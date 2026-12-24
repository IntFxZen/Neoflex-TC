import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.agent import (AcceptanceCheck, ToolCallRecord, ToolAgentRequest,
                       _tool_names_for_task, evaluate_checks, run_tool_agent)
from app.tools import ToolRuntime
from tests.test_tools import FakeMessage, _completion


def record(output, success=True):
    return ToolCallRecord(call_id="evidence-1", name="perform_ui_action",
                          arguments={"action": "checkout"}, success=success, output=output)


@pytest.mark.parametrize("output,success,status", [
    ({"order_count": 0}, True, "PASS"),
    ({"order_count": 1}, True, "FAIL"),
    ({"order_count": 0}, False, "BLOCKED"),
    ({"order_count": False}, True, "FAIL"),
])
def test_results_use_observations(output, success, status):
    check = AcceptanceCheck(name="Нет заказа", tool="perform_ui_action",
                            arguments={"action": "checkout"}, expected={"order_count": 0})
    result = evaluate_checks([check], [record(output, success)])[0]
    assert result.status == status
    assert result.evidence_call_id == "evidence-1"


def test_missing_or_out_of_order_evidence_is_blocked():
    check = AcceptanceCheck(name="Проверка", tool="perform_ui_action",
                            expected={"order_count": 0})
    assert evaluate_checks([check], [])[0].status == "BLOCKED"
    assert evaluate_checks([check, check], [record({"order_count": 0})])[1].status == "BLOCKED"


@pytest.mark.parametrize("task,tool", [
    ("Не создавай баг", "prepare_bug_report"),
    ("Не читай логи", "read_logs"),
    ("Не отключай сеть", "set_network"),
    ("Проверь каталог", "read_logs"),
    ("Проверь баг оплаты", "prepare_bug_report"),
])
def test_prohibitions_and_mentions_do_not_grant_permissions(task, tool):
    assert tool not in _tool_names_for_task(task)


def test_draft_request_survives_publication_prohibition():
    assert "prepare_bug_report" in _tool_names_for_task(
        "Подготовь черновик дефекта. Не публикуй тикет."
    )


@pytest.mark.parametrize("failure", ["normal", "error", "cancel"])
def test_network_restored_after_every_exit(tmp_path, monkeypatch, failure):
    runtime = ToolRuntime(tmp_path)
    monkeypatch.setattr("app.agent.ToolRuntime", lambda _: runtime)
    async def completion(**kwargs):
        runtime.environment.network_connected = False
        if failure == "error":
            raise RuntimeError("provider failed")
        if failure == "cancel":
            raise asyncio.CancelledError()
        if "response_format" in kwargs:
            return _completion(FakeMessage(content=json.dumps({
                "summary": "Успех без доказательств", "findings": [],
                "needs_human_review": False,
            })))
        return _completion(FakeMessage())
    client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=completion)))
    async def run():
        return await run_tool_agent(ToolAgentRequest(task="Проверь оплату"),
                                    client=client, model="fake", knowledge_dir=tmp_path)
    if failure == "normal":
        result = asyncio.run(run())
        assert result.status == "BLOCKED"
        assert result.network_restored
        assert result.tool_calls[-1].name == "cleanup_network"
        assert "Успех без доказательств" not in result.conclusion.summary
    else:
        with pytest.raises(RuntimeError if failure == "error" else asyncio.CancelledError):
            asyncio.run(run())
    assert runtime.environment.network_connected is True

@pytest.mark.parametrize("case_index", [0, 1, 2])
def test_assignment_scenarios_with_scripted_model(tmp_path, case_index):
    """Real tool execution; only LLM tool selection is scripted."""
    from pathlib import Path
    dataset = json.loads(Path("data/agent_benchmark.json").read_text(encoding="utf-8"))
    case = dataset["cases"][case_index]
    steps = []
    steps.extend((c["tool"], c.get("arguments", {})) for c in case["acceptance_checks"])
    if case_index == 2:
        steps[-1] = ("prepare_bug_report", {
            "title": "Тестовый черновик", "description": "Сценарий из задания",
            "reproduction_steps": ["Отключить сеть", "Начать оплату"],
        })
    completions = []
    for i, (name, args) in enumerate(steps):
        completions.append(_completion(FakeMessage(tool_calls=[
            SimpleNamespace(id=f"call-{i}", function=SimpleNamespace(
                name=name, arguments=json.dumps(args)))
        ])))
    completions.extend([
        _completion(FakeMessage()),
        _completion(FakeMessage(content=json.dumps({
            "summary": "Сводка модели", "findings": [], "needs_human_review": False,
        }))),
    ])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=AsyncMock(side_effect=completions))))
    result = asyncio.run(run_tool_agent(
        ToolAgentRequest(task=case["scenario"], checks=case["acceptance_checks"]),
        client=client, model="scripted", knowledge_dir=tmp_path))
    assert result.status == "PASS"
    assert result.network_restored
    assert result.pending_approval == case["pending_approval"]
    assert all(c.evidence_call_id for c in result.checks)

def test_rejected_attempt_can_recover_but_mismatch_cannot_be_hidden():
    check = AcceptanceCheck(name="Нет заказа", tool="perform_ui_action",
                            arguments={"action": "checkout"}, expected={"order_count": 0})
    assert evaluate_checks([check], [record({}, False), record({"order_count": 0})])[0].status == "PASS"
    assert evaluate_checks([check], [record({"order_count": 1}), record({"order_count": 0})])[0].status == "FAIL"


def test_prohibited_check_cannot_grant_capability(tmp_path):
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())))
    result = asyncio.run(run_tool_agent(
        ToolAgentRequest(task="Не отключай сеть", checks=[
            {"name": "Запрещённое воздействие", "tool": "set_network",
             "arguments": {"connected": False}, "expected": {"network_connected": False}}
        ]), client=client, model="fake", knowledge_dir=tmp_path))
    assert result.status == "BLOCKED"
    assert result.network_restored
    client.chat.completions.create.assert_not_awaited()
    assert not any(c.name == "set_network" for c in result.tool_calls)


def test_premature_finish_is_retried_with_bounded_budget(tmp_path):
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=AsyncMock(return_value=_completion(FakeMessage())))))
    result = asyncio.run(run_tool_agent(
        ToolAgentRequest(task="Открой корзину", checks=[
            {"name": "Корзина", "tool": "perform_ui_action",
             "arguments": {"action": "open_cart"}, "expected": {"screen": "cart"}}
        ]), client=client, model="fake", knowledge_dir=tmp_path))
    assert result.status == "BLOCKED"
    assert result.network_restored
    assert client.chat.completions.create.await_count == 3

def test_bound_plan_ignores_model_fields_outside_exposed_schema(tmp_path):
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=AsyncMock(return_value=_completion(FakeMessage(tool_calls=[
            SimpleNamespace(id="bound", function=SimpleNamespace(
                name="perform_ui_action",
                arguments='{"object":"invented","action":"submit_payment"}'))
        ]))))))
    result = asyncio.run(run_tool_agent(
        ToolAgentRequest(task="Открой корзину", checks=[
            {"name": "Корзина", "tool": "perform_ui_action",
             "arguments": {"action": "open_cart"}, "expected": {"screen": "cart"}}
        ]), client=client, model="fake", knowledge_dir=tmp_path))
    assert result.status == "PASS"
    call = next(c for c in result.tool_calls if c.call_id == "bound")
    assert call.arguments == {"action": "open_cart"}
    assert result.metrics["ignored_argument_fields"] == 2


def test_model_cannot_supply_expected_output_as_evidence(tmp_path):
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=AsyncMock(return_value=_completion(FakeMessage(tool_calls=[
            SimpleNamespace(id="actual", function=SimpleNamespace(
                name="perform_ui_action", arguments='{"order_count":10}'))
        ]))))))
    result = asyncio.run(run_tool_agent(
        ToolAgentRequest(task="Открой корзину", checks=[
            {"name": "Заведомо неверное ожидание", "tool": "perform_ui_action",
             "arguments": {"action": "open_cart"}, "expected": {"order_count": 10}}
        ]), client=client, model="fake", knowledge_dir=tmp_path))
    assert result.status == "FAIL"
    assert result.tool_calls[2].output["order_count"] == 0
    assert client.chat.completions.create.await_count == 1

def test_benchmark_distinguishes_recovery_from_scenario_failure():
    from scripts.benchmark_agent import _evaluate_case
    case = {"required_tools": ["perform_ui_action"], "observations": [
        {"tool": "perform_ui_action", "output": {"screen": "cart"}}
    ]}
    failed = {"name": "perform_ui_action", "arguments": {}, "success": False,
              "output": {"error": "invalid arguments"}}
    passed = {"name": "perform_ui_action", "arguments": {}, "success": True,
              "output": {"screen": "cart"}}
    response = {"status": "PASS", "network_restored": True, "pending_approval": False,
                "tool_calls": [failed, passed]}
    result = _evaluate_case(case, response)
    assert result["correct"]
    assert not result["calls_succeeded"]
    assert result["failed_call_count"] == 1
    response["status"] = "BLOCKED"
    assert not _evaluate_case(case, response)["correct"]
    response["status"] = "PASS"
    response["tool_calls"] = [failed]
    assert not _evaluate_case(case, response)["correct"]
