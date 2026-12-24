import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.agent import ToolAgentRequest, run_tool_agent
from app.tools import (
    PerformUIActionInput,
    SimulatedAndroidEnvironment,
    SetNetworkInput,
    TOOL_DEFINITIONS,
    ToolRuntime,
    redact_secrets,
)
from scripts.benchmark_agent import _evaluate_case, _run_cases


def test_simulated_checkout_is_blocked_for_empty_cart():
    environment = SimulatedAndroidEnvironment()
    environment.screen = "cart"

    result = environment.perform_ui_action(
        PerformUIActionInput(action="checkout", value="")
    )

    assert result.action_succeeded
    assert result.screen == "error"
    assert result.order_count == 0
    assert result.message


def test_simulated_payment_failure_then_retry_creates_only_one_order():
    environment = SimulatedAndroidEnvironment()
    environment.screen = "payment"
    environment.set_network(SetNetworkInput(connected=False))
    failed_payment = environment.perform_ui_action(
        PerformUIActionInput(action="submit_payment", value="")
    )
    environment.set_network(SetNetworkInput(connected=True))
    successful_retry = environment.perform_ui_action(
        PerformUIActionInput(action="retry_payment", value="")
    )
    environment.screen = "payment"
    second_retry = environment.perform_ui_action(
        PerformUIActionInput(action="retry_payment", value="")
    )

    assert "сеть недоступна" in failed_payment.message
    assert successful_retry.order_count == 1
    assert second_retry.order_count == 1
    assert "не создал новый заказ" in second_retry.message


def test_tool_schemas_forbid_extra_arguments_and_list_all_tools():
    assert {
        definition.name for definition in TOOL_DEFINITIONS
    } == {
        "search_knowledge",
        "read_screen",
        "perform_ui_action",
        "set_network",
        "read_logs",
        "prepare_bug_report",
    }
    with pytest.raises(ValidationError):
        PerformUIActionInput(action="submit_payment", value="", unexpected=True)


def test_bug_report_tool_creates_only_a_pending_draft(tmp_path):
    runtime = ToolRuntime(tmp_path)
    result = runtime.invoke(
        "prepare_bug_report",
        json.dumps(
            {
                "title": "Сбой оплаты",
                "description": "Симуляция вернула ошибку.",
                "reproduction_steps": ["Отключить сеть", "Начать оплату"],
            }
        ),
    )

    assert result["posted"] is False
    assert result["approval_required"] is True
    assert len(runtime.environment.bug_drafts) == 1


def test_network_control_is_blocked_outside_payment_flow(tmp_path):
    runtime = ToolRuntime(tmp_path)

    with pytest.raises(ValueError, match="only on payment or error screens"):
        runtime.invoke("set_network", '{"connected":false}')


def test_ui_actions_follow_the_current_simulator_screen(tmp_path):
    runtime = ToolRuntime(tmp_path)

    unavailable = runtime.invoke(
        "perform_ui_action",
        '{"action":"open_payment","value":""}',
    )
    assert unavailable["action_succeeded"] is False
    assert unavailable["screen"] == "home"

    opened_catalog = runtime.invoke(
        "perform_ui_action",
        '{"action":"open_catalog","value":""}',
    )
    repeated_catalog = runtime.invoke(
        "perform_ui_action",
        '{"action":"open_catalog","value":""}',
    )
    assert opened_catalog["action_succeeded"] is True
    assert repeated_catalog["action_succeeded"] is False


def test_logs_redact_secret_values():
    assert redact_secrets("token=abc password: secret123") == (
        "token=[REDACTED] password=[REDACTED]"
    )


class FakeMessage:
    def __init__(self, tool_calls=None, content=None):
        self.tool_calls = tool_calls or []
        self.content = content

    def model_dump(self, exclude_none=True):
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                }
                for tool_call in self.tool_calls
            ],
        }


def _completion(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_agent_observes_and_replans_after_batched_calls(tmp_path):
    def action(call_id, action):
        return SimpleNamespace(id=call_id, function=SimpleNamespace(
            name="perform_ui_action", arguments=json.dumps({"action": action})))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=AsyncMock(side_effect=[
            _completion(FakeMessage(tool_calls=[
                action("first", "open_catalog"), action("discarded", "select_product")])),
            _completion(FakeMessage(tool_calls=[action("second", "select_product")])),
        ]))))
    result = asyncio.run(run_tool_agent(
        ToolAgentRequest(task="Открой каталог, выбери товар", checks=[
            {"name": "Каталог", "tool": "perform_ui_action",
             "arguments": {"action": "open_catalog"}, "expected": {"screen": "catalog"}},
            {"name": "Товар", "tool": "perform_ui_action",
             "arguments": {"action": "select_product"}, "expected": {"screen": "product"}},
        ]), client=client, model="fake", knowledge_dir=tmp_path))
    assert result.status == "PASS"
    assert result.metrics["model_calls"] == 2
    assert result.metrics["ignored_batch_calls"] == 1
    assert not any(c.call_id == "discarded" for c in result.tool_calls)
    assert sum(c.name == "read_screen" for c in result.tool_calls) == 3
    assert sum(c.name == "search_knowledge" for c in result.tool_calls) == 1
    second = client.chat.completions.create.await_args_list[1].kwargs
    assert len(second["tools"]) == 1
    assert "action" not in second["tools"][0]["function"]["parameters"]["properties"]


def test_agent_benchmark_checks_observations_and_required_tools():
    case = {
        "required_tools": ["perform_ui_action"],
        "observations": [
            {
                "tool": "perform_ui_action",
                "arguments": {"action": "checkout"},
                "output": {"screen": "error", "order_count": 0},
            }
        ],
        "ordered_calls": [
            {"tool": "perform_ui_action", "arguments": {"action": "open_cart"}},
            {"tool": "perform_ui_action", "arguments": {"action": "checkout"}},
        ],
        "pending_approval": False,
    }
    response = {
        "pending_approval": False,
        "tool_calls": [
            {
                "name": "perform_ui_action",
                "arguments": {"action": "checkout", "value": ""},
                "success": True,
                "output": {"screen": "error", "order_count": 0},
            }
        ],
    }
    response["tool_calls"].insert(
        0,
        {
            "name": "perform_ui_action",
            "arguments": {"action": "open_cart", "value": ""},
            "success": True,
            "output": {"screen": "cart"},
        },
    )

    evaluation = _evaluate_case(case, response)

    assert evaluation["correct"]
    response["tool_calls"][0], response["tool_calls"][1] = (
        response["tool_calls"][1],
        response["tool_calls"][0],
    )
    assert not _evaluate_case(case, response)["correct"]
    response["tool_calls"][0], response["tool_calls"][1] = (
        response["tool_calls"][1],
        response["tool_calls"][0],
    )
    response["tool_calls"][1]["output"]["order_count"] = 1
    assert not _evaluate_case(case, response)["correct"]


def test_agent_benchmark_enforces_timeout_for_asgi_requests():
    async def slow_app(scope, receive, send):
        await asyncio.sleep(0.1)

    results = asyncio.run(
        _run_cases(
            slow_app,
            [{"id": "slow", "scenario": "wait"}],
            temperature=0.2,
            timeout=0.01,
        )
    )

    assert results[0]["http_status"] is None
    assert "exceeded timeout" in results[0]["error"]
