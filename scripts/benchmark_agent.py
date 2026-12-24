import argparse
import asyncio
import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from httpx import ASGITransport, AsyncClient, HTTPError


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "data" / "agent_benchmark.json"
DEFAULT_OUTPUT = ROOT / "results" / "agent-benchmark.json"


def _contains(expected: Any, actual: Any) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _contains(value, actual[key])
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return isinstance(actual, list) and all(item in actual for item in expected)
    return expected == actual


def _matches_call(expectation: dict[str, Any], call: dict[str, Any]) -> bool:
    return (
        call.get("name") == expectation["tool"]
        and _contains(expectation.get("arguments", {}), call.get("arguments", {}))
        and _contains(expectation.get("output", {}), call.get("output", {}))
        and all(
            substring in json.dumps(call.get("output", {}), ensure_ascii=False)
            for substring in expectation.get("output_contains", [])
        )
    )


def _evaluate_case(case: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    all_calls = response.get("tool_calls", [])
    tool_calls = [call for call in all_calls if call.get("success") is True]
    required_tools = case.get("required_tools", [])
    observed_tools = {call.get("name") for call in tool_calls}
    checks = []

    for observation in case.get("observations", []):
        matched = any(_matches_call(observation, call) for call in tool_calls)
        checks.append({"tool": observation["tool"], "passed": matched})

    next_call_index = 0
    for expectation in case.get("ordered_calls", []):
        matching_index = next(
            (
                index
                for index in range(next_call_index, len(tool_calls))
                if _matches_call(expectation, tool_calls[index])
            ),
            None,
        )
        if matching_index is None:
            checks.append({"tool": expectation["tool"], "ordered": True, "passed": False})
            break
        checks.append({"tool": expectation["tool"], "ordered": True, "passed": True})
        next_call_index = matching_index + 1

    required_tools_present = set(required_tools).issubset(observed_tools)
    calls_succeeded = all(call.get("success") is True for call in all_calls)
    # A rejected schema attempt followed by a validated retry is recoverable.
    # Scenario success and first-attempt tool correctness are separate metrics.
    scenario_completed = (response.get("status") == "PASS"
                          if "status" in response else calls_succeeded)
    approval_matches = response.get("pending_approval") is case.get(
        "pending_approval", False
    )
    return {
        "correct": (
            response.get("status", "PASS") == "PASS"
            and response.get("network_restored", True)
            and required_tools_present
            and scenario_completed
            and approval_matches
            and all(check["passed"] for check in checks)
        ),
        "required_tools_present": required_tools_present,
        "calls_succeeded": calls_succeeded,
        "failed_call_count": len(all_calls) - len(tool_calls),
        "approval_matches": approval_matches,
        "observation_checks": checks,
    }


async def _run_cases(
    app: Any,
    cases: list[dict[str, Any]],
    temperature: float,
    timeout: float,
    on_case_complete: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    results = []
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://benchmark.local",
        timeout=timeout,
    ) as client:
        for case in cases:
            print(f"Running agent benchmark case: {case['id']}", flush=True)
            started = time.perf_counter()
            result: dict[str, Any] = {
                "id": case["id"],
                "scenario": case["scenario"],
            }
            try:
                response = await asyncio.wait_for(
                    client.post(
                        "/agent/run",
                        json={"task": case["scenario"], "temperature": temperature,
                              "checks": case.get("acceptance_checks", [])},
                    ),
                    timeout=timeout,
                )
                result["http_status"] = response.status_code
                result["latency_ms"] = (time.perf_counter() - started) * 1000
                try:
                    body = response.json()
                except ValueError:
                    body = {"detail": response.text}
                result["response"] = body
                if response.status_code == 200:
                    result["evaluation"] = _evaluate_case(case, body)
            except asyncio.TimeoutError:
                result.update(
                    {
                        "http_status": None,
                        "latency_ms": (time.perf_counter() - started) * 1000,
                        "error": f"Scenario exceeded timeout of {timeout:g} seconds",
                    }
                )
            except HTTPError as exc:
                result.update(
                    {
                        "http_status": None,
                        "latency_ms": (time.perf_counter() - started) * 1000,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
            results.append(result)
            if on_case_complete is not None:
                on_case_complete(result)
    return results


async def _benchmark(
    model: str,
    base_url: str,
    knowledge_dir: Path,
    dataset_path: Path,
    output_path: Path,
    temperature: float,
    case_id: str | None,
    timeout: float,
) -> dict[str, Any]:
    dataset_bytes = dataset_path.read_bytes()
    dataset = json.loads(dataset_bytes.decode("utf-8"))
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Benchmark dataset must contain a non-empty 'cases' array")
    if case_id is not None:
        cases = [case for case in cases if case.get("id") == case_id]
        if not cases:
            raise ValueError(f"No benchmark case found with id: {case_id}")

    os.environ["OLLAMA_MODEL"] = model
    os.environ["OLLAMA_BASE_URL"] = base_url
    os.environ["MOBILE_QA_KNOWLEDGE_DIR"] = str(knowledge_dir)

    from app.main import app

    results: list[dict[str, Any]] = []

    def write_report() -> dict[str, Any]:
        passed_count = sum(
            result.get("evaluation", {}).get("correct") is True
            for result in results
        )
        report = {
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "base_url": base_url,
            "temperature": temperature,
            "knowledge_dir": str(knowledge_dir),
            "dataset_version": dataset.get("version"),
            "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
            "case_count": len(cases),
            "completed_case_count": len(results),
            "correct_count": passed_count,
            "accuracy": passed_count / len(results) if results else 0.0,
            "cases": results,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return report

    def record_result(result: dict[str, Any]) -> None:
        results.append(result)
        write_report()

    await _run_cases(app, cases, temperature, timeout, record_result)
    report = write_report()
    return report


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Run Mobile QA function-calling scenarios against local Ollama."
    )
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--knowledge-dir", type=Path, default=ROOT / "knowledge")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--case-id")
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()

    report = asyncio.run(
        _benchmark(
            args.model,
            args.base_url,
            args.knowledge_dir,
            args.dataset,
            args.output,
            args.temperature,
            args.case_id,
            args.timeout,
        )
    )
    summary = {
        key: value
        for key, value in report.items()
        if key not in {"cases", "evaluated_at_utc", "dataset_sha256"}
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Detailed results: {args.output}")


if __name__ == "__main__":
    main()
