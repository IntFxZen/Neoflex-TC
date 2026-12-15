import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from httpx import ASGITransport, AsyncClient, HTTPError


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "data" / "ollama_benchmark.json"
DEFAULT_OUTPUT = ROOT / "results" / "ollama-benchmark.json"


def _text_values(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for nested_value in value.values():
            yield from _text_values(nested_value)
    elif isinstance(value, list):
        for nested_value in value:
            yield from _text_values(nested_value)


def _percentile(values: list[float], percentile: int) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile / 100 * len(ordered)) - 1)
    return ordered[index]


async def _run_cases(
    app: Any, cases: list[dict[str, Any]], temperature: float
) -> list[dict[str, Any]]:
    results = []
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://benchmark.local",
        timeout=600,
    ) as client:
        for case in cases:
            started = time.perf_counter()
            try:
                response = await client.post(
                    "/generate",
                    json={"task": case["scenario"], "temperature": temperature},
                )
                latency_ms = (time.perf_counter() - started) * 1000
                try:
                    body = response.json()
                except ValueError:
                    body = {"detail": response.text}

                result: dict[str, Any] = {
                    "id": case["id"],
                    "scenario": case["scenario"],
                    "review_points": case.get("review_points", []),
                    "http_status": response.status_code,
                    "schema_valid": response.status_code == 200,
                    "latency_ms": latency_ms,
                    "response": body,
                }
                if response.status_code == 200:
                    text_fields = list(_text_values(body))
                    russian_fields = [
                        bool(re.search(r"[А-Яа-яЁё]", text)) for text in text_fields
                    ]
                    result["russian_text_fields"] = {
                        "with_cyrillic": sum(russian_fields),
                        "total": len(russian_fields),
                        "all_russian": bool(russian_fields) and all(russian_fields),
                    }
            except HTTPError as exc:
                result = {
                    "id": case["id"],
                    "scenario": case["scenario"],
                    "review_points": case.get("review_points", []),
                    "http_status": None,
                    "schema_valid": False,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            results.append(result)
    return results


async def _benchmark(
    model: str,
    base_url: str,
    knowledge_dir: Path,
    dataset_path: Path,
    output_path: Path,
    temperature: float,
) -> dict[str, Any]:
    dataset_bytes = dataset_path.read_bytes()
    dataset = json.loads(dataset_bytes.decode("utf-8"))
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Benchmark dataset must contain a non-empty 'cases' array")

    os.environ["OLLAMA_MODEL"] = model
    os.environ["OLLAMA_BASE_URL"] = base_url
    os.environ["MOBILE_QA_KNOWLEDGE_DIR"] = str(knowledge_dir)

    from app.main import app

    results = await _run_cases(app, cases, temperature)
    latencies = [result["latency_ms"] for result in results]
    valid_count = sum(result["schema_valid"] for result in results)
    russian_results = [
        result["russian_text_fields"]
        for result in results
        if result.get("schema_valid")
    ]
    russian_field_count = sum(item["with_cyrillic"] for item in russian_results)
    total_text_fields = sum(item["total"] for item in russian_results)

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "base_url": base_url,
        "temperature": temperature,
        "knowledge_dir": str(knowledge_dir),
        "dataset_version": dataset.get("version"),
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "case_count": len(cases),
        "schema_valid_count": valid_count,
        "schema_valid_rate": valid_count / len(cases),
        "all_text_russian_count": sum(
            item["all_russian"] for item in russian_results
        ),
        "russian_text_field_rate": (
            russian_field_count / total_text_fields if total_text_fields else 0.0
        ),
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "cases": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a local Ollama smoke benchmark through the Mobile QA API."
    )
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--knowledge-dir", type=Path, default=ROOT / "knowledge")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()

    report = asyncio.run(
        _benchmark(
            args.model,
            args.base_url,
            args.knowledge_dir,
            args.dataset,
            args.output,
            args.temperature,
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
