import argparse
import hashlib
import json
import math
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.retriever import BM25Retriever, DocumentChunk, load_knowledge_chunks


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "data" / "retriever_eval_corpus"
DEFAULT_DATASET = ROOT / "data" / "retriever_eval.json"
DEFAULT_OUTPUT = ROOT / "results" / "retriever-evaluation.json"


def calculate_metrics(
    retrieved_ids: list[str], relevance_by_id: dict[str, int], k: int
) -> dict[str, float]:
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not relevance_by_id:
        raise ValueError("At least one relevant chunk is required")

    top_ids = retrieved_ids[:k]
    relevant_found = sum(
        1 for chunk_id in top_ids if relevance_by_id.get(chunk_id, 0) > 0
    )
    precision = relevant_found / k
    precision_returned = relevant_found / len(top_ids) if top_ids else 0.0
    recall = relevant_found / len(relevance_by_id)
    reciprocal_rank = next(
        (
            1 / rank
            for rank, chunk_id in enumerate(top_ids, start=1)
            if relevance_by_id.get(chunk_id, 0) > 0
        ),
        0.0,
    )

    def dcg(relevances: list[int]) -> float:
        return sum(
            (2**relevance - 1) / math.log2(rank + 1)
            for rank, relevance in enumerate(relevances, start=1)
        )

    actual_relevances = [
        relevance_by_id.get(chunk_id, 0) for chunk_id in top_ids
    ]
    ideal_relevances = sorted(relevance_by_id.values(), reverse=True)[:k]
    ideal_dcg = dcg(ideal_relevances)
    ndcg = dcg(actual_relevances) / ideal_dcg if ideal_dcg else 0.0
    return {
        f"precision@{k}": precision,
        "precision@returned": precision_returned,
        f"recall@{k}": recall,
        "mrr": reciprocal_rank,
        f"ndcg@{k}": ndcg,
    }


def _chunk_ids(chunks: list[DocumentChunk]) -> list[str]:
    source_counts: dict[str, int] = {}
    ids = []
    for chunk in chunks:
        source_counts[chunk.source] = source_counts.get(chunk.source, 0) + 1
        ids.append(f"{chunk.source}#{source_counts[chunk.source]}")
    return ids


def _sha256(paths: list[Path], *, root: Path | None = None) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        name = path.relative_to(root).as_posix() if root else path.name
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _percentile(values: list[float], percentile: int) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(percentile / 100 * len(ordered)) - 1)
    return ordered[index]


def evaluate(
    corpus_dir: Path, dataset_path: Path, *, k: int = 5, repeats: int = 5
) -> dict[str, Any]:
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if repeats <= 0:
        raise ValueError("repeats must be greater than zero")

    corpus_files = sorted(
        path
        for path in corpus_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}
    )
    if not corpus_files:
        raise ValueError(f"No Markdown or TXT documents found in {corpus_dir}")
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(dataset, dict):
        raise ValueError("Dataset must be a JSON object")
    queries = dataset.get("queries")
    if not isinstance(queries, list) or not queries:
        raise ValueError("Dataset must contain a non-empty 'queries' array")

    chunks = load_knowledge_chunks(corpus_dir)
    ids = _chunk_ids(chunks)
    id_by_chunk_object = {id(chunk): chunk_id for chunk, chunk_id in zip(chunks, ids)}
    known_ids = set(ids)
    retriever = BM25Retriever(chunks)
    query_ids: set[str] = set()
    answerable_metrics: list[dict[str, float]] = []
    unanswerable_count = 0
    unanswerable_with_results = 0
    all_latencies_ms: list[float] = []
    query_results = []

    for query_data in queries:
        if not isinstance(query_data, dict):
            raise ValueError("Each query must be a JSON object")
        query_id = query_data.get("id")
        query = query_data.get("query")
        answerable = query_data.get("answerable")
        relevant_chunks = query_data.get("relevant_chunks")
        if not isinstance(query_id, str) or not query_id or query_id in query_ids:
            raise ValueError(f"Missing or duplicate query id: {query_id!r}")
        query_ids.add(query_id)
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Query {query_id} must have non-empty text")
        if not isinstance(answerable, bool) or not isinstance(relevant_chunks, list):
            raise ValueError(f"Query {query_id} has invalid answerability labels")

        relevance_by_id: dict[str, int] = {}
        for item in relevant_chunks:
            if not isinstance(item, dict):
                raise ValueError(f"Query {query_id} has an invalid relevance label")
            chunk_id = item.get("id")
            relevance = item.get("relevance")
            if not isinstance(chunk_id, str) or chunk_id not in known_ids:
                raise ValueError(
                    f"Query {query_id} references unknown chunk id {chunk_id!r}"
                )
            if type(relevance) is not int or not 1 <= relevance <= 3:
                raise ValueError(
                    f"Query {query_id} relevance for {chunk_id!r} must be 1, 2, or 3"
                )
            if chunk_id in relevance_by_id:
                raise ValueError(f"Query {query_id} repeats chunk id {chunk_id!r}")
            relevance_by_id[chunk_id] = relevance
        if answerable != bool(relevance_by_id):
            raise ValueError(
                f"Query {query_id}: answerable must match whether relevant_chunks is non-empty"
            )

        latencies = []
        results = []
        for _ in range(repeats):
            started = time.perf_counter()
            results = retriever.retrieve(query, top_k=k)
            latencies.append((time.perf_counter() - started) * 1000)
        all_latencies_ms.extend(latencies)
        retrieved_ids = [
            id_by_chunk_object[id(result.document)]
            for result in results
        ]

        per_query: dict[str, Any] = {
            "id": query_id,
            "query": query,
            "answerable": answerable,
            "retrieved_chunk_ids": retrieved_ids,
            "relevant_chunks": relevant_chunks,
            "median_latency_ms": statistics.median(latencies),
        }
        if answerable:
            metrics = calculate_metrics(retrieved_ids, relevance_by_id, k)
            per_query["metrics"] = metrics
            answerable_metrics.append(metrics)
        else:
            unanswerable_count += 1
            if retrieved_ids:
                unanswerable_with_results += 1
        query_results.append(per_query)

    metric_names = [
        f"precision@{k}",
        "precision@returned",
        f"recall@{k}",
        "mrr",
        f"ndcg@{k}",
    ]
    summary = {
        name: (
            statistics.mean(metric[name] for metric in answerable_metrics)
            if answerable_metrics
            else None
        )
        for name in metric_names
    }
    summary["answerable_queries"] = len(answerable_metrics)
    summary["unanswerable_queries"] = unanswerable_count
    summary["unanswerable_retrieval_rate"] = (
        unanswerable_with_results / unanswerable_count if unanswerable_count else 0.0
    )
    summary["latency_p50_ms"] = _percentile(all_latencies_ms, 50)
    summary["latency_p95_ms"] = _percentile(all_latencies_ms, 95)

    return {
        "dataset_version": dataset.get("version"),
        "dataset_description": dataset.get("description"),
        "corpus_documents": len(corpus_files),
        "corpus_chunks": len(chunks),
        "corpus_sha256": _sha256(corpus_files, root=corpus_dir),
        "dataset_sha256": _sha256([dataset_path]),
        "retriever": "BM25",
        "k": k,
        "repeats_per_query": repeats,
        "python_version": platform.python_version(),
        "summary": summary,
        "queries": query_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the Mobile QA Agent BM25 retriever."
    )
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    report = evaluate(args.corpus, args.dataset, k=args.k, repeats=args.repeats)
    report["evaluated_at_utc"] = datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Detailed results: {args.output}")


if __name__ == "__main__":
    main()
