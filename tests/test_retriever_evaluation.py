import math

import pytest

from scripts.evaluate_retriever import calculate_metrics, evaluate


def test_calculate_metrics_uses_rank_and_graded_relevance():
    metrics = calculate_metrics(
        ["relevant-first", "irrelevant", "relevant-second"],
        {"relevant-first": 3, "relevant-second": 1},
        k=3,
    )

    assert metrics["precision@3"] == pytest.approx(2 / 3)
    assert metrics["precision@returned"] == pytest.approx(2 / 3)
    assert metrics["recall@3"] == 1
    assert metrics["mrr"] == 1
    expected_ndcg = (7 + 1 / math.log2(4)) / (7 + 1 / math.log2(3))
    assert metrics["ndcg@3"] == pytest.approx(expected_ndcg)


def test_calculate_metrics_returns_zero_when_no_relevant_chunk_is_retrieved():
    metrics = calculate_metrics(["other"], {"relevant": 3}, k=5)

    assert metrics == {
        "precision@5": 0,
        "precision@returned": 0,
        "recall@5": 0,
        "mrr": 0,
        "ndcg@5": 0,
    }


def test_evaluate_validates_labels_against_the_corpus(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "known.md").write_text("Оплата заказа", encoding="utf-8")
    dataset = tmp_path / "queries.json"
    dataset.write_text(
        '{"queries":[{"id":"q1","query":"оплата","answerable":true,'
        '"relevant_chunks":[{"id":"missing.md#1","relevance":3}]}]}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown chunk id"):
        evaluate(corpus, dataset)


def test_evaluate_reports_retrieval_for_unanswerable_queries(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "known.md").write_text("Оплата заказа", encoding="utf-8")
    dataset = tmp_path / "queries.json"
    dataset.write_text(
        '{"queries":[{"id":"q1","query":"гироскоп","answerable":false,'
        '"relevant_chunks":[]}]}',
        encoding="utf-8",
    )

    report = evaluate(corpus, dataset, k=5, repeats=1)

    assert report["summary"]["unanswerable_retrieval_rate"] == 0
    assert report["summary"]["answerable_queries"] == 0

@pytest.mark.parametrize("chunk_id,relevance,error", [
    ("known.md#1", True, "must be 1, 2, or 3"),
    (["known.md#1"], 3, "unknown chunk id"),
])
def test_evaluate_rejects_invalid_relevance_types(tmp_path, chunk_id, relevance, error):
    import json
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "known.md").write_text("Оплата заказа", encoding="utf-8")
    dataset = tmp_path / "queries.json"
    dataset.write_text(json.dumps({"queries": [{
        "id": "q1", "query": "оплата", "answerable": True,
        "relevant_chunks": [{"id": chunk_id, "relevance": relevance}],
    }]}), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        evaluate(corpus, dataset)
