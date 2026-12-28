import pytest

from src.eval.metrics import evaluate_rankings, mrr_at_k, ndcg_at_k, recall_at_k, summarize_latency


def test_ir_metrics_exact_values() -> None:
    qrels = {"d1": 2, "d3": 1}
    ranked = ["d2", "d1", "d3"]

    assert recall_at_k(ranked, qrels, k=1) == pytest.approx(0.0)
    assert recall_at_k(ranked, qrels, k=2) == pytest.approx(0.5)
    assert recall_at_k(ranked, qrels, k=3) == pytest.approx(1.0)
    assert mrr_at_k(ranked, qrels, k=3) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(ranked, qrels, k=3) < 1.0

    summary = evaluate_rankings({"q1": qrels}, {"q1": ranked}, ks=[3])
    assert summary["Recall@3"] == pytest.approx(1.0)
    assert summary["MRR@3"] == pytest.approx(0.5)


def test_latency_summary() -> None:
    stats = summarize_latency([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats["mean_ms"] == pytest.approx(30.0)
    assert stats["p50_ms"] == pytest.approx(30.0)
    assert stats["p95_ms"] >= stats["p50_ms"]
