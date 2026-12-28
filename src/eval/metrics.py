from __future__ import annotations

import math

import numpy as np


def recall_at_k(ranked_doc_ids: list[str], rel_docs: dict[str, int], k: int) -> float:
    relevant = {d for d, rel in rel_docs.items() if rel > 0}
    if not relevant:
        return 0.0
    hits = sum(1 for d in ranked_doc_ids[:k] if d in relevant)
    return hits / len(relevant)


def mrr_at_k(ranked_doc_ids: list[str], rel_docs: dict[str, int], k: int) -> float:
    relevant = {d for d, rel in rel_docs.items() if rel > 0}
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_doc_ids: list[str], rel_docs: dict[str, int], k: int) -> float:
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        rel = rel_docs.get(doc_id, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(idx + 1)

    ideal_rels = sorted((r for r in rel_docs.values() if r > 0), reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_rankings(
    qrels: dict[str, dict[str, int]],
    predictions: dict[str, list[str]],
    ks: list[int] | tuple[int, ...] = (3, 5, 10),
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    eval_qids = [qid for qid in predictions.keys() if qid in qrels]
    if not eval_qids:
        return metrics

    for k in ks:
        recalls = [recall_at_k(predictions[q], qrels[q], k) for q in eval_qids]
        mrrs = [mrr_at_k(predictions[q], qrels[q], k) for q in eval_qids]
        ndcgs = [ndcg_at_k(predictions[q], qrels[q], k) for q in eval_qids]
        metrics[f"Recall@{k}"] = round(float(np.mean(recalls)), 4)
        metrics[f"MRR@{k}"] = round(float(np.mean(mrrs)), 4)
        metrics[f"nDCG@{k}"] = round(float(np.mean(ndcgs)), 4)
    return metrics


def summarize_latency(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }
