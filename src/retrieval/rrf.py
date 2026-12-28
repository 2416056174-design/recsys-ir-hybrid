from __future__ import annotations


def reciprocal_rank_fusion(
    rankings: dict[str, list[tuple[str, float]]],
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion (RRF)：无量纲依赖的多路召回融合。"""
    scores: dict[str, float] = {}
    weight_map = weights or {}
    for source, items in rankings.items():
        w = float(weight_map.get(source, 1.0))
        if w <= 0.0:
            continue
        for rank, (doc_id, _) in enumerate(items, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))
