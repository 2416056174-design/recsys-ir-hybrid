from src.retrieval.rrf import reciprocal_rank_fusion


def test_rrf_prefers_consensus_document() -> None:
    rankings = {
        "bm25": [("d1", 10.0), ("d2", 8.0), ("d3", 5.0)],
        "dense": [("d2", 0.92), ("d3", 0.85), ("d1", 0.70)],
    }
    fused = reciprocal_rank_fusion(rankings, k=60, weights={"bm25": 1.0, "dense": 1.0})
    ranked_ids = [doc_id for doc_id, _ in fused]
    # d2 在两路分别是第 2 名和第 1 名，RRF 得分应高于 (1, 3) 的 d1
    assert ranked_ids[0] == "d2"
    assert set(ranked_ids) == {"d1", "d2", "d3"}
