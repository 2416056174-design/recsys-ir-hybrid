from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

from src.rerank.cross_encoder import OptionalCrossEncoderReranker
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.rrf import reciprocal_rank_fusion


@dataclass
class SearchOutput:
    query: str
    bm25: list[tuple[str, float]]
    dense: list[tuple[str, float]]
    rrf: list[tuple[str, float]]
    final: list[tuple[str, float]]
    latency_ms: float


class HybridRetrievalPipeline:
    """端到端混合检索管线：BM25 + Dense -> RRF -> 可选 Cross-Encoder 重排。"""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        ret_cfg = config.get("retrieval", {})
        bm25_cfg = ret_cfg.get("bm25", {})
        dense_cfg = ret_cfg.get("dense", {})
        rerank_cfg = config.get("rerank", {})

        self.top_k = int(ret_cfg.get("top_k", 20))
        self.rrf_k = int(ret_cfg.get("rrf", {}).get("k", 60))
        self.rrf_weights = ret_cfg.get("rrf", {}).get("weights", {"bm25": 1.0, "dense": 1.0})

        dense_backend = os.getenv("DENSE_BACKEND", dense_cfg.get("backend", "hashing"))
        dense_device = os.getenv("DEVICE", dense_cfg.get("device", "auto"))

        self.bm25 = BM25Retriever(
            k1=float(bm25_cfg.get("k1", 1.5)),
            b=float(bm25_cfg.get("b", 0.75)),
        )
        self.dense = DenseRetriever(
            backend=dense_backend,
            model_name=os.getenv("DENSE_MODEL_NAME", dense_cfg.get("model_name", "")),
            dim=int(dense_cfg.get("dim", 256)),
            device=dense_device,
        )

        env_rerank = os.getenv("ENABLE_RERANK")
        if env_rerank is not None:
            self.enable_rerank = env_rerank.lower() in {"1", "true", "yes"}
        else:
            self.enable_rerank = bool(rerank_cfg.get("enabled", False))

        self.rerank_top_n = int(rerank_cfg.get("top_n_candidates", 20))
        self.rerank_top_k = int(rerank_cfg.get("top_k", 10))
        self.reranker: OptionalCrossEncoderReranker | None = None
        if self.enable_rerank:
            self.reranker = OptionalCrossEncoderReranker(
                model_name=os.getenv("RERANK_MODEL_NAME", rerank_cfg.get("model_name", "")),
                device=os.getenv("DEVICE", rerank_cfg.get("device", "auto")),
                fallback_to_cpu=os.getenv(
                    "FALLBACK_TO_CPU", str(rerank_cfg.get("fallback_to_cpu", True))
                ).lower()
                in {"1", "true", "yes"},
                batch_size=int(os.getenv("RERANK_BATCH_SIZE", rerank_cfg.get("batch_size", 16))),
            )

        self.corpus: dict[str, dict[str, Any]] = {}

    def fit(self, corpus: dict[str, dict[str, Any]]) -> "HybridRetrievalPipeline":
        self.corpus = corpus
        self.bm25.fit(corpus)
        self.dense.fit(corpus)
        return self

    def search(
        self,
        query: str,
        top_k: int | None = None,
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
        rrf_k: int | None = None,
    ) -> SearchOutput:
        t0 = time.perf_counter()
        k = top_k or self.top_k
        bm25_res = self.bm25.search(query, top_k=k)
        dense_res = self.dense.search(query, top_k=k)

        weights = {
            "bm25": self.rrf_weights.get("bm25", 1.0) if bm25_weight is None else bm25_weight,
            "dense": self.rrf_weights.get("dense", 1.0) if dense_weight is None else dense_weight,
        }
        rrf_res = reciprocal_rank_fusion(
            {"bm25": bm25_res, "dense": dense_res},
            k=self.rrf_k if rrf_k is None else rrf_k,
            weights=weights,
        )[:k]

        if self.enable_rerank and self.reranker is not None:
            final_res = self.reranker.rerank(
                query=query,
                candidates=rrf_res[: self.rerank_top_n],
                corpus=self.corpus,
                top_k=min(self.rerank_top_k, k),
            )
        else:
            final_res = rrf_res

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SearchOutput(
            query=query,
            bm25=bm25_res,
            dense=dense_res,
            rrf=rrf_res,
            final=final_res,
            latency_ms=latency_ms,
        )
