from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from src.retrieval.bm25 import tokenize_zh


class DenseRetriever:
    """稠密向量召回：默认 hashing 零权重离线跑通，可切换 sentence_transformer（如 BGE 中文模型）。"""

    def __init__(
        self,
        backend: str = "hashing",
        model_name: str = "BAAI/bge-small-zh-v1.5",
        dim: int = 256,
        device: str = "auto",
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self.dim = dim
        self.device = device
        self._st_model: Any = None
        self.doc_ids: list[str] = []
        self.doc_embeddings: np.ndarray | None = None

        if self.backend == "sentence_transformer":
            self._init_sentence_transformer()

    def _init_sentence_transformer(self) -> None:
        from sentence_transformers import SentenceTransformer

        resolved_device = self.device
        if resolved_device == "auto":
            try:
                import torch

                resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                resolved_device = "cpu"
        self._st_model = SentenceTransformer(self.model_name, device=resolved_device)

    def _hash_encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize_zh(text)
        # 加入字符 2-gram，提高中文语义/子词重叠鲁棒性
        compact = "".join(text.lower().split())
        bigrams = [compact[i : i + 2] for i in range(max(0, len(compact) - 1))]
        for feat in tokens + bigrams:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.backend == "sentence_transformer" and self._st_model is not None:
            emb = self._st_model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
            return np.asarray(emb, dtype=np.float32)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._hash_encode_one(t) for t in texts])

    def fit(self, corpus: dict[str, dict[str, str]]) -> "DenseRetriever":
        self.doc_ids = list(corpus.keys())
        texts = [f"{corpus[d].get('title', '')} {corpus[d].get('text', '')}" for d in self.doc_ids]
        self.doc_embeddings = self.encode(texts)
        return self

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        if self.doc_embeddings is None or not self.doc_ids:
            return []
        q_emb = self.encode([query])[0]
        sims = self.doc_embeddings @ q_emb
        top_idx = np.argsort(-sims)[:top_k]
        return [(self.doc_ids[int(i)], float(sims[int(i)])) for i in top_idx]
