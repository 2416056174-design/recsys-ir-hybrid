from __future__ import annotations

import math
import re
from collections import Counter

try:
    import jieba
except ImportError:  # pragma: no cover
    jieba = None


_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def tokenize_zh(text: str) -> list[str]:
    text = text.strip().lower()
    if not text:
        return []
    if jieba is not None:
        return [tok.strip() for tok in jieba.lcut(text) if tok.strip() and not tok.isspace()]
    return _TOKEN_PATTERN.findall(text)


class BM25Retriever:
    """轻量纯 Python BM25 稀疏检索器（支持中文分词与参数 k1 / b 调节）。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.avg_doc_len: float = 0.0
        self.idf: dict[str, float] = {}

    def fit(self, corpus: dict[str, dict[str, str]]) -> "BM25Retriever":
        self.doc_ids = list(corpus.keys())
        self.doc_freqs = []
        self.doc_lens = []
        df: Counter[str] = Counter()

        for doc_id in self.doc_ids:
            doc = corpus[doc_id]
            full_text = f"{doc.get('title', '')} {doc.get('text', '')}"
            tokens = tokenize_zh(full_text)
            tf = Counter(tokens)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(tokens))
            for term in tf.keys():
                df[term] += 1

        n_docs = len(self.doc_ids)
        self.avg_doc_len = sum(self.doc_lens) / max(1, n_docs)
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        return self

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        q_tokens = tokenize_zh(query)
        if not q_tokens or not self.doc_ids:
            return []

        scores: list[tuple[str, float]] = []
        for idx, doc_id in enumerate(self.doc_ids):
            tf = self.doc_freqs[idx]
            dl = self.doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                freq = tf[term]
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / max(1e-9, self.avg_doc_len))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scores.append((doc_id, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
