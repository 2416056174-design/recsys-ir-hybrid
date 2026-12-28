from __future__ import annotations

from typing import Any


class OptionalCrossEncoderReranker:
    """可选 Cross-Encoder 重排器，内置设备自动检测与显存 OOM 回退至 CPU。"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        device: str = "auto",
        fallback_to_cpu: bool = True,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.fallback_to_cpu = fallback_to_cpu
        self.batch_size = batch_size
        self.device = self._resolve_device(device)
        self._model: Any = None

    @staticmethod
    def _resolve_device(device: str) -> str:
        try:
            import torch

            has_cuda = torch.cuda.is_available()
        except ImportError:
            has_cuda = False

        if device == "auto":
            return "cuda" if has_cuda else "cpu"
        if device == "cuda" and not has_cuda:
            return "cpu"
        return device

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, float]],
        corpus: dict[str, dict[str, Any]],
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        if not candidates:
            return []

        model = self._ensure_loaded()
        pairs = [
            (query, f"{corpus[doc_id].get('title', '')} {corpus[doc_id].get('text', '')}")
            for doc_id, _ in candidates
        ]

        try:
            scores = model.predict(pairs, batch_size=self.batch_size)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or not self.fallback_to_cpu:
                raise
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            self.device = "cpu"
            model.model.to("cpu")
            scores = model.predict(pairs, batch_size=max(1, self.batch_size // 2))

        scored = [(candidates[i][0], float(scores[i])) for i in range(len(candidates))]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]
