"""Hybrid retrieval + cross-encoder reranking of the fused candidates."""

from __future__ import annotations

from . import Hit
from .hybrid import HybridIndex

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEPTH = 50  # candidates from the hybrid retriever that get reranked


class RerankedHybrid:
    def __init__(self, chunks: list[dict], model_name: str = MODEL_NAME, depth: int = DEPTH):
        self.base = HybridIndex(chunks)
        self.depth = depth
        self.model_name = model_name
        self._texts = {c["id"]: c["text"] for c in chunks}
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def search(self, query: str, k: int = 5) -> list[Hit]:
        candidates = self.base.search(query, self.depth)
        if not candidates:
            return []
        scores = self.model.predict([(query, self._texts[h.chunk_id]) for h in candidates])
        order = sorted(zip(candidates, scores), key=lambda pair: float(pair[1]), reverse=True)[:k]
        return [Hit(hit.chunk_id, float(score)) for hit, score in order]
