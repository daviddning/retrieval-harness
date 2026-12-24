"""Hybrid retrieval: BM25 + dense fused with Reciprocal Rank Fusion (RRF).

score(d) = sum over the two ranked lists of 1 / (rrf_k + rank(d)), rank starting at 1.
"""

from __future__ import annotations

from . import Hit
from .bm25 import BM25Index
from .dense import DenseIndex

RRF_K = 60
DEPTH = 50  # candidates taken from each ranker before fusing


class HybridIndex:
    def __init__(self, chunks: list[dict], depth: int = DEPTH, rrf_k: int = RRF_K):
        self.bm25 = BM25Index(chunks)
        self.dense = DenseIndex(chunks)
        self.depth = depth
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 5) -> list[Hit]:
        scores: dict[str, float] = {}
        lists = (
            self.bm25.search(query, self.depth),
            self.dense.search(query, self.depth),
        )
        for ranking in lists:
            for rank, hit in enumerate(ranking, start=1):
                scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
        top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [Hit(chunk_id, score) for chunk_id, score in top]
