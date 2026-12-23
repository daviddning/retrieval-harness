"""Retrieval baselines: BM25 (keyword) and dense (embeddings)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float
