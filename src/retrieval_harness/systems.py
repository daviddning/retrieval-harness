"""Retriever factory: system name -> retriever object (shared by eval + generation)."""

from __future__ import annotations

SYSTEM_NAMES = ("bm25", "dense", "hybrid", "rerank")


def build_retriever(name: str, chunks: list[dict]):
    if name == "bm25":
        from .retrieval.bm25 import BM25Index

        return BM25Index(chunks)
    if name == "dense":
        from .retrieval.dense import DenseIndex

        return DenseIndex(chunks)
    if name == "hybrid":
        from .retrieval.hybrid import HybridIndex

        return HybridIndex(chunks)
    if name == "rerank":
        from .retrieval.rerank import RerankedHybrid

        return RerankedHybrid(chunks)
    raise ValueError(f"unknown system: {name}")
