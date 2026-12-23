"""Pure-Python Okapi BM25 over the chunk corpus.

Keyword-search baseline; stays around as the correctness oracle for the later
C++ BM25 port (parity test).
"""

from __future__ import annotations

import math
import re
from collections import Counter

from . import Hit

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    def __init__(self, chunks: list[dict], k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunk_ids = [c["id"] for c in chunks]

        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, chunk in enumerate(chunks):
            tokens = tokenize(chunk["text"])
            self.doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.postings.setdefault(term, []).append((i, tf))

        self.n = len(chunks)
        self.avgdl = sum(self.doc_len) / self.n if self.n else 0.0
        self.idf = {
            term: math.log(1.0 + (self.n - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self.postings.items()
        }

    def search(self, query: str, k: int = 5) -> list[Hit]:
        k1, b = self.k1, self.b
        scores: dict[int, float] = {}
        for term in dict.fromkeys(tokenize(query)):  # unique terms, query order
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf[term]
            for i, tf in postings:
                denom = tf + k1 * (1 - b + b * self.doc_len[i] / self.avgdl)
                scores[i] = scores.get(i, 0.0) + idf * tf * (k1 + 1) / denom
        top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [Hit(self.chunk_ids[i], s) for i, s in top]
