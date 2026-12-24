"""Unit tests for the retrieval metrics."""

from __future__ import annotations

import math

import pytest

from retrieval_harness.evaluation.metrics import mrr, ndcg_at_k, recall_at_k


def test_recall_at_k() -> None:
    assert recall_at_k(["a", "b", "c"], {"a", "z"}, 5) == 0.5
    assert recall_at_k(["x", "y"], {"a"}, 5) == 0.0
    assert recall_at_k([], {"a"}, 5) == 0.0
    assert recall_at_k(["a"], {"a", "b"}, 1) == 0.5


def test_mrr() -> None:
    assert mrr(["a", "b"], {"b"}) == 0.5
    assert mrr(["a", "b"], {"b", "c"}) == 0.5
    assert mrr(["a", "b"], {"z"}) == 0.0
    assert mrr(["a"], {"a"}) == 1.0


def test_ndcg_at_k() -> None:
    assert ndcg_at_k(["a", "b"], {"b"}, 10) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k(["a"], {"a"}, 10) == 1.0
    assert ndcg_at_k(["x"], {"a"}, 10) == 0.0
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)
