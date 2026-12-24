"""CI gate: the frozen eval set and the BM25 retrieval baseline must not regress.

BM25 is the gate system: fast (a couple of seconds) and fully deterministic.
The dense/hybrid/rerank rows need the FAISS index (dense --build, ~20 min CPU)
and are rebuilt by hand, not in CI.
"""

from __future__ import annotations

import hashlib
import json

from retrieval_harness.corpus import load_chunks
from retrieval_harness.evaluation.runner import load_questions, score, summarize
from retrieval_harness.paths import REPO_ROOT
from retrieval_harness.retrieval.bm25 import BM25Index

BASELINE = json.loads((REPO_ROOT / "eval" / "baselines" / "v1.json").read_text(encoding="utf-8"))
EPS = 0.005  # tolerance for a pinned metric


def test_eval_set_is_frozen() -> None:
    # normalize line endings: git checkouts on Windows turn LF into CRLF
    data = (REPO_ROOT / "eval" / "questions.jsonl").read_bytes().replace(b"\r\n", b"\n")
    sha = hashlib.sha256(data).hexdigest()
    assert sha == BASELINE["questions_sha256"], (
        "eval/questions.jsonl changed - bump the baseline or restore the file"
    )


def test_bm25_retrieval_gate() -> None:
    summary = summarize(score(BM25Index(load_chunks()), load_questions()))
    ans = summary["by_slice"]["answerable"]
    mh = summary["by_slice"]["multi_hop"]
    bl = BASELINE["retrieval"]

    assert ans["n"] == bl["answerable"]["n"]
    assert mh["n"] == bl["multi_hop"]["n"]
    assert ans["recall@5"] >= bl["answerable"]["recall@5"] - EPS
    assert ans["mrr"] >= bl["answerable"]["mrr"] - EPS
    assert ans["ndcg@10"] >= bl["answerable"]["ndcg@10"] - EPS
    assert mh["recall@5"] >= bl["multi_hop"]["recall@5"] - EPS
