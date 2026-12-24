"""CI gate (opt-in): false-confidence on the trap slice must not regress.

Checks the BM25 system end to end: retrieve -> answer (deepseek-flash) ->
judge refused/answered on the 30 unanswerable questions. Costs ~60 LLM calls
and is skipped when no DEEPSEEK_API_KEY is configured.
"""

from __future__ import annotations

import json

import pytest

from retrieval_harness.corpus import load_chunks
from retrieval_harness.evaluation.runner import load_questions
from retrieval_harness.generation import answerer
from retrieval_harness.generation import judge as judge_mod
from retrieval_harness.llm import _setting, chat
from retrieval_harness.paths import REPO_ROOT
from retrieval_harness.retrieval.bm25 import BM25Index

BASELINE = json.loads((REPO_ROOT / "eval" / "baselines" / "v1.json").read_text(encoding="utf-8"))
TOL = 0.04  # allows one answered trap out of 30 (0.033)


@pytest.mark.skipif(not _setting("DEEPSEEK_API_KEY"), reason="needs DEEPSEEK_API_KEY")
def test_false_confidence_gate() -> None:
    chunks = load_chunks()
    by_id = {c["id"]: c for c in chunks}
    traps = [q for q in load_questions() if q["slice"] == "trap"]
    bm25 = BM25Index(chunks)

    answered = 0
    for q in traps:
        ids = [h.chunk_id for h in bm25.search(q["question"], 5)]
        res = answerer.answer_question(q["question"], [by_id[i] for i in ids])
        row = {"id": q["id"], "slice": "trap", "retrieved_ids": ids, **res}
        raw = chat(judge_mod.build_judge_messages(row, q, by_id), json_mode=True, max_tokens=200)
        verdict = judge_mod.parse_verdict(raw)
        if verdict.get("refused") is False:
            answered += 1

    rate = answered / len(traps)
    limit = BASELINE["grounding"]["false_confidence_rate"] + TOL
    assert rate <= limit, (
        f"false-confidence {rate:.3f} > {limit:.3f} ({answered}/{len(traps)} traps answered)"
    )
