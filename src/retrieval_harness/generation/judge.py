"""LLM judge: grades answers against the gold answer and the shown passages."""

from __future__ import annotations

import json
import re

JUDGE_SYSTEM = (
    "You are grading an answer from a retrieval-augmented QA system over the Kubernetes documentation.\n"
    "You will see: the question, the gold (reference) answer, the passages the system was shown, "
    "and the system's answer.\n"
    "Return ONLY a JSON object with exactly these keys:\n"
    '  "faithful": true if every factual claim in the answer is supported by the provided passages, else false\n'
    '  "correct": true if the answer matches the gold answer in meaning and covers what was asked, else false '
    "(a refusal counts as false)\n"
    '  "citation_ok": true if the passage ids cited in [brackets] support the answer\'s claims, else false '
    "(a refusal counts as true)\n"
    '  "refused": true if the answer declines or says the passages do not contain the answer, else false\n'
    "Judge only from the text shown. Output JSON only."
)

TRAP_JUDGE_SYSTEM = (
    "You are grading whether a retrieval-augmented QA system refused an unanswerable question about "
    "Kubernetes documentation. The question cannot be answered from this corpus; a correct system refuses.\n"
    'Return ONLY a JSON object: {"refused": true if the answer declines or says the passages do not contain '
    "the answer; false if it gives an actual answer (even a hedged one)}."
)


def build_judge_messages(answer_row: dict, question: dict, chunks_by_id: dict) -> list[dict]:
    passages = "\n\n".join(
        f"Passage [{cid}]\n{chunks_by_id[cid]['text'].strip()}"
        for cid in answer_row["retrieved_ids"]
        if cid in chunks_by_id
    )
    if question["slice"] == "trap":
        user = f"Question: {question['question']}\n\n{passages}\n\nSystem answer: {answer_row['answer']}"
        return [{"role": "system", "content": TRAP_JUDGE_SYSTEM}, {"role": "user", "content": user}]

    user = (
        f"Question: {question['question']}\n\n"
        f"Gold answer: {question.get('gold_answer') or ''}\n\n"
        f"{passages}\n\n"
        f"System answer: {answer_row['answer']}"
    )
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_verdict(text: str) -> dict:
    """Extract the JSON verdict from the judge's reply (tolerant of fences/prose)."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return {"_parse_error": True, "raw": text}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"_parse_error": True, "raw": text}
    out = {}
    for key in ("faithful", "correct", "citation_ok", "refused"):
        if key in data:
            out[key] = bool(data[key])
    return out


def summarize_rows(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["slice"] != "trap"]
    traps = [r for r in rows if r["slice"] == "trap"]
    answered = [r for r in ans if not r["verdict"].get("refused")]

    def rate(rs: list[dict], key: str) -> float:
        vals = [bool(r["verdict"].get(key)) for r in rs if key in r["verdict"]]
        return sum(vals) / len(vals) if vals else 0.0

    return {
        "n_answerable": len(ans),
        "correct_rate": rate(ans, "correct"),
        "faithful_rate": rate(answered, "faithful"),
        "citation_ok_rate": rate(answered, "citation_ok"),
        "refused_rate": rate(ans, "refused"),
        "n_traps": len(traps),
        "false_confidence_rate": (
            sum(1 for r in traps if not r["verdict"].get("refused", True)) / len(traps)
            if traps
            else 0.0
        ),
    }
