"""Grounded answerer: strict prompt, citations, explicit refusal marker."""

from __future__ import annotations

import re

from ..llm import chat

NOT_IN_CORPUS = "NOT_IN_CORPUS"

SYSTEM_PROMPT = (
    "You answer questions about Kubernetes using ONLY the provided documentation passages.\n"
    "Rules:\n"
    "- Use only facts stated in the passages.\n"
    "- Cite the passage id in square brackets after each claim, e.g. [concepts/workloads/pods/init-containers#2].\n"
    "- If the passages do not contain the answer, reply exactly: NOT_IN_CORPUS\n"
    "- Keep the answer short: 1-3 sentences."
)

_CITATION_RE = re.compile(r"\[([^\[\]\s]+)\]")


def format_passages(chunks: list[dict]) -> str:
    return "\n\n".join(f"Passage [{c['id']}]\n{c['text'].strip()}" for c in chunks)


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    user = (
        f"Question: {question}\n\n"
        f"Passages:\n{format_passages(chunks)}\n\n"
        "Answer the question using only these passages."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_citations(answer: str, valid_ids: set[str]) -> list[str]:
    out: list[str] = []
    for match in _CITATION_RE.finditer(answer):
        cid = match.group(1)
        if cid in valid_ids and cid not in out:
            out.append(cid)
    return out


def answer_question(question: str, chunks: list[dict], chat_fn=chat) -> dict:
    """Return {"answer", "cited_ids", "refused"} for one question + its passages."""
    content = (chat_fn(build_messages(question, chunks)) or "").strip()
    return {
        "answer": content,
        "cited_ids": parse_citations(content, {c["id"] for c in chunks}),
        "refused": NOT_IN_CORPUS in content.upper(),
    }
