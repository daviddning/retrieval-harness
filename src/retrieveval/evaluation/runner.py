"""Score a retrieval system over the eval set and aggregate the metrics."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ..paths import REPO_ROOT
from . import metrics

QUESTIONS_PATH = REPO_ROOT / "eval" / "questions.jsonl"


def load_questions(path: Path | str = QUESTIONS_PATH) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def score(retriever, questions: list[dict], k: int = 10) -> list[dict]:
    """Per-question retrieval scores for every answerable item (answerable + multi-hop)."""
    rows: list[dict] = []
    for q in questions:
        if not q.get("answerable") or not q.get("relevant_chunk_ids"):
            continue
        rel = set(q["relevant_chunk_ids"])
        ranked = [h.chunk_id for h in retriever.search(q["question"], k)]
        rows.append(
            {
                "id": q["id"],
                "slice": q["slice"],
                "doc_type": q.get("doc_type"),
                "recall@5": metrics.recall_at_k(ranked, rel, 5),
                "mrr": metrics.mrr(ranked, rel),
                "ndcg@10": metrics.ndcg_at_k(ranked, rel, 10),
            }
        )
    return rows


def summarize(rows: list[dict]) -> dict:
    def agg(rs: list[dict]) -> dict:
        if not rs:
            return {"n": 0, "recall@5": 0.0, "mrr": 0.0, "ndcg@10": 0.0}
        return {
            "n": len(rs),
            "recall@5": sum(r["recall@5"] for r in rs) / len(rs),
            "mrr": sum(r["mrr"] for r in rs) / len(rs),
            "ndcg@10": sum(r["ndcg@10"] for r in rs) / len(rs),
        }

    by_slice: defaultdict[str, list[dict]] = defaultdict(list)
    by_doc: defaultdict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_slice[r["slice"]].append(r)
        if r.get("doc_type"):
            by_doc[r["doc_type"]].append(r)

    return {
        "overall": agg(rows),
        "by_slice": {k: agg(v) for k, v in by_slice.items()},
        "by_doc_type": {k: agg(v) for k, v in by_doc.items()},
    }


def format_summary(summary: dict) -> str:
    lines: list[str] = []

    def table(title: str, groups: dict) -> None:
        lines.append(f"\n{title}")
        lines.append(f"  {'group':12s} {'n':>4s} {'recall@5':>9s} {'mrr':>8s} {'ndcg@10':>8s}")
        for name, m in groups.items():
            lines.append(
                f"  {name:12s} {m['n']:4d} {m['recall@5']:9.3f} {m['mrr']:8.3f} {m['ndcg@10']:8.3f}"
            )

    table("overall / slices", {"overall": summary["overall"], **summary["by_slice"]})
    if summary.get("by_doc_type"):
        table("by doc_type (answerable)", summary["by_doc_type"])
    return "\n".join(lines)
