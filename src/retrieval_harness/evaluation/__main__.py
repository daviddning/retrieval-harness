"""Benchmark CLI: score one retrieval system on the eval set.

    python -m retrieval_harness.evaluation bm25
    python -m retrieval_harness.evaluation dense
    python -m retrieval_harness.evaluation hybrid
    python -m retrieval_harness.evaluation rerank
"""

from __future__ import annotations

import argparse

from ..corpus import load_chunks
from ..systems import build_retriever
from .runner import format_summary, load_questions, score, summarize


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m retrieval_harness.evaluation")
    parser.add_argument("system", choices=["bm25", "dense", "hybrid", "rerank"])
    parser.add_argument("--questions", default=None, help="path to questions jsonl (default: eval/questions.jsonl)")
    args = parser.parse_args(argv)

    chunks = load_chunks()
    questions = load_questions(args.questions) if args.questions else load_questions()
    retriever = build_retriever(args.system, chunks)

    rows = score(retriever, questions)
    summary = summarize(rows)
    print(f"system: {args.system}   scored questions: {len(rows)}")
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
