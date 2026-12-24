"""Generation evaluation CLI: answer -> judge -> report.

python -m retrieval_harness.generation answer --system hybrid
python -m retrieval_harness.generation judge --system hybrid
python -m retrieval_harness.generation report
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from ..corpus import load_chunks
from ..evaluation.runner import load_questions
from ..llm import chat
from ..paths import RUNS_DIR
from ..systems import SYSTEM_NAMES, build_retriever
from . import answerer
from . import judge as judge_mod


def answers_path(system: str):
    return RUNS_DIR / f"answers_{system}.jsonl"


def judged_path(system: str):
    return RUNS_DIR / f"judged_{system}.jsonl"


def cmd_answer(args: argparse.Namespace) -> int:
    chunks = load_chunks()
    by_id = {c["id"]: c for c in chunks}
    questions = load_questions()
    if args.limit:
        questions = questions[: args.limit]

    retriever = build_retriever(args.system, chunks)
    prepared = [
        (q, [h.chunk_id for h in retriever.search(q["question"], args.k)]) for q in questions
    ]
    print(f"retrieved top-{args.k} for {len(prepared)} questions ({args.system})")

    def work(pair):
        q, ids = pair
        texts = [by_id[i] for i in ids if i in by_id]
        res = answerer.answer_question(q["question"], texts)
        return {
            "id": q["id"],
            "system": args.system,
            "slice": q["slice"],
            "retrieved_ids": ids,
            **res,
        }

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(work, prepared), 1):
            rows.append(row)
            if i % 20 == 0:
                print(f"  answered {i}/{len(prepared)}")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with answers_path(args.system).open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", answers_path(args.system))
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    chunks = load_chunks()
    by_id = {c["id"]: c for c in chunks}
    qmap = {q["id"]: q for q in load_questions()}

    with answers_path(args.system).open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]

    def work(row):
        q = qmap[row["id"]]
        msgs = judge_mod.build_judge_messages(row, q, by_id)
        raw = chat(msgs, json_mode=True, max_tokens=400)
        verdict = judge_mod.parse_verdict(raw)
        if verdict.get("_parse_error"):
            raise RuntimeError(f"judge reply for {row['id']} did not parse as JSON: {raw[:200]!r}")
        return {**row, "verdict": verdict}

    judged = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(work, rows), 1):
            judged.append(row)
            if i % 20 == 0:
                print(f"  judged {i}/{len(rows)}")

    with judged_path(args.system).open("w", encoding="utf-8", newline="\n") as fh:
        for r in judged:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", judged_path(args.system))

    s = judge_mod.summarize_rows(judged)
    print(
        f"{args.system}: n={s['n_answerable']} correct={s['correct_rate']:.3f} "
        f"faithful={s['faithful_rate']:.3f} citation_ok={s['citation_ok_rate']:.3f} "
        f"refused(ans)={s['refused_rate']:.3f} traps={s['n_traps']} "
        f"false_conf={s['false_confidence_rate']:.3f}"
    )
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    print(
        f"{'system':8s} {'n':>4s} {'correct':>8s} {'faithful':>9s} {'citation':>9s} {'refused':>8s} {'traps':>5s} {'false_conf':>10s}"
    )
    for system in SYSTEM_NAMES:
        path = judged_path(system)
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        s = judge_mod.summarize_rows(rows)
        print(
            f"{system:8s} {s['n_answerable']:4d} {s['correct_rate']:8.3f} {s['faithful_rate']:9.3f} "
            f"{s['citation_ok_rate']:9.3f} {s['refused_rate']:8.3f} {s['n_traps']:5d} "
            f"{s['false_confidence_rate']:10.3f}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m retrieval_harness.generation")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("answer")
    p.add_argument("--system", choices=list(SYSTEM_NAMES), required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_answer)

    p = sub.add_parser("judge")
    p.add_argument("--system", choices=list(SYSTEM_NAMES), required=True)
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=cmd_judge)

    p = sub.add_parser("report")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
