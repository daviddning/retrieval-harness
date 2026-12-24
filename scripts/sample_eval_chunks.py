"""Draw the stratified random chunk sample that the answerable eval questions
are written from.

Deterministic: the same seed gives the same sample. Writes eval/sample.json so
the draw is auditable.

    uv run python scripts/sample_eval_chunks.py
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from retrieval_harness.corpus import load_chunks

SEED = 20261223
ALLOCATION = {"concepts": 25, "tasks": 25, "tutorials": 12, "reference": 28}
RESERVE = {"concepts": 5, "tasks": 8, "tutorials": 4, "reference": 6}
EXCLUDED_PREFIXES = ("contribute/", "doc-contributor-tools")
EXCLUDED_DOCS = {"test"}

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "eval" / "sample.json"


def stratum_of(doc: str) -> str | None:
    if doc.startswith("concepts/"):
        return "concepts"
    if doc.startswith("tasks/"):
        return "tasks"
    if doc.startswith("tutorials/"):
        return "tutorials"
    if doc.startswith("reference/") or doc.startswith("setup/"):
        return "reference"
    return None


def main() -> None:
    chunks = load_chunks()
    pools: dict[str, list[str]] = defaultdict(list)
    for c in chunks:
        if c["doc"].startswith(EXCLUDED_PREFIXES) or c["doc"] in EXCLUDED_DOCS:
            continue
        s = stratum_of(c["doc"])
        if s:
            pools[s].append(c["id"])

    rng = random.Random(SEED)
    out = {"seed": SEED, "allocation": ALLOCATION, "sample": {}, "reserve": {}}
    for stratum, n in ALLOCATION.items():
        pool = sorted(pools[stratum])
        picked = sorted(rng.sample(pool, n))
        out["sample"][stratum] = picked
        print(f"{stratum:10s} pool {len(pool):5d} -> {len(picked)} picked")
    # reserves: independent RNG per stratum so skips never disturb the main draw
    for stratum, n_res in RESERVE.items():
        rest = sorted(set(pools[stratum]) - set(out["sample"][stratum]))
        out["reserve"][stratum] = sorted(
            random.Random(f"{SEED}:reserve:{stratum}").sample(rest, n_res)
        )
        print(f"{stratum:10s} reserve {n_res}")

    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {SAMPLE_PATH}")


if __name__ == "__main__":
    main()
