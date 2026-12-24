"""Fetch the pinned Kubernetes website snapshot into data/raw/.

Idempotent: if the snapshot clone is already at the pinned commit, do nothing.
"""

from __future__ import annotations

import subprocess
import sys

from . import (
    DOCS_SUBDIR,
    EXAMPLES_SUBDIR,
    INCLUDES_SUBDIR,
    SNAPSHOT_COMMIT,
    SNAPSHOT_DIR,
    SNAPSHOT_TAG,
    SOURCE_REPO,
)


def _git(*args: str) -> str:
    out = subprocess.run(
        ["git", *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return out.stdout.strip()


def main() -> int:
    if SNAPSHOT_DIR.exists():
        head = _git("-C", str(SNAPSHOT_DIR), "rev-parse", "HEAD")
        if head == SNAPSHOT_COMMIT:
            print(f"snapshot already at pinned commit {head[:12]}")
            return 0
        print(f"{SNAPSHOT_DIR} is at {head[:12]}, expected {SNAPSHOT_COMMIT[:12]}", file=sys.stderr)
        return 1

    SNAPSHOT_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"cloning {SOURCE_REPO} @ {SNAPSHOT_TAG} ...")
    _git(
        "clone",
        "--depth",
        "1",
        "--branch",
        SNAPSHOT_TAG,
        "--filter=blob:none",
        "--sparse",
        SOURCE_REPO,
        str(SNAPSHOT_DIR),
    )
    _git(
        "-C",
        str(SNAPSHOT_DIR),
        "sparse-checkout",
        "set",
        DOCS_SUBDIR,
        INCLUDES_SUBDIR,
        EXAMPLES_SUBDIR,
    )

    head = _git("-C", str(SNAPSHOT_DIR), "rev-parse", "HEAD")
    if head != SNAPSHOT_COMMIT:
        print(f"ERROR: HEAD is {head}, expected pinned {SNAPSHOT_COMMIT}", file=sys.stderr)
        return 1
    print(f"ok: {SNAPSHOT_DIR} @ {head[:12]} ({SNAPSHOT_TAG})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
