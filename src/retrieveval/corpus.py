"""Load the processed chunk corpus (data/processed/chunks.jsonl)."""

from __future__ import annotations

import json
from pathlib import Path

from .paths import CHUNKS_PATH


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
