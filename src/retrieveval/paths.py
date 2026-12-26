"""Repo data directories shared by all pipeline stages."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFEST_DIR = DATA_DIR / "manifests"
INDEX_DIR = REPO_ROOT / "indexes"
RUNS_DIR = REPO_ROOT / "runs"

CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
