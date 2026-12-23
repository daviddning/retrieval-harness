"""Pinned Kubernetes docs snapshot constants + repo data paths for the ingest step."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFEST_DIR = DATA_DIR / "manifests"

# Pinned snapshot of https://github.com/kubernetes/website (tag -> commit).
SOURCE_REPO = "https://github.com/kubernetes/website"
SNAPSHOT_TAG = "snapshot-initial-v1.38"
SNAPSHOT_VERSION = "v1.38"
SNAPSHOT_COMMIT = "8f62d01ed2062adeb219eef5b0ae0494cb0ab9e5"
# sha256 over "path:sha256(LF-normalized file bytes)" lines, sorted by path
SNAPSHOT_CONTENT_HASH = "8a60e19d975f859e6634d6c472a449364bcc1073792d724f2b083d0f19e38dab"

SNAPSHOT_DIR = RAW_DIR / "kubernetes-website"
DOCS_SUBDIR = "content/en/docs"
INCLUDES_SUBDIR = "content/en/includes"
EXAMPLES_SUBDIR = "content/en/examples"

DOCS_BASE_URL = "https://kubernetes.io/docs/"
