# retrieval-harness

Retrieval + grounding evaluation harness: hybrid search (BM25 + dense) over a pinned
Kubernetes documentation snapshot, scored against a hand-labelled question set, with a
CI gate that fails builds on quality regression.

Status: early build — ingest + chunking done (5,198 chunks); the two retrieval baselines work.
