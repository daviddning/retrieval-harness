# retrieval-harness

Retrieval + grounding evaluation harness: hybrid search (BM25 + dense) over a pinned
Kubernetes documentation snapshot, scored against a hand-labelled question set, with a
CI gate that fails builds on quality regression.

Status: early build — snapshot ingest + chunking done (5,211 chunks, v1.38 docs).
