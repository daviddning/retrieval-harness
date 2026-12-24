# retrieval-harness

A retrieval + grounding evaluation harness over the Kubernetes documentation: a frozen
150-question benchmark, four retrieval systems, a grounded answerer + LLM judge, and a
CI gate that fails when quality drops.

## Headline — frozen eval v1 (90 answerable, 30 multi-hop, 30 traps)

| system          | recall@5 (answerable) | answer correct (120) | false-confidence (traps) |
|-----------------|----------------------:|---------------------:|-------------------------:|
| dense-only      | 0.756 | 0.825 | 0.067 |
| BM25-only       | 0.867 | 0.908 | 0.000 |
| hybrid (RRF)    | 0.878 | 0.950 | 0.067 |
| hybrid + rerank | 0.856 | 0.892 | 0.033 |

- eval set: 90 answerable (stratified sample), 30 unanswerable traps, 30 multi-hop.
  Frozen at `eval/questions.jsonl`, sha256 `34f18e37...`; labelling protocol in `eval/README.md`.
- answerer + judge: `deepseek-flash`, top-5 passages; judge agreement 96.9% on 20 hand-labelled answers.
- corpus: pinned `kubernetes/website` snapshot-initial-v1.38 -> 5,198 chunks.

## Layout

    src/retrieval_harness/
      ingest/       fetch.py (pinned snapshot) · chunk.py (section-aware chunks)
      retrieval/    bm25 · dense (bge-small-en-v1.5 + FAISS) · hybrid (RRF) · rerank (cross-encoder)
      evaluation/   metrics (recall@k, MRR, nDCG@k) + benchmark CLI
      generation/   answerer · judge · CLI
      llm.py        DeepSeek chat client
    eval/           questions.jsonl · baselines/v1.json · README.md (protocol) · judge_validation*
    tests/          CI gate: frozen eval hash · BM25 recall@5 · false-confidence (needs DEEPSEEK_API_KEY)
    results/        benchmark_v1.json · generation_v1.json

## Run it

    uv sync
    cp .env.example .env                                 # fill DEEPSEEK_API_KEY for generation
    uv run python -m retrieval_harness.ingest.fetch      # clones the pinned snapshot (needs git)
    uv run python -m retrieval_harness.ingest.chunk
    uv run python -m retrieval_harness.retrieval dense --build   # ~20 min CPU, cached in indexes/

    uv run python -m retrieval_harness.retrieval bm25 "which flag makes kubectl apply do a dry run"
    uv run python -m retrieval_harness.evaluation bm25           # dense | hybrid | rerank
    uv run python -m retrieval_harness.generation answer --system hybrid
    uv run python -m retrieval_harness.generation judge  --system hybrid
    uv run python -m retrieval_harness.generation report

    uv run pytest -q

## Status

Milestone 1: retrieval + generation measured on the frozen set; CI gate in place.
Not yet: long-context baseline + cost frontier, other corpora, agentic retrieval, MCP endpoint.
