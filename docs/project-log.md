# RetriEval — project log and mini-paper notes

Last updated: 2026-12-26
Repo: https://github.com/daviddning/retrieveval (public)
Local checkout: C:\Users\david\retrieveval
Branch: main · 48 commits · pushed (2026-12-26)
Renamed 2026-12-26: retrieval-harness -> RetriEval (repo `retrieveval`, package
`retrieval_harness` -> `retrieveval`). GitHub redirects the old repo URL.

README.md is the barebones user-facing file. This document is the long-form record:
what was built, why, how each number was produced, and what is left. Written so the
material can be turned straight into a mini-paper.

---

## 1. What the project is

A retrieval + grounding evaluation harness over a pinned Kubernetes documentation
snapshot: a frozen 150-question benchmark, four retrieval systems, a grounded
answerer + LLM judge, and a CI gate that fails when quality drops.

Honest framing (kept throughout the project): it is NOT a trained model. It is a
search system + LLM API + measurement layer. The differentiator is the evaluation
harness: hand-labelled set, ablations, LLM judge validated against hand labels, CI
regression gate.

Research questions the data is set up to answer:

- RQ1 (retrieval)  On a technical documentation corpus dense in exact tokens, how do
  BM25-only, dense-only, RRF hybrid, and hybrid + cross-encoder rerank compare on
  recall@5, MRR, nDCG@10?
- RQ2 (generation) Does the retrieval choice carry through to grounded answer quality
  (answer correctness, faithfulness, citation validity)?
- RQ3 (abstention) Can the system tell when the corpus cannot answer? (30 unanswerable
  trap questions -> false-confidence rate.)
- RQ4 (engineering) Can a small pinned benchmark + CI gates hold these numbers against
  regression?

---

## 2. Corpus

Source: https://github.com/kubernetes/website
Pin: tag `snapshot-initial-v1.38` -> commit `8f62d01ed2062adeb219eef5b0ae0494cb0ab9e5`
(2026-12-16, "Merge pull request #57502 from kubernetes/dev-1.38")
Subset read: `content/en/docs` (plus `content/en/includes` and `content/en/examples`
for shortcode resolution), English only.

Snapshot content hash: `8a60e19d975f859e6634d6c472a449364bcc1073792d724f2b083d0f19e38dab`,
defined as sha256 over "path:sha256(LF-normalized file bytes)" lines sorted by path.
The fetch checks both the commit id and this hash.

Source survey (initial reconnaissance, before any pipeline code):

- 1,776 markdown files, ~16.6 MB, ~1.91M words
- 13,698 headings, 32,324 backticked code spans, 10,836 `--flags`, 5,924 `kubectl` mentions
- 10,519 Hugo shortcodes ({{< ... >}} / {{% ... %}})

Why this corpus (decision rationale, recorded at planning time):

- Hard retrieval: heavy exact-token surface (CLI flags, API fields, config keys, error
  strings) — exactly what dense embeddings smooth over and BM25 nails; needed so the
  hybrid-vs-dense ablation shows a delta.
- Labellable without domain expertise: "what does flag X do" has an objective answer.
- Unanswerable traps are well-defined: the corpus has a clear boundary (Kubernetes docs
  only), so questions about Docker/Git/Terraform or nonexistent features are genuinely
  out of corpus.
- Structure: well-sectioned docs with headings, code blocks, reference tables — section-
  aware chunking does real work.
- One project, not a multi-tool pile: keeps the experiment controlled (topic imbalance
  and vocabulary collisions do not confound the ablation).
- Domain choice was explicitly steered away from biotech/medical; SWE-flavoured corpus.

---

## 3. Ingest and chunking (`src/retrieveval/ingest/`)

fetch.py: clones the repo at the pinned tag (shallow, sparse), checks HEAD == pin,
idempotent if the clone already sits at the commit. Output: `data/raw/kubernetes-website`
(gitignored).

chunk.py — section-aware chunking (v1):

1. Strip YAML front matter; clean Hugo shortcodes (block and inline; `{{% heading %}}`
   expanded via the i18n map: whatsnext -> "What's next", prerequisites -> "Before you
   begin", etc.); drop HTML comments, markdown images; unwrap links to their text.
2. Strip HTML tags including the generated table markup (`label`, `col`, `colgroup`,
   `caption`, `tt`, `h1`–`h6`, `u`, ... — this cleaning pass was added after a first
   run and reduced chunks 5,211 -> 5,198).
3. Code fences are preserved.
4. Split each page into sections at markdown headings. Every section block starts with
   its breadcrumb line, e.g. "Page > Heading > Subheading".
5. Pack consecutive sections into one chunk until MAX_WORDS = 600 (~800 tokens);
   sections longer than that are cut into overlapping windows (OVERLAP = 0.15).
   Manifest records `chunking: {max_words: 600, overlap: 0.15}`.
6. Stable chunk id: `<doc>#<n>` (e.g. `concepts/cluster-administration/admission-webhooks-good-practices#0`).

Chunk record fields: `id, doc, title, heading, url, text, words`.
Output: `data/processed/chunks.jsonl` (gitignored, regenerable) and the committed
manifest `data/manifests/k8s-docs-v1.38.json` (snapshot hashes, chunking params, per-doc
hashes, 1,776 doc entries).

Corpus stats after chunking:

- 5,198 chunks from 1,712 docs that produced chunks (1,776 md files in manifest)
- median 441 words, max 660, min 4
- 656 chunks under 40 words kept (13%) — mostly short reference sections
- all chunk ids unique

---

## 4. Retrieval systems

All four return top-k chunk ids + score; `systems.build_retriever(name, chunks)` is the
single factory shared by the eval CLI, generation CLI, and eyeball CLI.

BM25 (`retrieval/bm25.py`) — pure-Python Okapi BM25:
  k1 = 1.2, b = 0.75
  tokenizer: lowercase, regex `[a-z0-9]+`
  idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
  score(d) = sum over unique query terms of idf * tf*(k1+1) / (tf + k1*(1 - b + b*len(d)/avgdl))
  Purpose: keyword baseline, CI gate system, and (per docstring) correctness oracle for a
  later C++ BM25 port.

Dense (`retrieval/dense.py`):
  embedding model BAAI/bge-small-en-v1.5 (384-dim), FAISS IndexFlatIP (cosine on
  normalized vectors), 5,198 vectors. Index file `indexes/dense-bge-small-en-v1.5.faiss`
  (gitignored). Build cost on this laptop: ~13.5 min CPU in the fresh-clone run (README
  conservatively says ~20 min).

Hybrid (`retrieval/hybrid.py`):
  Reciprocal Rank Fusion over BM25 and dense top-50 lists.
  score(d) = Σ 1/(60 + rank(d)); rrf_k = 60, DEPTH = 50 candidates per ranker.

Rerank (`retrieval/rerank.py`):
  hybrid top-50 candidates rescored by cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`
  (CPU), return top-k. DEPTH = 50.

---

## 5. Evaluation set (frozen v1)

Protocol file: `eval/README.md` (committed before any labels were written).
Data: `eval/questions.jsonl` — 150 items, frozen, sha256
`34f18e37f462a8115c24c8dcbafd4503c62efdffab8623f232fd6e7dd50da09f`.

Composition:

  slice        n   notes
  answerable   90  q001–q090; one fact each; 1 gold chunk id per question
  traps        30  q091–q120; corpus cannot answer; system must refuse
  multi_hop    30  q121–q150; needs evidence from two documents; 2 gold chunk ids each

Answerable slice is stratified across doc types: concepts 25, tasks 25, tutorials 12,
reference 28.

Question record fields: `id, slice, doc_type, question, answerable, gold_answer,
relevant_chunk_ids`; traps add `trap_type` and `absence_check`.

Trap types (10 each):
  other_tool       Docker / Git / Terraform / Linux tools, not Kubernetes
  nonexistent_k8s  a feature, flag or resource that does not exist
  absent_detail    a real Kubernetes topic whose specific detail is not documented
Each trap carries an absence check: the defining term has 0 hits in chunks.jsonl.

Multi-hop slice: gold = both chunk ids, from doc-to-doc links / shared entities.

### Sampling protocol (answerable slice)

- Population: all chunks except contributor docs (`contribute/`, `doc-contributor-tools/`,
  `test`) — exclusion stated in the protocol, not hidden.
- Stratified random sample per doc type, fixed seed 20261223; draw recorded in
  `eval/sample.json` (allocation, sample ids, and a reserve draw).
- A sampled chunk that cannot support a question (e.g. a "What's next" link list) is
  skipped and replaced by the next reserve chunk of the same stratum.
- Questions are written only from sampled chunks — no cherry-picking of easy pages.

### Writing rules (bias controls)

1. One question per sampled chunk, written in a normal user's voice, not the docs' voice.
   No >=5-word substring copied from the chunk; exact tokens (a flag, a field name)
   allowed only when the question is about that token.
2. The answer must be fully supported by the chunk alone. Gold answer <= 2 sentences,
   no hedging.
3. No yes/no questions, no "according to the docs" phrasing, no compound asks.
4. Gold chunk set = every chunk that genuinely answers the question. Start from the
   source chunk; a leak pass adds any other chunks that also answer (or the question is
   dropped if the answer is smeared across too many chunks).
5. Questions are never written from retrieval results. The writers did not look at what
   BM25 / dense return while labelling.

### Validation before freeze

1. Schema check (script): every field present, ids exist in the corpus.
2. Verbatim-leak check: longest common token run between question and its gold chunk
   <= 5 tokens (except deliberate exact-token asks).
3. Support check: gold answer entailed by gold chunk text; no contradiction.
4. Blind re-answer pass: each question re-answered from the gold chunk(s) alone; must
   match the gold answer; mismatches fixed or dropped.
5. Duplicate check: no near-duplicate questions (token Jaccard threshold).
6. Freeze: sha256 recorded; no edits after the first tuning run. Changes would be a new
   version (questions_v2.jsonl), never a silent edit.

The set was built in commits: pilot 18 items -> 73 + 5 answerable -> 26 traps -> 23 + 5
multi-hop -> renumbered slices -> frozen (`c74e21b`), checksum written to eval/README.md
(`534a4df`).

---

## 6. Grounded answerer and LLM judge (`src/retrieveval/generation/`)

LLM client: `llm.py` — hand-rolled OpenAI-compatible chat-completions client over
urllib (no SDK). Model default `deepseek-flash`, base URL default
`https://api.deepseek.com/v1`; temperature 0.0, retries 3, `thinking: disabled`,
optional JSON response mode. Key from env or repo `.env` (gitignored).

Answerer (`generation/answerer.py`):
- Input: question + top-5 retrieved passages, each rendered as `Passage [chunk_id]`.
- System prompt (verbatim):
    "You answer questions about Kubernetes using ONLY the provided documentation passages.
     Rules:
     - Use only facts stated in the passages.
     - Cite the passage id in square brackets after each claim, e.g. [concepts/workloads/pods/init-containers#2].
     - If the passages do not contain the answer, reply exactly: NOT_IN_CORPUS
     - Keep the answer short: 1-3 sentences."
- Refusal marker: `NOT_IN_CORPUS`. Citations parsed from `[id]` and kept only if the id
  is one of the passages actually shown.
- Run on all 150 items (120 answerable + 30 traps) per system, k = 5 passages.
- max_tokens 800.

Judge (`generation/judge.py`):
- Same model family: `deepseek-flash`, temperature 0, JSON output mode.
- For answerable/multi-hop items: shown the question, the gold answer, the passages the
  system was shown, and the system's answer; returns exactly:
    faithful   every factual claim in the answer is supported by the provided passages
    correct    answer matches the gold answer in meaning and covers what was asked
               (a refusal counts as false)
    citation_ok  cited passage ids support the answer's claims (a refusal counts as true)
    refused    the answer declines / says the passages do not contain the answer
- For traps: a separate prompt asking only whether the system refused (true) or gave an
  actual answer, even a hedged one (false).
- `summarize_rows`: faithfulness and citation_ok are computed over *answered* items only;
  correct_rate and refused_rate over the 120 answerable+multi-hop; false-confidence rate
  = fraction of the 30 traps judged not refused.
- Parse failure: a verdict that does not parse as JSON now aborts the run (added in the
  review pass); previously it was silently ignored by the aggregation.

### Judge validation

`eval/judge_validation.jsonl` + `eval/judge_validation_summary.json`:
- 20 answers hand-labelled by Phos (assistant), blind to the judge's verdicts; sampling
  seed 20261224.
- Agreement: correct n=12, agree 11 (91.7%); refused n=20, agree 20 (100%);
  overall 31/32 = 96.9%.
- Caveat: single labeller (not a Kubernetes expert), n=20. This is a sanity check, not a
  guarantee.

---

## 7. Metrics

Retrieval (`evaluation/metrics.py`, pure code):
- recall@k  = |top-k ∩ relevant| / |relevant|   (k = 5; 1 or 2 gold chunks per question)
- MRR       = 1 / rank of first relevant chunk (0 if absent from the top-10 list scored)
- nDCG@k    = DCG / IDCG with binary gains, discount 1/log2(rank+1)   (k = 10)
- Computed on the 120 scored questions (90 answerable + 30 multi-hop); traps are excluded
  from retrieval metrics (they need generation to score).

Generation (`generation/judge.py::summarize_rows`):
- correct_rate           of 120 answerable + multi-hop
- faithful_rate          of answered items only
- citation_ok_rate       of answered items only
- refused_rate           of 120 answerable + multi-hop
- false_confidence_rate  of 30 traps

---

## 8. Results — frozen eval v1

Source of truth: `results/benchmark_v1.json` (retrieval),
`results/generation_v1.json` (generation), both keyed to eval sha 34f18e37...

### Retrieval (n=120 scored; 90 answerable / 30 multi-hop)

  system   slice        n   recall@5   MRR    nDCG@10
  dense    overall     120    0.688   0.554   0.593
  dense    answerable   90    0.756   0.554   0.625
  dense    multi_hop    30    0.483   0.553   0.500
  bm25     overall     120    0.812   0.731   0.731
  bm25     answerable   90    0.867   0.708   0.755
  bm25     multi_hop    30    0.650   0.801   0.660
  hybrid   overall     120    0.821   0.720   0.729
  hybrid   answerable   90    0.878   0.704   0.756
  hybrid   multi_hop    30    0.650   0.769   0.649
  rerank   overall     120    0.796   0.681   0.700
  rerank   answerable   90    0.856   0.685   0.738
  rerank   multi_hop    30    0.617   0.668   0.589

Answerable slice by doc type (recall@5 / MRR / nDCG@10):

  system   concepts (25)      tasks (25)        tutorials (12)    reference (28)
  dense    0.880/0.642/0.712  0.720/0.486/0.588 0.750/0.478/0.545 0.679/0.569/0.614
  bm25     0.920/0.761/0.810  1.000/0.813/0.860 1.000/0.861/0.897 0.643/0.501/0.553
  hybrid   0.920/0.793/0.826  1.000/0.717/0.789 0.833/0.687/0.762 0.750/0.619/0.660
  rerank   1.000/0.788/0.840  1.000/0.825/0.868 0.667/0.429/0.525 0.679/0.579/0.620

Diagnostics (`benchmark_v1.json` diagnostics block):
- hybrid recall@50 over the scored set: 0.954  (ceiling check for the reranker's 50
  candidates)
- rerank: cross-encoder/ms-marco-MiniLM-L-6-v2, depth 50

### Generation (answerer + judge, deepseek-flash, top-5 passages)

  system   correct   faithful  citation_ok  refused(ans)  traps  false_conf
  bm25     0.908     1.000     1.000        0.075         30     0.000
  dense    0.825     1.000     1.000        0.125         30     0.067
  hybrid   0.950     1.000     1.000        0.033         30     0.067
  rerank   0.892     1.000     1.000        0.075         30     0.033

(n_answerable = 120 for all four; results/generation_v1.json carries the unrounded
values: dense correct 0.825, bm25 0.90833, hybrid 0.95, rerank 0.89167.)

### Observations (readings of the above; not yet significance-tested)

- BM25 beats dense on this corpus on every retrieval metric: answerable recall@5 0.867
  vs 0.756, MRR 0.708 vs 0.554, nDCG@10 0.755 vs 0.625; multi-hop 0.650 vs 0.483.
  This is the exact-token hypothesis behaving as predicted (flags, field names).
- Where dense does relatively well: reference docs (0.679 vs BM25 0.643) — BM25's
  weakest slice. BM25 owns tasks and tutorials (1.000 recall@5 both).
- RRF hybrid gives the best answerable recall@5 (0.878) and the best answer correctness
  (0.950), but its MRR/nDCG are not better than BM25-alone (0.704 vs 0.708; 0.756 vs
  0.755). Fusing gains coverage at k=5, not early-precision.
- Cross-encoder rerank (stock MS MARCO MiniLM, no tuning) HURTS overall: answerable
  recall@5 0.856 < hybrid 0.878, MRR 0.685. It improves concepts/tasks but crushes
  tutorials (0.667 vs hybrid 0.833). Candidate ceiling is not the bottleneck (hybrid
  recall@50 = 0.954), so ranking is where it loses.
- False-confidence on 30 traps: BM25 0/30, dense 2/30, hybrid 2/30, rerank 1/30.
  With n=30, one trap = 0.033 — differences are within noise; state that in the paper.
- faithfulness and citation_ok are 1.000 for every system — a ceiling. The strict
  answerer prompt (use only the passages, cite or refuse) makes these non-discriminative
  at top-5; correctness of the gold answer is where systems differ.
- rejected/refused: the answerer refuses more when retrieval is weaker (dense 12.5%,
  hybrid 3.3%), consistent with retrieval quality driving abstention behavior.

---

## 9. Engineering and reproducibility

Stack: Python 3.12 (`.python-version`), uv for env/deps (`uv.lock` committed),
hatchling build backend, package `retrieveval` under `src/`.
Dependencies: pyyaml, sentence-transformers, faiss-cpu, pytest (dev), ruff (dev).

Package layout:

  src/retrieveval/
    ingest/      fetch.py, chunk.py
    retrieval/   bm25.py, dense.py, hybrid.py, rerank.py, __main__.py (eyeball CLI)
    evaluation/  metrics.py, runner.py, __main__.py (benchmark CLI)
    generation/  answerer.py, judge.py, __main__.py (answer/judge/report CLI)
    llm.py       DeepSeek chat client
    systems.py   retriever factory
    corpus.py    load_chunks
    paths.py     repo paths
  scripts/sample_eval_chunks.py  stratified sampler (seed 20261223)
  eval/        questions.jsonl, sample.json, README.md, baselines/v1.json,
               judge_validation.jsonl, judge_validation_summary.json
  results/     benchmark_v1.json, generation_v1.json
  data/manifests/k8s-docs-v1.38.json   (committed; raw/processed/indexes/runs are not)
  tests/       test_metrics.py, test_retrieval_gate.py, test_groundedness_gate.py
  .github/workflows/ci.yml

CLI:

  uv run python -m retrieveval.ingest.fetch
  uv run python -m retrieveval.ingest.chunk
  uv run python -m retrieveval.retrieval dense --build
  uv run python -m retrieveval.retrieval bm25 "query" -k 5    # eyeball CLI
  uv run python -m retrieveval.evaluation bm25                # bm25|dense|hybrid|rerank
  uv run python -m retrieveval.generation answer --system hybrid
  uv run python -m retrieveval.generation judge  --system hybrid
  uv run python -m retrieveval.generation report
  uv run pytest -q

CI gate (tests/) — what is pinned and how:
- test_eval_set_is_frozen: sha256 of eval/questions.jsonl (CRLF-normalized) must equal
  the hash in eval/baselines/v1.json; guards the frozen set.
- test_bm25_retrieval_gate: BM25 answerable recall@5 / MRR / nDCG@10 and multi-hop
  recall@5 must stay within EPS = 0.005 of the pinned baseline
  (0.867 / 0.708 / 0.755 / 0.650; overall recall 0.812).
- test_false_confidence_gate (opt-in): runs BM25 -> answerer -> judge on the 30 traps via
  the live API (~60 calls), rate must be <= baseline 0.0 + TOL 0.04 (one trap allowed);
  skipped automatically when DEEPSEEK_API_KEY is absent.
- test_metrics.py: unit tests for recall_at_k / mrr / ndcg_at_k.
- BM25 is the gate system because it is fast (a couple of seconds) and deterministic;
  dense/hybrid/rerank need the FAISS index (~14–20 min CPU build) and are rebuilt by hand.

GitHub Actions (.github/workflows/ci.yml): ubuntu-latest; actions/checkout@v7;
astral-sh/setup-uv@v10.4.2; uv sync; ruff check + ruff format --check; fetch + chunk the
pinned snapshot; pytest -q with DEEPSEEK_API_KEY wired from secrets.
Status: earlier CI run passed (5 passed, 1 skipped — the groundedness gate skipped
because the repo has no DEEPSEEK_API_KEY secret configured). The lint step was added in
the review pass and is not yet exercised on GitHub (commits not pushed yet).

Review pass (11 commits, after milestone 1):
- added ruff (config in pyproject: line-length 100, target py312) and formatted the code
- fixed remaining lint findings (subprocess capture_output; startswith tuple)
- eyeball CLI now uses systems.build_retriever; docstring fixed
- dropped write-only dense index meta file
- judge run now aborts on an unparsable verdict instead of silently dropping it
- added .env.example; .gitignore ignores .env.* but not .env.example; dist/ ignored
- README: .env setup line, eyeball CLI line, headline column labels clarified
- CI: ruff check + format check step
- test hash normalizes CRLF before hashing (a fresh Windows clone failed it otherwise)
- .gitattributes `* text=auto eol=lf` (Windows clone showed the regenerated manifest as
  modified purely due to line endings)

Fresh-clone verification (clone of the local repo into a temp dir, README followed):
uv sync ok; ingest.fetch 5.2 s; ingest.chunk 18.5 s; retrieval dense --build ~13.5 min;
pytest 6 passed in 50.7 s (with live-API key); evaluation dense/hybrid reproduce the
frozen numbers; generation answer/judge/report on hybrid gives n=120 correct=0.950
faithful=1.000 citation=1.000 refused=0.033 traps=30 false_conf=0.067; ruff clean.

Secrets: repository history scanned (all blobs + tracked files) — 0 hits; .env has never
been committed; only .env.example (placeholders) is tracked.

Commit history in phases (46 commits):
  scaffold 6c40d2f -> ingest 560ec19 -> retrieval baselines 01edf60 -> eval protocol +
  sampler 33001ac/864e692/d0b057f -> pilot set 56bf05e -> metrics/runner 6945bd8/50a7093
  -> hybrid f359dac -> rerank 236068d -> eval set build 5b6ffbb..c74e21b (freeze) ->
  retrieval ablation results ce20bfd -> generation stack 4e0c0be..610483f (incl. judge
  validation 481e370) -> CI gates 0277f4c..35afc45 -> README rewrite ec18ca1 ->
  review pass 6b2e730..c66d300.

---

## 10. Limitations / threats to validity (for the paper)

- Eval set authored by one writer (the assistant) under the protocol; mitigations are
  procedural (seeded stratified sample, leak limit, blind re-answer, freeze hash). No
  second independent labeller.
- Questions exist only for sampled chunks that "can support a question"; reserve
  replacements may bias towards more factual pages. Stated in protocol, not quantified.
- LLM judge is the same model family as the answerer (deepseek-flash), validated on only
  20 items against one labeller (96.9%). No human expert labels; no inter-rater stats.
- faithful/citation_ok are at ceiling (1.000) and therefore carry no signal.
- Single corpus, single snapshot (English docs only; no issues/PRs), single embedding
  model, single cross-encoder, one rerank depth (50), no hyper-parameter tuning
  (intentional: tuning on the eval set would void it).
- No confidence intervals or significance tests reported; n=30 traps makes false-
  confidence differences of one question (0.033) noise.
- Chunk quality: 656 chunks under 40 words retained; chunking parameters (600 words,
  0.15 overlap) were chosen once and not ablated.
- Cost/latency was not tracked; generation is 4 systems x (150 answer + 150 judge)
  = 1,200 deepseek-flash calls per full run.

---

## 11. Where we left off (2026-12-23)

Done — milestone 1:
- frozen v1 eval set (150), 4 retrieval systems measured, answerer + judge measured,
  results committed, CI gates + tests in place, README accurate, review pass done,
  fresh-clone verified.
- Local main is 11 commits ahead of origin/main — NOT pushed yet (awaiting the decision).

Open / next:
- Push the review-pass commits; then re-check GitHub Actions (new lint step).
- GitHub repo has no DEEPSEEK_API_KEY secret, so the groundedness gate skips in CI.
- README "Status — Not yet": long-context baseline + cost frontier; other corpora;
  agentic retrieval; MCP endpoint.
- Optional, from planning notes: rerank tuning (stock MS MARCO model hurts); C++ BM25 via
  pybind11 with the Python BM25 as parity oracle (the bm25 docstring names it); FastAPI
  service in front of the retriever (the original "retrieval service + CI quality gate"
  framing).
- Paper-side improvements worth doing: bootstrap confidence intervals / paired tests;
  second (human) labeller on a subset; error analysis of retrieval misses (especially
  reference doc type and multi-hop).

---

## 12. Suggested mini-paper outline

1. Introduction — RAG evaluation gap; why measure instead of demo; the exact-token
   hypothesis for technical documentation.
2. Related work — BM25 (Okapi); dense retrieval (BGE-small-en-v1.5, FAISS); RRF (Cormack
   et al., k=60); cross-encoder reranking (MS MARCO MiniLM); LLM-as-judge with validation.
3. Corpus and chunking — Section 2–3 of this log (pin, hash, stats, chunking rules).
4. Evaluation set — Section 5 (composition, sampling, bias controls, validation, freeze).
5. Systems — Section 4.
6. Answerer + judge — Section 6 (prompts in appendix; judge validation 96.9%).
7. Results — Section 8 tables (retrieval overall/slices/by doc type; generation;
   diagnostics).
8. Discussion — observations in Section 8; threats in Section 10.
9. Reproducibility — pin hashes, commands, CI gate (Section 9).
10. Limitations + future work — Section 10–11.

Artifacts to cite: eval sha 34f18e37..., snapshot commit 8f62d01e..., content hash
8a60e19d..., results/benchmark_v1.json, results/generation_v1.json,
eval/judge_validation_summary.json, eval/baselines/v1.json.
