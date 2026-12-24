# Eval set — labelling protocol

The eval set is 150 hand-written questions over the pinned v1.38 snapshot (5,198
chunks). It is frozen before any retrieval tuning; the numbers it produces are the
project's claim.

Composition:

  answerable   90   one fact each, answerable from one chunk
  traps        30   the corpus cannot answer; the system must refuse
  multi-hop    30   the answer needs evidence from two different documents


## Sampling (answerable slice)

- Population: all chunks except contributor docs (`contribute/`,
  `doc-contributor-tools/`, `test`). The exclusion is stated, not hidden.
- Stratified random sample per doc type: concepts 25, tasks 25, tutorials 12,
  reference 28. Balanced-ish allocation so every doc-type slice has usable n.
- Fixed seed (20261223); the draw is recorded in `eval/sample.json`. Questions
  are written only from sampled chunks - no cherry-picking of easy pages.
- A sampled chunk that cannot support a question (e.g. a "What's next" link list)
  is skipped and replaced by the next reserve chunk of the same stratum
  (`reserve` in `eval/sample.json`).


## Writing rules (bias controls)

1. One question per sampled chunk. Written in a normal user's voice - not in the
   docs' voice. No >=5-word substring copied from the chunk; exact tokens
   (a flag, a field name) are allowed only when the question is about that token.
2. The answer must be fully supported by the chunk alone. Gold answer <= 2
   sentences, no hedging.
3. No yes/no questions, no "according to the docs" phrasing, no compound asks.
4. Gold chunk set = every chunk that genuinely answers the question. Start from
   the source chunk; a leak pass then adds other chunks that also answer (or the
   question is dropped if the answer is smeared across too many chunks).
5. Questions are never written from retrieval results. The writers do not look
   at what BM25 / dense return while labelling.


## Traps (30)

Three types, 10 each:

  other_tool          about Docker / Git / Terraform / Linux tools, not Kubernetes
  nonexistent_k8s     a feature, flag or resource that does not exist
  absent_detail       a Kubernetes topic exists but the specific detail is not documented

Each trap records an absence check: the defining term has 0 hits in chunks.jsonl.
Traps must be plausible and phrased like answerable questions (no giveaways).


## Multi-hop (30)

Questions whose answer needs two different documents; gold = both chunk ids.
Built from doc-to-doc links / shared entities; same writing rules apply.


## Validation before freeze

1. Schema check (script): every field present, ids exist in the corpus.
2. Verbatim-leak check: longest common token run between question and its gold
   chunk is <= 5 tokens (except deliberate exact-token asks).
3. Support check: gold answer is entailed by the gold chunk text; no contradiction.
4. Blind re-answer pass: each question is re-answered from the gold chunk(s) alone
   and must match the gold answer; mismatches are fixed or dropped.
5. Duplicate check: no near-duplicate questions (token Jaccard below threshold).
6. Freeze: sha256 of the file recorded; no edits after the first tuning run.
   Changes are a new version (questions_v2.jsonl), never a silent edit.


## Frozen v1

- `eval/questions.jsonl` - 150 items: answerable 90, trap 30, multi-hop 30
- sha256: `34f18e37f462a8115c24c8dcbafd4503c62efdffab8623f232fd6e7dd50da09f`
