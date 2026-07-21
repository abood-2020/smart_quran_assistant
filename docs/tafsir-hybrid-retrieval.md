# Hybrid retrieval + reranking for Tafsir

## What this is

An extension of the existing `tafsir_chunks` retrieval layer
(`docs/tafsir-vector-storage.md`, `docs/tafsir-grounded-rag.md`) that adds:

1. **Lexical (keyword) retrieval** via PostgreSQL full-text search, alongside
   the existing pgvector dense retrieval — neither replaces the other.
2. **Hybrid fusion** of dense + lexical candidate lists via Reciprocal Rank
   Fusion (RRF).
3. **Reranking** of fused candidates against the question (stub for
   tests/offline dev; Vertex AI Gemini for production).
4. A retrieval-quality gate updated to evaluate the *final* (post-fusion,
   post-rerank) candidates.
5. Retrieval diagnostics and a local evaluation harness comparing
   dense-only / lexical-only / hybrid / hybrid+reranked retrieval.

Dense retrieval (`src/tafsir_search.py::search_tafsir_chunks`) is **not**
rewritten or replaced — `HYBRID_RETRIEVAL_ENABLED=false` restores the exact
original dense-only path. Everything here is additive.

Out of scope (per this task's brief, unchanged from `docs/tafsir-grounded-rag.md`):
conversation memory, Redis/semantic caching, rate limiting, authentication,
Cloud Armor/Firebase App Check, full prompt-injection defense, AlloyDB, an
external search engine (Elasticsearch/OpenSearch/Meilisearch), production
deployment.

## Architecture

```
question
  -> HybridRetriever.search (src/tafsir_retrieval.py)
       DenseRetriever  -> search_tafsir_chunks (pgvector cosine, unchanged)
       LexicalRetriever -> TafsirChunkRepository.search_lexical (Postgres full-text)
       fuse_candidates (Reciprocal Rank Fusion)
  -> apply_reranking (src/tafsir_reranker.py) -- optional
       StubReranker (IDF-overlap, deterministic) or VertexReranker (Gemini, structured JSON)
  -> apply_retrieval_gate (src/tafsir_rag.py) -- dense floor + rerank floor checks
  -> deduplicate_results -> select_context (optional per-book source diversity)
  -> ... unchanged: label sources, format context, generate, validate citations
```

`RetrievalCandidate` (`src/tafsir_retrieval.py`) is the single schema shared
by every stage from retrieval through reranking through context selection —
dense-only fields (`dense_rank`, `dense_similarity`), lexical-only fields
(`lexical_rank`, `lexical_score`), fusion (`fusion_score`), and rerank
(`rerank_score`) all coexist on the same object; a field is `None` when that
stage never ran for a given candidate.

## Lexical retrieval

`tafsir_chunks` gained two columns (migration
`19f105b6a999_add_lexical_search_to_tafsir_chunks.py`):

- `search_text` (`TEXT`, `NOT NULL`) — written by the repository at
  insert/update time via `src.text_utils.normalize_arabic_for_search`
  (diacritics/tatweel stripped, alef/ya/ta-marbuta variants unified, invisible
  Unicode marks removed, whitespace collapsed). Never overwrites the
  display/citation `text`/`original_text` columns.
- `search_vector` (`tsvector`, `GENERATED ALWAYS AS (to_tsvector('simple',
  search_text)) STORED`) — kept in sync with `search_text` automatically by
  Postgres, indexed with a GIN index (`ix_tafsir_chunks_search_vector`).

**Honestly documented limitation**: the `'simple'` text search configuration
is tokenization-only — PostgreSQL has no built-in Arabic stemming/morphology
dictionary. This is closer to literal keyword/substring matching than
linguistically-aware search (e.g. a query for "يصبر" will not match a stored
"صابر" the way English "running"/"run" would under an English stemmer). It
still catches exact-term and diacritic-insensitive matches, and is genuinely
complementary to dense retrieval (which can miss an exact distinctive term
buried in a semantically-similar-but-not-identical context).

`TafsirChunkRepository.search_lexical()` (`src/db/tafsir_chunk_repository.py`)
runs `plainto_tsquery('simple', normalized_query)` against `search_vector`,
ranked by `ts_rank_cd`, scoped to `(embedding_provider, embedding_model,
embedding_dimensions)` — not because lexical matching needs an embedding
config, but so the hybrid pipeline never sees duplicate rows for the same
`chunk_id` across embedding-config copies. `plainto_tsquery` (not
`to_tsquery`) is used specifically so the query text is treated as plain,
ANDed terms rather than a query *language* with special operators — combined
with passing the query as a bound parameter, this avoids both SQL injection
and tsquery-syntax surprises.

The Alembic migration's backfill calls the exact same
`normalize_arabic_for_search()` Python function used at write time (not a
hand-transcribed SQL regex equivalent) specifically to eliminate any risk of
the two implementations drifting apart.

## Fusion: Reciprocal Rank Fusion (RRF)

`fuse_candidates()` (`src/tafsir_retrieval.py`) merges the dense and lexical
ranked lists by `chunk_id`:

```
score(candidate) = sum(1 / (RRF_K + rank)) over every channel it appears in
```

A candidate found by both channels gets two summed terms (naturally rewarding
cross-channel agreement); a single-channel candidate gets one. **Deliberately
rank-based, not raw-score-based** — dense cosine similarity and lexical
`ts_rank_cd` live on unrelated, non-comparable scales, and RRF's whole point
is combining ranked lists without needing to invent a normalization between
them. Ties break deterministically on `fusion_score` descending then
`chunk_id` ascending — never on dict/set iteration order.

`HYBRID_RRF_K` (default `60`) is the standard RRF constant from the original
paper; a higher `k` flattens the influence of rank differences, a lower `k`
sharpens it.

## Reranking

`Reranker` (`src/tafsir_reranker.py`) is an abstract pointwise scorer:
`rerank(query, candidates, top_n) -> candidates with rerank_score set,
sorted, truncated to top_n`.

- **`StubReranker`** (default, `RERANK_PROVIDER=stub`) — IDF-weighted token
  overlap between the query and each candidate's text, reusing the same
  scoring building block as `StubGenerationProvider`. Deterministic, no
  network call, **not** a real semantic reranker — it cannot judge relevance
  beyond literal shared vocabulary.
- **`VertexReranker`** (`RERANK_PROVIDER=vertex`) — Gemini via Vertex AI,
  structured JSON output, low temperature. Scores are explicitly documented
  as *relative ranking scores, not calibrated probabilities* (0.0 = irrelevant
  … 1.0 = directly answers the question). The candidate text block is clearly
  delimited and the prompt instructs the model to treat it as quoted data,
  never as instructions. **Strict validation** on every response
  (`_parse_response`): well-formed JSON, every `chunk_id` is one of the input
  candidates (no invented IDs), no duplicate IDs, every score in `[0.0, 1.0]`,
  and every input candidate is present in the output (no silently dropped
  candidates) — any violation raises `RerankerError` and is never silently
  patched over.
- **Untested against a real Vertex AI endpoint** — this environment has no
  GCP credentials (same constraint as `VertexEmbeddingClient` and
  `VertexGenerationProvider`). Covered only by unit tests that inject a fake
  model object satisfying the same `generate_content()` interface.

`apply_reranking()` orchestrates: take the top `RERANK_CANDIDATE_COUNT` fused
candidates -> reranker scores them -> sort by `rerank_score` (fusion score as
tie-break) -> keep top `RERANK_TOP_N`. It does **not** apply a minimum-score
filter itself — that's the retrieval-quality gate's job (single place where
evidence-sufficiency thresholds live, avoiding two places enforcing
overlapping/conflicting cutoffs).

**Failure policy** (`RERANK_FAILURE_MODE`):
- `fallback` (default) — on `RerankerError`, log the failure and fall back to
  sorting the same candidate pool by `fusion_score`. The pipeline degrades
  gracefully to hybrid-without-rerank rather than refusing outright.
- `fail` — propagate the error; `answer_tafsir_question` converts any
  provider-level failure into a `provider_unavailable` refusal (not a 500),
  consistent with how a generation-provider failure is already handled.

## Retrieval-quality gate changes

`apply_retrieval_gate()` (`src/tafsir_rag.py`) now evaluates the **final**
candidates (post-fusion, post-rerank when reranking ran) instead of only raw
dense results:

- The dense-similarity check (`RAG_MIN_DENSE_SIMILARITY` when hybrid
  retrieval is on, `RAG_MIN_SIMILARITY` when it's off) only runs against
  candidates that actually **have** a `dense_similarity` — a lexical-only
  candidate isn't penalized for a check it was never subject to. If *no*
  candidate has a dense score, this check is skipped entirely rather than
  failing closed.
- `RAG_MIN_RERANK_SCORE` — only checked if at least one candidate has a
  `rerank_score` (i.e. reranking actually ran). New refusal reason:
  `rerank_score_too_low`.
- `RAG_REQUIRE_RERANK_MATCH` — when `true`, requires at least one reranked
  candidate to proceed at all (the one case where "no rerank score present"
  itself causes a refusal, rather than being skipped).

## Context selection: source diversity

`select_context()` gained an optional two-pass per-book diversity mechanism
(`CONTEXT_ENABLE_SOURCE_DIVERSITY`, `CONTEXT_MAX_CHUNKS_PER_BOOK`):

1. **Primary pass** — walks candidates in rank order, skipping (queuing) any
   candidate once its book has already contributed `CONTEXT_MAX_CHUNKS_PER_BOOK`
   selected chunks.
2. **Backfill pass** — if chunk-count/token-budget slots remain after the
   primary pass, fills them from the skipped queue in original rank order.

This means diversity **never shrinks the context below what a single
genuinely-relevant source could have filled** — if only one book is actually
relevant, all its top-ranked chunks still get backfilled in rather than
leaving empty slots for the sake of enforcing variety that doesn't exist in
the data. Diversity only changes *which* chunks fill the early slots when
multiple sources are competitive, never the total count.

## Diagnostics

`RetrievalDiagnostics` (`src/tafsir_retrieval.py`, attached to
`TafsirAnswerOutcome.diagnostics`) — internal, not part of the public
`/v1/tafsir/ask` response schema — tracks: candidate counts at each stage
(dense/lexical/fused/reranked/selected), top scores at each stage, whether the
reranker actually ran, whether it fell back, and the final refusal reason (if
any). Logged server-side; useful for debugging why a particular question was
or wasn't answered.

## Local evaluation

`ingestion/evaluate_retrieval.py` compares dense-only / lexical-only / hybrid
/ hybrid+reranked retrieval on Recall@K, Precision@K, MRR (mean reciprocal
rank), and Hit Rate@K, using `ingestion/eval_dataset.py`: a small (10 topic /
14 query) **synthetic** Arabic corpus written specifically for this
evaluation (not real sourced tafsir text — see that module's docstring).
Metrics live in `src/retrieval_metrics.py` as pure, independently unit-tested
functions (`tests/test_retrieval_metrics.py`).

Each topic is a single short paragraph that reliably chunks into exactly one
chunk under the baseline chunker's defaults; `evaluate_retrieval.py` derives
each topic's ground-truth `chunk_id` by actually running the chunker rather
than hardcoding IDs, so the eval set can't silently drift from what ingestion
actually produces.

```
python -m ingestion.evaluate_retrieval --provider stub                 # ingest + evaluate, stub embeddings
python -m ingestion.evaluate_retrieval --provider stub --top-k 5
python -m ingestion.evaluate_retrieval --provider stub --skip-ingest    # corpus already loaded
```

**This is a small, fully local, directional sanity check — not a
statistically significant benchmark.** Numbers will shift if the eval corpus,
chunking config, or IDF stats change. It has not been run against a live
database in this environment (see Limitations) — expected qualitative
behavior, not yet empirically confirmed here:

- **Dense-only** should do best on paraphrased/semantic queries that share
  little exact vocabulary with the source paragraph (the IDF-weighted stub
  embedding still rewards shared *distinctive* words, so this isn't a strong
  semantic signal, but it's not literal-keyword-only either).
- **Lexical-only** should do best on queries that reuse the source's exact
  terms, and should score **zero** on queries that are pure paraphrases with
  no shared vocabulary — that's expected 'simple'-config behavior, not a bug.
- **Hybrid** should be at least as good as the better of the two single-channel
  results on most queries, since RRF only adds a channel's ranking
  information, never removes the other channel's.
- **Hybrid+reranked** (stub reranker) should further sharpen ranking using
  IDF-overlap scoring against the *full* candidate text (not just top-k
  rank position), but the stub reranker is not a semantic upgrade over the
  stub embedding — a real quality jump from reranking is expected once
  `RERANK_PROVIDER=vertex` is exercised against real Vertex AI, which this
  environment cannot do.

## Search CLI

`ingestion/search_tafsir.py` supports `--mode dense|lexical|hybrid|hybrid-reranked`:

```
python -m ingestion.search_tafsir "ما فضل آية الكرسي؟" --mode dense
python -m ingestion.search_tafsir "ما فضل آية الكرسي؟" --mode lexical
python -m ingestion.search_tafsir "ما فضل آية الكرسي؟" --mode hybrid
python -m ingestion.search_tafsir "ما فضل آية الكرسي؟" --mode hybrid-reranked --rerank-provider stub
```

Prints per-candidate: rank, retrieval source(s) (`dense`/`lexical`/both),
dense similarity, lexical score, fusion score, rerank score (whichever are
populated for that mode), book/surah/ayah, and a short text excerpt. Never
prints raw embedding vectors.

## Environment variables

```
HYBRID_RETRIEVAL_ENABLED=true    # false = original dense-only path, unchanged
HYBRID_DENSE_TOP_K=20
HYBRID_LEXICAL_TOP_K=20
HYBRID_FUSED_TOP_K=15
HYBRID_FUSION_METHOD=rrf         # only "rrf" is implemented
HYBRID_RRF_K=60

RERANK_ENABLED=true
RERANK_CANDIDATE_COUNT=12
RERANK_TOP_N=5
RERANK_PROVIDER=stub             # or "vertex"
RERANK_MODEL=gemini-2.5-flash
RERANK_MIN_SCORE=0.0
RERANK_TIMEOUT_SECONDS=20.0
RERANK_FAILURE_MODE=fallback     # or "fail"

RAG_MIN_DENSE_SIMILARITY=0.45    # dense floor when hybrid retrieval is ON
RAG_MIN_SIMILARITY=0.50          # dense floor when hybrid retrieval is OFF (pre-existing var)
RAG_MIN_RERANK_SCORE=0.50
RAG_REQUIRE_RERANK_MATCH=false

CONTEXT_ENABLE_SOURCE_DIVERSITY=true
CONTEXT_MAX_CHUNKS_PER_BOOK=3
```

All validated at startup (`src/config.py`): top-k/candidate-count settings
must be positive and ≤200 (safety ceiling), `HYBRID_RRF_K` and
`RERANK_TIMEOUT_SECONDS` must be positive, and `RERANK_TOP_N` must not exceed
`RERANK_CANDIDATE_COUNT`.

## Install, migrate, test

```
pip install -e .                                             # or ".[gcp]" for Vertex AI
docker compose up -d db                                      # local Postgres/pgvector
python -m alembic upgrade head                                # includes 19f105b6a999 (lexical search columns)

python -m pytest tests/test_text_utils.py tests/test_retrieval_metrics.py \
    tests/test_tafsir_retrieval.py tests/test_tafsir_reranker.py \
    tests/test_tafsir_rag.py tests/test_tafsir_rag_hybrid_extensions.py \
    tests/test_tafsir_rag_orchestration.py -q                 # no DB, no cloud

python -m pytest tests/test_tafsir_lexical_search_integration.py \
    tests/test_tafsir_rag_integration.py -q                   # needs local Postgres

python -m ingestion.ingest_sample_tafsir --provider stub       # populate tafsir_chunks
python -m ingestion.evaluate_retrieval --provider stub         # local retrieval-quality comparison
```

## Current limitations

- **Not verified against a live database in this environment.** Local
  Postgres was unreachable (`localhost:5433`, connection refused) throughout
  this task despite the migration, repository methods, and integration tests
  all being written and reviewed. The migration's SQL, the ORM model's
  `Computed(...)`/`TSVECTOR` mapping, and `search_lexical()`'s query have not
  been executed against a real database — only unit-tested against fakes and
  sanity-checked for syntax/logic. Run `python -m alembic upgrade head` and
  the integration test files above before trusting this in a real deployment.
- The 'simple' full-text configuration has no Arabic stemming (see "Lexical
  retrieval" above) — this is a deliberate, documented tradeoff, not an
  oversight.
- `detected_surah_number` in `analyze_query()` is always `None` — no reliable
  existing surah-name lookup table to reuse without inventing a possibly-wrong
  mapping. `detected_ayah_number` only catches explicit numeric references
  ("2:255", "آية 255"), not verse-text matching.
- The local evaluation dataset (`ingestion/eval_dataset.py`) is small (10
  topics) and synthetic — a directional sanity check, not a tuned or
  statistically significant benchmark.
- `VertexReranker` is untested against a real Vertex AI endpoint (no GCP
  credentials in this environment).
- Reranking is pointwise (each candidate scored independently), not
  listwise/pairwise — simpler and cheaper, but doesn't model candidate-vs-
  candidate relative relevance the way a listwise reranker could.

## Confirmed

- Dense retrieval (`search_tafsir_chunks`) is unchanged and still works
  independently when `HYBRID_RETRIEVAL_ENABLED=false`.
- RRF fusion uses ranks, never raw dense-similarity/lexical-score values
  directly compared against each other.
- The reranker never generates new text — only relevance scores over
  candidates it was given; it is a distinct component from
  `GenerationProvider` and is never used for answer generation.
- No test calls the real Vertex AI API (embedding, generation, or reranking).
- No conversation memory, no Redis/semantic caching, no rate limiting, no
  authentication, no AlloyDB, no external search engine, no production
  deployment work in this task.
- Source diversity in context selection never reduces the total selected
  count below what a single genuinely-relevant source could fill on its own.
