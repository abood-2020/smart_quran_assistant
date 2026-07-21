# Semantic chunking

## What it does

`ingestion/semantic_chunker.py` extends the baseline sentence-first pipeline
(`ingestion/sentence_chunker.py`) with an embedding-similarity-aware alternative:
instead of only closing a chunk once it hits a target/max token size, it also
looks at where adjacent sentences become *semantically dissimilar* and prefers to
split there — so a chunk is less likely to straddle two unrelated topics (e.g. a
discussion of prayer immediately followed by a discussion of zakat within the same
Tafsir entry).

## Baseline vs. semantic

| | `chunk_tafsir_document()` (baseline) | `semantic_chunk_tafsir_document()` (semantic) |
|---|---|---|
| Split decision | Token size only (target/max) | Token size **and** embedding-similarity boundaries |
| Needs an embedding provider | No | Yes (`EmbeddingClient` — stub or Vertex AI) |
| Speed / cost | Instant, free | One embedding call per sentence (batched) |
| Chunk IDs | `book-X_surah-Y_ayah-A-B_chunk-N` | `book-X_surah-Y_ayah-A-B_semantic_chunk-N` (deliberately different — same document/index would otherwise collide despite different content) |

Both share the same cleaning (`clean_arabic_text`), sentence splitting
(`split_arabic_sentences`), fragment merging (`merge_short_sentences`), token
estimation (`count_tokens`), and sentence-based overlap (`add_sentence_overlap`) —
nothing in the baseline pipeline was changed or duplicated.

## How semantic boundary detection works

1. Each sentence is embedded (`EmbeddingClient.embed_texts(..., task_type="SEMANTIC_SIMILARITY")`).
2. Cosine similarity is computed between every pair of *adjacent* sentences only
   (`calculate_adjacent_similarities`) — N sentences → N-1 scores.
3. A threshold is selected (`detect_semantic_boundaries`), either:
   - **`fixed`** — any adjacent similarity below `fixed_similarity_threshold`
     (default 0.60) is a candidate boundary.
   - **`percentile`** (default) — the lowest `boundary_percentile`% (default 20%)
     of similarities in *this document* are candidate boundaries.
4. `create_semantic_chunks` walks the sentences and only actually splits at a
   candidate boundary once the current chunk has reached both `min_tokens` and
   `target_tokens` — a semantic boundary alone never creates an undersized chunk,
   and `max_tokens` is still a hard cap regardless of boundaries.

**These thresholds (0.60 fixed / 20th percentile) are experimental starting
points, not universally correct values.** They haven't been evaluated against
real Tafsir retrieval quality — only against the shape of the resulting chunks
(see `summarize_chunking`). Tune them once real retrieval evaluation exists (a
later task).

## Embedding provider

Reuses the project's existing `EmbeddingClient` (`src/embedding/base.py`) —
`StubEmbeddingClient` (deterministic, local, no credentials) or
`VertexEmbeddingClient` (`src/embedding/vertex.py`) — rather than a second,
parallel abstraction. `EmbeddingClient.embed_texts(texts, *, task_type=None)`
already matches the shape this module needs.

## Required environment variables

Only relevant when using the Vertex AI provider — the stub provider needs none.

```
EMBEDDING_PROVIDER=vertex
EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_DIMENSIONS=768
GOOGLE_CLOUD_PROJECT=your-project-id
GOOGLE_CLOUD_LOCATION=us-central1
```

See `.env.example` for the full list with comments. No API key is stored in
config — authentication is via Application Default Credentials.

## Local Google Cloud authentication

```
gcloud auth application-default login
gcloud services enable aiplatform.googleapis.com --project=YOUR_PROJECT_ID
```

Do not create or commit a service-account key file. `.env` and any local
credential files are already excluded via `.gitignore`.

## Running with the fake provider (no cloud, no credentials)

```
python -m ingestion.compare_chunking --provider fake
```

Uses `StubEmbeddingClient` — fully local, deterministic, free.

## Running with Vertex AI

```
pip install -e ".[gcp]"
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=your-project-id
python -m ingestion.compare_chunking --provider vertex
```

## Running tests

```
python -m pytest tests/test_semantic_chunker.py tests/test_embedding_vertex.py -q
```

No test in either file makes a real network call or requires
`google-cloud-aiplatform` to be installed — `tests/test_semantic_chunker.py` uses
a deterministic, category-based fake `EmbeddingClient`; `tests/test_embedding_vertex.py`
injects a fake model object into `VertexEmbeddingClient` via its `model=`
constructor parameter.

## Local embedding cache

Optional (`SemanticChunkingConfig.enable_embedding_cache`, default `True`),
file-based, one small JSON file per cache key under
`SemanticChunkingConfig.embedding_cache_path` (default `.cache/embeddings/`). The
cache key is a hash of provider + model + dimension + task_type + normalized text
— never the raw text itself, so filenames don't leak content. To clear it:

```
rm -rf .cache/embeddings
```

The cache directory is local-only and already excluded from version control.

## Current limitations

- **Thresholds are unvalidated.** 0.60 / 20th-percentile are reasonable starting
  points from general chunking literature, not values tuned on this corpus.
- **Percentile strategy is per-document, not corpus-wide.** A very topically
  uniform document and a very topically diverse document both get "the bottom
  20%" flagged as boundaries, even though that may mean very different things.
- **No sub-sentence semantic analysis.** A single sentence that itself covers two
  topics can't be split mid-sentence — the atomic unit is always a full sentence.
- **Inherits the baseline sentence splitter's limitations** (`split_arabic_sentences`
  in `ingestion/sentence_chunker.py`): it's rule-based, not a trained model, and
  can't parse balanced parentheses/quotes — a period inside a parenthesized
  Quranic quote can still end a "sentence" there.
- **`VertexEmbeddingClient` is untested against a real endpoint** — this project
  has no GCP credentials as of this writing. Covered only by mocked unit tests.

## Confirmed

- No AlloyDB, PostgreSQL, pgvector, or Redis integration was added or touched.
- No vectors are stored anywhere — `EmbeddedChunk`/`EmbeddedSentence` are
  in-memory-only return values.
- No retrieval, reranking, or answer-generation logic was added.
