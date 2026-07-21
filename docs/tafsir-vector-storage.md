# Tafsir chunk storage and vector search

## What this is

Persistent storage and local semantic search for chunks produced by
`ingestion/sentence_chunker.py` / `ingestion/semantic_chunker.py`, backed by
PostgreSQL + pgvector.

**Separate from the existing `/v1/assistant/ask` pipeline.** `rag_chunks` /
`rag_documents` (`src/db/models.py`, queried by `src/assistant/retriever.py`) are
the existing, working retrieval tables behind the live API and are untouched by
this work — they use a different shape (a combined `ref: "2:255"` string rather
than typed `surah_number`/`ayah_from`/`ayah_to`). `tafsir_chunks` is a new,
independent table for the newer chunking pipelines. No answer generation,
reranking, or citation rendering happens here — this is storage + retrieval only.

## Schema

`TafsirChunkRecord` (`src/db/models.py`), table `tafsir_chunks`:

| column | type | notes |
|---|---|---|
| id | UUID | primary key |
| chunk_id | text | deterministic (see chunker modules), indexed |
| book_id, book_name | int, text | |
| surah_number, ayah_from, ayah_to | smallint | |
| surah_name | text | |
| chunk_index | int | |
| text, original_text | text | |
| token_count, sentence_count, overlap_sentence_count | int | |
| chunking_method | text | `"semantic"` or `"size_based"` |
| embedding_provider, embedding_model, embedding_dimensions | text, text, int | see "Embedding isolation" below |
| embedding | `vector(768)` | pgvector column, HNSW-indexed (cosine) |
| content_hash | text | sha256 of chunk text + source identity — drives idempotent upserts |
| created_at, updated_at | timestamptz | |

**Row identity** is `(chunk_id, embedding_provider, embedding_model,
embedding_dimensions)` — not `chunk_id` alone. The same logical chunk can be
stored twice: once embedded by `stub` (for tests/local dev) and once by `vertex`
(for real semantic search). Both coexist; searches never mix them (see below).

## Embedding model isolation

**Vectors from different providers/models are never comparable, even at the same
dimension.** Every query is scoped to one exact
`(embedding_provider, embedding_model, embedding_dimensions)` combination — a
query embedded with `stub` only ever searches `stub`-embedded rows, and a Vertex
query only searches Vertex rows of the same model. This is enforced in
`TafsirChunkRepository.search_similar()`, not left to the caller.

## Embedding dimensions and the database column

The `embedding` column is `vector(768)` — fixed at migration time (see
`migrations/versions/7bef8433c687_create_tafsir_chunks_table.py`), because pgvector
column dimensions cannot be read from a runtime environment variable. If
`EMBEDDING_DIMENSIONS` is ever changed to something other than 768, this requires
a new migration (a new vector column or a new table) — existing 768-dim rows
can't be reinterpreted at a different width.

## Local pgvector setup

`docker-compose.yml` already uses the `pgvector/pgvector:pg16` image (pgvector
built in) on port `5433`, and the extension is enabled by the very first
migration (`7f261fc21f0d`; this task's migration re-enables it defensively,
`CREATE EXTENSION IF NOT EXISTS vector`, in case it's ever run against a fresh
database out of order). No image change was needed for this task.

```
docker compose up -d db
python -m alembic upgrade head
python -m ingestion.verify_pgvector
```

`verify_pgvector` checks, in order: DB connectivity, the `vector` extension, the
`tafsir_chunks` table, and the embedding column's dimension — and fails with a
specific, actionable message (including the exact command to fix it) at the
first check that doesn't pass.

## Ingest sample data (stub provider — no credentials needed)

```
python -m ingestion.ingest_sample_tafsir --provider stub
```

Run it again — `skipped_unchanged` should equal `total_generated_chunks`,
demonstrating idempotency (unchanged content is never re-embedded or re-written).

## Search (stub provider)

```
python -m ingestion.search_tafsir "ما فضل آية الكرسي؟" --provider stub
```

## Vertex AI: ingest and search

```
pip install -e ".[gcp]"
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=your-project-id
python -m ingestion.ingest_sample_tafsir --provider vertex
python -m ingestion.search_tafsir "ما فضل آية الكرسي؟" --provider vertex
```

## API

`POST /v1/tafsir/search` — read-only, returns retrieved chunks only (no
generated answer). Unauthenticated, matching the existing precedent of
`/v1/assistant/debug-retrieval` (development-only). An ingestion endpoint was
deliberately **not** added: this project has no admin-auth convention yet, and an
unauthenticated public ingest endpoint would let anyone write arbitrary content
into the database. Use `ingestion/ingest_sample_tafsir.py` (or a similar script)
instead.

```json
{
  "query": "ما فضل آية الكرسي؟",
  "top_k": 5,
  "book_ids": [49],
  "surah_number": 2,
  "ayah_from": 255,
  "ayah_to": 255
}
```

Response never includes the raw embedding vector.

## Configuration

```
RETRIEVAL_TOP_K=5
RETRIEVAL_MIN_SIMILARITY=0.45
RETRIEVAL_MAX_TOP_K=50
```

**Experimental values** — 0.45 is a starting point, not evaluated against real
retrieval quality on this corpus. Tune once real evaluation exists (a later
task). `RETRIEVAL_MAX_TOP_K` bounds any single request regardless of what a
caller asks for.

## Ayah range overlap filtering

A stored chunk `[stored_from, stored_to]` matches a requested range
`[requested_from, requested_to]` when:

```
stored_from <= requested_to AND stored_to >= requested_from
```

i.e. genuine range overlap, not exact match — a chunk covering ayahs 249-252
correctly matches a request for ayah 251 alone.

## Tests

```
python -m pytest -q                                          # everything
python -m pytest tests/test_tafsir_search.py tests/test_tafsir_ingestion.py tests/test_tafsir_router.py -q
```

The three files above need **no PostgreSQL and no Redis** — validation and
pure-logic tests only, using a fake `EmbeddingClient`.

```
python -m pytest tests/test_tafsir_chunk_repository.py tests/test_tafsir_ingestion_integration.py -q
```

These two need a running local PostgreSQL with pgvector (`docker compose up -d db`
+ `python -m alembic upgrade head` first) — they exercise real SQL (upsert,
cosine search, metadata filters) against the actual database. No test anywhere in
this project calls the real Vertex AI API.

## Current limitations

- Retrieval thresholds (`RETRIEVAL_MIN_SIMILARITY=0.45`) are unvalidated starting
  points.
- No reranking, no answer generation, no citation formatting — chunks only.
- The HNSW index was created against an empty table; its practical
  recall/latency behavior on a real, fully-ingested corpus hasn't been measured.
- `ingest_tafsir_document`'s plain (non-`ON CONFLICT`) insert path assumes a
  single-writer local CLI; concurrent ingestion of the *same* document from two
  processes at once could raise an `IntegrityError` rather than gracefully
  merging (out of scope for this task's expected usage).
- `VertexEmbeddingClient` is untested against a real endpoint — no GCP
  credentials in this environment.

## Confirmed

- No AlloyDB integration — local PostgreSQL only, migration-compatible with a
  future AlloyDB move (standard pgvector + SQLAlchemy, no Postgres-flavor-specific
  extensions beyond `vector` itself).
- No answer-generation model was added.
- No reranking was added.
- No test in this project calls the real Vertex AI API.
