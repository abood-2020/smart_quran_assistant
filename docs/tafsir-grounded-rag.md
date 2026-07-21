# Grounded Tafsir question answering

## What this is

The first grounded answer-generation layer on top of `tafsir_chunks`
(`docs/tafsir-vector-storage.md`): a user question is validated, relevant chunks
are retrieved and quality-gated, a generation model answers **only** from that
retrieved evidence with explicit citation labels, and the structured output is
validated before ever reaching the client. Insufficient, irrelevant, or
untrustworthy evidence produces a transparent refusal instead of an invented
answer.

**Separate from `/v1/assistant/ask`** (`src/assistant/`, `src/generation/`) —
the existing, working extractive-stub pipeline over `rag_chunks`. That pipeline
and this one share no code; both remain fully functional. `/v1/tafsir/ask` is
new and independent, built over the newer `tafsir_chunks` storage layer.

Request-level hardening (client identity, rate limiting, usage quotas,
prompt-injection defense, response-safety validation) is documented
separately in `docs/tafsir-security.md` — this document covers the grounding
pipeline itself.

## Flow

```
question
  -> validate_question (length, punctuation-only, language)
  -> retrieve: dense-only (search_tafsir_chunks), or hybrid dense+lexical+RRF fusion
     (HybridRetriever — see docs/tafsir-hybrid-retrieval.md)
  -> optionally rerank (Reranker.rerank — stub or Vertex AI)
  -> apply_retrieval_gate (no_results / similarity_below_threshold / invalid_source_metadata
     / insufficient_evidence / rerank_score_too_low)
  -> deduplicate_results (exact chunk_id / exact text)
  -> select_context (max chunks, token budget, optional per-book source diversity)
  -> assign_source_labels ([S1], [S2], ... — assigned by app code, never the model)
  -> format_grounded_context (delimited, quoted-evidence context block)
  -> GenerationProvider.generate_grounded_answer (structured JSON)
  -> validate_generated_answer (citations must be real, non-fabricated, consistent)
  -> TafsirAnswerOutcome -> API response
```

All of this lives in `src/tafsir_rag.py` (deterministic, independently-testable
steps) plus `src/tafsir_generation*.py` (the provider abstraction). The
orchestration function is `answer_tafsir_question()`. Hybrid retrieval and
reranking are documented in full in `docs/tafsir-hybrid-retrieval.md` — this
document covers the parts of the pipeline unchanged by that addition
(question validation, context selection basics, generation, citation
validation, refusals).

## Embeddings vs. generation

Two independently configured models, never conflated:

| | Purpose | Config |
|---|---|---|
| Embedding model | question/chunk -> vector, for retrieval | `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` |
| Generation model | retrieved evidence -> final natural-language answer | `TAFSIR_GENERATION_PROVIDER`, `TAFSIR_GENERATION_MODEL` |

The generation model is never used to produce a retrieval vector, and the two
providers can be mixed freely (e.g. stub embeddings + Vertex generation, or vice
versa — see `ingestion/ask_tafsir.py --embedding-provider` / `--generation-provider`).

## Required environment variables

```
TAFSIR_GENERATION_PROVIDER=stub          # or "vertex"
TAFSIR_GENERATION_MODEL=gemini-2.5-flash
TAFSIR_GENERATION_TEMPERATURE=0.1
TAFSIR_GENERATION_MAX_OUTPUT_TOKENS=1200
TAFSIR_GENERATION_TIMEOUT_SECONDS=30

QUESTION_MIN_CHARACTERS=3
QUESTION_MAX_CHARACTERS=1000

RAG_RETRIEVAL_TOP_K=8
RAG_CONTEXT_MAX_CHUNKS=5
RAG_CONTEXT_MAX_TOKENS=6000
RAG_MIN_SIMILARITY=0.50
```

Plus the existing `EMBEDDING_*` / `GOOGLE_CLOUD_*` vars — see
`docs/tafsir-vector-storage.md` — and the `HYBRID_*` / `RERANK_*` /
`RAG_MIN_DENSE_SIMILARITY` / `RAG_MIN_RERANK_SCORE` / `CONTEXT_*` vars
documented in `docs/tafsir-hybrid-retrieval.md`.

## Run in stub mode (no credentials)

```
python -m ingestion.ingest_sample_tafsir --provider stub   # populate tafsir_chunks first
python -m ingestion.ask_tafsir "ما فضل آية الكرسي؟" --generation-provider stub
```

`StubGenerationProvider` does **not** perform real language understanding — it
deterministically picks the most lexically-relevant retrieved source (via the
project's existing IDF-weighted tokenizer) and returns that source's own text
verbatim, citing it. This is a predictable pipeline-verification fixture for
tests/offline dev, not production-quality generation.

## Run with Vertex AI

```
pip install -e ".[gcp]"
gcloud auth application-default login
gcloud services enable aiplatform.googleapis.com --project=YOUR_PROJECT_ID
export GOOGLE_CLOUD_PROJECT=your-project-id
python -m ingestion.ingest_sample_tafsir --provider vertex
python -m ingestion.ask_tafsir "ما فضل آية الكرسي؟" --generation-provider vertex
```

If `TAFSIR_GENERATION_PROVIDER=vertex` is set but the SDK isn't installed or
credentials are missing, the request fails with a clear error — it never
silently falls back to the stub.

## Retrieval-quality gate

Before any generation call, `apply_retrieval_gate()` (deterministic, no model
call) evaluates the **final** candidates — post-fusion, post-rerank when
reranking ran, not just raw dense results — and checks:

- **`no_results`** — retrieval returned nothing.
- **`invalid_source_metadata`** — every candidate had empty text or broken
  book/surah/ayah metadata.
- **`similarity_below_threshold`** — the single best dense-scored result
  doesn't clear the dense floor (`RAG_MIN_DENSE_SIMILARITY` when hybrid
  retrieval is on, `RAG_MIN_SIMILARITY` when it's off). Skipped entirely if no
  candidate has a dense score (e.g. a lexical-only hit).
- **`rerank_score_too_low`** — the top rerank score doesn't clear
  `RAG_MIN_RERANK_SCORE`, or `RAG_REQUIRE_RERANK_MATCH=true` and no candidate
  was ever reranked. Skipped if reranking didn't run.
- **`insufficient_evidence`** — fewer than the minimum number of results clear
  the dense threshold.

Any refusal here means **the generation model is never called** — no API cost,
no chance of an ungrounded answer. See `docs/tafsir-hybrid-retrieval.md` for
the full rationale behind the dense/rerank threshold split.

## Citations

Source labels (`[S1]`, `[S2]`, ...) are assigned by application code in
retrieval-rank order — the model only ever cites labels it was explicitly given,
never invents new ones. After generation, `validate_generated_answer()` checks:
every cited label is real and in-context, a successful answer has at least one
citation, a refusal carries none, labels mentioned in the answer text match
`cited_source_labels`, and duplicate citations are normalized. Any failure here
becomes a `generation_grounding_failure` refusal — the malformed answer is never
returned to the client.

## When the assistant refuses

Normalized, user-facing refusal reasons: `no_relevant_sources`,
`low_retrieval_confidence`, `insufficient_source_detail`, `conflicting_sources`,
`generation_grounding_failure`, `provider_unavailable`. The refusal message
(`"لا تتوفر في المصادر المسترجعة معلومات كافية للإجابة عن هذا السؤال بدقة."`)
only ever claims the **currently retrieved, approved sources** were
insufficient — never that no answer exists anywhere. A refusal is a normal `200`
response (`refused: true`), not a server error; a genuine provider/infrastructure
failure during generation is also mapped to a refusal
(`provider_unavailable`) rather than a raw `500`, since retrieval already
succeeded at that point and a graceful response is more useful than an opaque
error.

## API

`POST /v1/tafsir/ask` — unauthenticated (development/internal, same posture as
`/v1/tafsir/search` and `/v1/assistant/debug-retrieval`).

```json
{
  "question": "ما فضل آية الكرسي؟",
  "language": "ar",
  "top_k": 8,
  "book_ids": [49],
  "surah_number": 2,
  "ayah_from": 255,
  "ayah_to": 255
}
```

Response never includes raw embeddings, internal prompts, full model responses,
or credentials. `generation_provider`/`generation_model` are deliberately
excluded from the public response (internal diagnostics only, matching how
`/v1/assistant/ask`'s `AskResponse` doesn't expose them either) — logged
server-side instead (`src/tafsir_rag.py`'s `logger.info` calls).

## Tests

```
python -m pytest -q                                                    # everything
python -m pytest tests/test_tafsir_rag.py tests/test_tafsir_rag_hybrid_extensions.py \
    tests/test_tafsir_rag_orchestration.py tests/test_tafsir_retrieval.py \
    tests/test_tafsir_reranker.py tests/test_text_utils.py tests/test_retrieval_metrics.py \
    tests/test_tafsir_generation_stub.py tests/test_tafsir_generation_vertex.py \
    tests/test_tafsir_router.py -q                                     # no DB, no cloud
python -m pytest tests/test_tafsir_rag_integration.py \
    tests/test_tafsir_lexical_search_integration.py -q                 # needs local Postgres
```

`test_tafsir_rag_orchestration.py` exercises the **full** orchestration flow
(validate → retrieve → gate → dedup → context → label → format → generate →
validate output → validate citations) using a fake repository whose
`search_similar()`/`search_lexical()` return canned rows — no PostgreSQL
connection needed for that file either. No test anywhere calls the real Vertex
AI API.

## Current limitations

- `RAG_MIN_SIMILARITY` / `RAG_MIN_DENSE_SIMILARITY` / `RAG_MIN_RERANK_SCORE`
  and the other RAG_*/HYBRID_*/RERANK_* defaults are unevaluated starting
  points (see `docs/tafsir-hybrid-retrieval.md`'s local eval numbers for
  directional-only figures), not tuned against real answer quality.
- Conversation memory, semantic/Redis caching, streaming, and an external
  search engine (Elasticsearch/OpenSearch/Meilisearch) remain explicitly out
  of scope.
- Deduplication is conservative (exact chunk_id / exact text only) — doesn't
  catch partial sentence-level overlap from ingestion's overlap step.
- Full prompt-injection defense is **not** implemented — only basic separation
  (source text is delimited and explicitly labeled as untrusted evidence, the
  model is instructed to ignore embedded instructions). The other pipeline's
  `src/assistant/guardrails.py` (fatwa/injection/scope detection) is not wired
  into this endpoint yet.
- `VertexGenerationProvider` and `VertexReranker` are untested against a real
  endpoint — no GCP credentials in this environment; covered only by mocked
  unit tests.
- No rate limiting or Redis caching on `/v1/tafsir/ask` (deliberately, per this
  task's scope).

## Confirmed

- No AlloyDB integration.
- No Redis caching (semantic or otherwise).
- No conversation memory, no rate limiting, no authentication on this endpoint.
- No test calls the real Vertex AI API (generation or reranking).
- Successful answers always carry at least one validated, non-fabricated
  citation — an uncited "successful" answer is impossible by construction
  (`validate_generated_answer` rejects it before it reaches the client).
