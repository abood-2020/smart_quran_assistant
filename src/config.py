from functools import lru_cache

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # env_ignore_empty=True: an empty .env value (e.g. "GENERATION_INPUT_COST_PER_MILLION=")
    # falls back to the field's own default instead of being parsed literally --
    # without this, pydantic-settings tries to parse "" as the field's type and
    # raises a ValidationError for every Optional[float] cost-tracking setting
    # left blank (the documented "leave empty when unknown" convention in
    # .env.example), which is the whole point of those fields being optional.
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )

    env: str = "development"

    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5433/quran_assistant"
    redis_url: str = "redis://localhost:6379/0"

    islamweb_api_base: str = "https://islamweb.net/mushafq-api/AppController.php"
    islamweb_api_key: str = ""

    embedding_provider: str = "stub"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    generation_provider: str = "stub"

    # Only required when embedding_provider="vertex". No API keys here — Vertex AI
    # auth is via Application Default Credentials (gcloud auth application-default
    # login, or the runtime service account in GCP), never a credential in config.
    google_cloud_project: str = ""
    google_cloud_location: str = "us-central1"

    rate_limit_per_minute: int = 10
    daily_request_limit: int = 100

    # Retrieval tuning. NOTE: these are calibrated for the current hashing-trick
    # TF-IDF stub embedding, which has poor score separation (good matches often
    # only reach similarity ~0.2-0.4). Tighten rag_min_similarity_score once a real
    # embedding model (Vertex AI or local sentence-transformers) is in use — it will
    # have much better separation and can support a stricter cutoff.
    rag_candidate_pool_size: int = 50
    # Weighted heavily toward lexical overlap over raw dense similarity: with the
    # current hashing-trick embedding, dense similarity is noisy enough that a
    # literal keyword match is a far more trustworthy signal (verified empirically —
    # see tests/test_retrieval_relevance.py). Revisit once a real embedding model
    # (Vertex AI or local sentence-transformers) replaces the stub.
    rag_lexical_boost_weight: float = 1.5
    rag_phrase_boost_weight: float = 2.0
    rag_min_similarity_score: float = 0.05
    # Calibrated empirically: a hard-negative match (query "أركان الإسلام الخمسة"
    # against a chunk about "أولي العزم الخمسة" — the five great messengers, not the
    # five pillars) scored 0.354 overlap purely from coincidental shared words.
    # Genuine matches in this corpus scored >=0.56. 0.4 separates them cleanly.
    rag_min_lexical_overlap: float = 0.4

    # tafsir_chunks vector search (src/tafsir_search.py) — separate from the
    # rag_* settings above, which tune the OTHER, existing hybrid retrieval
    # pipeline (src/assistant/retriever.py). EXPERIMENTAL defaults, not evaluated
    # against real retrieval quality yet — see docs/tafsir-vector-storage.md.
    retrieval_top_k: int = 5
    retrieval_min_similarity: float = 0.45
    retrieval_max_top_k: int = 50

    # Grounded generation (src/tafsir_generation*.py, src/tafsir_rag.py) — a
    # separate, newer grounded-answer pipeline over tafsir_chunks. Distinct from
    # generation_provider above, which is the OTHER, existing extractive-stub
    # pipeline behind /v1/assistant/ask (src/generation/, src/assistant/generator.py) —
    # that one is untouched by this task.
    tafsir_generation_provider: str = "stub"
    tafsir_generation_model: str = "gemini-2.5-flash"
    tafsir_generation_temperature: float = 0.1
    # Confirmed against a real Vertex AI endpoint: 1200 is too small once the
    # structured-JSON schema overhead (claims[], final_answer, citations) is
    # combined with how verbose classical Arabic Tafsir citations are -- the
    # response gets truncated mid-JSON, which VertexGenerationProvider then
    # (correctly) surfaces as a parse failure rather than silently returning
    # broken output. 4096 leaves real headroom; still explicitly configurable
    # per deployment.
    tafsir_generation_max_output_tokens: int = 4096
    tafsir_generation_timeout_seconds: float = 30.0

    question_min_characters: int = 3
    question_max_characters: int = 1000

    # RAG_* settings scope retrieval/context specifically for the grounded
    # generation flow — separate from retrieval_* above (src/tafsir_search.py's
    # plain search endpoint), since the generation flow wants a wider initial
    # candidate pool (rag_retrieval_top_k) than it ultimately puts in the model's
    # context (rag_context_max_chunks). EXPERIMENTAL, unevaluated against real
    # retrieval/answer quality yet.
    rag_retrieval_top_k: int = 8
    rag_context_max_chunks: int = 5
    rag_context_max_tokens: int = 6000
    rag_min_similarity: float = 0.50

    # Hybrid retrieval (src/tafsir_retrieval.py): dense (pgvector) + lexical
    # (PostgreSQL full-text) fused via Reciprocal Rank Fusion, then optionally
    # reranked. Dense-only retrieval (src/tafsir_search.py) is unaffected and
    # keeps working when this is disabled — see docs/tafsir-hybrid-retrieval.md.
    hybrid_retrieval_enabled: bool = True
    hybrid_dense_top_k: int = 20
    hybrid_lexical_top_k: int = 20
    hybrid_fused_top_k: int = 15
    hybrid_fusion_method: str = "rrf"
    hybrid_rrf_k: int = 60

    rerank_enabled: bool = True
    rerank_candidate_count: int = 12
    rerank_top_n: int = 5
    rerank_provider: str = "stub"
    rerank_model: str = ""
    rerank_min_score: float = 0.0
    rerank_timeout_seconds: float = 20.0
    # "fallback" (use fused ranking, log the failure) or "fail" (propagate the
    # error) — see src/tafsir_reranker.py.
    rerank_failure_mode: str = "fallback"

    # Final evidence gate on the (possibly reranked) candidates — separate,
    # additional thresholds from rag_min_similarity above, which the gate still
    # uses as its dense-only floor when hybrid/rerank is disabled.
    rag_min_dense_similarity: float = 0.45
    rag_min_rerank_score: float = 0.50
    rag_require_rerank_match: bool = False

    context_enable_source_diversity: bool = True
    context_max_chunks_per_book: int = 3

    # --- API security (src/security/, docs/tafsir-security.md) -----------------
    # Disabled by default in local development, matching this project's existing
    # convention of every other provider defaulting to "stub"/off until
    # explicitly configured. API_KEYS is a comma-separated list of "id:secret"
    # pairs (see src/security/api_keys.py) — never a raw secret with no
    # identifier, so a compromised key can be revoked/rotated by ID without
    # guessing which one it was from a log.
    api_auth_enabled: bool = False
    api_keys: str = ""

    request_max_body_bytes: int = 32_768
    request_max_book_ids: int = 12
    request_max_top_k: int = 20

    # Comma-separated origins. Empty/unset means "no cross-origin browser access"
    # (FastAPI's CORSMiddleware is simply not added) rather than defaulting to
    # permissive — see src/main.py.
    cors_allowed_origins: str = "http://localhost:3000"
    cors_allow_credentials: bool = False

    # --- Prompt injection protection (src/security/injection_detector.py) ------
    # A deterministic regex/heuristic detector, not an ML/LLM classifier — see
    # that module's docstring for what it can and can't catch.
    prompt_injection_detection_enabled: bool = True
    prompt_injection_block_severity: str = "high"
    prompt_injection_sanitize_medium: bool = True

    # --- Rate limiting for /v1/tafsir/* (src/security/rate_limiter.py) ---------
    # Deliberately separate from rate_limit_per_minute / daily_request_limit
    # above, which remain scoped to the OTHER, existing /v1/assistant/ask
    # pipeline (src/middleware/rate_limiter.py) — untouched by this task.
    rate_limit_enabled: bool = True
    rate_limit_backend: str = "redis"
    # "fail_open" (allow the request through and log) or "fail_closed" (reject
    # with 503) when the Redis backend is unreachable. fail_open favors local
    # dev convenience; fail_closed is safer for a public generation endpoint —
    # see docs/tafsir-security.md for the tradeoff.
    rate_limit_failure_mode: str = "fail_open"

    rate_limit_anonymous_requests: int = 10
    rate_limit_anonymous_window_seconds: int = 60

    rate_limit_authenticated_requests: int = 60
    rate_limit_authenticated_window_seconds: int = 60

    rate_limit_generation_requests: int = 20
    rate_limit_generation_window_seconds: int = 60

    # --- Usage quotas (src/security/quota_service.py) --------------------------
    # Cumulative daily usage, separate from the short-term burst limits above.
    usage_quotas_enabled: bool = True

    anonymous_daily_request_quota: int = 100
    anonymous_daily_generation_quota: int = 30

    authenticated_daily_request_quota: int = 1000
    authenticated_daily_generation_quota: int = 300

    authenticated_daily_input_token_quota: int = 500_000
    authenticated_daily_output_token_quota: int = 150_000

    # --- Usage cost estimation (src/security/usage_estimator.py) ---------------
    # Prices are None (unset) by default rather than 0.0 — 0.0 would silently
    # compute a real-looking $0 cost instead of signaling "not configured".
    # Manually maintained, never fetched at runtime — see docs/tafsir-security.md.
    usage_cost_tracking_enabled: bool = False
    embedding_input_cost_per_million: float | None = None
    generation_input_cost_per_million: float | None = None
    generation_output_cost_per_million: float | None = None

    # --- Quran page images (src/quran_pages.py, src/quran_pages_router.py) -----
    # Pre-generated page images served through Google Cloud CDN — the backend
    # only ever returns the URL, never the image bytes. Empty by default
    # (feature unconfigured; both endpoints return HTTP 500 until set),
    # matching this file's existing convention for every other
    # optionally-configured provider (e.g. google_cloud_project above) rather
    # than failing Settings() construction outright for every deployment that
    # doesn't need this feature yet.
    quran_pages_cdn_base_url: str = ""
    quran_total_pages: int = 604

    @field_validator("quran_pages_cdn_base_url")
    @classmethod
    def _normalize_quran_pages_cdn_base_url(cls, value: str) -> str:
        """Strips any trailing slash so build_page_image_url's single '/'
        join never produces 'https://cdn.example.com/pages//page-001.webp'."""
        return value.rstrip("/")

    @field_validator("quran_total_pages")
    @classmethod
    def _positive_quran_total_pages(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("quran_total_pages must be positive")
        return value

    @model_validator(mode="after")
    def _quran_pages_cdn_https_in_production(self) -> "Settings":
        if (
            self.env == "production"
            and self.quran_pages_cdn_base_url
            and not self.quran_pages_cdn_base_url.startswith("https://")
        ):
            raise ValueError("quran_pages_cdn_base_url must use HTTPS when env='production'")
        return self

    @field_validator("request_max_body_bytes", "request_max_book_ids", "request_max_top_k")
    @classmethod
    def _positive_request_limits(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("request limit settings must be positive")
        return value

    @field_validator(
        "rate_limit_anonymous_requests", "rate_limit_anonymous_window_seconds",
        "rate_limit_authenticated_requests", "rate_limit_authenticated_window_seconds",
        "rate_limit_generation_requests", "rate_limit_generation_window_seconds",
    )
    @classmethod
    def _positive_rate_limit_settings(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("rate-limit settings must be positive")
        return value

    @field_validator(
        "anonymous_daily_request_quota", "anonymous_daily_generation_quota",
        "authenticated_daily_request_quota", "authenticated_daily_generation_quota",
        "authenticated_daily_input_token_quota", "authenticated_daily_output_token_quota",
    )
    @classmethod
    def _positive_quota_settings(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("usage-quota settings must be positive")
        return value

    @field_validator("rate_limit_backend")
    @classmethod
    def _valid_rate_limit_backend(cls, value: str) -> str:
        if value not in ("redis", "memory"):
            raise ValueError(f"rate_limit_backend must be 'redis' or 'memory', got {value!r}")
        return value

    @field_validator("rate_limit_failure_mode")
    @classmethod
    def _valid_rate_limit_failure_mode(cls, value: str) -> str:
        if value not in ("fail_open", "fail_closed"):
            raise ValueError(f"rate_limit_failure_mode must be 'fail_open' or 'fail_closed', got {value!r}")
        return value

    @field_validator("prompt_injection_block_severity")
    @classmethod
    def _valid_injection_block_severity(cls, value: str) -> str:
        if value not in ("none", "low", "medium", "high", "critical"):
            raise ValueError(f"prompt_injection_block_severity must be a valid severity level, got {value!r}")
        return value

    @field_validator(
        "hybrid_dense_top_k", "hybrid_lexical_top_k", "hybrid_fused_top_k",
        "rerank_candidate_count", "rerank_top_n",
    )
    @classmethod
    def _positive_and_bounded(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("top-k/candidate-count settings must be positive")
        if value > 200:
            raise ValueError("top-k/candidate-count settings must not exceed 200 (safety ceiling)")
        return value

    @field_validator("hybrid_rrf_k")
    @classmethod
    def _positive_rrf_k(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("hybrid_rrf_k must be positive")
        return value

    @field_validator("rerank_timeout_seconds")
    @classmethod
    def _positive_timeout(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("rerank_timeout_seconds must be positive")
        return value

    @model_validator(mode="after")
    def _rerank_top_n_within_candidate_count(self) -> "Settings":
        if self.rerank_top_n > self.rerank_candidate_count:
            raise ValueError(
                f"rerank_top_n ({self.rerank_top_n}) must not exceed "
                f"rerank_candidate_count ({self.rerank_candidate_count})"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
