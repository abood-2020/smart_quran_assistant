from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    env: str = "development"

    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5433/quran_assistant"
    redis_url: str = "redis://localhost:6379/0"

    islamweb_api_base: str = "https://islamweb.net/mushafq-api/AppController.php"
    islamweb_api_key: str = ""

    embedding_provider: str = "stub"
    generation_provider: str = "stub"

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
