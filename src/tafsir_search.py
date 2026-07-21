"""Semantic search over the tafsir_chunks table (src/db/models.py::TafsirChunkRecord).

Separate from src/assistant/retriever.py — the existing, working hybrid
retrieval pipeline behind /v1/assistant/ask, which queries rag_chunks/rag_documents
(a different table with a different shape) and is untouched by this module.
"""

import logging
import time
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from src.db.tafsir_chunk_repository import TafsirChunkRepository
from src.embedding.base import EmbeddingClient

logger = logging.getLogger(__name__)

MAX_QUERY_LENGTH = 500


class InvalidSearchRequestError(ValueError):
    """Invalid query/filter input — callers (CLI, API route) should turn this
    into a 4xx response, not a 500."""


@dataclass
class TafsirSearchResult:
    chunk_id: str
    book_id: int
    book_name: str
    surah_number: int
    surah_name: str
    ayah_from: int
    ayah_to: int
    text: str
    original_text: str
    token_count: int
    similarity: float
    distance: float


def _validate_query(query: str) -> str:
    cleaned = query.strip()
    if not cleaned:
        raise InvalidSearchRequestError("query must not be empty")
    if len(cleaned) > MAX_QUERY_LENGTH:
        raise InvalidSearchRequestError(f"query exceeds the {MAX_QUERY_LENGTH}-character limit")
    return cleaned


def _validate_top_k(top_k: int, max_top_k: int) -> None:
    if top_k <= 0:
        raise InvalidSearchRequestError(f"top_k must be positive, got {top_k}")
    if top_k > max_top_k:
        raise InvalidSearchRequestError(f"top_k={top_k} exceeds the maximum of {max_top_k}")


def _validate_min_similarity(min_similarity: float) -> None:
    if not (-1.0 <= min_similarity <= 1.0):
        raise InvalidSearchRequestError(f"min_similarity must be within [-1, 1], got {min_similarity}")


def _validate_filters(surah_number: int | None, ayah_from: int | None, ayah_to: int | None) -> None:
    if surah_number is not None and not (1 <= surah_number <= 114):
        raise InvalidSearchRequestError(f"surah_number must be between 1 and 114, got {surah_number}")
    if ayah_from is not None and ayah_from <= 0:
        raise InvalidSearchRequestError(f"ayah_from must be positive, got {ayah_from}")
    if ayah_to is not None and ayah_from is None:
        raise InvalidSearchRequestError("ayah_from is required when ayah_to is given")
    if ayah_to is not None and ayah_from is not None and ayah_to < ayah_from:
        raise InvalidSearchRequestError(f"ayah_to ({ayah_to}) must be >= ayah_from ({ayah_from})")


async def search_tafsir_chunks(
    session: AsyncSession,
    query: str,
    *,
    embedding_provider: EmbeddingClient,
    embedding_model: str,
    embedding_dimensions: int,
    repository: TafsirChunkRepository | None = None,
    top_k: int = 5,
    max_top_k: int = 50,
    min_similarity: float | None = None,
    book_ids: list[int] | None = None,
    surah_number: int | None = None,
    ayah_from: int | None = None,
    ayah_to: int | None = None,
) -> list[TafsirSearchResult]:
    """query -> validate -> embed as ONE input (task_type=RETRIEVAL_QUERY, never
    sentence-chunked) -> pgvector cosine search inside PostgreSQL -> metadata
    filters -> optional similarity threshold -> ranked results.

    Always scoped to (embedding_provider, embedding_model, embedding_dimensions)
    — a query embedded by one provider/model is never compared against chunks
    stored under a different one, even if the vector dimensions happen to match.
    """
    cleaned_query = _validate_query(query)
    _validate_top_k(top_k, max_top_k)
    if min_similarity is not None:
        _validate_min_similarity(min_similarity)
    _validate_filters(surah_number, ayah_from, ayah_to)

    provider_name = getattr(embedding_provider, "provider_name", type(embedding_provider).__name__)
    start = time.monotonic()

    query_vectors = await embedding_provider.embed_texts([cleaned_query], task_type="RETRIEVAL_QUERY")
    query_embedding = query_vectors[0]
    if len(query_embedding) != embedding_dimensions:
        raise InvalidSearchRequestError(
            f"query embedding has {len(query_embedding)} dimensions but embedding_dimensions="
            f"{embedding_dimensions} — provider/config mismatch"
        )

    repo = repository or TafsirChunkRepository()
    rows = await repo.search_similar(
        session,
        query_embedding,
        embedding_provider=provider_name,
        embedding_model=embedding_model,
        embedding_dimensions=embedding_dimensions,
        limit=top_k,
        book_ids=book_ids,
        surah_number=surah_number,
        ayah_from=ayah_from,
        ayah_to=ayah_to,
    )

    results: list[TafsirSearchResult] = []
    for record, distance in rows:
        # Cosine distance is in [0, 2]; similarity = 1 - distance is in [-1, 1].
        # Clamp only for tiny floating-point overshoot, never to hide a real
        # out-of-range value.
        similarity = max(-1.0, min(1.0, 1.0 - distance))
        if min_similarity is not None and similarity < min_similarity:
            continue
        results.append(
            TafsirSearchResult(
                chunk_id=record.chunk_id,
                book_id=record.book_id,
                book_name=record.book_name,
                surah_number=record.surah_number,
                surah_name=record.surah_name,
                ayah_from=record.ayah_from,
                ayah_to=record.ayah_to,
                text=record.text,
                original_text=record.original_text,
                token_count=record.token_count,
                similarity=similarity,
                distance=distance,
            )
        )

    elapsed_ms = (time.monotonic() - start) * 1000
    logger.info(
        "tafsir_search provider=%s model=%s dimensions=%d top_k=%d returned=%d elapsed_ms=%.1f",
        provider_name, embedding_model, embedding_dimensions, top_k, len(results), elapsed_ms,
    )

    return results
