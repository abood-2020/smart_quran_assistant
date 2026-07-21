"""Unit tests for src/tafsir_search.py validation and the pre-database-call
error paths. No PostgreSQL connection is needed for any test in this file —
validation happens before the repository is ever touched."""

import pytest

from src.embedding.base import EmbeddingClient
from src.tafsir_search import InvalidSearchRequestError, search_tafsir_chunks


class _FixedVectorProvider(EmbeddingClient):
    dimension = 8
    provider_name = "fake"
    model_name = "fake-v1"

    def __init__(self, vector: list[float] | None = None):
        self._vector = vector or [0.1] * 8

    async def embed_texts(self, texts, *, task_type=None):
        return [list(self._vector) for _ in texts]


@pytest.mark.asyncio
async def test_rejects_empty_query():
    with pytest.raises(InvalidSearchRequestError):
        await search_tafsir_chunks(
            None, "   ", embedding_provider=_FixedVectorProvider(), embedding_model="m", embedding_dimensions=8
        )


@pytest.mark.asyncio
async def test_rejects_query_over_max_length():
    with pytest.raises(InvalidSearchRequestError):
        await search_tafsir_chunks(
            None, "س" * 501, embedding_provider=_FixedVectorProvider(), embedding_model="m", embedding_dimensions=8
        )


@pytest.mark.asyncio
async def test_rejects_non_positive_top_k():
    with pytest.raises(InvalidSearchRequestError):
        await search_tafsir_chunks(
            None, "test", embedding_provider=_FixedVectorProvider(), embedding_model="m", embedding_dimensions=8,
            top_k=0,
        )


@pytest.mark.asyncio
async def test_rejects_top_k_over_max():
    with pytest.raises(InvalidSearchRequestError):
        await search_tafsir_chunks(
            None, "test", embedding_provider=_FixedVectorProvider(), embedding_model="m", embedding_dimensions=8,
            top_k=100, max_top_k=50,
        )


@pytest.mark.asyncio
async def test_rejects_out_of_range_min_similarity():
    with pytest.raises(InvalidSearchRequestError):
        await search_tafsir_chunks(
            None, "test", embedding_provider=_FixedVectorProvider(), embedding_model="m", embedding_dimensions=8,
            min_similarity=1.5,
        )


@pytest.mark.asyncio
async def test_rejects_out_of_range_surah_number():
    with pytest.raises(InvalidSearchRequestError):
        await search_tafsir_chunks(
            None, "test", embedding_provider=_FixedVectorProvider(), embedding_model="m", embedding_dimensions=8,
            surah_number=200,
        )


@pytest.mark.asyncio
async def test_rejects_non_positive_ayah_from():
    with pytest.raises(InvalidSearchRequestError):
        await search_tafsir_chunks(
            None, "test", embedding_provider=_FixedVectorProvider(), embedding_model="m", embedding_dimensions=8,
            ayah_from=0,
        )


@pytest.mark.asyncio
async def test_rejects_ayah_to_without_ayah_from():
    with pytest.raises(InvalidSearchRequestError):
        await search_tafsir_chunks(
            None, "test", embedding_provider=_FixedVectorProvider(), embedding_model="m", embedding_dimensions=8,
            ayah_to=10,
        )


@pytest.mark.asyncio
async def test_rejects_ayah_to_less_than_ayah_from():
    with pytest.raises(InvalidSearchRequestError):
        await search_tafsir_chunks(
            None, "test", embedding_provider=_FixedVectorProvider(), embedding_model="m", embedding_dimensions=8,
            ayah_from=10, ayah_to=5,
        )


@pytest.mark.asyncio
async def test_rejects_query_embedding_dimension_mismatch():
    # Provider returns 8-dim vectors but we claim the DB column is 16-dim —
    # must fail before ever reaching the repository/database.
    with pytest.raises(InvalidSearchRequestError):
        await search_tafsir_chunks(
            None, "test", embedding_provider=_FixedVectorProvider(), embedding_model="m", embedding_dimensions=16,
        )
