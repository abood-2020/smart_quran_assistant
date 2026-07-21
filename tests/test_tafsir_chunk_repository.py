"""Integration tests for TafsirChunkRepository against the real local
PostgreSQL/pgvector instance (same pattern as tests/test_retriever.py) —
requires `docker compose up -d db` and `python -m alembic upgrade head` first.

Each test cleans up its own rows via a unique book_id (9000+ range, reserved for
tests) so runs don't collide with real ingested data or each other.
"""

import random

import pytest
from sqlalchemy import delete

from ingestion.sentence_chunker import TafsirChunk
from src.db.models import TafsirChunkRecord
from src.db.session import async_session_factory
from src.db.tafsir_chunk_repository import ChunkUpsertInput, TafsirChunkRepository

TEST_PROVIDER = "test-fake"
TEST_MODEL = "test-fake-v1"
# Must match src.db.models.EMBEDDING_DIM: the tafsir_chunks.embedding column is
# a fixed-width pgvector(768) column at the schema level (set at migration
# time, not runtime-configurable) — a different-length vector is rejected by
# Postgres itself, not just by application-level validation.
TEST_DIMENSIONS = 768


def _unique_book_id() -> int:
    return random.randint(900_000, 999_999)


def _chunk(book_id: int, chunk_index: int, text: str = "نص تجريبي للاختبار") -> TafsirChunk:
    return TafsirChunk(
        chunk_id=f"book-{book_id}_surah-2_ayah-1-1_chunk-{chunk_index}",
        book_id=book_id, book_name="كتاب اختبار", surah_number=2, surah_name="البقرة",
        ayah_from=1, ayah_to=1, chunk_index=chunk_index,
        text=text, original_text=text, token_count=5, sentence_count=1, overlap_sentence_count=0,
    )


def _upsert_input(chunk: TafsirChunk, embedding: list[float] | None = None, content_hash: str = "hash-1") -> ChunkUpsertInput:
    return ChunkUpsertInput(
        chunk=chunk,
        embedding=embedding or [0.1] * TEST_DIMENSIONS,
        content_hash=content_hash,
        chunking_method="semantic",
        embedding_provider=TEST_PROVIDER,
        embedding_model=TEST_MODEL,
        embedding_dimensions=TEST_DIMENSIONS,
    )


@pytest.fixture
async def cleanup_book_ids():
    book_ids: list[int] = []
    yield book_ids
    if book_ids:
        async with async_session_factory() as session:
            await session.execute(delete(TafsirChunkRecord).where(TafsirChunkRecord.book_id.in_(book_ids)))
            await session.commit()


@pytest.mark.asyncio
async def test_upsert_inserts_new_chunks(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    async with async_session_factory() as session:
        records = [_upsert_input(_chunk(book_id, 0)), _upsert_input(_chunk(book_id, 1))]
        stats = await repo.upsert_chunks(session, records)
        await session.commit()

    assert stats.inserted == 2
    assert stats.updated == 0
    assert stats.skipped_unchanged == 0

    async with async_session_factory() as session:
        assert await repo.count_chunks(session, book_id=book_id) == 2


@pytest.mark.asyncio
async def test_upsert_skips_unchanged_chunks(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    async with async_session_factory() as session:
        record = _upsert_input(_chunk(book_id, 0), content_hash="same-hash")
        await repo.upsert_chunks(session, [record])
        await session.commit()

    async with async_session_factory() as session:
        stats = await repo.upsert_chunks(session, [record])
        await session.commit()

    assert stats.inserted == 0
    assert stats.skipped_unchanged == 1


@pytest.mark.asyncio
async def test_upsert_updates_changed_chunks(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    async with async_session_factory() as session:
        original = _upsert_input(_chunk(book_id, 0, "النص الأصلي"), content_hash="hash-v1")
        await repo.upsert_chunks(session, [original])
        await session.commit()

    async with async_session_factory() as session:
        changed = _upsert_input(_chunk(book_id, 0, "النص المعدل بالكامل"), content_hash="hash-v2")
        stats = await repo.upsert_chunks(session, [changed])
        await session.commit()

    assert stats.updated == 1
    assert stats.inserted == 0

    async with async_session_factory() as session:
        record = await repo.get_by_chunk_id(session, changed.chunk.chunk_id, TEST_PROVIDER, TEST_MODEL, TEST_DIMENSIONS)
        assert record is not None
        assert record.text == "النص المعدل بالكامل"
        assert record.content_hash == "hash-v2"


@pytest.mark.asyncio
async def test_upsert_rejects_dimension_mismatch(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    bad_record = _upsert_input(_chunk(book_id, 0), embedding=[0.1] * (TEST_DIMENSIONS + 1))
    async with async_session_factory() as session:
        with pytest.raises(ValueError):
            await repo.upsert_chunks(session, [bad_record])


@pytest.mark.asyncio
async def test_upsert_rejects_mixed_embedding_config(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    a = _upsert_input(_chunk(book_id, 0))
    b = _upsert_input(_chunk(book_id, 1))
    b.embedding_model = "a-different-model"

    async with async_session_factory() as session:
        with pytest.raises(ValueError):
            await repo.upsert_chunks(session, [a, b])


@pytest.mark.asyncio
async def test_delete_for_source_is_scoped_and_removes_only_stale_chunks(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    async with async_session_factory() as session:
        records = [_upsert_input(_chunk(book_id, i)) for i in range(3)]
        await repo.upsert_chunks(session, records)
        await session.commit()

    # Re-chunking now only produces chunk 0 -- chunks 1 and 2 are stale.
    async with async_session_factory() as session:
        deleted = await repo.delete_for_source(
            session, book_id=book_id, surah_number=2, ayah_from=1, ayah_to=1,
            embedding_provider=TEST_PROVIDER, embedding_model=TEST_MODEL, embedding_dimensions=TEST_DIMENSIONS,
            keep_chunk_ids={_chunk(book_id, 0).chunk_id},
        )
        await session.commit()

    assert deleted == 2
    async with async_session_factory() as session:
        assert await repo.count_chunks(session, book_id=book_id) == 1


@pytest.mark.asyncio
async def test_search_similar_orders_by_cosine_distance(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    # One-hot at different positions -- orthogonal (cosine distance 1)
    # regardless of dimension count, so this still exercises "close to the
    # query" vs. "maximally far" at the real 768-dim column width.
    close_vector = [1.0] + [0.0] * (TEST_DIMENSIONS - 1)
    far_vector = [0.0, 1.0] + [0.0] * (TEST_DIMENSIONS - 2)

    async with async_session_factory() as session:
        records = [
            _upsert_input(_chunk(book_id, 0, "بعيد عن الاستعلام"), embedding=far_vector, content_hash="h0"),
            _upsert_input(_chunk(book_id, 1, "قريب من الاستعلام"), embedding=close_vector, content_hash="h1"),
        ]
        await repo.upsert_chunks(session, records)
        await session.commit()

    async with async_session_factory() as session:
        rows = await repo.search_similar(
            session, close_vector, embedding_provider=TEST_PROVIDER, embedding_model=TEST_MODEL,
            embedding_dimensions=TEST_DIMENSIONS, limit=5, book_ids=[book_id],
        )

    assert len(rows) == 2
    assert rows[0][0].text == "قريب من الاستعلام"
    assert rows[0][1] < rows[1][1]  # first row's distance is smaller


@pytest.mark.asyncio
async def test_search_similar_filters_by_book_and_surah(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    async with async_session_factory() as session:
        await repo.upsert_chunks(session, [_upsert_input(_chunk(book_id, 0))])
        await session.commit()

    async with async_session_factory() as session:
        rows = await repo.search_similar(
            session, [0.1] * TEST_DIMENSIONS, embedding_provider=TEST_PROVIDER, embedding_model=TEST_MODEL,
            embedding_dimensions=TEST_DIMENSIONS, book_ids=[book_id + 1],  # wrong book
        )
    assert rows == []


@pytest.mark.asyncio
async def test_search_similar_ayah_range_overlap(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    chunk = TafsirChunk(
        chunk_id=f"book-{book_id}_surah-2_ayah-10-20_chunk-0",
        book_id=book_id, book_name="كتاب اختبار", surah_number=2, surah_name="البقرة",
        ayah_from=10, ayah_to=20, chunk_index=0,
        text="نص", original_text="نص", token_count=1, sentence_count=1, overlap_sentence_count=0,
    )
    async with async_session_factory() as session:
        await repo.upsert_chunks(session, [_upsert_input(chunk)])
        await session.commit()

    async with async_session_factory() as session:
        overlapping = await repo.search_similar(
            session, [0.1] * TEST_DIMENSIONS, embedding_provider=TEST_PROVIDER, embedding_model=TEST_MODEL,
            embedding_dimensions=TEST_DIMENSIONS, book_ids=[book_id], ayah_from=15, ayah_to=25,
        )
        non_overlapping = await repo.search_similar(
            session, [0.1] * TEST_DIMENSIONS, embedding_provider=TEST_PROVIDER, embedding_model=TEST_MODEL,
            embedding_dimensions=TEST_DIMENSIONS, book_ids=[book_id], ayah_from=30, ayah_to=40,
        )

    assert len(overlapping) == 1
    assert non_overlapping == []


@pytest.mark.asyncio
async def test_search_similar_does_not_mix_embedding_configs(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    async with async_session_factory() as session:
        await repo.upsert_chunks(session, [_upsert_input(_chunk(book_id, 0))])
        await session.commit()

    async with async_session_factory() as session:
        rows = await repo.search_similar(
            session, [0.1] * TEST_DIMENSIONS,
            embedding_provider="a-different-provider", embedding_model=TEST_MODEL,
            embedding_dimensions=TEST_DIMENSIONS, book_ids=[book_id],
        )
    assert rows == []
