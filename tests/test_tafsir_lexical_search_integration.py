"""Integration tests for the lexical (PostgreSQL full-text) search columns and
TafsirChunkRepository.search_lexical() against the real local
PostgreSQL/pgvector instance -- requires `docker compose up -d db` and
`python -m alembic upgrade head` first (including the
19f105b6a999_add_lexical_search_to_tafsir_chunks migration, which adds
search_text/search_vector to tafsir_chunks and backfills existing rows).

Same isolation convention as tests/test_tafsir_chunk_repository.py: each test
uses a unique book_id in the 900_000-999_999 range and cleans up its own rows.
"""

import random

import pytest
from sqlalchemy import delete, inspect, text

from ingestion.sentence_chunker import TafsirChunk
from src.db.models import TafsirChunkRecord
from src.db.session import async_session_factory
from src.db.tafsir_chunk_repository import ChunkUpsertInput, TafsirChunkRepository
from src.text_utils import normalize_arabic_for_search

TEST_PROVIDER = "test-fake"
TEST_MODEL = "test-fake-v1"
# Must match src.db.models.EMBEDDING_DIM — see the identical comment in
# tests/test_tafsir_chunk_repository.py.
TEST_DIMENSIONS = 768


def _unique_book_id() -> int:
    return random.randint(900_000, 999_999)


def _chunk(book_id: int, chunk_index: int, text_: str) -> TafsirChunk:
    return TafsirChunk(
        chunk_id=f"book-{book_id}_surah-2_ayah-1-1_chunk-{chunk_index}",
        book_id=book_id, book_name="كتاب اختبار", surah_number=2, surah_name="البقرة",
        ayah_from=1, ayah_to=1, chunk_index=chunk_index,
        text=text_, original_text=text_, token_count=5, sentence_count=1, overlap_sentence_count=0,
    )


def _upsert_input(chunk: TafsirChunk, content_hash: str) -> ChunkUpsertInput:
    return ChunkUpsertInput(
        chunk=chunk, embedding=[0.1] * TEST_DIMENSIONS, content_hash=content_hash,
        chunking_method="semantic", embedding_provider=TEST_PROVIDER, embedding_model=TEST_MODEL,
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


# --- Migration sanity (runs once, no book_id needed) -----------------------------------


@pytest.mark.asyncio
async def test_gin_index_on_search_vector_exists():
    """Guards against the migration silently not applying, or a future
    migration accidentally dropping the index the lexical retriever depends
    on for performance."""
    async with async_session_factory() as session:

        def _get_index_names(sync_session):
            connection = sync_session.connection()
            return {ix["name"] for ix in inspect(connection).get_indexes("tafsir_chunks")}

        index_names = await session.run_sync(_get_index_names)
    assert "ix_tafsir_chunks_search_vector" in index_names


@pytest.mark.asyncio
async def test_search_text_and_search_vector_columns_exist():
    async with async_session_factory() as session:

        def _get_column_names(sync_session):
            connection = sync_session.connection()
            return {c["name"] for c in inspect(connection).get_columns("tafsir_chunks")}

        column_names = await session.run_sync(_get_column_names)
    assert {"search_text", "search_vector"} <= column_names


# --- Upsert populates search_text / search_vector ---------------------------------------


@pytest.mark.asyncio
async def test_upsert_populates_normalized_search_text(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()
    raw_text = "الصَّمَد ـــ العظيم"

    async with async_session_factory() as session:
        await repo.upsert_chunks(session, [_upsert_input(_chunk(book_id, 0, raw_text), "h0")])
        await session.commit()

    async with async_session_factory() as session:
        record = await repo.get_by_chunk_id(
            session, f"book-{book_id}_surah-2_ayah-1-1_chunk-0", TEST_PROVIDER, TEST_MODEL, TEST_DIMENSIONS
        )
        assert record is not None
        assert record.search_text == normalize_arabic_for_search(raw_text)
        # original text/display columns are never overwritten by the search-time normalization
        assert record.text == raw_text


@pytest.mark.asyncio
async def test_search_vector_is_generated_from_search_text(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    async with async_session_factory() as session:
        await repo.upsert_chunks(session, [_upsert_input(_chunk(book_id, 0, "الصمد العظيم"), "h0")])
        await session.commit()

    async with async_session_factory() as session:
        result = await session.execute(
            text("SELECT search_vector IS NOT NULL FROM tafsir_chunks WHERE chunk_id = :cid"),
            {"cid": f"book-{book_id}_surah-2_ayah-1-1_chunk-0"},
        )
        assert result.scalar_one() is True


# --- search_lexical ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_lexical_finds_matching_chunk_by_keyword(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    async with async_session_factory() as session:
        await repo.upsert_chunks(session, [_upsert_input(_chunk(book_id, 0, "الصمد هو السيد الذي كمل في سؤدده"), "h0")])
        await session.commit()

    async with async_session_factory() as session:
        rows = await repo.search_lexical(
            session, normalize_arabic_for_search("الصمد"),
            embedding_provider=TEST_PROVIDER, embedding_model=TEST_MODEL, embedding_dimensions=TEST_DIMENSIONS,
            book_ids=[book_id],
        )

    assert len(rows) == 1
    record, score = rows[0]
    assert record.chunk_id == f"book-{book_id}_surah-2_ayah-1-1_chunk-0"
    assert score > 0


@pytest.mark.asyncio
async def test_search_lexical_ranks_higher_term_frequency_first(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    async with async_session_factory() as session:
        # 'simple' config does no stemming or prefix stripping (see
        # docs/tafsir-hybrid-retrieval.md) -- "للصبر" (with an attached
        # prefix) is a DIFFERENT literal token from "الصبر" and would never
        # match at all. Both texts here use "الصبر" as its own
        # whitespace-delimited token, at different frequencies, so this
        # actually tests ranking-by-term-frequency rather than accidentally
        # testing "does it match at all".
        records = [
            _upsert_input(_chunk(book_id, 0, "ذكر عابر عن الصبر هنا"), "h0"),
            _upsert_input(_chunk(book_id, 1, "الصبر الصبر الصبر هو أساس النجاح في الحياة"), "h1"),
        ]
        await repo.upsert_chunks(session, records)
        await session.commit()

    async with async_session_factory() as session:
        rows = await repo.search_lexical(
            session, normalize_arabic_for_search("الصبر"),
            embedding_provider=TEST_PROVIDER, embedding_model=TEST_MODEL, embedding_dimensions=TEST_DIMENSIONS,
            book_ids=[book_id],
        )

    assert len(rows) == 2
    assert rows[0][0].chunk_id == f"book-{book_id}_surah-2_ayah-1-1_chunk-1"
    assert rows[0][1] > rows[1][1]


@pytest.mark.asyncio
async def test_search_lexical_no_match_returns_empty(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    async with async_session_factory() as session:
        await repo.upsert_chunks(session, [_upsert_input(_chunk(book_id, 0, "الصمد العظيم"), "h0")])
        await session.commit()

    async with async_session_factory() as session:
        rows = await repo.search_lexical(
            session, normalize_arabic_for_search("الديناصورات"),
            embedding_provider=TEST_PROVIDER, embedding_model=TEST_MODEL, embedding_dimensions=TEST_DIMENSIONS,
            book_ids=[book_id],
        )
    assert rows == []


@pytest.mark.asyncio
async def test_search_lexical_filters_by_book_id(cleanup_book_ids):
    book_id = _unique_book_id()
    other_book_id = _unique_book_id()
    cleanup_book_ids.extend([book_id, other_book_id])
    repo = TafsirChunkRepository()

    async with async_session_factory() as session:
        await repo.upsert_chunks(session, [_upsert_input(_chunk(book_id, 0, "الصمد العظيم"), "h0")])
        await repo.upsert_chunks(session, [_upsert_input(_chunk(other_book_id, 0, "الصمد العظيم"), "h1")])
        await session.commit()

    async with async_session_factory() as session:
        rows = await repo.search_lexical(
            session, normalize_arabic_for_search("الصمد"),
            embedding_provider=TEST_PROVIDER, embedding_model=TEST_MODEL, embedding_dimensions=TEST_DIMENSIONS,
            book_ids=[book_id],
        )
    assert len(rows) == 1
    assert rows[0][0].book_id == book_id


@pytest.mark.asyncio
async def test_search_lexical_ayah_range_overlap(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    chunk = TafsirChunk(
        chunk_id=f"book-{book_id}_surah-2_ayah-10-20_chunk-0",
        book_id=book_id, book_name="كتاب اختبار", surah_number=2, surah_name="البقرة",
        ayah_from=10, ayah_to=20, chunk_index=0,
        text="الصمد العظيم", original_text="الصمد العظيم", token_count=2, sentence_count=1, overlap_sentence_count=0,
    )
    async with async_session_factory() as session:
        await repo.upsert_chunks(session, [_upsert_input(chunk, "h0")])
        await session.commit()

    async with async_session_factory() as session:
        overlapping = await repo.search_lexical(
            session, normalize_arabic_for_search("الصمد"),
            embedding_provider=TEST_PROVIDER, embedding_model=TEST_MODEL, embedding_dimensions=TEST_DIMENSIONS,
            book_ids=[book_id], ayah_from=15, ayah_to=25,
        )
        non_overlapping = await repo.search_lexical(
            session, normalize_arabic_for_search("الصمد"),
            embedding_provider=TEST_PROVIDER, embedding_model=TEST_MODEL, embedding_dimensions=TEST_DIMENSIONS,
            book_ids=[book_id], ayah_from=30, ayah_to=40,
        )

    assert len(overlapping) == 1
    assert non_overlapping == []


@pytest.mark.asyncio
async def test_search_lexical_does_not_mix_embedding_configs(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    async with async_session_factory() as session:
        await repo.upsert_chunks(session, [_upsert_input(_chunk(book_id, 0, "الصمد العظيم"), "h0")])
        await session.commit()

    async with async_session_factory() as session:
        rows = await repo.search_lexical(
            session, normalize_arabic_for_search("الصمد"),
            embedding_provider="a-different-provider", embedding_model=TEST_MODEL,
            embedding_dimensions=TEST_DIMENSIONS, book_ids=[book_id],
        )
    assert rows == []


@pytest.mark.asyncio
async def test_search_lexical_is_diacritic_insensitive(cleanup_book_ids):
    """Lexical matching runs against search_vector (built from the normalized
    search_text), so a query with different diacritics than the stored text
    still matches -- normalize_arabic_for_search unifies both sides."""
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    repo = TafsirChunkRepository()

    async with async_session_factory() as session:
        await repo.upsert_chunks(session, [_upsert_input(_chunk(book_id, 0, "الصَّمَدُ العظيم"), "h0")])
        await session.commit()

    async with async_session_factory() as session:
        rows = await repo.search_lexical(
            session, normalize_arabic_for_search("الصمد"),  # no diacritics in the query
            embedding_provider=TEST_PROVIDER, embedding_model=TEST_MODEL, embedding_dimensions=TEST_DIMENSIONS,
            book_ids=[book_id],
        )
    assert len(rows) == 1
