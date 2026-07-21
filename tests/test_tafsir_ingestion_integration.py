"""Integration tests for ingest_tafsir_document against the real local
PostgreSQL/pgvector instance — requires `docker compose up -d db` and
`python -m alembic upgrade head` first. Uses a fake embedding provider (no real
Vertex AI call) with a unique book_id per test to avoid collisions.
"""

import random

import pytest
from sqlalchemy import delete

from ingestion.sentence_chunker import TafsirDocument
from ingestion.tafsir_ingestion import ingest_tafsir_document
from src.db.models import TafsirChunkRecord
from src.db.session import async_session_factory
from src.db.tafsir_chunk_repository import TafsirChunkRepository
from src.embedding.base import EmbeddingClient

# Must match src.db.models.EMBEDDING_DIM — the tafsir_chunks.embedding column
# is a fixed-width pgvector(768) column at the schema level, rejected by
# Postgres itself (not just application validation) for any other length.
DIMENSIONS = 768


class FakeEmbeddingProvider(EmbeddingClient):
    dimension = DIMENSIONS
    provider_name = "test-fake"
    model_name = "test-fake-v1"

    async def embed_texts(self, texts, *, task_type=None):
        return [[0.1] * self.dimension for _ in texts]


def _unique_book_id() -> int:
    return random.randint(900_000, 999_999)


def _document(book_id: int, text: str) -> TafsirDocument:
    return TafsirDocument(
        book_id=book_id, book_name="كتاب اختبار", surah_number=2, surah_name="البقرة",
        ayah_from=1, ayah_to=1, text=text,
    )


@pytest.fixture
async def cleanup_book_ids():
    book_ids: list[int] = []
    yield book_ids
    if book_ids:
        async with async_session_factory() as session:
            await session.execute(delete(TafsirChunkRecord).where(TafsirChunkRecord.book_id.in_(book_ids)))
            await session.commit()


SAMPLE_TEXT = (
    "هذه جملة أولى في النص التجريبي هنا. هذه جملة ثانية مختلفة عن الأولى هنا أيضا. "
    "وهذه جملة ثالثة تختم النص التجريبي المستخدم في هذا الاختبار المحلي."
)


@pytest.mark.asyncio
async def test_ingest_persists_chunks_with_embeddings(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    provider = FakeEmbeddingProvider()

    async with async_session_factory() as session:
        result = await ingest_tafsir_document(
            session, _document(book_id, SAMPLE_TEXT),
            embedding_provider=provider, embedding_model=provider.model_name, embedding_dimensions=DIMENSIONS,
            chunking_method="semantic",
        )

    assert result.total_generated_chunks > 0
    assert result.inserted == result.total_generated_chunks
    assert result.embedding_provider == "test-fake"


@pytest.mark.asyncio
async def test_ingest_is_idempotent(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    provider = FakeEmbeddingProvider()
    document = _document(book_id, SAMPLE_TEXT)

    async with async_session_factory() as session:
        first = await ingest_tafsir_document(
            session, document, embedding_provider=provider, embedding_model=provider.model_name,
            embedding_dimensions=DIMENSIONS,
        )

    async with async_session_factory() as session:
        second = await ingest_tafsir_document(
            session, document, embedding_provider=provider, embedding_model=provider.model_name,
            embedding_dimensions=DIMENSIONS,
        )

    assert second.inserted == 0
    assert second.skipped_unchanged == first.total_generated_chunks

    async with async_session_factory() as session:
        count = await TafsirChunkRepository().count_chunks(session, book_id=book_id)
    assert count == first.total_generated_chunks  # no duplicate rows from re-ingesting


@pytest.mark.asyncio
async def test_ingest_updates_changed_content(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    provider = FakeEmbeddingProvider()

    async with async_session_factory() as session:
        await ingest_tafsir_document(
            session, _document(book_id, SAMPLE_TEXT), embedding_provider=provider,
            embedding_model=provider.model_name, embedding_dimensions=DIMENSIONS,
        )

    changed_text = SAMPLE_TEXT + " وجملة جديدة تماما أضيفت الآن لتغيير محتوى النص الأصلي بالكامل."
    async with async_session_factory() as session:
        result = await ingest_tafsir_document(
            session, _document(book_id, changed_text), embedding_provider=provider,
            embedding_model=provider.model_name, embedding_dimensions=DIMENSIONS,
        )

    assert result.updated > 0 or result.inserted > 0  # content changed -> not a pure skip


@pytest.mark.asyncio
async def test_ingest_rejects_wrong_embedding_dimensions(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    provider = FakeEmbeddingProvider()

    async with async_session_factory() as session:
        with pytest.raises(ValueError):
            await ingest_tafsir_document(
                session, _document(book_id, SAMPLE_TEXT), embedding_provider=provider,
                embedding_model=provider.model_name, embedding_dimensions=DIMENSIONS + 1,
            )


@pytest.mark.asyncio
async def test_ingest_empty_document_deletes_previously_stored_chunks(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    provider = FakeEmbeddingProvider()

    async with async_session_factory() as session:
        first = await ingest_tafsir_document(
            session, _document(book_id, SAMPLE_TEXT), embedding_provider=provider,
            embedding_model=provider.model_name, embedding_dimensions=DIMENSIONS,
        )
    assert first.total_generated_chunks > 0

    async with async_session_factory() as session:
        result = await ingest_tafsir_document(
            session, _document(book_id, ""), embedding_provider=provider,
            embedding_model=provider.model_name, embedding_dimensions=DIMENSIONS,
        )

    assert result.total_generated_chunks == 0
    assert result.deleted_stale == first.total_generated_chunks


@pytest.mark.asyncio
async def test_ingest_deletes_stale_chunks_after_rechunk_produces_fewer(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    provider = FakeEmbeddingProvider()

    long_text = SAMPLE_TEXT * 3
    async with async_session_factory() as session:
        first = await ingest_tafsir_document(
            session, _document(book_id, long_text), embedding_provider=provider,
            embedding_model=provider.model_name, embedding_dimensions=DIMENSIONS,
            chunking_method="size_based",
        )

    async with async_session_factory() as session:
        second = await ingest_tafsir_document(
            session, _document(book_id, SAMPLE_TEXT), embedding_provider=provider,
            embedding_model=provider.model_name, embedding_dimensions=DIMENSIONS,
            chunking_method="size_based",
        )

    if second.total_generated_chunks < first.total_generated_chunks:
        assert second.deleted_stale > 0
