"""Integration tests for the full grounded RAG pipeline against the real local
PostgreSQL/pgvector instance — requires `docker compose up -d db` and
`python -m alembic upgrade head` first (same pattern as
tests/test_tafsir_chunk_repository.py). Uses StubEmbeddingClient and
StubGenerationProvider — no Google Cloud credentials or network access needed.

Each test inserts its own chunks under a unique book_id (900,000+ range) and
cleans them up afterward, so runs never collide with real ingested data.
"""

import random

import pytest
from sqlalchemy import delete

from ingestion.sentence_chunker import TafsirDocument
from ingestion.tafsir_ingestion import ingest_tafsir_document
from src.db.models import TafsirChunkRecord
from src.db.session import async_session_factory
from src.embedding.stub import StubEmbeddingClient
from src.tafsir_generation_stub import StubGenerationProvider
from src.tafsir_rag import RAGConfig, answer_tafsir_question

EMBEDDING_MODEL = "stub"
# Must match src.db.models.EMBEDDING_DIM — the tafsir_chunks.embedding column
# is a fixed-width pgvector(768) column at the schema level.
EMBEDDING_DIMENSIONS = 768


def _unique_book_id() -> int:
    return random.randint(900_000, 999_999)


@pytest.fixture
async def cleanup_book_ids():
    book_ids: list[int] = []
    yield book_ids
    if book_ids:
        async with async_session_factory() as session:
            await session.execute(delete(TafsirChunkRecord).where(TafsirChunkRecord.book_id.in_(book_ids)))
            await session.commit()


AYAT_AL_KURSI_TEXT = (
    "آية الكرسي من أعظم آيات القرآن الكريم، وفيها بيان توحيد الله عز وجل وأسمائه وصفاته. "
    "قال تعالى الله لا إله إلا هو الحي القيوم لا تأخذه سنة ولا نوم. "
    "وقد ثبت في الحديث الصحيح أنها سيدة آي القرآن لعظم ما تضمنته من معاني التوحيد."
)

UNRELATED_TEXT = (
    "الزكاة ركن من أركان الإسلام الخمسة وهي حق معلوم في مال الأغنياء يعطى للفقراء والمساكين. "
    "تجب الزكاة على من ملك النصاب وحال عليه الحول."
)


async def _ingest(book_id: int, text: str, ayah_from: int = 255, ayah_to: int = 255) -> None:
    provider = StubEmbeddingClient(dimension=EMBEDDING_DIMENSIONS)
    document = TafsirDocument(
        book_id=book_id, book_name="تفسير ابن كثير", surah_number=2, surah_name="البقرة",
        ayah_from=ayah_from, ayah_to=ayah_to, text=text,
    )
    async with async_session_factory() as session:
        await ingest_tafsir_document(
            session, document, embedding_provider=provider, embedding_model=EMBEDDING_MODEL,
            embedding_dimensions=EMBEDDING_DIMENSIONS, chunking_method="size_based",
        )


@pytest.mark.asyncio
async def test_grounded_answer_with_real_stored_chunks(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    await _ingest(book_id, AYAT_AL_KURSI_TEXT)

    async with async_session_factory() as session:
        outcome = await answer_tafsir_question(
            session, "ما فضل آية الكرسي؟",
            embedding_provider=StubEmbeddingClient(dimension=EMBEDDING_DIMENSIONS),
            embedding_model=EMBEDDING_MODEL, embedding_dimensions=EMBEDDING_DIMENSIONS,
            generation_provider=StubGenerationProvider(),
            config=RAGConfig(min_similarity=0.05),  # stub embedding has poor score separation
            book_ids=[book_id],
        )

    assert outcome.grounded is True
    assert outcome.refused is False
    assert len(outcome.citations) >= 1
    assert outcome.citations[0].book_id == book_id


@pytest.mark.asyncio
async def test_unrelated_sources_are_excluded_by_book_filter(cleanup_book_ids):
    ayat_book = _unique_book_id()
    zakat_book = _unique_book_id()
    cleanup_book_ids.extend([ayat_book, zakat_book])
    await _ingest(ayat_book, AYAT_AL_KURSI_TEXT)
    await _ingest(zakat_book, UNRELATED_TEXT)

    async with async_session_factory() as session:
        outcome = await answer_tafsir_question(
            session, "ما فضل آية الكرسي؟",
            embedding_provider=StubEmbeddingClient(dimension=EMBEDDING_DIMENSIONS),
            embedding_model=EMBEDDING_MODEL, embedding_dimensions=EMBEDDING_DIMENSIONS,
            generation_provider=StubGenerationProvider(),
            config=RAGConfig(min_similarity=0.05),
            book_ids=[ayat_book],  # explicitly excludes the zakat book
        )

    for citation in outcome.citations:
        assert citation.book_id == ayat_book


@pytest.mark.asyncio
async def test_insufficient_evidence_produces_refusal(cleanup_book_ids):
    book_id = _unique_book_id()
    cleanup_book_ids.append(book_id)
    await _ingest(book_id, UNRELATED_TEXT)  # only zakat content stored

    async with async_session_factory() as session:
        outcome = await answer_tafsir_question(
            session, "ما هو الترانزستور في الإلكترونيات؟",  # unrelated technical question
            embedding_provider=StubEmbeddingClient(dimension=EMBEDDING_DIMENSIONS),
            embedding_model=EMBEDDING_MODEL, embedding_dimensions=EMBEDDING_DIMENSIONS,
            generation_provider=StubGenerationProvider(),
            config=RAGConfig(min_similarity=0.6),  # deliberately strict for this test
            book_ids=[book_id],
        )

    assert outcome.refused is True
    assert outcome.grounded is False
    assert outcome.citations == []
    assert outcome.refusal_reason is not None
