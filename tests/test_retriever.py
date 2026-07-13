import pytest
from sqlalchemy import select

from src.assistant.retriever import parse_ref, retrieve
from src.db.models import RagChunk, RagDocument
from src.db.session import async_session_factory


def test_parse_ref_single_ayah():
    assert parse_ref("1:6") == (1, 6, 6)


def test_parse_ref_ayah_range():
    assert parse_ref("9:118-119") == (9, 118, 119)


def test_parse_ref_invalid_raises():
    with pytest.raises(ValueError):
        parse_ref("not-a-ref")


@pytest.mark.asyncio
async def test_retrieve_exact_chunk_text_ranks_first():
    """Integration test against the real local Postgres/pgvector instance — requires
    the ingestion pipeline to have already populated rag_chunks (see ingestion/upsert.py)."""
    async with async_session_factory() as session:
        row = (
            await session.execute(
                select(RagChunk.chunk_text, RagDocument.ref)
                .join(RagDocument, RagChunk.document_id == RagDocument.id)
                .limit(1)
            )
        ).first()
        assert row is not None, "no rows in rag_chunks — run ingestion/upsert.py first"
        chunk_text, ref = row

        results = await retrieve(session, query=chunk_text, lang="ar", top_k=3)
        assert results[0].ref == ref
        assert results[0].distance < 1e-6
