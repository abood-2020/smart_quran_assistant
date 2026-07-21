"""Repository layer for TafsirChunkRecord — the only place that runs SQL against
the tafsir_chunks table. Chunking (ingestion/sentence_chunker.py,
ingestion/semantic_chunker.py) and embedding (src/embedding/) modules never touch
the database directly; ingestion/tafsir_ingestion.py coordinates between them and
this repository.
"""

from dataclasses import dataclass

from sqlalchemy import Row, delete, func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ingestion.sentence_chunker import TafsirChunk
from src.db.models import TafsirChunkRecord
from src.text_utils import normalize_arabic_for_search


@dataclass
class ChunkUpsertInput:
    """What the ingestion service hands the repository per chunk: the chunk
    record itself plus everything about how it was produced/embedded."""

    chunk: TafsirChunk
    embedding: list[float]
    content_hash: str
    chunking_method: str
    embedding_provider: str
    embedding_model: str
    embedding_dimensions: int


@dataclass
class UpsertStats:
    inserted: int = 0
    updated: int = 0
    skipped_unchanged: int = 0
    deleted_stale: int = 0


class TafsirChunkRepository:
    """Async repository for TafsirChunkRecord. All methods take an AsyncSession
    explicitly (no session management here) — the caller (ingestion service, API
    route, or a test) owns the transaction boundary."""

    async def get_by_chunk_id(
        self,
        session: AsyncSession,
        chunk_id: str,
        embedding_provider: str,
        embedding_model: str,
        embedding_dimensions: int,
    ) -> TafsirChunkRecord | None:
        stmt = select(TafsirChunkRecord).where(
            TafsirChunkRecord.chunk_id == chunk_id,
            TafsirChunkRecord.embedding_provider == embedding_provider,
            TafsirChunkRecord.embedding_model == embedding_model,
            TafsirChunkRecord.embedding_dimensions == embedding_dimensions,
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def count_chunks(
        self,
        session: AsyncSession,
        *,
        book_id: int | None = None,
        embedding_provider: str | None = None,
    ) -> int:
        stmt = select(TafsirChunkRecord.id)
        if book_id is not None:
            stmt = stmt.where(TafsirChunkRecord.book_id == book_id)
        if embedding_provider is not None:
            stmt = stmt.where(TafsirChunkRecord.embedding_provider == embedding_provider)
        rows = (await session.execute(stmt)).all()
        return len(rows)

    async def upsert_chunks(
        self, session: AsyncSession, records: list[ChunkUpsertInput]
    ) -> UpsertStats:
        """Batched insert/update/skip — never one row at a time. Requires every
        record to share the same embedding_provider/model/dimensions (true for
        any single ingestion run; mixing them here would defeat the point of the
        identity check below)."""
        stats = UpsertStats()
        if not records:
            return stats

        provider = records[0].embedding_provider
        model = records[0].embedding_model
        dimensions = records[0].embedding_dimensions
        for r in records:
            if (r.embedding_provider, r.embedding_model, r.embedding_dimensions) != (provider, model, dimensions):
                raise ValueError(
                    "upsert_chunks received records with mixed embedding_provider/model/dimensions — "
                    "call it once per embedding configuration"
                )
            if len(r.embedding) != dimensions:
                raise ValueError(
                    f"chunk {r.chunk.chunk_id!r} has a {len(r.embedding)}-dim embedding but "
                    f"embedding_dimensions={dimensions} — refusing to store a mismatched vector"
                )

        chunk_ids = [r.chunk.chunk_id for r in records]
        existing_rows = (
            await session.execute(
                select(TafsirChunkRecord).where(
                    TafsirChunkRecord.chunk_id.in_(chunk_ids),
                    TafsirChunkRecord.embedding_provider == provider,
                    TafsirChunkRecord.embedding_model == model,
                    TafsirChunkRecord.embedding_dimensions == dimensions,
                )
            )
        ).scalars().all()
        existing_by_chunk_id = {row.chunk_id: row for row in existing_rows}

        to_insert: list[dict] = []
        to_update: list[dict] = []
        for r in records:
            existing = existing_by_chunk_id.get(r.chunk.chunk_id)
            if existing is None:
                to_insert.append(_record_to_row_dict(r))
            elif existing.content_hash != r.content_hash:
                row_dict = _record_to_row_dict(r)
                row_dict["id"] = existing.id
                to_update.append(row_dict)
            else:
                stats.skipped_unchanged += 1

        if to_insert:
            # Plain insert, not ON CONFLICT: the existing-row lookup above already
            # excludes anything that would collide. Fine for the expected
            # single-writer local ingestion CLI this task targets; a concurrent
            # writer racing on the same chunk_id could still raise IntegrityError.
            await session.execute(insert(TafsirChunkRecord), to_insert)
            stats.inserted = len(to_insert)

        if to_update:
            await session.execute(update(TafsirChunkRecord), to_update)
            stats.updated = len(to_update)

        return stats

    async def delete_for_source(
        self,
        session: AsyncSession,
        *,
        book_id: int,
        surah_number: int,
        ayah_from: int,
        ayah_to: int,
        embedding_provider: str,
        embedding_model: str,
        embedding_dimensions: int,
        keep_chunk_ids: set[str],
    ) -> int:
        """Deletes chunks previously stored for this exact source document +
        embedding configuration that are NOT in keep_chunk_ids (i.e. chunks a
        prior chunking run produced but the current run no longer does — a
        smaller/differently-worded re-chunk). Scoped tightly to one document; call
        inside the same transaction as the corresponding upsert_chunks call."""
        stmt = delete(TafsirChunkRecord).where(
            TafsirChunkRecord.book_id == book_id,
            TafsirChunkRecord.surah_number == surah_number,
            TafsirChunkRecord.ayah_from == ayah_from,
            TafsirChunkRecord.ayah_to == ayah_to,
            TafsirChunkRecord.embedding_provider == embedding_provider,
            TafsirChunkRecord.embedding_model == embedding_model,
            TafsirChunkRecord.embedding_dimensions == embedding_dimensions,
        )
        if keep_chunk_ids:
            stmt = stmt.where(TafsirChunkRecord.chunk_id.notin_(keep_chunk_ids))
        result = await session.execute(stmt)
        return result.rowcount or 0

    async def search_similar(
        self,
        session: AsyncSession,
        query_embedding: list[float],
        *,
        embedding_provider: str,
        embedding_model: str,
        embedding_dimensions: int,
        limit: int = 5,
        book_ids: list[int] | None = None,
        surah_number: int | None = None,
        ayah_from: int | None = None,
        ayah_to: int | None = None,
    ) -> list[Row]:
        """Cosine-distance similarity search inside PostgreSQL (pgvector) — never
        loads the whole table into Python. Always scoped to one embedding
        configuration (provider+model+dimensions): vectors from a different
        model/provider are never compared, even if dimensions happen to match.

        Returns raw (TafsirChunkRecord, distance) rows — src/tafsir_search.py
        turns these into the public TafsirSearchResult shape."""
        if len(query_embedding) != embedding_dimensions:
            raise ValueError(
                f"query embedding has {len(query_embedding)} dimensions but "
                f"embedding_dimensions={embedding_dimensions} — refusing to search with a mismatched vector"
            )

        distance = TafsirChunkRecord.embedding.cosine_distance(query_embedding)
        stmt = (
            select(TafsirChunkRecord, distance.label("distance"))
            .where(
                TafsirChunkRecord.embedding_provider == embedding_provider,
                TafsirChunkRecord.embedding_model == embedding_model,
                TafsirChunkRecord.embedding_dimensions == embedding_dimensions,
            )
            .order_by(distance)
            .limit(limit)
        )
        if book_ids:
            stmt = stmt.where(TafsirChunkRecord.book_id.in_(book_ids))
        if surah_number is not None:
            stmt = stmt.where(TafsirChunkRecord.surah_number == surah_number)
        if ayah_from is not None and ayah_to is not None:
            # Overlap test: a stored chunk's [ayah_from, ayah_to] range overlaps
            # the requested [ayah_from, ayah_to] range.
            stmt = stmt.where(
                TafsirChunkRecord.ayah_from <= ayah_to,
                TafsirChunkRecord.ayah_to >= ayah_from,
            )

        return (await session.execute(stmt)).all()

    async def search_lexical(
        self,
        session: AsyncSession,
        normalized_query: str,
        *,
        embedding_provider: str,
        embedding_model: str,
        embedding_dimensions: int,
        limit: int = 20,
        book_ids: list[int] | None = None,
        surah_number: int | None = None,
        ayah_from: int | None = None,
        ayah_to: int | None = None,
    ) -> list[Row]:
        """PostgreSQL full-text search (GIN-indexed tsvector, 'simple'
        configuration — tokenization only, no Arabic stemming) inside the
        database, never in Python. `normalized_query` must already be run through
        src.text_utils.normalize_arabic_for_search — this method does not
        normalize it itself, so callers control that step explicitly (matching
        search_similar(), which likewise expects an already-embedded vector).

        plainto_tsquery() is used rather than to_tsquery() specifically because it
        treats the input as plain terms (ANDed together) rather than a query
        *language* with special operators (&, |, !, <->) — the query text is
        passed as a bound parameter either way (no string concatenation, so no
        SQL-injection surface), but plainto_tsquery additionally means a query
        containing characters that would otherwise be tsquery syntax can't change
        the search semantics unexpectedly.

        Scoped to one embedding configuration purely for consistency with
        search_similar() and the rest of the hybrid pipeline (a chunk's text
        content is identical across embedding-config copies of the same
        chunk_id, but this avoids ever returning duplicate rows for what the
        hybrid fusion step will treat as "the same candidate") — not because
        lexical matching itself depends on embeddings.
        """
        tsquery = func.plainto_tsquery("simple", normalized_query)
        rank = func.ts_rank_cd(TafsirChunkRecord.search_vector, tsquery)
        stmt = (
            select(TafsirChunkRecord, rank.label("lexical_score"))
            .where(
                TafsirChunkRecord.embedding_provider == embedding_provider,
                TafsirChunkRecord.embedding_model == embedding_model,
                TafsirChunkRecord.embedding_dimensions == embedding_dimensions,
                TafsirChunkRecord.search_vector.op("@@")(tsquery),
            )
            .order_by(rank.desc())
            .limit(limit)
        )
        if book_ids:
            stmt = stmt.where(TafsirChunkRecord.book_id.in_(book_ids))
        if surah_number is not None:
            stmt = stmt.where(TafsirChunkRecord.surah_number == surah_number)
        if ayah_from is not None and ayah_to is not None:
            stmt = stmt.where(
                TafsirChunkRecord.ayah_from <= ayah_to,
                TafsirChunkRecord.ayah_to >= ayah_from,
            )

        return (await session.execute(stmt)).all()


def _record_to_row_dict(r: ChunkUpsertInput) -> dict:
    return {
        "chunk_id": r.chunk.chunk_id,
        "book_id": r.chunk.book_id,
        "book_name": r.chunk.book_name,
        "surah_number": r.chunk.surah_number,
        "surah_name": r.chunk.surah_name,
        "ayah_from": r.chunk.ayah_from,
        "ayah_to": r.chunk.ayah_to,
        "chunk_index": r.chunk.chunk_index,
        "text": r.chunk.text,
        "original_text": r.chunk.original_text,
        "token_count": r.chunk.token_count,
        "sentence_count": r.chunk.sentence_count,
        "overlap_sentence_count": r.chunk.overlap_sentence_count,
        "chunking_method": r.chunking_method,
        "embedding_provider": r.embedding_provider,
        "embedding_model": r.embedding_model,
        "embedding_dimensions": r.embedding_dimensions,
        "embedding": r.embedding,
        "content_hash": r.content_hash,
        "search_text": normalize_arabic_for_search(r.chunk.text),
    }
