"""Ingestion orchestration: TafsirDocument -> chunks -> embeddings -> persisted
tafsir_chunks rows. Coordinates between the chunking pipelines
(ingestion/sentence_chunker.py, ingestion/semantic_chunker.py), an embedding
provider (src/embedding/), and the repository (src/db/tafsir_chunk_repository.py)
— this module itself never runs SQL directly.
"""

import dataclasses
import hashlib
import logging
from dataclasses import dataclass
from typing import Literal

from sqlalchemy.ext.asyncio import AsyncSession

from ingestion.semantic_chunker import SemanticChunkingConfig, batch_embed_texts, semantic_chunk_tafsir_document
from ingestion.sentence_chunker import ChunkingConfig, TafsirChunk, TafsirDocument, chunk_tafsir_document
from src.db.tafsir_chunk_repository import ChunkUpsertInput, TafsirChunkRepository, UpsertStats
from src.embedding.base import EmbeddingClient

logger = logging.getLogger(__name__)

ChunkingMethod = Literal["semantic", "size_based"]


class InvalidSourceDocumentError(ValueError):
    """Raised for invalid TafsirDocument metadata — caught at the ingestion
    boundary, not something that should reach the database layer."""


@dataclass
class TafsirIngestionResult:
    source_identifier: str
    total_generated_chunks: int
    inserted: int
    updated: int
    skipped_unchanged: int
    deleted_stale: int
    embedding_provider: str
    embedding_model: str
    embedding_dimensions: int


def _validate_document(document: TafsirDocument) -> None:
    if document.book_id <= 0:
        raise InvalidSourceDocumentError(f"book_id must be positive, got {document.book_id}")
    if not (1 <= document.surah_number <= 114):
        raise InvalidSourceDocumentError(f"surah_number must be between 1 and 114, got {document.surah_number}")
    if document.ayah_from <= 0:
        raise InvalidSourceDocumentError(f"ayah_from must be positive, got {document.ayah_from}")
    if document.ayah_to < document.ayah_from:
        raise InvalidSourceDocumentError(
            f"ayah_to ({document.ayah_to}) must be >= ayah_from ({document.ayah_from})"
        )


def compute_content_hash(chunk: TafsirChunk, chunking_method: str) -> str:
    """Hash of the chunk's own text plus its source identity — an unchanged
    chunk (same text, same position) hashes identically across ingestion runs,
    letting the repository skip re-embedding/re-writing it."""
    key = "|".join(
        [
            str(chunk.book_id),
            str(chunk.surah_number),
            str(chunk.ayah_from),
            str(chunk.ayah_to),
            str(chunk.chunk_index),
            chunking_method,
            chunk.text,
        ]
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _source_identifier(document: TafsirDocument) -> str:
    return f"book-{document.book_id}_surah-{document.surah_number}_ayah-{document.ayah_from}-{document.ayah_to}"


async def _build_chunks(
    document: TafsirDocument,
    embedding_provider: EmbeddingClient,
    chunking_method: ChunkingMethod,
    semantic_config: SemanticChunkingConfig | None,
    baseline_config: ChunkingConfig | None,
) -> tuple[list[TafsirChunk], list[list[float]]]:
    """Returns (chunks, chunk_embeddings) — reuses final-chunk embeddings from
    the semantic pipeline when available instead of embedding the same chunks
    twice."""
    if chunking_method == "semantic":
        config = semantic_config or SemanticChunkingConfig()
        # Ingestion always needs final-chunk embeddings to store, regardless of
        # what a caller's config says (e.g. the comparison script leaves this
        # off since it only needs sentence-level embeddings for the demo).
        config = dataclasses.replace(config, embed_final_chunks=True)
        result = await semantic_chunk_tafsir_document(document, embedding_provider, config)
        embeddings = [ec.embedding for ec in (result.embedded_chunks or [])]
        return result.chunks, embeddings

    if chunking_method == "size_based":
        config = baseline_config or ChunkingConfig()
        chunks = chunk_tafsir_document(document, config)
        embeddings = await batch_embed_texts(
            embedding_provider, [c.text for c in chunks], batch_size=32, task_type="RETRIEVAL_DOCUMENT"
        )
        return chunks, embeddings

    raise ValueError(f"unknown chunking_method: {chunking_method!r}")


async def ingest_tafsir_document(
    session: AsyncSession,
    document: TafsirDocument,
    *,
    embedding_provider: EmbeddingClient,
    embedding_model: str,
    embedding_dimensions: int,
    chunk_repository: TafsirChunkRepository | None = None,
    chunking_method: ChunkingMethod = "semantic",
    semantic_config: SemanticChunkingConfig | None = None,
    baseline_config: ChunkingConfig | None = None,
    delete_stale: bool = True,
) -> TafsirIngestionResult:
    """clean -> chunk (semantic or size-based) -> embed final chunks (reusing
    embeddings the semantic pipeline already produced, never re-embedding) ->
    validate -> upsert (insert new / update changed / skip unchanged) ->
    optionally delete chunks a previous run of THIS document produced but the
    current run no longer does. One transaction per document."""
    _validate_document(document)
    repo = chunk_repository or TafsirChunkRepository()
    provider_name = getattr(embedding_provider, "provider_name", type(embedding_provider).__name__)

    chunks, embeddings = await _build_chunks(
        document, embedding_provider, chunking_method, semantic_config, baseline_config
    )

    if len(embeddings) != len(chunks):
        raise ValueError(
            f"chunking produced {len(chunks)} chunk(s) but got {len(embeddings)} embedding(s) — "
            "refusing to persist a misaligned result"
        )

    records = [
        ChunkUpsertInput(
            chunk=chunk,
            embedding=embedding,
            content_hash=compute_content_hash(chunk, chunking_method),
            chunking_method=chunking_method,
            embedding_provider=provider_name,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]

    stats: UpsertStats = await repo.upsert_chunks(session, records)

    deleted = 0
    if delete_stale:
        deleted = await repo.delete_for_source(
            session,
            book_id=document.book_id,
            surah_number=document.surah_number,
            ayah_from=document.ayah_from,
            ayah_to=document.ayah_to,
            embedding_provider=provider_name,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
            keep_chunk_ids={c.chunk_id for c in chunks},
        )

    await session.commit()

    logger.info(
        "ingest_tafsir_document source=%s chunking_method=%s provider=%s model=%s dimensions=%d "
        "generated=%d inserted=%d updated=%d skipped=%d deleted_stale=%d",
        _source_identifier(document), chunking_method, provider_name, embedding_model, embedding_dimensions,
        len(chunks), stats.inserted, stats.updated, stats.skipped_unchanged, deleted,
    )

    return TafsirIngestionResult(
        source_identifier=_source_identifier(document),
        total_generated_chunks=len(chunks),
        inserted=stats.inserted,
        updated=stats.updated,
        skipped_unchanged=stats.skipped_unchanged,
        deleted_stale=deleted,
        embedding_provider=provider_name,
        embedding_model=embedding_model,
        embedding_dimensions=embedding_dimensions,
    )
