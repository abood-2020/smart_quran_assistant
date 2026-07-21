import uuid
from datetime import date, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Computed,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.base import Base

EMBEDDING_DIM = 768


class RagDocument(Base):
    __tablename__ = "rag_documents"

    id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source_book: Mapped[str] = mapped_column(Text, nullable=False)
    ref: Mapped[str] = mapped_column(Text, nullable=False)
    lang: Mapped[str] = mapped_column(Text, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    doc_metadata: Mapped[dict] = mapped_column("metadata", JSON, default=dict)

    chunks: Mapped[list["RagChunk"]] = relationship(back_populates="document", cascade="all, delete-orphan")


class RagChunk(Base):
    __tablename__ = "rag_chunks"

    id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("rag_documents.id", ondelete="CASCADE"), nullable=False
    )
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    # Precomputed normalize_arabic(chunk_text) — lets SQL-level lexical search match
    # regardless of hamza/alef/ta-marbuta spelling variants, without needing raw
    # chunk_text (which preserves original spelling) to be touched.
    normalized_text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)

    document: Mapped["RagDocument"] = relationship(back_populates="chunks")


class TafsirChunkRecord(Base):
    """Persistent storage for the sentence-first / semantic chunking pipelines
    (ingestion/sentence_chunker.py, ingestion/semantic_chunker.py) — a separate
    table from RagChunk/RagDocument above (the existing, working /v1/assistant/ask
    retrieval pipeline), which has a different shape (a combined "ref" string
    rather than typed surah_number/ayah_from/ayah_to) and is left untouched.

    Rows are keyed by (chunk_id, embedding_provider, embedding_model,
    embedding_dimensions) rather than chunk_id alone: the same logical chunk can
    legitimately be stored multiple times with different embeddings (e.g. once
    under "stub" for local dev/tests, once under "vertex" for real semantic
    search) — see docs/tafsir-vector-storage.md for why those must never be
    compared against each other in one query.
    """

    __tablename__ = "tafsir_chunks"
    __table_args__ = (
        UniqueConstraint(
            "chunk_id", "embedding_provider", "embedding_model", "embedding_dimensions",
            name="uq_tafsir_chunks_identity",
        ),
        Index("ix_tafsir_chunks_source", "book_id", "surah_number", "ayah_from", "ayah_to"),
        Index("ix_tafsir_chunks_embedding_config", "embedding_provider", "embedding_model", "embedding_dimensions"),
        Index("ix_tafsir_chunks_content_hash", "content_hash"),
        Index("ix_tafsir_chunks_search_vector", "search_vector", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)

    # Deterministic, human-readable source identity (see
    # ingestion/sentence_chunker.py::_build_chunk_id /
    # ingestion/semantic_chunker.py::_build_semantic_chunk_id) — NOT globally
    # unique on its own (see class docstring); indexed for lookups, uniqueness is
    # enforced by the composite constraint above.
    chunk_id: Mapped[str] = mapped_column(Text, nullable=False, index=True)

    book_id: Mapped[int] = mapped_column(Integer, nullable=False)
    book_name: Mapped[str] = mapped_column(Text, nullable=False)
    surah_number: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    surah_name: Mapped[str] = mapped_column(Text, nullable=False)
    ayah_from: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    ayah_to: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)

    text: Mapped[str] = mapped_column(Text, nullable=False)
    original_text: Mapped[str] = mapped_column(Text, nullable=False)

    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    sentence_count: Mapped[int] = mapped_column(Integer, nullable=False)
    overlap_sentence_count: Mapped[int] = mapped_column(Integer, nullable=False)

    # "size_based" (ingestion/sentence_chunker.py) or "semantic"
    # (ingestion/semantic_chunker.py) — which pipeline produced this chunk.
    chunking_method: Mapped[str] = mapped_column(Text, nullable=False)

    # Embedding provenance — see the class docstring on why all three are part of
    # the identity, not just embedding_model.
    embedding_provider: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_model: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    # Fixed at 768 (the project's current EMBEDDING_DIM) because pgvector column
    # dimensions are fixed at migration time, not runtime-configurable — see
    # docs/tafsir-vector-storage.md for what changing EMBEDDING_DIMENSIONS requires.
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)

    # sha256 of (cleaned chunk text + source identity fields) — lets ingestion
    # detect an unchanged chunk without re-embedding it. See
    # ingestion/tafsir_ingestion.py::compute_content_hash.
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)

    # Lexical search (src/db/tafsir_chunk_repository.py::search_lexical).
    # search_text = normalize_arabic_for_search(text) (src/text_utils.py) —
    # written by the repository at insert/update time, NOT a DB-generated column,
    # since the normalization is Python logic. search_vector IS a Postgres
    # GENERATED ALWAYS ... STORED column derived from search_text, so it's always
    # in sync automatically once search_text is written. Uses the 'simple' text
    # search configuration (tokenization only, no stemming) — Postgres has no
    # built-in Arabic stemming dictionary; see docs/tafsir-hybrid-retrieval.md.
    search_text: Mapped[str] = mapped_column(Text, nullable=False)
    search_vector: Mapped[str] = mapped_column(
        TSVECTOR, Computed("to_tsvector('simple', search_text)", persisted=True)
    )

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class UsageDailyAggregate(Base):
    """Durable, per-client-per-day usage aggregate for /v1/tafsir/* — request
    security Parts 16-18. One row per (client_key_hash, usage_date); an
    UPSERT (see src/security/usage_repository.py) increments counters
    atomically rather than one row per request, since a daily aggregate is
    all quota enforcement needs (Part 17: "avoid one database row per
    request when a daily aggregate model is sufficient").

    client_key_hash is the SAME hashed value as ClientIdentity.quota_key
    (src/security/client_identity.py) — never a raw API key or IP address.
    generation_provider/generation_model reflect only the MOST RECENT
    generation call that day (a lossy aggregate by design — this table
    tracks quota consumption, not a full per-request audit trail; see
    src/security/audit_logger.py for structured event logging instead).
    """

    __tablename__ = "usage_daily_aggregates"
    __table_args__ = (
        UniqueConstraint("client_key_hash", "usage_date", name="uq_usage_daily_aggregates_client_date"),
        Index("ix_usage_daily_aggregates_usage_date", "usage_date"),
    )

    id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)

    client_key_hash: Mapped[str] = mapped_column(Text, nullable=False)
    identity_type: Mapped[str] = mapped_column(Text, nullable=False)
    usage_date: Mapped[date] = mapped_column(Date, nullable=False)

    request_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    search_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    generation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Actual provider-reported usage where available, otherwise the
    # estimator's fallback (src/security/usage_estimator.py) — this table
    # doesn't distinguish actual vs. estimated per-row; that distinction is
    # logged (not persisted) at request time.
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    embedding_requests: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding_input_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    generation_provider: Mapped[str | None] = mapped_column(Text, nullable=True)
    generation_model: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class CatalogItem(Base):
    __tablename__ = "catalog_items"

    id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    provenance: Mapped[str | None] = mapped_column(Text, nullable=True)
    approval_state: Mapped[str] = mapped_column(Text, default="pending")
