"""create tafsir chunks table

Revision ID: 7bef8433c687
Revises: 12368e25e7e8
Create Date: 2026-07-17 00:25:14.311748

"""
from typing import Sequence, Union

import pgvector.sqlalchemy
import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = '7bef8433c687'
down_revision: Union[str, Sequence[str], None] = '12368e25e7e8'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Fixed at migration time (pgvector column dimensions can't be read from a
# runtime env var) — must match src.db.models.EMBEDDING_DIM. Changing
# EMBEDDING_DIMENSIONS later requires a new migration (and re-embedding
# everything, since a column can't hold two different vector sizes at once).
EMBEDDING_DIM = 768


def upgrade() -> None:
    # Already created by 7f261fc21f0d, repeated defensively (IF NOT EXISTS) so
    # this migration doesn't implicitly depend on running after that one against
    # some future reordered/squashed history.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "tafsir_chunks",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("chunk_id", sa.Text(), nullable=False),
        sa.Column("book_id", sa.Integer(), nullable=False),
        sa.Column("book_name", sa.Text(), nullable=False),
        sa.Column("surah_number", sa.SmallInteger(), nullable=False),
        sa.Column("surah_name", sa.Text(), nullable=False),
        sa.Column("ayah_from", sa.SmallInteger(), nullable=False),
        sa.Column("ayah_to", sa.SmallInteger(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("original_text", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("sentence_count", sa.Integer(), nullable=False),
        sa.Column("overlap_sentence_count", sa.Integer(), nullable=False),
        sa.Column("chunking_method", sa.Text(), nullable=False),
        sa.Column("embedding_provider", sa.Text(), nullable=False),
        sa.Column("embedding_model", sa.Text(), nullable=False),
        sa.Column("embedding_dimensions", sa.Integer(), nullable=False),
        sa.Column("embedding", pgvector.sqlalchemy.vector.VECTOR(dim=EMBEDDING_DIM), nullable=False),
        sa.Column("content_hash", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "chunk_id", "embedding_provider", "embedding_model", "embedding_dimensions",
            name="uq_tafsir_chunks_identity",
        ),
    )

    op.create_index("ix_tafsir_chunks_chunk_id", "tafsir_chunks", ["chunk_id"])
    op.create_index(
        "ix_tafsir_chunks_source", "tafsir_chunks", ["book_id", "surah_number", "ayah_from", "ayah_to"]
    )
    op.create_index(
        "ix_tafsir_chunks_embedding_config",
        "tafsir_chunks",
        ["embedding_provider", "embedding_model", "embedding_dimensions"],
    )
    op.create_index("ix_tafsir_chunks_content_hash", "tafsir_chunks", ["content_hash"])

    # HNSW built now, while the table is empty (index build cost is effectively
    # free on zero rows) rather than deferred until after a large ingestion run.
    # Uses cosine distance ops to match search_similar()'s `<=>` query operator.
    op.execute(
        "CREATE INDEX ix_tafsir_chunks_embedding_hnsw ON tafsir_chunks "
        "USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)"
    )


def downgrade() -> None:
    op.drop_index("ix_tafsir_chunks_embedding_hnsw", table_name="tafsir_chunks")
    op.drop_index("ix_tafsir_chunks_content_hash", table_name="tafsir_chunks")
    op.drop_index("ix_tafsir_chunks_embedding_config", table_name="tafsir_chunks")
    op.drop_index("ix_tafsir_chunks_source", table_name="tafsir_chunks")
    op.drop_index("ix_tafsir_chunks_chunk_id", table_name="tafsir_chunks")
    op.drop_table("tafsir_chunks")
