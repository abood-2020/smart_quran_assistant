"""add normalized_text to rag_chunks

Revision ID: ab207afd6a95
Revises: 7f261fc21f0d
Create Date: 2026-07-13 00:31:24.950079

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'ab207afd6a95'
down_revision: Union[str, Sequence[str], None] = '7f261fc21f0d'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Added nullable first — existing rows get backfilled by re-running
    # ingestion/upsert.py (full delete+reinsert per book), then a follow-up
    # migration tightens this to NOT NULL. Autogenerate also proposed dropping
    # idx_chunks_embedding (a false positive — that HNSW index isn't represented
    # in the SQLAlchemy model metadata since it was created via raw SQL) — omitted.
    op.add_column('rag_chunks', sa.Column('normalized_text', sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column('rag_chunks', 'normalized_text')
