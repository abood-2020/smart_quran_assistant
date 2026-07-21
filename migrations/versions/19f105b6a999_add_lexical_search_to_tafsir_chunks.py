"""add lexical search to tafsir chunks

Revision ID: 19f105b6a999
Revises: 7bef8433c687
Create Date: 2026-07-17 01:27:45.015948

Adds search_text (Python-normalized text, written by the repository at
insert/update time — see src.text_utils.normalize_arabic_for_search) and
search_vector (a Postgres GENERATED ALWAYS ... STORED tsvector column derived
from search_text, always kept in sync automatically), plus a GIN index.

Uses the 'simple' text search configuration — tokenization only, no stemming.
PostgreSQL has no built-in Arabic stemming dictionary; this is a literal-token
lexical matcher (closer to a keyword search than a linguistically-aware search),
not full Arabic morphological analysis. See docs/tafsir-hybrid-retrieval.md.

The backfill below calls the exact same normalize_arabic_for_search() Python
function used at write time (not a hand-transcribed SQL equivalent), so there is
no risk of the two implementations drifting apart.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = '19f105b6a999'
down_revision: Union[str, Sequence[str], None] = '7bef8433c687'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('tafsir_chunks', sa.Column('search_text', sa.Text(), nullable=True))

    connection = op.get_bind()
    from src.text_utils import normalize_arabic_for_search  # local import: only needed for this one-time backfill

    rows = connection.execute(sa.text("SELECT id, text FROM tafsir_chunks")).fetchall()
    for row in rows:
        connection.execute(
            sa.text("UPDATE tafsir_chunks SET search_text = :search_text WHERE id = :id"),
            {"search_text": normalize_arabic_for_search(row.text), "id": row.id},
        )

    op.alter_column('tafsir_chunks', 'search_text', nullable=False)

    op.execute(
        "ALTER TABLE tafsir_chunks ADD COLUMN search_vector tsvector "
        "GENERATED ALWAYS AS (to_tsvector('simple', search_text)) STORED"
    )
    op.execute(
        "CREATE INDEX ix_tafsir_chunks_search_vector ON tafsir_chunks USING gin (search_vector)"
    )


def downgrade() -> None:
    op.drop_index('ix_tafsir_chunks_search_vector', table_name='tafsir_chunks')
    op.execute("ALTER TABLE tafsir_chunks DROP COLUMN search_vector")
    op.drop_column('tafsir_chunks', 'search_text')
