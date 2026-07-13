"""tighten normalized_text to not null

Revision ID: ac6add6c50c2
Revises: ab207afd6a95
Create Date: 2026-07-13 00:35:43.830849

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'ac6add6c50c2'
down_revision: Union[str, Sequence[str], None] = 'ab207afd6a95'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.alter_column('rag_chunks', 'normalized_text', nullable=False)


def downgrade() -> None:
    op.alter_column('rag_chunks', 'normalized_text', nullable=True)
