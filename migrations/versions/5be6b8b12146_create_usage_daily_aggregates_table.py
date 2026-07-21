"""create usage daily aggregates table

Revision ID: 5be6b8b12146
Revises: 19f105b6a999
Create Date: 2026-07-17 12:00:00.000000

Durable per-client-per-day usage aggregate backing src/security/quota_service.py
(request-security hardening task). One row per (client_key_hash, usage_date) --
see src.db.models.UsageDailyAggregate for the full field rationale.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = '5be6b8b12146'
down_revision: Union[str, Sequence[str], None] = '19f105b6a999'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "usage_daily_aggregates",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("client_key_hash", sa.Text(), nullable=False),
        sa.Column("identity_type", sa.Text(), nullable=False),
        sa.Column("usage_date", sa.Date(), nullable=False),
        sa.Column("request_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("search_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("generation_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("output_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("embedding_requests", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("embedding_input_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("generation_provider", sa.Text(), nullable=True),
        sa.Column("generation_model", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("client_key_hash", "usage_date", name="uq_usage_daily_aggregates_client_date"),
    )
    op.create_index("ix_usage_daily_aggregates_usage_date", "usage_daily_aggregates", ["usage_date"])


def downgrade() -> None:
    op.drop_index("ix_usage_daily_aggregates_usage_date", table_name="usage_daily_aggregates")
    op.drop_table("usage_daily_aggregates")
