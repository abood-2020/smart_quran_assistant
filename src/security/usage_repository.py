"""Persistence for src.db.models.UsageDailyAggregate (Part 17). All writes go
through increment_usage(), a single atomic Postgres UPSERT (INSERT ... ON
CONFLICT DO UPDATE) that adds deltas to the existing row instead of a
read-modify-write — race-free under concurrent requests from the same client
without needing an application-level lock, matching this project's existing
"atomic INCR" convention (src/middleware/rate_limiter.py).

Like src/db/tafsir_chunk_repository.py::TafsirChunkRepository, this repository
never commits — the caller owns the transaction boundary (see
src/security/quota_service.py).
"""

from datetime import date

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import UsageDailyAggregate


class UsageRepository:
    async def increment_usage(
        self,
        session: AsyncSession,
        *,
        client_key_hash: str,
        identity_type: str,
        usage_date: date,
        request_delta: int = 0,
        search_delta: int = 0,
        generation_delta: int = 0,
        input_tokens_delta: int = 0,
        output_tokens_delta: int = 0,
        embedding_requests_delta: int = 0,
        embedding_input_count_delta: int = 0,
        generation_provider: str | None = None,
        generation_model: str | None = None,
    ) -> UsageDailyAggregate:
        """Deltas may be negative (e.g. QuotaService.release_failed_reservation
        correcting an over-estimated token reservation back down) — the
        underlying counters are never clamped to zero here, callers are
        responsible for only ever issuing corrections that stay consistent
        with what was actually reserved."""
        stmt = pg_insert(UsageDailyAggregate).values(
            client_key_hash=client_key_hash,
            identity_type=identity_type,
            usage_date=usage_date,
            request_count=request_delta,
            search_count=search_delta,
            generation_count=generation_delta,
            input_tokens=input_tokens_delta,
            output_tokens=output_tokens_delta,
            embedding_requests=embedding_requests_delta,
            embedding_input_count=embedding_input_count_delta,
            generation_provider=generation_provider,
            generation_model=generation_model,
        )
        update_set = {
            "request_count": UsageDailyAggregate.request_count + stmt.excluded.request_count,
            "search_count": UsageDailyAggregate.search_count + stmt.excluded.search_count,
            "generation_count": UsageDailyAggregate.generation_count + stmt.excluded.generation_count,
            "input_tokens": UsageDailyAggregate.input_tokens + stmt.excluded.input_tokens,
            "output_tokens": UsageDailyAggregate.output_tokens + stmt.excluded.output_tokens,
            "embedding_requests": UsageDailyAggregate.embedding_requests + stmt.excluded.embedding_requests,
            "embedding_input_count": UsageDailyAggregate.embedding_input_count + stmt.excluded.embedding_input_count,
        }
        if generation_provider is not None:
            update_set["generation_provider"] = stmt.excluded.generation_provider
        if generation_model is not None:
            update_set["generation_model"] = stmt.excluded.generation_model

        stmt = stmt.on_conflict_do_update(
            index_elements=["client_key_hash", "usage_date"], set_=update_set
        ).returning(UsageDailyAggregate)
        result = await session.execute(stmt)
        return result.scalar_one()

    async def get_usage(
        self, session: AsyncSession, *, client_key_hash: str, usage_date: date
    ) -> UsageDailyAggregate | None:
        stmt = select(UsageDailyAggregate).where(
            UsageDailyAggregate.client_key_hash == client_key_hash,
            UsageDailyAggregate.usage_date == usage_date,
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def list_usage_for_date(
        self, session: AsyncSession, *, usage_date: date, limit: int = 100
    ) -> list[UsageDailyAggregate]:
        """Used by scripts/show_usage.py -- a bounded local-development report,
        never an unauthenticated public endpoint (see src/tafsir_router.py's
        admin-route protection)."""
        stmt = (
            select(UsageDailyAggregate)
            .where(UsageDailyAggregate.usage_date == usage_date)
            .order_by(UsageDailyAggregate.request_count.desc())
            .limit(limit)
        )
        return list((await session.execute(stmt)).scalars().all())
