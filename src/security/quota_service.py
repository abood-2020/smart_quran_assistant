"""Daily usage-quota enforcement (Part 16-18), separate from the short-term
burst limits in src/security/rate_limiter.py. Each method commits its own
increment immediately (unlike src/db/tafsir_chunk_repository.py's
read-only-flow convention of leaving commits to the caller) — usage counters
must be durable and visible to the next concurrent request right away, since
concurrent INSERT...ON CONFLICT DO UPDATE statements against the same row
block each other at the row-lock level until the holder commits.

Accounting policy (Part 18, followed exactly):
  - Every accepted API request counts as a request (check_request_quota
    increments unconditionally, then compares -- the same atomic
    increment-then-compare pattern as the existing Redis rate limiter).
  - Actual embedding usage counts when an embedding call occurs
    (record_embedding_usage, called by the caller only after the call
    happened).
  - Generation count counts when a generation request is SENT, not when it
    returns (reserve_generation_usage increments generation_count before the
    provider call).
  - Token usage is reserved (estimated) before the generation call so
    concurrent requests can't collectively exceed the daily token quota
    between check and commit, then corrected to the actual amount afterward
    (finalize_generation_usage) or walked back entirely on provider failure
    (release_failed_reservation) -- never permanently charging the full
    estimated output for a call that produced little or nothing.
"""

from dataclasses import dataclass
from datetime import date

from sqlalchemy.ext.asyncio import AsyncSession

from src.config import Settings
from src.security.schemas import ClientIdentity
from src.security.usage_repository import UsageRepository

REASON_REQUEST_QUOTA_EXCEEDED = "request_quota_exceeded"
REASON_GENERATION_QUOTA_EXCEEDED = "generation_quota_exceeded"
REASON_INPUT_TOKEN_QUOTA_EXCEEDED = "input_token_quota_exceeded"
REASON_OUTPUT_TOKEN_QUOTA_EXCEEDED = "output_token_quota_exceeded"


@dataclass(frozen=True)
class QuotaDecision:
    allowed: bool
    reason: str | None = None


class QuotaService:
    def __init__(self, repository: UsageRepository | None = None):
        self._repository = repository or UsageRepository()

    async def check_request_quota(
        self, session: AsyncSession, *, identity: ClientIdentity, settings: Settings
    ) -> QuotaDecision:
        if not settings.usage_quotas_enabled:
            return QuotaDecision(allowed=True)

        quota = (
            settings.authenticated_daily_request_quota
            if identity.authenticated
            else settings.anonymous_daily_request_quota
        )
        row = await self._repository.increment_usage(
            session, client_key_hash=identity.quota_key, identity_type=identity.identity_type,
            usage_date=date.today(), request_delta=1,
        )
        await session.commit()
        if row.request_count > quota:
            return QuotaDecision(allowed=False, reason=REASON_REQUEST_QUOTA_EXCEEDED)
        return QuotaDecision(allowed=True)

    async def reserve_generation_usage(
        self,
        session: AsyncSession,
        *,
        identity: ClientIdentity,
        settings: Settings,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
    ) -> QuotaDecision:
        """Increments generation_count and reserves estimated_input_tokens +
        estimated_output_tokens BEFORE the generation provider is called. The
        caller must remember estimated_output_tokens to later pass to
        finalize_generation_usage()/release_failed_reservation()."""
        if not settings.usage_quotas_enabled:
            return QuotaDecision(allowed=True)

        generation_quota = (
            settings.authenticated_daily_generation_quota
            if identity.authenticated
            else settings.anonymous_daily_generation_quota
        )
        # Only authenticated identities have configured token quotas (no
        # ANONYMOUS_DAILY_*_TOKEN_QUOTA setting exists) -- unset means
        # "not enforced for this identity tier", not "unlimited by mistake".
        input_quota = settings.authenticated_daily_input_token_quota if identity.authenticated else None
        output_quota = settings.authenticated_daily_output_token_quota if identity.authenticated else None

        row = await self._repository.increment_usage(
            session, client_key_hash=identity.quota_key, identity_type=identity.identity_type,
            usage_date=date.today(), generation_delta=1,
            input_tokens_delta=estimated_input_tokens, output_tokens_delta=estimated_output_tokens,
        )
        await session.commit()

        if row.generation_count > generation_quota:
            return QuotaDecision(allowed=False, reason=REASON_GENERATION_QUOTA_EXCEEDED)
        if input_quota is not None and row.input_tokens > input_quota:
            return QuotaDecision(allowed=False, reason=REASON_INPUT_TOKEN_QUOTA_EXCEEDED)
        if output_quota is not None and row.output_tokens > output_quota:
            return QuotaDecision(allowed=False, reason=REASON_OUTPUT_TOKEN_QUOTA_EXCEEDED)
        return QuotaDecision(allowed=True)

    async def finalize_generation_usage(
        self,
        session: AsyncSession,
        *,
        identity: ClientIdentity,
        reserved_output_tokens: int,
        actual_output_tokens: int,
        generation_provider: str,
        generation_model: str,
    ) -> None:
        """Corrects the earlier reservation to the real output size (delta
        may be positive or negative)."""
        delta = actual_output_tokens - reserved_output_tokens
        await self._repository.increment_usage(
            session, client_key_hash=identity.quota_key, identity_type=identity.identity_type,
            usage_date=date.today(), output_tokens_delta=delta,
            generation_provider=generation_provider, generation_model=generation_model,
        )
        await session.commit()

    async def release_failed_reservation(
        self, session: AsyncSession, *, identity: ClientIdentity, reserved_output_tokens: int
    ) -> None:
        """Walks the token reservation back to zero after a provider failure
        -- generation_count is deliberately NOT decremented (a generation
        request was genuinely sent, per the accounting policy above)."""
        await self._repository.increment_usage(
            session, client_key_hash=identity.quota_key, identity_type=identity.identity_type,
            usage_date=date.today(), output_tokens_delta=-reserved_output_tokens,
        )
        await session.commit()

    async def record_search_usage(self, session: AsyncSession, *, identity: ClientIdentity) -> None:
        await self._repository.increment_usage(
            session, client_key_hash=identity.quota_key, identity_type=identity.identity_type,
            usage_date=date.today(), search_delta=1,
        )
        await session.commit()

    async def record_embedding_usage(
        self, session: AsyncSession, *, identity: ClientIdentity, requests: int, input_count: int
    ) -> None:
        await self._repository.increment_usage(
            session, client_key_hash=identity.quota_key, identity_type=identity.identity_type,
            usage_date=date.today(), embedding_requests_delta=requests, embedding_input_count_delta=input_count,
        )
        await session.commit()
