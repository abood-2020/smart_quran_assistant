"""Unit tests for src/security/quota_service.py (Parts 16-18) against a fake
in-memory UsageRepository -- no DB needed. The fake repository replicates the
real one's atomic "increment deltas onto the row, return the new row" contract
exactly, so these tests exercise the actual accounting policy, not a mock of
convenience."""

from dataclasses import dataclass
from datetime import date, timedelta

import pytest

from src.config import Settings
from src.security.quota_service import (
    REASON_GENERATION_QUOTA_EXCEEDED,
    REASON_INPUT_TOKEN_QUOTA_EXCEEDED,
    REASON_OUTPUT_TOKEN_QUOTA_EXCEEDED,
    REASON_REQUEST_QUOTA_EXCEEDED,
    QuotaService,
)
from src.security.schemas import ClientIdentity


@dataclass
class _Row:
    client_key_hash: str
    identity_type: str
    usage_date: date
    request_count: int = 0
    search_count: int = 0
    generation_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_requests: int = 0
    embedding_input_count: int = 0
    generation_provider: str | None = None
    generation_model: str | None = None


class FakeUsageRepository:
    def __init__(self):
        self.rows: dict[tuple[str, date], _Row] = {}
        self.calls: list[dict] = []

    async def increment_usage(self, session, *, client_key_hash, identity_type, usage_date, **deltas):
        self.calls.append(deltas)
        key = (client_key_hash, usage_date)
        row = self.rows.get(key) or _Row(client_key_hash=client_key_hash, identity_type=identity_type, usage_date=usage_date)
        row.request_count += deltas.get("request_delta", 0)
        row.search_count += deltas.get("search_delta", 0)
        row.generation_count += deltas.get("generation_delta", 0)
        row.input_tokens += deltas.get("input_tokens_delta", 0)
        row.output_tokens += deltas.get("output_tokens_delta", 0)
        row.embedding_requests += deltas.get("embedding_requests_delta", 0)
        row.embedding_input_count += deltas.get("embedding_input_count_delta", 0)
        if deltas.get("generation_provider") is not None:
            row.generation_provider = deltas["generation_provider"]
        if deltas.get("generation_model") is not None:
            row.generation_model = deltas["generation_model"]
        self.rows[key] = row
        return row

    async def get_usage(self, session, *, client_key_hash, usage_date):
        return self.rows.get((client_key_hash, usage_date))


class FakeSession:
    def __init__(self):
        self.commits = 0

    async def commit(self):
        self.commits += 1


def _identity(authenticated=False, key="client-1"):
    return ClientIdentity(
        client_id=key, identity_type="authenticated_user" if authenticated else "anonymous",
        authenticated=authenticated, rate_limit_key=key, quota_key=key,
    )


# --- request quota ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_request_quota_allows_within_limit():
    repo = FakeUsageRepository()
    service = QuotaService(repository=repo)
    settings = Settings(anonymous_daily_request_quota=3, _env_file=None)
    identity = _identity()
    session = FakeSession()

    for _ in range(3):
        decision = await service.check_request_quota(session, identity=identity, settings=settings)
        assert decision.allowed is True


@pytest.mark.asyncio
async def test_request_quota_blocks_when_exceeded():
    repo = FakeUsageRepository()
    service = QuotaService(repository=repo)
    settings = Settings(anonymous_daily_request_quota=2, _env_file=None)
    identity = _identity()
    session = FakeSession()

    await service.check_request_quota(session, identity=identity, settings=settings)
    await service.check_request_quota(session, identity=identity, settings=settings)
    decision = await service.check_request_quota(session, identity=identity, settings=settings)
    assert decision.allowed is False
    assert decision.reason == REASON_REQUEST_QUOTA_EXCEEDED


@pytest.mark.asyncio
async def test_request_quota_disabled_always_allows():
    repo = FakeUsageRepository()
    service = QuotaService(repository=repo)
    settings = Settings(usage_quotas_enabled=False, anonymous_daily_request_quota=1, _env_file=None)
    identity = _identity()
    session = FakeSession()

    await service.check_request_quota(session, identity=identity, settings=settings)
    decision = await service.check_request_quota(session, identity=identity, settings=settings)
    assert decision.allowed is True
    assert repo.rows == {}  # never even touched the repository


@pytest.mark.asyncio
async def test_authenticated_and_anonymous_quotas_are_independent():
    repo = FakeUsageRepository()
    service = QuotaService(repository=repo)
    settings = Settings(anonymous_daily_request_quota=1, authenticated_daily_request_quota=5, _env_file=None)
    session = FakeSession()

    anon = _identity(authenticated=False, key="anon-1")
    auth = _identity(authenticated=True, key="auth-1")

    await service.check_request_quota(session, identity=anon, settings=settings)
    d_anon = await service.check_request_quota(session, identity=anon, settings=settings)
    d_auth = await service.check_request_quota(session, identity=auth, settings=settings)
    assert d_anon.allowed is False
    assert d_auth.allowed is True


# --- generation quota / reservation --------------------------------------------------------


@pytest.mark.asyncio
async def test_generation_quota_reservation_within_limit():
    repo = FakeUsageRepository()
    service = QuotaService(repository=repo)
    settings = Settings(anonymous_daily_generation_quota=2, _env_file=None)
    identity = _identity()
    session = FakeSession()

    decision = await service.reserve_generation_usage(
        session, identity=identity, settings=settings, estimated_input_tokens=100, estimated_output_tokens=200
    )
    assert decision.allowed is True
    row = repo.rows[(identity.quota_key, date.today())]
    assert row.generation_count == 1
    assert row.output_tokens == 200


@pytest.mark.asyncio
async def test_generation_quota_blocks_when_exceeded():
    repo = FakeUsageRepository()
    service = QuotaService(repository=repo)
    settings = Settings(anonymous_daily_generation_quota=1, _env_file=None)
    identity = _identity()
    session = FakeSession()

    await service.reserve_generation_usage(
        session, identity=identity, settings=settings, estimated_input_tokens=10, estimated_output_tokens=10
    )
    decision = await service.reserve_generation_usage(
        session, identity=identity, settings=settings, estimated_input_tokens=10, estimated_output_tokens=10
    )
    assert decision.allowed is False
    assert decision.reason == REASON_GENERATION_QUOTA_EXCEEDED


@pytest.mark.asyncio
async def test_input_token_quota_only_enforced_for_authenticated():
    repo = FakeUsageRepository()
    service = QuotaService(repository=repo)
    settings = Settings(authenticated_daily_input_token_quota=50, anonymous_daily_generation_quota=100, _env_file=None)
    session = FakeSession()

    anon = _identity(authenticated=False, key="anon-2")
    decision = await service.reserve_generation_usage(
        session, identity=anon, settings=settings, estimated_input_tokens=1000, estimated_output_tokens=10
    )
    assert decision.allowed is True  # no anonymous input-token quota configured


@pytest.mark.asyncio
async def test_input_token_quota_blocks_authenticated_when_exceeded():
    repo = FakeUsageRepository()
    service = QuotaService(repository=repo)
    settings = Settings(authenticated_daily_input_token_quota=50, authenticated_daily_generation_quota=100, _env_file=None)
    session = FakeSession()

    auth = _identity(authenticated=True, key="auth-2")
    decision = await service.reserve_generation_usage(
        session, identity=auth, settings=settings, estimated_input_tokens=1000, estimated_output_tokens=10
    )
    assert decision.allowed is False
    assert decision.reason == REASON_INPUT_TOKEN_QUOTA_EXCEEDED


@pytest.mark.asyncio
async def test_output_token_quota_blocks_authenticated_when_exceeded():
    repo = FakeUsageRepository()
    service = QuotaService(repository=repo)
    settings = Settings(authenticated_daily_output_token_quota=50, authenticated_daily_generation_quota=100, _env_file=None)
    session = FakeSession()

    auth = _identity(authenticated=True, key="auth-3")
    decision = await service.reserve_generation_usage(
        session, identity=auth, settings=settings, estimated_input_tokens=1, estimated_output_tokens=1000
    )
    assert decision.allowed is False
    assert decision.reason == REASON_OUTPUT_TOKEN_QUOTA_EXCEEDED


@pytest.mark.asyncio
async def test_finalize_generation_usage_corrects_reservation_downward():
    repo = FakeUsageRepository()
    service = QuotaService(repository=repo)
    settings = Settings(anonymous_daily_generation_quota=10, _env_file=None)
    identity = _identity()
    session = FakeSession()

    await service.reserve_generation_usage(
        session, identity=identity, settings=settings, estimated_input_tokens=50, estimated_output_tokens=1200
    )
    await service.finalize_generation_usage(
        session, identity=identity, reserved_output_tokens=1200, actual_output_tokens=30,
        generation_provider="stub", generation_model="stub",
    )
    row = repo.rows[(identity.quota_key, date.today())]
    assert row.output_tokens == 30
    assert row.generation_provider == "stub"
    assert row.generation_model == "stub"


@pytest.mark.asyncio
async def test_finalize_generation_usage_can_correct_upward():
    repo = FakeUsageRepository()
    service = QuotaService(repository=repo)
    settings = Settings(_env_file=None)
    identity = _identity()
    session = FakeSession()

    await service.reserve_generation_usage(
        session, identity=identity, settings=settings, estimated_input_tokens=10, estimated_output_tokens=100
    )
    await service.finalize_generation_usage(
        session, identity=identity, reserved_output_tokens=100, actual_output_tokens=150,
        generation_provider="vertex", generation_model="gemini-2.5-flash",
    )
    row = repo.rows[(identity.quota_key, date.today())]
    assert row.output_tokens == 150


@pytest.mark.asyncio
async def test_release_failed_reservation_walks_back_tokens_but_keeps_generation_count():
    repo = FakeUsageRepository()
    service = QuotaService(repository=repo)
    settings = Settings(_env_file=None)
    identity = _identity()
    session = FakeSession()

    await service.reserve_generation_usage(
        session, identity=identity, settings=settings, estimated_input_tokens=50, estimated_output_tokens=1200
    )
    await service.release_failed_reservation(session, identity=identity, reserved_output_tokens=1200)
    row = repo.rows[(identity.quota_key, date.today())]
    assert row.output_tokens == 0
    assert row.generation_count == 1  # a generation request WAS sent -- still counted


@pytest.mark.asyncio
async def test_search_and_embedding_usage_are_recorded_independently_of_generation():
    repo = FakeUsageRepository()
    service = QuotaService(repository=repo)
    identity = _identity()
    session = FakeSession()

    await service.record_search_usage(session, identity=identity)
    await service.record_embedding_usage(session, identity=identity, requests=1, input_count=1)
    row = repo.rows[(identity.quota_key, date.today())]
    assert row.search_count == 1
    assert row.embedding_requests == 1
    assert row.embedding_input_count == 1
    assert row.generation_count == 0


@pytest.mark.asyncio
async def test_each_write_commits_the_session():
    repo = FakeUsageRepository()
    service = QuotaService(repository=repo)
    identity = _identity()
    session = FakeSession()

    await service.record_search_usage(session, identity=identity)
    assert session.commits == 1


# --- date boundary ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_usage_is_scoped_per_calendar_day():
    """Directly exercises the repository's per-date key scoping (rather than
    QuotaService, which always uses date.today()) to confirm yesterday's and
    today's usage never merge."""
    repo = FakeUsageRepository()
    identity = _identity()
    session = FakeSession()
    yesterday = date.today() - timedelta(days=1)

    await repo.increment_usage(
        session, client_key_hash=identity.quota_key, identity_type=identity.identity_type,
        usage_date=yesterday, request_delta=5,
    )
    await repo.increment_usage(
        session, client_key_hash=identity.quota_key, identity_type=identity.identity_type,
        usage_date=date.today(), request_delta=1,
    )
    assert repo.rows[(identity.quota_key, yesterday)].request_count == 5
    assert repo.rows[(identity.quota_key, date.today())].request_count == 1
