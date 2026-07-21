"""Unit tests for src/security/rate_limiter.py (Parts 12-15): InMemoryRateLimiter
fully (no infra needed), and RedisRateLimiter's failure-mode behavior against
a genuinely unreachable Redis instance (proves fail_open/fail_closed without
requiring a live Redis in this environment)."""

import pytest
from redis.asyncio import Redis

from src.config import Settings
from src.security.rate_limiter import (
    InMemoryRateLimiter,
    RedisRateLimiter,
    generation_rate_limit_policy,
    request_rate_limit_policy,
)
from src.security.schemas import ClientIdentity, RateLimitPolicy


def _policy(max_requests=3, window_seconds=60, name="test"):
    return RateLimitPolicy(name=name, max_requests=max_requests, window_seconds=window_seconds)


# --- InMemoryRateLimiter -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_requests_within_limit_are_allowed():
    limiter = InMemoryRateLimiter()
    policy = _policy(max_requests=3)
    for _ in range(3):
        decision = await limiter.check(key="client-a", policy=policy)
        assert decision.allowed is True


@pytest.mark.asyncio
async def test_request_exceeding_limit_is_blocked():
    limiter = InMemoryRateLimiter()
    policy = _policy(max_requests=2)
    await limiter.check(key="client-a", policy=policy)
    await limiter.check(key="client-a", policy=policy)
    decision = await limiter.check(key="client-a", policy=policy)
    assert decision.allowed is False
    assert decision.reason == "rate_limit_exceeded"
    assert decision.remaining == 0


@pytest.mark.asyncio
async def test_separate_client_keys_have_independent_counters():
    limiter = InMemoryRateLimiter()
    policy = _policy(max_requests=1)
    await limiter.check(key="client-a", policy=policy)
    decision_a = await limiter.check(key="client-a", policy=policy)
    decision_b = await limiter.check(key="client-b", policy=policy)
    assert decision_a.allowed is False
    assert decision_b.allowed is True


@pytest.mark.asyncio
async def test_separate_policies_have_independent_counters_for_same_key():
    limiter = InMemoryRateLimiter()
    request_policy = _policy(max_requests=1, name="request")
    generation_policy = _policy(max_requests=1, name="generation")
    await limiter.check(key="client-a", policy=request_policy)
    decision_request = await limiter.check(key="client-a", policy=request_policy)
    decision_generation = await limiter.check(key="client-a", policy=generation_policy)
    assert decision_request.allowed is False
    assert decision_generation.allowed is True


@pytest.mark.asyncio
async def test_window_reset_allows_requests_again():
    """A fresh policy.window_seconds bucket is a new counter -- simulated
    here by using a 1-second window and waiting past it."""
    import asyncio

    limiter = InMemoryRateLimiter()
    policy = _policy(max_requests=1, window_seconds=1)
    d1 = await limiter.check(key="client-a", policy=policy)
    d2 = await limiter.check(key="client-a", policy=policy)
    assert d1.allowed is True
    assert d2.allowed is False
    await asyncio.sleep(1.1)
    d3 = await limiter.check(key="client-a", policy=policy)
    assert d3.allowed is True


@pytest.mark.asyncio
async def test_remaining_count_decreases_correctly():
    limiter = InMemoryRateLimiter()
    policy = _policy(max_requests=5)
    remainings = []
    for _ in range(5):
        d = await limiter.check(key="client-a", policy=policy)
        remainings.append(d.remaining)
    assert remainings == [4, 3, 2, 1, 0]


# --- RedisRateLimiter failure modes (against a genuinely unreachable Redis) ---------------


@pytest.mark.asyncio
async def test_redis_unavailable_fail_open_allows_request():
    redis = Redis.from_url(
        "redis://localhost:6399/0", decode_responses=True, socket_connect_timeout=1, socket_timeout=1
    )
    limiter = RedisRateLimiter(redis, env="test", failure_mode="fail_open")
    decision = await limiter.check(key="client-a", policy=_policy())
    assert decision.allowed is True
    assert decision.reason == "backend_unavailable_fail_open"


@pytest.mark.asyncio
async def test_redis_unavailable_fail_closed_blocks_request():
    redis = Redis.from_url(
        "redis://localhost:6399/0", decode_responses=True, socket_connect_timeout=1, socket_timeout=1
    )
    limiter = RedisRateLimiter(redis, env="test", failure_mode="fail_closed")
    decision = await limiter.check(key="client-a", policy=_policy())
    assert decision.allowed is False
    assert decision.reason == "backend_unavailable_fail_closed"


def test_redis_rate_limiter_rejects_invalid_failure_mode():
    redis = Redis.from_url("redis://localhost:6399/0", decode_responses=True)
    with pytest.raises(ValueError, match="failure_mode"):
        RedisRateLimiter(redis, env="test", failure_mode="not_a_real_mode")


# --- Key hashing: no raw client identifiers ------------------------------------------------


@pytest.mark.asyncio
async def test_rate_limit_key_used_is_never_a_raw_ip():
    """ClientIdentity.rate_limit_key is already hashed (see
    test_security_client_identity.py) -- this test documents that the
    limiter itself performs no additional raw-identifier handling, it just
    uses whatever key string it's given verbatim."""
    limiter = InMemoryRateLimiter()
    identity = ClientIdentity(
        client_id="abc123hash", identity_type="anonymous", authenticated=False,
        rate_limit_key="abc123hash", quota_key="abc123hash",
    )
    decision = await limiter.check(key=identity.rate_limit_key, policy=_policy())
    assert decision.allowed is True
    assert "203.0.113" not in identity.rate_limit_key  # never a raw-looking IP


# --- Policy selection ------------------------------------------------------------------------


def test_request_rate_limit_policy_picks_authenticated_tier():
    settings = Settings(
        rate_limit_authenticated_requests=60, rate_limit_authenticated_window_seconds=60, _env_file=None
    )
    identity = ClientIdentity(client_id="x", identity_type="api_key", authenticated=True, rate_limit_key="x", quota_key="x")
    policy = request_rate_limit_policy(identity, settings)
    assert policy.name == "authenticated"
    assert policy.max_requests == 60


def test_request_rate_limit_policy_picks_anonymous_tier():
    settings = Settings(rate_limit_anonymous_requests=10, rate_limit_anonymous_window_seconds=60, _env_file=None)
    identity = ClientIdentity(client_id="x", identity_type="anonymous", authenticated=False, rate_limit_key="x", quota_key="x")
    policy = request_rate_limit_policy(identity, settings)
    assert policy.name == "anonymous"
    assert policy.max_requests == 10


def test_generation_rate_limit_policy_is_independent_of_identity():
    settings = Settings(rate_limit_generation_requests=20, rate_limit_generation_window_seconds=60, _env_file=None)
    policy = generation_rate_limit_policy(settings)
    assert policy.name == "generation"
    assert policy.max_requests == 20
