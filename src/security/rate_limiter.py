"""Rate limiting for /v1/tafsir/* (Parts 12-15). Deliberately separate from
src/middleware/rate_limiter.py, which remains scoped to the OTHER, existing
/v1/assistant/ask pipeline and is untouched by this task — but the Redis
*connection* (get_redis()) is reused as-is rather than opening a second pool,
since it's already a shared, general-purpose accessor (also used by
src/assistant/cache.py).

Algorithm: fixed window via Redis INCR+EXPIRE — the same proven-simplest
approach already used by src/middleware/rate_limiter.py for this repo (Part 13
explicitly allows picking "the simplest correct implementation compatible
with the repository" from {fixed window, sliding window, token bucket}). Keys
use a distinct "tsec:ratelimit:" prefix so they never collide with (or get
swept up by) the OTHER pipeline's "ratelimit:*" keys.
"""

import asyncio
import time
from typing import Protocol

from redis.asyncio import Redis

from src.config import Settings
from src.security.schemas import ClientIdentity, RateLimitDecision, RateLimitPolicy

_KEY_PREFIX = "tsec:ratelimit"


class RateLimiter(Protocol):
    async def check(self, *, key: str, policy: RateLimitPolicy) -> RateLimitDecision: ...


def _redis_key(env: str, policy: RateLimitPolicy, key: str, window_bucket: int) -> str:
    return f"{_KEY_PREFIX}:{env}:{policy.name}:{key}:{window_bucket}"


class RedisRateLimiter:
    """`key` must already be a hashed/opaque client identifier (see
    src/security/client_identity.py) — this class never hashes it itself, so
    a caller passing a raw IP or API key would leak it into Redis; that
    responsibility lives entirely with ClientIdentity."""

    def __init__(self, redis: Redis, *, env: str, failure_mode: str = "fail_open"):
        if failure_mode not in ("fail_open", "fail_closed"):
            raise ValueError(f"failure_mode must be 'fail_open' or 'fail_closed', got {failure_mode!r}")
        self._redis = redis
        self._env = env
        self._failure_mode = failure_mode

    async def check(self, *, key: str, policy: RateLimitPolicy) -> RateLimitDecision:
        now = time.time()
        window_bucket = int(now // policy.window_seconds)
        window_start = window_bucket * policy.window_seconds
        reset_after = max(1, window_start + policy.window_seconds - int(now))
        redis_key = _redis_key(self._env, policy, key, window_bucket)

        try:
            count = await self._redis.incr(redis_key)
            if count == 1:
                await self._redis.expire(redis_key, policy.window_seconds)
        except Exception:  # noqa: BLE001 — deliberately broad: any Redis failure (timeout, connection refused, ...)
            if self._failure_mode == "fail_open":
                return RateLimitDecision(
                    allowed=True, limit=policy.max_requests, remaining=policy.max_requests,
                    reset_after_seconds=policy.window_seconds, reason="backend_unavailable_fail_open",
                )
            return RateLimitDecision(
                allowed=False, limit=policy.max_requests, remaining=0,
                reset_after_seconds=policy.window_seconds, reason="backend_unavailable_fail_closed",
            )

        if count > policy.max_requests:
            return RateLimitDecision(
                allowed=False, limit=policy.max_requests, remaining=0,
                reset_after_seconds=reset_after, reason="rate_limit_exceeded",
            )
        return RateLimitDecision(
            allowed=True, limit=policy.max_requests, remaining=policy.max_requests - count,
            reset_after_seconds=reset_after,
        )


class InMemoryRateLimiter:
    """Single-process fixed-window limiter — for unit tests, local dev without
    Redis, and RATE_LIMIT_BACKEND=memory. Explicitly NOT a multi-instance
    production solution: counters live in this process's memory only and are
    lost on restart / not shared across replicas."""

    def __init__(self):
        self._buckets: dict[str, tuple[int, int]] = {}  # "policy:key" -> (window_bucket, count)
        self._lock = asyncio.Lock()

    async def check(self, *, key: str, policy: RateLimitPolicy) -> RateLimitDecision:
        now = time.time()
        window_bucket = int(now // policy.window_seconds)
        window_start = window_bucket * policy.window_seconds
        reset_after = max(1, window_start + policy.window_seconds - int(now))
        bucket_key = f"{policy.name}:{key}"

        async with self._lock:
            stored_bucket, stored_count = self._buckets.get(bucket_key, (window_bucket, 0))
            count = stored_count + 1 if stored_bucket == window_bucket else 1
            self._buckets[bucket_key] = (window_bucket, count)

        if count > policy.max_requests:
            return RateLimitDecision(
                allowed=False, limit=policy.max_requests, remaining=0,
                reset_after_seconds=reset_after, reason="rate_limit_exceeded",
            )
        return RateLimitDecision(
            allowed=True, limit=policy.max_requests, remaining=policy.max_requests - count,
            reset_after_seconds=reset_after,
        )


def request_rate_limit_policy(identity: ClientIdentity, settings: Settings) -> RateLimitPolicy:
    if identity.authenticated:
        return RateLimitPolicy(
            name="authenticated", max_requests=settings.rate_limit_authenticated_requests,
            window_seconds=settings.rate_limit_authenticated_window_seconds,
        )
    return RateLimitPolicy(
        name="anonymous", max_requests=settings.rate_limit_anonymous_requests,
        window_seconds=settings.rate_limit_anonymous_window_seconds,
    )


def generation_rate_limit_policy(settings: Settings) -> RateLimitPolicy:
    return RateLimitPolicy(
        name="generation", max_requests=settings.rate_limit_generation_requests,
        window_seconds=settings.rate_limit_generation_window_seconds,
    )


_rate_limiter_singleton: RateLimiter | None = None


def get_tafsir_rate_limiter() -> RateLimiter:
    """Cached singleton, mirroring src/tafsir_reranker.py::get_tafsir_reranker's
    factory pattern. Picks the backend from settings.rate_limit_backend --
    never silently falls back from "redis" to "memory" if Redis is
    misconfigured (that would defeat multi-instance correctness silently);
    Redis *runtime* unavailability is instead handled per-request by
    RATE_LIMIT_FAILURE_MODE, not by swapping implementations."""
    global _rate_limiter_singleton
    if _rate_limiter_singleton is not None:
        return _rate_limiter_singleton

    from src.config import get_settings
    from src.middleware.rate_limiter import get_redis

    settings = get_settings()
    if settings.rate_limit_backend == "memory":
        _rate_limiter_singleton = InMemoryRateLimiter()
    elif settings.rate_limit_backend == "redis":
        _rate_limiter_singleton = RedisRateLimiter(
            get_redis(), env=settings.env, failure_mode=settings.rate_limit_failure_mode
        )
    else:
        raise NotImplementedError(f"rate_limit_backend {settings.rate_limit_backend!r} is not implemented")
    return _rate_limiter_singleton
