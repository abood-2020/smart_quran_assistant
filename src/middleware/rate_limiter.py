import time

from fastapi import HTTPException, Request
from redis.asyncio import Redis

from src.config import get_settings

_redis_client: Redis | None = None


def get_redis() -> Redis:
    global _redis_client
    if _redis_client is None:
        _redis_client = Redis.from_url(get_settings().redis_url, decode_responses=True)
    return _redis_client


def get_client_id(request: Request) -> str:
    # TODO: swap to the Firebase App Check device ID once auth (step 15) is wired in.
    # IP is a reasonable stand-in for local dev/testing but is not a stable per-device
    # identity in production (NATs, shared IPs, IP rotation).
    return request.client.host if request.client else "unknown"


async def enforce_rate_limit(request: Request) -> None:
    settings = get_settings()
    redis = get_redis()
    client_id = get_client_id(request)

    minute_key = f"ratelimit:minute:{client_id}:{int(time.time() // 60)}"
    day_key = f"ratelimit:day:{client_id}:{time.strftime('%Y-%m-%d')}"

    minute_count = await redis.incr(minute_key)
    if minute_count == 1:
        await redis.expire(minute_key, 60)

    day_count = await redis.incr(day_key)
    if day_count == 1:
        await redis.expire(day_key, 86400)

    if minute_count > settings.rate_limit_per_minute:
        raise HTTPException(
            status_code=429,
            detail={"code": "rate_limited", "message": "تجاوزت الحد المسموح من الطلبات بالدقيقة، حاول لاحقاً."},
            headers={"Retry-After": "60"},
        )

    if day_count > settings.daily_request_limit:
        raise HTTPException(
            status_code=429,
            detail={"code": "rate_limited", "message": "تجاوزت الحد اليومي المسموح من الطلبات."},
            headers={"Retry-After": "86400"},
        )
