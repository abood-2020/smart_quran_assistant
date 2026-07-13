import random

import httpx
import pytest_asyncio

from src.main import app
from src.middleware.rate_limiter import get_redis


@pytest_asyncio.fixture
async def api_client():
    # A unique client IP per test isolates rate-limit counters between tests.
    client_ip = f"203.0.113.{random.randint(1, 254)}"
    transport = httpx.ASGITransport(app=app, client=(client_ip, 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

    redis = get_redis()
    async for key in redis.scan_iter(f"ratelimit:*:{client_ip}:*"):
        await redis.delete(key)
