"""Tests for /v1/tafsir/search. The pure-validation tests here need neither
PostgreSQL nor Redis — invalid requests are rejected by Pydantic field
constraints before the handler (and therefore before any database access) runs.
A local httpx client is used instead of the shared conftest.api_client fixture,
whose teardown unconditionally touches Redis (unrelated to this router, which
isn't rate-limited — see src/tafsir_router.py's module docstring)."""

import httpx
import pytest

from src.main import app


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
async def test_search_rejects_empty_query(client):
    response = await client.post("/v1/tafsir/search", json={"query": ""})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_search_rejects_invalid_top_k(client):
    response = await client.post("/v1/tafsir/search", json={"query": "test", "top_k": 0})
    assert response.status_code == 422

    response = await client.post("/v1/tafsir/search", json={"query": "test", "top_k": 1000})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_search_rejects_invalid_surah(client):
    response = await client.post("/v1/tafsir/search", json={"query": "test", "surah_number": 0})
    assert response.status_code == 422

    response = await client.post("/v1/tafsir/search", json={"query": "test", "surah_number": 200})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_search_rejects_invalid_ayah(client):
    response = await client.post("/v1/tafsir/search", json={"query": "test", "ayah_from": 0})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_search_rejects_invalid_min_similarity(client):
    response = await client.post("/v1/tafsir/search", json={"query": "test", "min_similarity": 5.0})
    assert response.status_code == 422


# --- /v1/tafsir/ask: validation-only tests (Pydantic rejects before the handler
# runs, so these need neither PostgreSQL nor a generation provider) -------------


@pytest.mark.asyncio
async def test_ask_rejects_empty_question(client):
    response = await client.post("/v1/tafsir/ask", json={"question": ""})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_ask_rejects_invalid_top_k(client):
    response = await client.post("/v1/tafsir/ask", json={"question": "ما فضل آية الكرسي؟", "top_k": 0})
    assert response.status_code == 422

    response = await client.post("/v1/tafsir/ask", json={"question": "ما فضل آية الكرسي؟", "top_k": 1000})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_ask_rejects_invalid_surah(client):
    response = await client.post("/v1/tafsir/ask", json={"question": "سؤال", "surah_number": 0})
    assert response.status_code == 422

    response = await client.post("/v1/tafsir/ask", json={"question": "سؤال", "surah_number": 200})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_ask_rejects_invalid_ayah_range(client):
    response = await client.post("/v1/tafsir/ask", json={"question": "سؤال", "ayah_from": 10, "ayah_to": 5})
    assert response.status_code == 422

    response = await client.post("/v1/tafsir/ask", json={"question": "سؤال", "ayah_to": 5})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_ask_rejects_duplicate_book_ids(client):
    response = await client.post("/v1/tafsir/ask", json={"question": "سؤال", "book_ids": [49, 49]})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_ask_rejects_invalid_language(client):
    response = await client.post("/v1/tafsir/ask", json={"question": "سؤال", "language": "fr"})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_ask_rejects_question_over_max_length(client):
    response = await client.post("/v1/tafsir/ask", json={"question": "س" * 1001})
    assert response.status_code == 422
