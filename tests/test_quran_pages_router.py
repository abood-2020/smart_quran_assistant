"""HTTP-level tests for /api/quran/pages and /api/quran/pages/{page_number}.
No PostgreSQL/Redis dependency — these endpoints touch neither. Uses a local
httpx client (matches tests/test_tafsir_router.py's pattern) rather than any
shared fixture that assumes DB/Redis are reachable."""

import httpx
import pytest

import src.config as config_module
from src.main import app


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture(autouse=True)
def _configure_quran_pages_cdn(monkeypatch):
    """Default for every test in this file: a real CDN base URL configured,
    604 total pages (matching Settings' own default) -- individual tests
    override further via monkeypatch + cache_clear where needed."""
    monkeypatch.setenv("QURAN_PAGES_CDN_BASE_URL", "https://cdn.example.com/pages")
    monkeypatch.setenv("QURAN_TOTAL_PAGES", "604")
    config_module.get_settings.cache_clear()
    yield
    config_module.get_settings.cache_clear()


# --- GET /api/quran/pages/{page_number}: zero-padding ---------------------------------


@pytest.mark.asyncio
async def test_page_one_returns_zero_padded_url(client):
    response = await client.get("/api/quran/pages/1")
    assert response.status_code == 200
    body = response.json()
    assert body["image_url"] == "https://cdn.example.com/pages/page-0001.webp"
    assert body["page_number"] == 1
    assert body["total_pages"] == 604


@pytest.mark.asyncio
async def test_page_nine_returns_zero_padded_url(client):
    response = await client.get("/api/quran/pages/9")
    assert response.json()["image_url"] == "https://cdn.example.com/pages/page-0009.webp"


@pytest.mark.asyncio
async def test_page_fifty_returns_zero_padded_url(client):
    response = await client.get("/api/quran/pages/50")
    assert response.json()["image_url"] == "https://cdn.example.com/pages/page-0050.webp"


@pytest.mark.asyncio
async def test_page_604_returns_zero_padded_url(client):
    response = await client.get("/api/quran/pages/604")
    assert response.json()["image_url"] == "https://cdn.example.com/pages/page-0604.webp"


# --- previous_page / next_page navigation ------------------------------------------------


@pytest.mark.asyncio
async def test_first_page_has_null_previous_page(client):
    response = await client.get("/api/quran/pages/1")
    body = response.json()
    assert body["previous_page"] is None
    assert body["next_page"] == 2


@pytest.mark.asyncio
async def test_last_page_has_null_next_page(client):
    response = await client.get("/api/quran/pages/604")
    body = response.json()
    assert body["next_page"] is None
    assert body["previous_page"] == 603


@pytest.mark.asyncio
async def test_middle_page_has_correct_previous_and_next(client):
    response = await client.get("/api/quran/pages/50")
    body = response.json()
    assert body["previous_page"] == 49
    assert body["next_page"] == 51


# --- validation: page < 1 rejected --------------------------------------------------------


@pytest.mark.asyncio
async def test_page_zero_is_rejected(client):
    response = await client.get("/api/quran/pages/0")
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_negative_page_is_rejected(client):
    response = await client.get("/api/quran/pages/-5")
    assert response.status_code == 422


# --- validation: page beyond total_pages returns 404 with a clear message ----------------


@pytest.mark.asyncio
async def test_page_beyond_total_returns_404_with_clear_message(client):
    response = await client.get("/api/quran/pages/700")
    assert response.status_code == 404
    assert response.json()["detail"] == "Quran page 700 does not exist. Valid pages are from 1 to 604."


# --- GET /api/quran/pages: metadata --------------------------------------------------------


@pytest.mark.asyncio
async def test_metadata_endpoint_returns_correct_values(client):
    response = await client.get("/api/quran/pages")
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "total_pages": 604,
        "first_page": 1,
        "last_page": 604,
        "image_format": "webp",
        "page_url_pattern": "https://cdn.example.com/pages/page-{page_number:04d}.webp",
    }


# --- CDN base URL trailing-slash normalization (no double slash) -------------------------


@pytest.mark.asyncio
async def test_trailing_slash_in_cdn_base_url_does_not_produce_double_slash(client, monkeypatch):
    monkeypatch.setenv("QURAN_PAGES_CDN_BASE_URL", "https://cdn.example.com/pages/")
    config_module.get_settings.cache_clear()
    try:
        response = await client.get("/api/quran/pages/1")
        assert response.json()["image_url"] == "https://cdn.example.com/pages/page-0001.webp"
        assert "//page-0001" not in response.json()["image_url"]
    finally:
        config_module.get_settings.cache_clear()


# --- custom QURAN_TOTAL_PAGES configuration -----------------------------------------------


@pytest.mark.asyncio
async def test_custom_total_pages_configuration_is_respected(client, monkeypatch):
    monkeypatch.setenv("QURAN_TOTAL_PAGES", "10")
    config_module.get_settings.cache_clear()
    try:
        response = await client.get("/api/quran/pages/10")
        body = response.json()
        assert body["total_pages"] == 10
        assert body["next_page"] is None  # page 10 is now the last page

        response = await client.get("/api/quran/pages/11")
        assert response.status_code == 404
        assert "Valid pages are from 1 to 10" in response.json()["detail"]

        metadata_response = await client.get("/api/quran/pages")
        assert metadata_response.json()["total_pages"] == 10
        assert metadata_response.json()["last_page"] == 10
    finally:
        config_module.get_settings.cache_clear()


# --- missing/invalid CDN configuration -----------------------------------------------------


@pytest.mark.asyncio
async def test_missing_cdn_configuration_returns_500_not_a_broken_url(client, monkeypatch):
    """Deliberately does NOT use monkeypatch.setenv("QURAN_PAGES_CDN_BASE_URL", "")
    -- Settings.model_config has env_ignore_empty=True (see src/config.py),
    so an empty env var is treated as "not set" and falls through to
    whatever the real, developer-local .env file has configured, making the
    test's outcome depend on machine-local state. Constructing a Settings
    instance directly with _env_file=None sidesteps that fallthrough
    entirely and keeps this test hermetic."""
    import src.quran_pages_router as router_module

    forced_settings = config_module.Settings(_env_file=None, quran_pages_cdn_base_url="")
    monkeypatch.setattr(router_module, "get_settings", lambda: forced_settings)

    response = await client.get("/api/quran/pages/1")
    assert response.status_code == 500

    metadata_response = await client.get("/api/quran/pages")
    assert metadata_response.status_code == 500
