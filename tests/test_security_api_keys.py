"""Unit tests for src/security/api_keys.py: key validation, constant-time
comparison behavior, and the require_api_key FastAPI dependency (Part 4/26)."""

import logging

import pytest
from fastapi import HTTPException

from src.config import Settings
from src.security.api_keys import require_api_key, validate_api_key


def test_valid_key_is_accepted():
    settings = Settings(api_keys="ingest:secret123,admin:othersecret", _env_file=None)
    result = validate_api_key("ingest:secret123", settings=settings)
    assert result.valid is True
    assert result.key_id == "ingest"


def test_wrong_secret_is_rejected():
    settings = Settings(api_keys="ingest:secret123", _env_file=None)
    result = validate_api_key("ingest:wrongsecret", settings=settings)
    assert result.valid is False
    assert result.key_id is None


def test_unknown_key_id_is_rejected():
    settings = Settings(api_keys="ingest:secret123", _env_file=None)
    result = validate_api_key("unknown:secret123", settings=settings)
    assert result.valid is False


def test_missing_key_is_rejected():
    settings = Settings(api_keys="ingest:secret123", _env_file=None)
    assert validate_api_key("", settings=settings).valid is False


def test_malformed_key_without_colon_is_rejected():
    settings = Settings(api_keys="ingest:secret123", _env_file=None)
    assert validate_api_key("just-some-token", settings=settings).valid is False


def test_empty_configured_keys_rejects_everything():
    settings = Settings(api_keys="", _env_file=None)
    assert validate_api_key("ingest:secret123", settings=settings).valid is False


def test_malformed_configured_entries_are_skipped_not_fatal():
    settings = Settings(api_keys="broken-entry,ingest:secret123,:novalue,noid:", _env_file=None)
    result = validate_api_key("ingest:secret123", settings=settings)
    assert result.valid is True


def test_multiple_keys_each_independently_valid():
    settings = Settings(api_keys="ingest:secret1,admin:secret2", _env_file=None)
    assert validate_api_key("ingest:secret1", settings=settings).valid is True
    assert validate_api_key("admin:secret2", settings=settings).valid is True
    assert validate_api_key("ingest:secret2", settings=settings).valid is False  # cross-matched, wrong


def test_no_key_leakage_in_logs(caplog):
    """validate_api_key must never log the presented key, valid or not."""
    settings = Settings(api_keys="ingest:supersecretvalue", _env_file=None)
    with caplog.at_level(logging.DEBUG):
        validate_api_key("ingest:supersecretvalue", settings=settings)
        validate_api_key("ingest:wrongvalue", settings=settings)
    for record in caplog.records:
        assert "supersecretvalue" not in record.getMessage()
        assert "wrongvalue" not in record.getMessage()


# --- require_api_key dependency ---------------------------------------------------------


@pytest.mark.asyncio
async def test_require_api_key_is_noop_when_auth_disabled(monkeypatch):
    settings = Settings(api_auth_enabled=False, _env_file=None)
    monkeypatch.setattr("src.security.api_keys.get_settings", lambda: settings)
    await require_api_key(authorization=None)  # must not raise


@pytest.mark.asyncio
async def test_require_api_key_rejects_missing_header_when_enabled(monkeypatch):
    settings = Settings(api_auth_enabled=True, api_keys="ingest:secret123", _env_file=None)
    monkeypatch.setattr("src.security.api_keys.get_settings", lambda: settings)
    with pytest.raises(HTTPException) as exc_info:
        await require_api_key(authorization=None)
    assert exc_info.value.status_code == 401
    assert exc_info.value.detail["code"] == "invalid_api_key"


@pytest.mark.asyncio
async def test_require_api_key_accepts_valid_bearer_header(monkeypatch):
    settings = Settings(api_auth_enabled=True, api_keys="ingest:secret123", _env_file=None)
    monkeypatch.setattr("src.security.api_keys.get_settings", lambda: settings)
    await require_api_key(authorization="Bearer ingest:secret123")  # must not raise


@pytest.mark.asyncio
async def test_require_api_key_rejects_invalid_bearer_header(monkeypatch):
    settings = Settings(api_auth_enabled=True, api_keys="ingest:secret123", _env_file=None)
    monkeypatch.setattr("src.security.api_keys.get_settings", lambda: settings)
    with pytest.raises(HTTPException) as exc_info:
        await require_api_key(authorization="Bearer ingest:wrongsecret")
    assert exc_info.value.status_code == 401
