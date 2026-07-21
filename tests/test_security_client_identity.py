"""Unit tests for src/security/client_identity.py: trust-order resolution,
untrusted-header rejection, and stable hashed keys. No DB/Redis needed --
Request is a lightweight fake with just .client.host and .headers."""

from types import SimpleNamespace

from src.config import Settings
from src.security.client_identity import resolve_client_identity
from src.security.schemas import IDENTITY_TYPE_ANONYMOUS, IDENTITY_TYPE_API_KEY, IDENTITY_TYPE_DEVELOPMENT


def _request(ip="203.0.113.5", headers=None):
    return SimpleNamespace(client=SimpleNamespace(host=ip), headers=headers or {})


def test_development_env_anonymous_fallback_uses_ip_based_identity():
    settings = Settings(env="development", api_auth_enabled=False, _env_file=None)
    identity = resolve_client_identity(_request(), settings)
    assert identity.identity_type == IDENTITY_TYPE_DEVELOPMENT
    assert identity.authenticated is False


def test_production_env_anonymous_fallback_identity_type():
    settings = Settings(env="production", api_auth_enabled=False, _env_file=None)
    identity = resolve_client_identity(_request(), settings)
    assert identity.identity_type == IDENTITY_TYPE_ANONYMOUS
    assert identity.authenticated is False


def test_valid_api_key_produces_authenticated_identity():
    settings = Settings(api_auth_enabled=True, api_keys="ingest:secret123", _env_file=None)
    req = _request(headers={"Authorization": "Bearer ingest:secret123"})
    identity = resolve_client_identity(req, settings)
    assert identity.identity_type == IDENTITY_TYPE_API_KEY
    assert identity.authenticated is True


def test_invalid_api_key_falls_back_to_ip_based_identity():
    settings = Settings(api_auth_enabled=True, api_keys="ingest:secret123", env="production", _env_file=None)
    req = _request(headers={"Authorization": "Bearer ingest:wrongsecret"})
    identity = resolve_client_identity(req, settings)
    assert identity.identity_type == IDENTITY_TYPE_ANONYMOUS
    assert identity.authenticated is False


def test_authenticated_user_id_takes_priority_over_api_key():
    settings = Settings(api_auth_enabled=True, api_keys="ingest:secret123", _env_file=None)
    req = _request(headers={"Authorization": "Bearer ingest:secret123"})
    identity = resolve_client_identity(req, settings, authenticated_user_id="real-user-42")
    assert identity.identity_type == "authenticated_user"
    assert identity.authenticated is True


def test_untrusted_forwarded_headers_are_never_read():
    """X-User-ID / X-Client-ID / X-Forwarded-For must never influence
    identity -- this project has no trusted-reverse-proxy configuration, so
    honoring them would let any client spoof/evade rate limits."""
    settings = Settings(env="development", api_auth_enabled=False, _env_file=None)
    spoofed = _request(
        ip="203.0.113.5",
        headers={"X-User-ID": "admin", "X-Client-ID": "vip", "X-Forwarded-For": "10.0.0.1"},
    )
    honest = _request(ip="203.0.113.5")
    assert resolve_client_identity(spoofed, settings) == resolve_client_identity(honest, settings)


def test_client_id_is_stable_for_same_ip():
    settings = Settings(env="development", api_auth_enabled=False, _env_file=None)
    a = resolve_client_identity(_request(ip="198.51.100.7"), settings)
    b = resolve_client_identity(_request(ip="198.51.100.7"), settings)
    assert a.client_id == b.client_id
    assert a.rate_limit_key == a.client_id
    assert a.quota_key == a.client_id


def test_client_id_differs_for_different_ips():
    settings = Settings(env="development", api_auth_enabled=False, _env_file=None)
    a = resolve_client_identity(_request(ip="198.51.100.7"), settings)
    b = resolve_client_identity(_request(ip="198.51.100.8"), settings)
    assert a.client_id != b.client_id


def test_client_id_is_never_the_raw_ip():
    settings = Settings(env="development", api_auth_enabled=False, _env_file=None)
    identity = resolve_client_identity(_request(ip="198.51.100.7"), settings)
    assert "198.51.100.7" not in identity.client_id
    assert "198.51.100.7" not in identity.rate_limit_key


def test_no_client_header_falls_back_to_unknown_but_still_hashed():
    settings = Settings(env="development", api_auth_enabled=False, _env_file=None)
    req = SimpleNamespace(client=None, headers={})
    identity = resolve_client_identity(req, settings)
    assert identity.client_id
    assert "unknown" not in identity.client_id
