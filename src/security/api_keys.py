"""Minimal internal API-key mechanism for protected development/admin
endpoints (Part 4 of the security brief). Disabled by default
(API_AUTH_ENABLED=false) — this is NOT a user-management system: no
registration, login, or password reset. Keys are provisioned out-of-band via
the API_KEYS environment variable, never generated or stored by this app.

API_KEYS format: comma-separated "key_id:key_secret" pairs, e.g.
"ingest:9f2c...,admin:7ab1..." — the ID is separate from the secret so a
compromised key can be identified/revoked by ID without ever logging or
guessing the secret itself.
"""

import hmac
from dataclasses import dataclass

from fastapi import Header, HTTPException

from src.config import Settings, get_settings


@dataclass(frozen=True)
class ApiKeyValidationResult:
    valid: bool
    key_id: str | None = None


def _parse_configured_keys(raw: str) -> dict[str, str]:
    """key_id -> key_secret. Malformed entries (no ':', empty id/secret) are
    silently skipped rather than raising — a typo in one entry must not take
    down the whole app at startup; see docs/tafsir-security.md."""
    keys: dict[str, str] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry or ":" not in entry:
            continue
        key_id, _, key_secret = entry.partition(":")
        key_id, key_secret = key_id.strip(), key_secret.strip()
        if key_id and key_secret:
            keys[key_id] = key_secret
    return keys


def validate_api_key(presented_key: str, *, settings: Settings) -> ApiKeyValidationResult:
    """presented_key is expected in "key_id:key_secret" form (matching the
    configured format), e.g. from an `Authorization: Bearer key_id:key_secret`
    header. Uses hmac.compare_digest for the secret comparison specifically to
    avoid a timing side-channel that could let an attacker learn the secret
    byte-by-byte. Never logs the presented key (valid or not) -- callers must
    log only key_id (once matched) or nothing at all on failure."""
    if not presented_key or ":" not in presented_key:
        return ApiKeyValidationResult(valid=False)

    key_id, _, presented_secret = presented_key.partition(":")
    key_id = key_id.strip()
    presented_secret = presented_secret.strip()
    if not key_id or not presented_secret:
        return ApiKeyValidationResult(valid=False)

    configured_keys = _parse_configured_keys(settings.api_keys)
    expected_secret = configured_keys.get(key_id)
    if expected_secret is None:
        # Still run a constant-time comparison against a dummy value so a
        # nonexistent key_id doesn't return measurably faster than a
        # wrong-secret one -- reduces (doesn't eliminate) key_id enumeration
        # via timing.
        hmac.compare_digest(presented_secret, "")
        return ApiKeyValidationResult(valid=False)

    if hmac.compare_digest(presented_secret, expected_secret):
        return ApiKeyValidationResult(valid=True, key_id=key_id)
    return ApiKeyValidationResult(valid=False)


async def require_api_key(authorization: str | None = Header(default=None)) -> None:
    """FastAPI dependency protecting administrative/diagnostic routes (Part
    26), e.g. `dependencies=[Depends(require_api_key)]` on a route decorator.

    A no-op when API_AUTH_ENABLED=false -- this project's default, matching
    every other provider/security control in this codebase (off until
    explicitly configured), and consistent with these routes already being
    documented as development-only. When enabled, requires a valid
    "Authorization: Bearer key_id:key_secret" header; returns a generic 401
    for every failure mode (missing header, malformed value, unknown key_id,
    wrong secret) -- never reveals which part was wrong, and never logs the
    presented value."""
    settings = get_settings()
    if not settings.api_auth_enabled:
        return

    presented = authorization or ""
    if presented.lower().startswith("bearer "):
        presented = presented[7:].strip()

    result = validate_api_key(presented, settings=settings)
    if not result.valid:
        raise HTTPException(status_code=401, detail={"code": "invalid_api_key", "message": "مفتاح الوصول غير صالح."})
