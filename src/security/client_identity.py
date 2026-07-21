"""Resolves a ClientIdentity for an inbound request. See docs/tafsir-security.md
for the full trust-order rationale.

No authenticated-user or trusted-gateway identity source actually exists in
this codebase yet (see src/tafsir_router.py's pre-existing module docstring:
"this project has no admin-auth convention yet") — this resolver is written to
accept a real one later (`authenticated_user_id` parameter) without changing
its interface, but today only two branches are reachable: IDENTITY_TYPE_API_KEY
(when API_AUTH_ENABLED=true and a valid key is presented) and
IDENTITY_TYPE_ANONYMOUS/IDENTITY_TYPE_DEVELOPMENT (IP-based fallback).

Untrusted headers (X-User-ID, X-Client-ID, X-Forwarded-For) are never read
here — there is no reverse-proxy trust configuration in this project, so any
client could set those headers to anything and impersonate/evade rate limits.
The only inputs trusted are: a validated API key, and the raw TCP peer address
FastAPI/Starlette itself observed (which a client cannot spoof over a direct
connection).
"""

import hashlib

from fastapi import Request

from src.config import Settings
from src.security.api_keys import ApiKeyValidationResult, validate_api_key
from src.security.schemas import (
    IDENTITY_TYPE_ANONYMOUS,
    IDENTITY_TYPE_API_KEY,
    IDENTITY_TYPE_DEVELOPMENT,
    ClientIdentity,
)

_HASH_PREFIX_LENGTH = 16


def _hash_identifier(raw: str, *, salt: str) -> str:
    """A stable, non-reversible fingerprint safe to embed in a Redis key or log
    line — never the raw IP/key itself (see Part 14/23 of the security brief:
    "hash sensitive client identifiers", "do not log raw IP addresses when
    avoidable"). Truncated to keep Redis keys short; collision risk at 16 hex
    chars (64 bits) is negligible for this use case (rate-limit/quota bucketing,
    not a security boundary by itself)."""
    digest = hashlib.sha256(f"{salt}:{raw}".encode("utf-8")).hexdigest()
    return digest[:_HASH_PREFIX_LENGTH]


def _peer_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def resolve_client_identity(
    request: Request, settings: Settings, *, authenticated_user_id: str | None = None
) -> ClientIdentity:
    """Trust order: authenticated_user_id (not wired to anything yet, accepted
    for future use) > validated API key > IP-based anonymous/development
    fallback. Never falls back silently from a HIGHER trust level to a lower
    one without the caller explicitly choosing to (e.g. an invalid API key is
    rejected by the caller before this function is even reached in the
    API_AUTH_ENABLED=true + protected-route case — see src/tafsir_router.py)."""
    salt = f"clientid:{settings.env}"

    if authenticated_user_id:
        client_id = _hash_identifier(authenticated_user_id, salt=salt)
        return ClientIdentity(
            client_id=client_id,
            identity_type="authenticated_user",
            authenticated=True,
            rate_limit_key=client_id,
            quota_key=client_id,
        )

    if settings.api_auth_enabled:
        presented_key = request.headers.get("Authorization", "")
        if presented_key.lower().startswith("bearer "):
            presented_key = presented_key[7:].strip()
        result: ApiKeyValidationResult = validate_api_key(presented_key, settings=settings)
        if result.valid:
            client_id = _hash_identifier(f"apikey:{result.key_id}", salt=salt)
            return ClientIdentity(
                client_id=client_id,
                identity_type=IDENTITY_TYPE_API_KEY,
                authenticated=True,
                rate_limit_key=client_id,
                quota_key=client_id,
            )

    ip = _peer_ip(request)
    client_id = _hash_identifier(ip, salt=salt)
    identity_type = IDENTITY_TYPE_DEVELOPMENT if settings.env == "development" else IDENTITY_TYPE_ANONYMOUS
    return ClientIdentity(
        client_id=client_id,
        identity_type=identity_type,
        authenticated=False,
        rate_limit_key=client_id,
        quota_key=client_id,
    )
