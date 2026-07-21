"""Structured security audit logging (Part 23). Every field accepted by
log_event() is safe-by-construction (counts, hashes, reason codes, booleans) —
there is no parameter here that could ever carry a full question, full source
context, full answer, API key, credential, access token, raw vector, raw
Redis key, or system prompt. Callers must never pass raw sensitive text
through question_length or any other field; that's why the signature only
accepts a length (int), not the text itself.

No structured-logging/request-ID convention existed anywhere in this codebase
before this task (confirmed during Part 1 inspection: only plain
`logging.getLogger(__name__)` module loggers, no formatter/handler config,
no correlation ID) — this module and the request-ID middleware in src/main.py
establish the first one, scoped to security events only.
"""

import json
import logging
import time
from dataclasses import dataclass

logger = logging.getLogger("security_audit")

EVENT_REQUEST_BLOCKED = "request_blocked"
EVENT_PROMPT_INJECTION_DETECTED = "prompt_injection_detected"
EVENT_RATE_LIMIT_EXCEEDED = "rate_limit_exceeded"
EVENT_QUOTA_EXCEEDED = "quota_exceeded"
EVENT_UNSAFE_MODEL_OUTPUT = "unsafe_model_output"
EVENT_UNKNOWN_CITATION_DETECTED = "unknown_citation_detected"
EVENT_PROVIDER_FAILURE = "provider_failure"
EVENT_INVALID_API_KEY = "invalid_api_key"
EVENT_OVERSIZED_REQUEST = "oversized_request"


@dataclass(frozen=True)
class SecurityEvent:
    event_type: str
    request_id: str
    environment: str
    route: str
    identity_type: str
    client_key_hash: str
    severity: str = "none"
    reason_codes: tuple[str, ...] = ()
    question_length: int | None = None
    retrieval_attempted: bool = False
    generation_attempted: bool = False
    generation_provider: str | None = None
    generation_model: str | None = None


class SecurityAuditLogger:
    """Thin wrapper over the stdlib logger so call sites depend on an
    interface (mockable/injectable in tests), not a bare module function."""

    def log_event(self, event: SecurityEvent) -> None:
        payload = {
            "timestamp": time.time(),
            "event_type": event.event_type,
            "request_id": event.request_id,
            "environment": event.environment,
            "route": event.route,
            "identity_type": event.identity_type,
            "client_key_hash": event.client_key_hash,
            "severity": event.severity,
            "reason_codes": list(event.reason_codes),
            "question_length": event.question_length,
            "retrieval_attempted": event.retrieval_attempted,
            "generation_attempted": event.generation_attempted,
            "generation_provider": event.generation_provider,
            "generation_model": event.generation_model,
        }
        logger.info(json.dumps(payload, ensure_ascii=False))


_default_logger = SecurityAuditLogger()


def get_security_audit_logger() -> SecurityAuditLogger:
    return _default_logger
