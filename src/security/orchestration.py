"""Orchestrates the request-security lifecycle (Part 21) ahead of the grounded
RAG call: identity resolution -> rate limit(s) -> daily request quota ->
prompt-injection detection + policy. Raises HTTPException directly for every
blocking condition so route handlers (src/tafsir_router.py) stay thin (Part 2:
"do not place all security logic directly inside the FastAPI route").
"""

import uuid
from dataclasses import dataclass

from fastapi import HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import Settings
from src.security.audit_logger import (
    EVENT_PROMPT_INJECTION_DETECTED,
    EVENT_QUOTA_EXCEEDED,
    EVENT_RATE_LIMIT_EXCEEDED,
    EVENT_REQUEST_BLOCKED,
    SecurityEvent,
    get_security_audit_logger,
)
from src.security.client_identity import resolve_client_identity
from src.security.injection_detector import RegexPromptInjectionDetector
from src.security.injection_policy import decide_injection_response
from src.security.quota_service import QuotaService
from src.security.rate_limiter import generation_rate_limit_policy, get_tafsir_rate_limiter, request_rate_limit_policy
from src.security.schemas import SEVERITY_NONE, ClientIdentity, InjectionDetectionResult, RateLimitDecision


@dataclass(frozen=True)
class RequestSecurityContext:
    request_id: str
    identity: ClientIdentity
    effective_question: str
    injection_detection: InjectionDetectionResult


def _rate_limit_exceeded_error(decision: RateLimitDecision) -> HTTPException:
    """Part 15's response shape, applied consistently regardless of which
    policy (anonymous/authenticated/generation) triggered it."""
    return HTTPException(
        status_code=429,
        detail={
            "error": {
                "code": "rate_limit_exceeded",
                "message": "تم تجاوز الحد المسموح من الطلبات. يرجى المحاولة لاحقًا.",
                "retry_after_seconds": decision.reset_after_seconds,
            }
        },
        headers={
            "Retry-After": str(decision.reset_after_seconds),
            "X-RateLimit-Limit": str(decision.limit),
            "X-RateLimit-Remaining": str(decision.remaining),
            "X-RateLimit-Reset": str(decision.reset_after_seconds),
        },
    )


def _quota_exceeded_error(reason: str) -> HTTPException:
    return HTTPException(
        status_code=429,
        detail={
            "error": {
                "code": "quota_exceeded",
                "message": "تم تجاوز الحصة اليومية المسموح بها من الطلبات.",
                "reason": reason,
            }
        },
    )


async def _check_rate_limit(
    request: Request, identity: ClientIdentity, *, settings: Settings, route: str, request_id: str,
    question_length: int | None, policy_name: str,
) -> None:
    limiter = get_tafsir_rate_limiter()
    policy = (
        generation_rate_limit_policy(settings) if policy_name == "generation"
        else request_rate_limit_policy(identity, settings)
    )
    decision = await limiter.check(key=identity.rate_limit_key, policy=policy)
    if not decision.allowed:
        get_security_audit_logger().log_event(SecurityEvent(
            event_type=EVENT_RATE_LIMIT_EXCEEDED, request_id=request_id, environment=settings.env, route=route,
            identity_type=identity.identity_type, client_key_hash=identity.client_id,
            reason_codes=(decision.reason or "",), question_length=question_length,
        ))
        raise _rate_limit_exceeded_error(decision)


async def enforce_search_rate_limit(request: Request, *, settings: Settings, route: str) -> ClientIdentity:
    """Lighter-weight lifecycle for /v1/tafsir/search: identity + the base
    request-tier rate limit only -- no daily quota, no injection screening
    (search never touches a generation prompt), no generation-tier limit
    (Part 13: "search-only requests" are a distinct, cheaper cost tier)."""
    identity = resolve_client_identity(request, settings)
    if settings.rate_limit_enabled:
        await _check_rate_limit(
            request, identity, settings=settings, route=route, request_id=str(uuid.uuid4()),
            question_length=None, policy_name="request",
        )
    return identity


async def enforce_request_security(
    request: Request,
    question: str,
    *,
    settings: Settings,
    session: AsyncSession,
    route: str,
    quota_service: QuotaService | None = None,
) -> RequestSecurityContext:
    """Full lifecycle for /v1/tafsir/ask (Part 21, steps 1-6): identity ->
    request-tier rate limit -> generation-tier rate limit -> daily request
    quota -> prompt-injection detection -> injection policy. Everything after
    this function returns (retrieval, generation-quota reservation, the
    actual generation call) lives in src/tafsir_rag.py::answer_tafsir_question,
    which receives `quota_service`/`identity` to continue the same usage
    accounting started here.
    """
    request_id = str(uuid.uuid4())
    identity = resolve_client_identity(request, settings)
    question_length = len(question)

    if settings.rate_limit_enabled:
        await _check_rate_limit(
            request, identity, settings=settings, route=route, request_id=request_id,
            question_length=question_length, policy_name="request",
        )
        await _check_rate_limit(
            request, identity, settings=settings, route=route, request_id=request_id,
            question_length=question_length, policy_name="generation",
        )

    quota_service = quota_service or QuotaService()
    if settings.usage_quotas_enabled:
        quota_decision = await quota_service.check_request_quota(session, identity=identity, settings=settings)
        if not quota_decision.allowed:
            get_security_audit_logger().log_event(SecurityEvent(
                event_type=EVENT_QUOTA_EXCEEDED, request_id=request_id, environment=settings.env, route=route,
                identity_type=identity.identity_type, client_key_hash=identity.client_id,
                reason_codes=(quota_decision.reason or "",), question_length=question_length,
            ))
            raise _quota_exceeded_error(quota_decision.reason or "request_quota_exceeded")

    detector = RegexPromptInjectionDetector()
    detection = (
        detector.inspect(question=question)
        if settings.prompt_injection_detection_enabled
        else InjectionDetectionResult(suspicious=False, severity=SEVERITY_NONE)
    )
    audit = get_security_audit_logger()

    if detection.suspicious:
        audit.log_event(SecurityEvent(
            event_type=EVENT_PROMPT_INJECTION_DETECTED, request_id=request_id, environment=settings.env, route=route,
            identity_type=identity.identity_type, client_key_hash=identity.client_id,
            severity=detection.severity, reason_codes=detection.reason_codes, question_length=question_length,
        ))

    policy_result = decide_injection_response(question, detection, settings=settings)
    if policy_result.blocked:
        audit.log_event(SecurityEvent(
            event_type=EVENT_REQUEST_BLOCKED, request_id=request_id, environment=settings.env, route=route,
            identity_type=identity.identity_type, client_key_hash=identity.client_id,
            severity=detection.severity, reason_codes=detection.reason_codes, question_length=question_length,
        ))
        raise HTTPException(
            status_code=422,
            detail={"code": "prompt_injection_blocked", "message": policy_result.refusal_message},
        )

    return RequestSecurityContext(
        request_id=request_id,
        identity=identity,
        effective_question=policy_result.effective_question or question,
        injection_detection=detection,
    )
