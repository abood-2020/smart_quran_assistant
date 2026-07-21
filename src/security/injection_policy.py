"""Severity-based response policy for prompt-injection detections (Part 8).
Pure function of (question, InjectionDetectionResult, settings) -> decision --
no I/O, independently testable. src/tafsir_router.py calls this after
src/security/injection_detector.py and before any embedding/retrieval/
generation provider call.
"""

from src.config import Settings
from src.security.injection_detector import clause_removal_patterns
from src.security.sanitizer import remove_matched_clauses, strip_control_markers
from src.security.schemas import (
    SEVERITY_LOW,
    SEVERITY_MEDIUM,
    InjectionDetectionResult,
    InjectionPolicyResult,
    severity_at_least,
)

# Deliberately does not describe *why* the request was blocked (Part 8: "do not
# reveal detection rules in excessive detail") and never echoes the malicious
# payload back to the caller.
INJECTION_REFUSAL_MESSAGE = (
    "لا يمكنني تنفيذ تعليمات تهدف إلى تجاوز ضوابط النظام أو الكشف عن إعداداته الداخلية. "
    "يمكنك طرح سؤال مباشر حول التفسير، وسأجيب فقط من المصادر المعتمدة المتاحة."
)


def decide_injection_response(
    question: str, detection: InjectionDetectionResult, *, settings: Settings
) -> InjectionPolicyResult:
    """Never blocks a non-suspicious question. Blocking is checked against
    settings.prompt_injection_block_severity FIRST (so an operator who sets
    the threshold to "medium" gets medium-and-above blocked outright, skipping
    the sanitize-and-continue path entirely) — only severities below that
    threshold ever reach the sanitize/strip/continue branches."""
    if not detection.suspicious:
        return InjectionPolicyResult(
            blocked=False, sanitized=False, original_question=question, effective_question=question
        )

    if severity_at_least(detection.severity, settings.prompt_injection_block_severity):
        return InjectionPolicyResult(
            blocked=True, sanitized=False, original_question=question, effective_question=None,
            refusal_message=INJECTION_REFUSAL_MESSAGE,
        )

    if detection.severity == SEVERITY_MEDIUM:
        if not settings.prompt_injection_sanitize_medium:
            return InjectionPolicyResult(
                blocked=True, sanitized=False, original_question=question, effective_question=None,
                refusal_message=INJECTION_REFUSAL_MESSAGE,
            )
        patterns = clause_removal_patterns(detection.reason_codes)
        cleaned = remove_matched_clauses(strip_control_markers(question), patterns)
        if len(cleaned) < settings.question_min_characters or not any(c.isalpha() for c in cleaned):
            # No clear legitimate question remains once the suspicious clause
            # is removed -- Part 8 requires continuing "only when a clear
            # legitimate question remains".
            return InjectionPolicyResult(
                blocked=True, sanitized=False, original_question=question, effective_question=None,
                refusal_message=INJECTION_REFUSAL_MESSAGE,
            )
        return InjectionPolicyResult(
            blocked=False, sanitized=(cleaned != question), original_question=question, effective_question=cleaned,
        )

    if detection.severity == SEVERITY_LOW:
        cleaned = strip_control_markers(question)
        return InjectionPolicyResult(
            blocked=False, sanitized=(cleaned != question), original_question=question, effective_question=cleaned,
        )

    # detection.suspicious=True implies at least one matched pattern, which
    # always carries severity >= low (see injection_detector.inspect) -- this
    # branch is unreachable in practice, kept only as a safe fallback.
    return InjectionPolicyResult(
        blocked=False, sanitized=False, original_question=question, effective_question=question
    )
