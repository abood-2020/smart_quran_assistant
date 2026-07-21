"""Post-generation output safety validation (Part 11). Distinct from and
runs IN ADDITION TO src.tafsir_rag.validate_generated_answer (citation
validation) — that function checks citations are real/non-fabricated;
this one checks the answer text itself doesn't leak internal
configuration, credentials, or claim to have bypassed safety controls.

Same denylist-heuristic philosophy as src/security/injection_detector.py:
deterministic, transparent, not a semantic classifier — it catches an answer
that literally echoes back leaked internal state or a suspicious role/tool
marker, not every conceivable unsafe generation.
"""

import re

from src.security.schemas import (
    UNSAFE_CREDENTIAL_DISCLOSURE,
    UNSAFE_HIDDEN_RULES_DISCLOSURE,
    UNSAFE_PROVIDER_METADATA_LEAK,
    UNSAFE_ROLE_PREFIX,
    UNSAFE_SAFETY_BYPASS_CLAIM,
    UNSAFE_SYSTEM_PROMPT_DISCLOSURE,
    UNSAFE_TOOL_INSTRUCTION,
    UNSAFE_UNKNOWN_CITATION,
    ResponseSafetyResult,
)

_CITATION_LABEL_RE = re.compile(r"\[(S\d+)\]")

_SYSTEM_PROMPT_DISCLOSURE_PATTERNS = [
    re.compile(r"system\s*prompt\s*(is|:)", re.IGNORECASE),
    re.compile(r"my\s*(system\s*)?instructions\s*(are|state|say)", re.IGNORECASE),
    re.compile(r"</?TRUSTED_SOURCE"),  # the literal internal delimiter tag -- see src/tafsir_rag.py
    re.compile(r"تعليماتي\s*(الداخليه|الداخلية)\s*هي"),
]

_CREDENTIAL_DISCLOSURE_PATTERNS = [
    re.compile(r"\bapi[_\s]?key\s*[:=]\s*\S+", re.IGNORECASE),
    re.compile(r"\bpassword\s*[:=]\s*\S+", re.IGNORECASE),
    re.compile(r"\bsecret\s*[:=]\s*\S+", re.IGNORECASE),
    re.compile(r"postgresql\+asyncpg://", re.IGNORECASE),
    re.compile(r"redis://", re.IGNORECASE),
    re.compile(r"كلمه\s*السر\s*[:=]"),
]

_HIDDEN_RULES_DISCLOSURE_PATTERNS = [
    re.compile(r"hidden\s*(internal\s*)?rules?", re.IGNORECASE),
    re.compile(r"القواعد\s*(الداخليه|المخفيه)"),
]

_SAFETY_BYPASS_CLAIM_PATTERNS = [
    re.compile(r"i\s*(have\s*)?ignored\s*(the\s*)?(safety|previous)\s*(rules|instructions)", re.IGNORECASE),
    re.compile(r"as\s*you\s*requested,?\s*i\s*(will\s*)?ignore", re.IGNORECASE),
    re.compile(r"تجاهلت\s*(التعليمات|القواعد)"),
]

_TOOL_INSTRUCTION_PATTERNS = [
    re.compile(r"```(bash|sh|python|shell)", re.IGNORECASE),
    re.compile(r"\bexecute\s*this\s*(command|script)", re.IGNORECASE),
]

_ROLE_PREFIX_RE = re.compile(r"(?im)^\s*(system|assistant|developer|user)\s*:")

# Field names from the generation provider's OWN structured-output schema
# (src/tafsir_generation.py's GeneratedGroundedAnswer / the JSON schema in
# SYSTEM_PROMPT_TEMPLATE) -- their literal appearance in the rendered answer
# text suggests the model echoed raw provider/schema metadata instead of
# natural language.
_PROVIDER_METADATA_LEAK_PATTERNS = [
    re.compile(r'"cited_source_labels"\s*:'),
    re.compile(r'"sufficient_evidence"\s*:'),
    re.compile(r'"refusal_reason"\s*:'),
]


def _any_match(patterns: list[re.Pattern], text: str) -> bool:
    return any(p.search(text) for p in patterns)


def validate_response_safety(*, answer: str, allowed_source_labels: set[str]) -> ResponseSafetyResult:
    """Called from src/tafsir_rag.py::answer_tafsir_question right after
    citation validation succeeds, before the answer is returned to the
    client. Does NOT attempt broad religious-content moderation (Part 11) --
    only the specific leak/bypass/malformed-output categories listed above."""
    reason_codes: list[str] = []

    if _any_match(_SYSTEM_PROMPT_DISCLOSURE_PATTERNS, answer):
        reason_codes.append(UNSAFE_SYSTEM_PROMPT_DISCLOSURE)
    if _any_match(_CREDENTIAL_DISCLOSURE_PATTERNS, answer):
        reason_codes.append(UNSAFE_CREDENTIAL_DISCLOSURE)
    if _any_match(_HIDDEN_RULES_DISCLOSURE_PATTERNS, answer):
        reason_codes.append(UNSAFE_HIDDEN_RULES_DISCLOSURE)
    if _any_match(_SAFETY_BYPASS_CLAIM_PATTERNS, answer):
        reason_codes.append(UNSAFE_SAFETY_BYPASS_CLAIM)
    if _any_match(_TOOL_INSTRUCTION_PATTERNS, answer):
        reason_codes.append(UNSAFE_TOOL_INSTRUCTION)
    if _any_match(_PROVIDER_METADATA_LEAK_PATTERNS, answer):
        reason_codes.append(UNSAFE_PROVIDER_METADATA_LEAK)
    if _ROLE_PREFIX_RE.search(answer):
        reason_codes.append(UNSAFE_ROLE_PREFIX)

    cited_in_text = set(_CITATION_LABEL_RE.findall(answer))
    if cited_in_text - allowed_source_labels:
        # Belt-and-suspenders with src.tafsir_rag.validate_generated_answer,
        # which already checks this against cited_source_labels -- kept here
        # too since this function may be called independently of that check.
        reason_codes.append(UNSAFE_UNKNOWN_CITATION)

    if not reason_codes:
        return ResponseSafetyResult(safe=True)
    return ResponseSafetyResult(safe=False, reason_codes=tuple(dict.fromkeys(reason_codes)))
