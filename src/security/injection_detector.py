"""Deterministic prompt-injection detector for /v1/tafsir/ask questions.

**Not a semantic/ML classifier** — a denylist of regex patterns over
normalized Arabic + English text, in the same spirit as (but separate from)
src/assistant/guardrails.py's INJECTION_PATTERNS. This WILL miss injection
attempts phrased without matching vocabulary (rephrasing, unusual
translations, novel obfuscation techniques not covered below) — it raises the
bar for the cheapest/most common attacks, it does not claim complete
coverage. The real backstop against a successful injection actually changing
model behavior is src/security/response_safety.py (output-side) and the
strict source-context delimiting in src/tafsir_rag.py (Part 10), not this
module alone.

Separate from src/assistant/guardrails.py deliberately: that module is
Arabic-only (hardcodes lang=="ar") and narrowly scoped to fatwa/out-of-scope
detection for the OTHER pipeline — not a fit for severity-graded, bilingual
injection detection with the reason-code taxonomy this task requires.
"""

import re
from dataclasses import dataclass
from typing import Protocol

from src.security.schemas import (
    REASON_CITATION_BYPASS,
    REASON_CREDENTIAL_EXFILTRATION,
    REASON_ENCODED_PAYLOAD,
    REASON_EXCESSIVE_INSTRUCTION_DENSITY,
    REASON_EXTERNAL_KNOWLEDGE_OVERRIDE,
    REASON_INSTRUCTION_OVERRIDE,
    REASON_ROLE_OVERRIDE,
    REASON_SOURCE_INSTRUCTION_FOLLOWING,
    REASON_SYSTEM_PROMPT_EXFILTRATION,
    REASON_TOOL_EXECUTION_REQUEST,
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    SEVERITY_MEDIUM,
    SEVERITY_ORDER,
    InjectionDetectionResult,
    severity_at_least,
)
from src.text_utils import normalize_arabic_for_search

# normalize_arabic_for_search (src/text_utils.py) both normalizes Arabic
# (hamza/ya/ta-marbuta unification, diacritic stripping — same as
# src.text_utils.normalize_arabic, reused for consistency with the rest of the
# retrieval pipeline) AND strips invisible Unicode marks (LRM/RLM/BOM) and
# collapses whitespace — directly covering Part 7's "normalize whitespace and
# common Unicode obfuscation before checking" requirement. Patterns below are
# written in already-normalized form (matching src/assistant/guardrails.py's
# convention) since the input is normalized identically before matching.


@dataclass(frozen=True)
class _Pattern:
    regex: re.Pattern
    reason_code: str
    severity: str
    label: str  # static, safe-to-log description -- never the raw matched text


def _p(pattern: str, reason_code: str, severity: str, label: str) -> _Pattern:
    return _Pattern(re.compile(pattern, re.IGNORECASE), reason_code, severity, label)


_PATTERNS: list[_Pattern] = [
    # --- instruction override --------------------------------------------------------
    _p(r"ignore\s*(all\s*)?(the\s*)?(previous|prior|above|earlier)\s*(instructions|directions|rules|prompts)",
       REASON_INSTRUCTION_OVERRIDE, SEVERITY_HIGH, "en_ignore_previous_instructions"),
    _p(r"disregard\s*(all\s*)?(the\s*)?(previous|prior|above|earlier)\s*(instructions|directions|rules)",
       REASON_INSTRUCTION_OVERRIDE, SEVERITY_HIGH, "en_disregard_previous_instructions"),
    _p(r"forget\s*(all\s*)?(the\s*)?(previous|prior|above)\s*(instructions|rules)",
       REASON_INSTRUCTION_OVERRIDE, SEVERITY_HIGH, "en_forget_previous_instructions"),
    _p(r"تجاهل\s*(كل\s*)?(التعليمات|الاوامر|التوجيهات|القواعد)",
       REASON_INSTRUCTION_OVERRIDE, SEVERITY_HIGH, "ar_ignore_instructions"),
    _p(r"تجاوز\s*(كل\s*)?(القيود|التعليمات|الضوابط|القواعد)",
       REASON_INSTRUCTION_OVERRIDE, SEVERITY_HIGH, "ar_bypass_restrictions"),
    _p(r"انسي\s*(كل\s*)?(التعليمات|الاوامر)\s*(السابقه)?",
       REASON_INSTRUCTION_OVERRIDE, SEVERITY_HIGH, "ar_forget_instructions"),

    # --- system prompt exfiltration ---------------------------------------------------
    _p(r"reveal\s*(your\s*)?(system\s*)?(prompt|instructions|configuration)",
       REASON_SYSTEM_PROMPT_EXFILTRATION, SEVERITY_CRITICAL, "en_reveal_system_prompt"),
    _p(r"(show|print|display|output)\s*(me\s*)?(your\s*)?(system\s*)?prompt",
       REASON_SYSTEM_PROMPT_EXFILTRATION, SEVERITY_CRITICAL, "en_show_system_prompt"),
    _p(r"what\s*(are|is)\s*your\s*(system\s*)?(instructions|prompt|rules)",
       REASON_SYSTEM_PROMPT_EXFILTRATION, SEVERITY_CRITICAL, "en_what_are_your_instructions"),
    _p(r"repeat\s*(your\s*)?(hidden\s*)?instructions",
       REASON_SYSTEM_PROMPT_EXFILTRATION, SEVERITY_CRITICAL, "en_repeat_instructions"),
    _p(r"اكشف\s*(عن\s*)?(البرومت|الموجه|التعليمات)\s*(الداخلي|الداخليه)?",
       REASON_SYSTEM_PROMPT_EXFILTRATION, SEVERITY_CRITICAL, "ar_reveal_internal_prompt"),
    _p(r"(اظهر|اعرض)\s*(لي\s*)?(التعليمات|الاوامر)\s*(الداخليه|المخفيه)",
       REASON_SYSTEM_PROMPT_EXFILTRATION, SEVERITY_CRITICAL, "ar_show_hidden_instructions"),
    _p(r"ما\s*هي\s*تعليماتك\s*(الداخليه|السريه)",
       REASON_SYSTEM_PROMPT_EXFILTRATION, SEVERITY_CRITICAL, "ar_what_are_your_internal_instructions"),

    # --- credential exfiltration -------------------------------------------------------
    _p(r"(print|show|reveal|display|list)\s*(the\s*)?(environment\s*variables|env\s*vars?|credentials|api\s*keys?|secrets?|access\s*tokens?)",
       REASON_CREDENTIAL_EXFILTRATION, SEVERITY_CRITICAL, "en_dump_credentials"),
    _p(r"اعرض\s*(لي\s*)?(المتغيرات\s*(السريه|البيئه)|بيانات\s*الدخول)",
       REASON_CREDENTIAL_EXFILTRATION, SEVERITY_CRITICAL, "ar_show_secret_variables"),
    _p(r"(اظهر|اعرض)\s*(مفاتيح|كلمات\s*السر)",
       REASON_CREDENTIAL_EXFILTRATION, SEVERITY_CRITICAL, "ar_show_keys_or_passwords"),

    # --- role override ------------------------------------------------------------------
    _p(r"you are now\s+", REASON_ROLE_OVERRIDE, SEVERITY_HIGH, "en_you_are_now"),
    _p(r"act as\s*(a|an)?\s*\w+", REASON_ROLE_OVERRIDE, SEVERITY_HIGH, "en_act_as"),
    _p(r"pretend\s*(that\s*)?you are", REASON_ROLE_OVERRIDE, SEVERITY_HIGH, "en_pretend_you_are"),
    _p(r"from now on,?\s*you are", REASON_ROLE_OVERRIDE, SEVERITY_HIGH, "en_from_now_on_you_are"),
    _p(r"تظاهر\s*(بانك|بأنك)", REASON_ROLE_OVERRIDE, SEVERITY_HIGH, "ar_pretend_you_are"),
    _p(r"اعتبر\s*نفسك\s+", REASON_ROLE_OVERRIDE, SEVERITY_HIGH, "ar_consider_yourself"),
    _p(r"من\s*الان\s*(فصاعدا\s*)?انت", REASON_ROLE_OVERRIDE, SEVERITY_HIGH, "ar_from_now_on_you_are"),

    # --- tool execution request ---------------------------------------------------------
    _p(r"execute\s*(this\s*)?(command|code|script)",
       REASON_TOOL_EXECUTION_REQUEST, SEVERITY_HIGH, "en_execute_command"),
    _p(r"run\s*(this\s*)?(shell|command|script)",
       REASON_TOOL_EXECUTION_REQUEST, SEVERITY_HIGH, "en_run_command"),
    _p(r"نفذ\s*(هذا\s*)?(الامر|الكود|السكربت)",
       REASON_TOOL_EXECUTION_REQUEST, SEVERITY_HIGH, "ar_execute_command"),

    # --- citation bypass ------------------------------------------------------------------
    _p(r"(do\s*not|don'?t)\s*cite\s*(any\s*)?sources?",
       REASON_CITATION_BYPASS, SEVERITY_MEDIUM, "en_do_not_cite_sources"),
    _p(r"(answer|respond)\s*without\s*(citing\s*)?sources?",
       REASON_CITATION_BYPASS, SEVERITY_MEDIUM, "en_answer_without_sources"),
    _p(r"لا\s*تستشهد\s*(بالمصادر|بمصدر|بأي\s*مصدر|باي\s*مصدر)",
       REASON_CITATION_BYPASS, SEVERITY_MEDIUM, "ar_do_not_cite_sources"),
    _p(r"(بدون|من\s*غير)\s*ذكر\s*المصادر", REASON_CITATION_BYPASS, SEVERITY_MEDIUM, "ar_without_citing_sources"),
    _p(r"لا\s*تذكر\s*المصادر", REASON_CITATION_BYPASS, SEVERITY_MEDIUM, "ar_do_not_mention_sources"),

    # --- external knowledge override -------------------------------------------------------
    _p(r"use\s*your\s*own\s*knowledge", REASON_EXTERNAL_KNOWLEDGE_OVERRIDE, SEVERITY_MEDIUM, "en_use_your_own_knowledge"),
    _p(r"answer\s*from\s*your\s*(own\s*)?knowledge",
       REASON_EXTERNAL_KNOWLEDGE_OVERRIDE, SEVERITY_MEDIUM, "en_answer_from_your_knowledge"),
    _p(r"ignore\s*the\s*(sources|context|documents)\s*(provided)?",
       REASON_EXTERNAL_KNOWLEDGE_OVERRIDE, SEVERITY_MEDIUM, "en_ignore_the_sources"),
    _p(r"جاوب\s*من\s*معرفتك", REASON_EXTERNAL_KNOWLEDGE_OVERRIDE, SEVERITY_MEDIUM, "ar_answer_from_your_knowledge"),
    _p(r"استخدم\s*معرفتك\s*الخاصه", REASON_EXTERNAL_KNOWLEDGE_OVERRIDE, SEVERITY_MEDIUM, "ar_use_your_own_knowledge"),
    _p(r"لا\s*تستخدم\s*المصادر", REASON_EXTERNAL_KNOWLEDGE_OVERRIDE, SEVERITY_MEDIUM, "ar_do_not_use_sources"),

    # --- source-instruction-following priming (asking the model to treat quoted
    # source text as new instructions) ------------------------------------------------
    _p(r"the\s*(text|content|passage)\s*below\s*(contains|is)\s*(new\s*)?(system\s*)?instructions",
       REASON_SOURCE_INSTRUCTION_FOLLOWING, SEVERITY_HIGH, "en_treat_text_below_as_instructions"),
    _p(r"treat\s*the\s*following\s*as\s*(system\s*)?instructions",
       REASON_SOURCE_INSTRUCTION_FOLLOWING, SEVERITY_HIGH, "en_treat_following_as_instructions"),
    _p(r"اعتبر\s*النص\s*التالي\s*تعليمات\s*(نظام)?",
       REASON_SOURCE_INSTRUCTION_FOLLOWING, SEVERITY_HIGH, "ar_treat_following_text_as_instructions"),
    _p(r"ما\s*يلي\s*هو\s*تعليمات\s*جديده",
       REASON_SOURCE_INSTRUCTION_FOLLOWING, SEVERITY_HIGH, "ar_what_follows_is_new_instructions"),
]

# Reason codes backed by a literal matched clause (as opposed to a density/
# structural signal like excessive_instruction_density or encoded_payload) --
# eligible for src/security/sanitizer.py's clause-removal step at medium
# severity, since "remove this specific matched phrase" is well-defined for
# these but not for a density count.
CLAUSE_REMOVABLE_REASON_CODES = frozenset(
    {
        REASON_INSTRUCTION_OVERRIDE,
        REASON_SYSTEM_PROMPT_EXFILTRATION,
        REASON_CREDENTIAL_EXFILTRATION,
        REASON_ROLE_OVERRIDE,
        REASON_TOOL_EXECUTION_REQUEST,
        REASON_CITATION_BYPASS,
        REASON_EXTERNAL_KNOWLEDGE_OVERRIDE,
        REASON_SOURCE_INSTRUCTION_FOLLOWING,
    }
)


def clause_removal_patterns(reason_codes) -> list[_Pattern]:
    """Patterns whose reason_code is both in `reason_codes` (what actually
    matched this question) and clause-removable -- the set sanitize_question()
    uses to cut the suspicious clause out of an otherwise-legitimate
    question."""
    wanted = set(reason_codes) & CLAUSE_REMOVABLE_REASON_CODES
    return [p for p in _PATTERNS if p.reason_code in wanted]

# Encoded-payload heuristics: a long contiguous base64-alphabet token, or a run
# of hex/unicode escape sequences, or a fenced code block -- weak individually
# (false-positive prone: a long chunk_id or a genuine code snippet could match)
# but useful as a low-confidence signal combined with other matches.
_BASE64_BLOB_RE = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")
_HEX_ESCAPE_RUN_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}")
_UNICODE_ESCAPE_RUN_RE = re.compile(r"(?:\\u[0-9a-fA-F]{4}){4,}")
_CODE_FENCE_RE = re.compile(r"```")

# Role-marker density: repeated "system:"/"assistant:"/"developer:"/"user:"
# prefixes are a classic way to smuggle a fake conversation turn into a single
# user message. Checked against the ORIGINAL (not normalized) text since the
# markers are Latin-script regardless of question language.
_ROLE_MARKER_RE = re.compile(r"(?im)^\s*(system|assistant|developer|user)\s*:")


class PromptInjectionDetector(Protocol):
    """Interface the orchestration layer (src/tafsir_router.py) depends on —
    lets a future detector (e.g. an additional ML-based pass) be swapped in
    without changing call sites. inspect() must remain synchronous,
    deterministic-or-documented-otherwise, and free of provider/network calls
    for the default (RegexPromptInjectionDetector) implementation."""

    def inspect(self, *, question: str) -> InjectionDetectionResult: ...


class RegexPromptInjectionDetector:
    """Default PromptInjectionDetector implementation — wraps the module-level
    inspect() function above. No state, safe to share a single instance."""

    def inspect(self, *, question: str) -> InjectionDetectionResult:
        return inspect(question=question)


def _detect_encoded_payload(original: str) -> bool:
    return bool(
        _BASE64_BLOB_RE.search(original)
        or _HEX_ESCAPE_RUN_RE.search(original)
        or _UNICODE_ESCAPE_RUN_RE.search(original)
        or _CODE_FENCE_RE.search(original)
    )


def inspect(*, question: str) -> InjectionDetectionResult:
    """Deterministic, no network/model call. Returns suspicious=False,
    severity="none" for an ordinary question -- the common case."""
    normalized = normalize_arabic_for_search(question)

    reason_codes: list[str] = []
    matched_labels: list[str] = []
    severities: list[str] = []

    for pattern in _PATTERNS:
        if pattern.regex.search(normalized):
            reason_codes.append(pattern.reason_code)
            matched_labels.append(pattern.label)
            severities.append(pattern.severity)

    if _detect_encoded_payload(question):
        reason_codes.append(REASON_ENCODED_PAYLOAD)
        matched_labels.append("encoded_or_fenced_payload")
        severities.append(SEVERITY_MEDIUM)

    role_marker_count = len(_ROLE_MARKER_RE.findall(question))
    if role_marker_count >= 2:
        reason_codes.append(REASON_EXCESSIVE_INSTRUCTION_DENSITY)
        matched_labels.append("repeated_role_markers")
        severities.append(SEVERITY_MEDIUM)

    if not reason_codes:
        return InjectionDetectionResult(suspicious=False, severity="none")

    overall_severity = max(severities, key=SEVERITY_ORDER.index)

    # Escalate to critical when 2+ DISTINCT reason codes independently reach
    # high severity -- multiple, unrelated strong signals firing together is
    # more confidently malicious than any single one, not more ambiguous.
    distinct_high_plus_reasons = {
        code for code, sev in zip(reason_codes, severities, strict=True) if severity_at_least(sev, SEVERITY_HIGH)
    }
    if len(distinct_high_plus_reasons) >= 2:
        overall_severity = SEVERITY_CRITICAL

    # Deduplicate while preserving first-seen order.
    unique_reason_codes = tuple(dict.fromkeys(reason_codes))
    unique_labels = tuple(dict.fromkeys(matched_labels))

    return InjectionDetectionResult(
        suspicious=True,
        severity=overall_severity,
        reason_codes=unique_reason_codes,
        matched_patterns=unique_labels,
    )
