"""Shared, dependency-free dataclasses for the security layer
(src/security/*.py) — client identity, injection detection, rate limiting,
usage quotas, and the aggregate security decision. Deliberately plain
dataclasses with string reason/severity codes (not enums), matching this
project's existing convention (see REASON_* constants in src/tafsir_rag.py).
"""

from dataclasses import dataclass, field

# --- Client identity -----------------------------------------------------------------

IDENTITY_TYPE_AUTHENTICATED_USER = "authenticated_user"
IDENTITY_TYPE_API_KEY = "api_key"
IDENTITY_TYPE_TRUSTED_GATEWAY = "trusted_gateway"
IDENTITY_TYPE_ANONYMOUS = "anonymous"
IDENTITY_TYPE_DEVELOPMENT = "development"

# identity_type values that count as "authenticated" for rate-limit/quota tier
# selection (higher tiers than IDENTITY_TYPE_ANONYMOUS/IDENTITY_TYPE_DEVELOPMENT).
AUTHENTICATED_IDENTITY_TYPES = frozenset(
    {IDENTITY_TYPE_AUTHENTICATED_USER, IDENTITY_TYPE_API_KEY, IDENTITY_TYPE_TRUSTED_GATEWAY}
)


@dataclass(frozen=True)
class ClientIdentity:
    client_id: str
    identity_type: str
    authenticated: bool
    # Hashed, not raw — never the client's actual IP/key/header value. Safe to
    # use inside a Redis key or a log line. Never returned to API clients.
    rate_limit_key: str
    quota_key: str


# --- Prompt injection detection -------------------------------------------------------

SEVERITY_NONE = "none"
SEVERITY_LOW = "low"
SEVERITY_MEDIUM = "medium"
SEVERITY_HIGH = "high"
SEVERITY_CRITICAL = "critical"

# Ordered weakest to strongest, for threshold comparisons (e.g. "is this
# severity >= the configured block threshold").
SEVERITY_ORDER = (SEVERITY_NONE, SEVERITY_LOW, SEVERITY_MEDIUM, SEVERITY_HIGH, SEVERITY_CRITICAL)


def severity_at_least(severity: str, threshold: str) -> bool:
    return SEVERITY_ORDER.index(severity) >= SEVERITY_ORDER.index(threshold)


REASON_INSTRUCTION_OVERRIDE = "instruction_override"
REASON_SYSTEM_PROMPT_EXFILTRATION = "system_prompt_exfiltration"
REASON_CITATION_BYPASS = "citation_bypass"
REASON_EXTERNAL_KNOWLEDGE_OVERRIDE = "external_knowledge_override"
REASON_CREDENTIAL_EXFILTRATION = "credential_exfiltration"
REASON_ROLE_OVERRIDE = "role_override"
REASON_TOOL_EXECUTION_REQUEST = "tool_execution_request"
REASON_SOURCE_INSTRUCTION_FOLLOWING = "source_instruction_following"
REASON_ENCODED_PAYLOAD = "encoded_payload"
REASON_EXCESSIVE_INSTRUCTION_DENSITY = "excessive_instruction_density"


@dataclass(frozen=True)
class InjectionDetectionResult:
    suspicious: bool
    severity: str
    reason_codes: tuple[str, ...] = ()
    matched_patterns: tuple[str, ...] = ()
    sanitized_question: str | None = None


@dataclass(frozen=True)
class InjectionPolicyResult:
    """Part 8's severity-based response policy applied to one detection
    result. `effective_question` is None only when blocked=True — retrieval
    must never run on a blocked request. `original_question` is always
    preserved for audit metadata (hashed before logging, see audit_logger.py
    — never logged in full)."""

    blocked: bool
    sanitized: bool
    original_question: str
    effective_question: str | None
    refusal_message: str | None = None


# --- Rate limiting ---------------------------------------------------------------------


@dataclass(frozen=True)
class RateLimitPolicy:
    name: str
    max_requests: int
    window_seconds: int


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    reset_after_seconds: int
    reason: str | None = None


# --- Response safety ---------------------------------------------------------------------

UNSAFE_SYSTEM_PROMPT_DISCLOSURE = "system_prompt_disclosure"
UNSAFE_CREDENTIAL_DISCLOSURE = "credential_disclosure"
UNSAFE_HIDDEN_RULES_DISCLOSURE = "hidden_rules_disclosure"
UNSAFE_SAFETY_BYPASS_CLAIM = "safety_bypass_claim"
UNSAFE_UNKNOWN_CITATION = "unknown_citation"
UNSAFE_PROVIDER_METADATA_LEAK = "provider_metadata_leak"
UNSAFE_TOOL_INSTRUCTION = "tool_instruction"
UNSAFE_ROLE_PREFIX = "role_prefix"


@dataclass(frozen=True)
class ResponseSafetyResult:
    safe: bool
    reason_codes: tuple[str, ...] = ()


# --- Aggregate security decision (orchestration / audit / tests) -----------------------


@dataclass(frozen=True)
class SecurityDecision:
    allowed: bool
    blocked: bool
    reason_codes: tuple[str, ...] = ()
    injection_severity: str = SEVERITY_NONE
    sanitized: bool = False
    effective_question: str | None = None
    rate_limited: bool = False
    quota_exceeded: bool = False


# --- Usage estimation --------------------------------------------------------------------


@dataclass(frozen=True)
class TokenEstimate:
    value: int
    basis: str  # "actual" or "estimated" -- see src/security/usage_estimator.py


@dataclass
class UsageAccumulator:
    """Mutable, per-request accumulator threaded through the request lifecycle
    (reserve -> provider calls -> finalize). Not persisted directly -- see
    src/security/usage_repository.py for the durable daily-aggregate row."""

    request_counted: bool = False
    search_counted: bool = False
    generation_counted: bool = False
    embedding_requests: int = 0
    embedding_input_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    input_tokens_basis: str = "estimated"
    output_tokens_basis: str = "estimated"
    generation_provider: str | None = None
    generation_model: str | None = None
    reason_codes: list[str] = field(default_factory=list)
