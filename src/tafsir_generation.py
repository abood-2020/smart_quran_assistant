"""Generation-provider abstraction for grounded Tafsir answers.

Separate from src/generation/ (GenerationClient/StubGenerationClient) — the
existing abstraction behind /v1/assistant/ask. That one is tied to
RetrievedChunk/rag_chunks and its stub does purely extractive passage selection
(returns a literal excerpt, no structured citations). This module's shape —
structured claims, explicit source labels like [S1], a sufficient_evidence flag,
a normalized refusal_reason — doesn't fit that interface, so it's a new,
independent abstraction rather than a retrofit. src/generation/ is untouched.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field


class GenerationProviderError(RuntimeError):
    """A provider-level failure (timeout, API/SDK error, malformed response) —
    distinct from a grounding refusal, which is a normal outcome the provider
    reports through GeneratedGroundedAnswer.sufficient_evidence=False, not an
    exception."""


@dataclass(frozen=True)
class GeneratedClaim:
    text: str
    source_labels: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class GeneratedGroundedAnswer:
    """Raw structured output from a GenerationProvider — NOT yet validated
    against the actual allowed source labels (see src/tafsir_rag.py::
    validate_generated_answer). Provider-specific response objects (a Vertex AI
    SDK response, an HTTP client response, ...) must never leak past this
    boundary into the RAG orchestration layer."""

    claims: tuple[GeneratedClaim, ...]
    final_answer: str
    cited_source_labels: tuple[str, ...]
    sufficient_evidence: bool
    refusal_reason: str | None
    language: str


class GenerationProvider(ABC):
    provider_name: str
    model_name: str

    @abstractmethod
    async def generate_grounded_answer(
        self,
        *,
        question: str,
        context: str,
        source_labels: Sequence[str],
        language: str,
    ) -> GeneratedGroundedAnswer:
        """`context` is the already-formatted, delimited evidence block (see
        src/tafsir_rag.py::format_grounded_context) — never raw, un-delimited
        chunk text. `source_labels` are the ONLY labels ([S1], [S2], ...) the
        model may cite; the provider must not invent new ones. Raises
        GenerationProviderError on provider failure — never returns a fabricated
        answer on error."""
        ...
