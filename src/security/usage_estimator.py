"""Token usage estimation (Part 19). Reuses the project's existing
approximate token counter (ingestion/sentence_chunker.py::count_tokens --
word_count * TOKEN_ESTIMATE_FACTOR) rather than introducing a second one.

Honest limitation: neither GenerationProvider (src/tafsir_generation.py) nor
EmbeddingClient (src/embedding/base.py) currently returns provider-reported
token-usage metadata anywhere in this codebase — plumbing that through is out
of scope for this task (it would mean changing the GenerationProvider/
EmbeddingClient interfaces and every implementation). Every TokenEstimate this
module produces today therefore has basis="estimated"; the "actual" basis
path exists and is exercised in tests, ready for real provider usage metadata
once a provider surfaces it, but is not reachable via any current call site.
Never claim these estimates are exact — see TokenEstimate.basis and
docs/tafsir-security.md.
"""

from ingestion.sentence_chunker import count_tokens
from src.security.schemas import TokenEstimate


class UsageEstimator:
    def estimate_question_tokens(self, question: str) -> TokenEstimate:
        return TokenEstimate(value=count_tokens(question), basis="estimated")

    def estimate_context_tokens(self, context: str) -> TokenEstimate:
        return TokenEstimate(value=count_tokens(context), basis="estimated")

    def estimate_generation_output_tokens(self, *, max_output_tokens: int) -> TokenEstimate:
        """A conservative reservation for quota purposes -- assumes the
        generation call could use its full configured output budget. The
        quota service replaces this with the (currently always estimated,
        see module docstring) actual output size once generation completes."""
        return TokenEstimate(value=max_output_tokens, basis="estimated")

    def finalize_output_tokens(
        self, *, answer_text: str, provider_reported_tokens: int | None = None
    ) -> TokenEstimate:
        if provider_reported_tokens is not None:
            return TokenEstimate(value=provider_reported_tokens, basis="actual")
        return TokenEstimate(value=count_tokens(answer_text), basis="estimated")
