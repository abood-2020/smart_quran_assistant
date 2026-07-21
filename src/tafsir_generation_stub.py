"""Deterministic stub GenerationProvider for tests, offline development, and API
contract verification without Google Cloud access.

Does NOT perform real language understanding or synthesis. Given the
deterministic context format produced by src/tafsir_rag.py::format_grounded_context,
it picks the single most lexically-relevant labeled source (via the project's
existing IDF-weighted tokenizer — src/embedding/idf.py, the same one
src/assistant/retriever.py uses) and returns that source's own text verbatim as
the "answer", citing exactly that one label. This is a predictable
pipeline-verification fixture, not production-quality generation — swap for
VertexGenerationProvider once GCP credentials are available; the orchestration in
src/tafsir_rag.py does not need to change.
"""

from src.embedding.idf import load_idf_stats, tokenize
from src.tafsir_generation import GeneratedClaim, GeneratedGroundedAnswer, GenerationProvider
from src.tafsir_rag import parse_grounded_context


def _lexical_overlap(query_words: set[str], text_words: set[str], idf: dict[str, float], max_idf: float) -> float:
    if not query_words:
        return 0.0
    query_idf_sum = sum(idf.get(w, max_idf) for w in query_words)
    if query_idf_sum == 0:
        return 0.0
    matched_idf_sum = sum(idf.get(w, max_idf) for w in (query_words & text_words))
    return matched_idf_sum / query_idf_sum


class StubGenerationProvider(GenerationProvider):
    provider_name = "stub"
    model_name = "stub"

    async def generate_grounded_answer(
        self, *, question: str, context: str, source_labels: list, language: str
    ) -> GeneratedGroundedAnswer:
        if not source_labels:
            return GeneratedGroundedAnswer(
                claims=(), final_answer="", cited_source_labels=(), sufficient_evidence=False,
                refusal_reason="no_relevant_sources", language=language,
            )

        sections = parse_grounded_context(context)
        idf_stats = load_idf_stats()
        idf, max_idf = idf_stats["idf"], idf_stats["max_idf"]
        question_words = set(tokenize(question))

        best_label: str | None = None
        best_score = -1.0
        for label in source_labels:
            text = sections.get(label, "")
            score = _lexical_overlap(question_words, set(tokenize(text)), idf, max_idf)
            if score > best_score:
                best_score = score
                best_label = label

        if best_label is None or best_score <= 0:
            return GeneratedGroundedAnswer(
                claims=(), final_answer="", cited_source_labels=(), sufficient_evidence=False,
                refusal_reason="insufficient_source_detail", language=language,
            )

        answer_text = sections[best_label]
        return GeneratedGroundedAnswer(
            claims=(GeneratedClaim(text=answer_text, source_labels=(best_label,)),),
            final_answer=f"{answer_text} [{best_label}]",
            cited_source_labels=(best_label,),
            sufficient_evidence=True,
            refusal_reason=None,
            language=language,
        )
