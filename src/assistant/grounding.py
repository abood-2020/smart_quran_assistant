from src.assistant.generator import NOT_FOUND_MESSAGE
from src.assistant.schemas import RetrievedChunk
from src.text_utils import extract_words

OVERLAP_THRESHOLD = 0.8


def _words(text: str) -> set[str]:
    return set(extract_words(text))


def is_not_found_message(answer: str, lang: str) -> bool:
    return answer.strip() == NOT_FOUND_MESSAGE.get(lang, NOT_FOUND_MESSAGE["ar"]).strip()


def check_grounding(answer: str, lang: str, context_chunks: list[RetrievedChunk]) -> bool:
    """Heuristic lexical-overlap grounding check: verifies the answer's vocabulary is
    substantially drawn from the retrieved context, catching obvious hallucination or
    off-context drift. This deterministic baseline works without an LLM call; once a
    real generative model is in place it can be paired with (or replaced by) a
    stronger NLI-style entailment check.
    """
    if is_not_found_message(answer, lang):
        return True  # a transparent refusal is trivially grounded — nothing to verify

    if not context_chunks:
        return False

    context_words: set[str] = set()
    for chunk in context_chunks:
        context_words |= _words(chunk.chunk_text)

    answer_words = _words(answer)
    if not answer_words:
        return False

    overlap = len(answer_words & context_words) / len(answer_words)
    return overlap >= OVERLAP_THRESHOLD
