from src.assistant.passage_selection import select_best_passage
from src.assistant.schemas import RetrievedChunk
from src.generation.base import GenerationClient


class StubGenerationClient(GenerationClient):
    """Deterministic extractive stub: picks the single best-matching sentence-level
    passage across ALL retrieved chunks (src/assistant/passage_selection.py) instead
    of blindly returning the first chunk verbatim. This trivially satisfies
    "no hallucination" since the output is always a literal excerpt of a retrieved
    source, and citations are scoped to only the chunk actually used. Still not real
    synthesis — swap for a real Vertex AI (Gemini) client once GCP credentials are
    available; the grounded-generation orchestration in src/assistant/generator.py
    does not need to change.
    """

    async def generate(
        self, question: str, lang: str, context_chunks: list[RetrievedChunk]
    ) -> tuple[str, list[RetrievedChunk]]:
        selection = select_best_passage(context_chunks, question)
        if selection is None:
            return "", []
        return selection.text, [selection.chunk]
