from abc import ABC, abstractmethod

from src.assistant.schemas import RetrievedChunk


class GenerationClient(ABC):
    @abstractmethod
    async def generate(
        self, question: str, lang: str, context_chunks: list[RetrievedChunk]
    ) -> tuple[str, list[RetrievedChunk]]:
        """Returns (answer_text, chunks_actually_used) — used_chunks lets callers
        cite only the evidence the answer relies on, not every retrieved chunk."""
        ...
