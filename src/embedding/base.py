from abc import ABC, abstractmethod


class EmbeddingClient(ABC):
    """Shared interface for all embedding providers (stub, Vertex AI, ...).

    `task_type` is an optional hint some real providers use to bias the embedding
    space for how the text will be used (e.g. Vertex AI's RETRIEVAL_QUERY,
    RETRIEVAL_DOCUMENT, SEMANTIC_SIMILARITY). It defaults to None so existing
    callers that never pass it keep working unchanged; a provider that doesn't
    need the distinction (like the stub) simply ignores it."""

    dimension: int
    # Identity tags every concrete provider must set — used to tag stored
    # embeddings (src/db/models.py::TafsirChunkRecord) so vectors from different
    # providers/models are never compared against each other at search time.
    provider_name: str
    model_name: str

    @abstractmethod
    async def embed_texts(self, texts: list[str], *, task_type: str | None = None) -> list[list[float]]: ...

    async def embed_text(self, text: str, *, task_type: str | None = None) -> list[float]:
        return (await self.embed_texts([text], task_type=task_type))[0]
