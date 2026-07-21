from functools import lru_cache

from src.config import get_settings
from src.embedding.base import EmbeddingClient
from src.embedding.stub import StubEmbeddingClient


@lru_cache
def get_embedding_client() -> EmbeddingClient:
    """Cached per process — embedding clients (especially Vertex AI, which loads a
    model handle) must not be constructed per-request."""
    settings = get_settings()

    if settings.embedding_provider == "stub":
        return StubEmbeddingClient(dimension=settings.embedding_dimensions)

    if settings.embedding_provider == "vertex":
        from src.embedding.vertex import VertexEmbeddingClient

        return VertexEmbeddingClient(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dimensions,
            project=settings.google_cloud_project or None,
            location=settings.google_cloud_location or None,
        )

    raise NotImplementedError(
        f"Embedding provider '{settings.embedding_provider}' is not implemented — "
        "supported values are 'stub' and 'vertex'."
    )
