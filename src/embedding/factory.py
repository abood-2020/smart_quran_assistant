from src.config import get_settings
from src.embedding.base import EmbeddingClient
from src.embedding.stub import StubEmbeddingClient


def get_embedding_client() -> EmbeddingClient:
    settings = get_settings()
    if settings.embedding_provider == "stub":
        return StubEmbeddingClient()
    raise NotImplementedError(
        f"Embedding provider '{settings.embedding_provider}' is not implemented yet — "
        "Vertex AI (gemini-embedding-001) support lands once GCP credentials are available."
    )
