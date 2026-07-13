from src.config import get_settings
from src.generation.base import GenerationClient
from src.generation.stub import StubGenerationClient


def get_generation_client() -> GenerationClient:
    settings = get_settings()
    if settings.generation_provider == "stub":
        return StubGenerationClient()
    raise NotImplementedError(
        f"Generation provider '{settings.generation_provider}' is not implemented yet — "
        "Vertex AI (Gemini) support lands once GCP credentials are available."
    )
