"""Provider selection for grounded Tafsir generation (src/tafsir_generation.py).

Separate from src/generation/factory.py (the OTHER, existing generation-provider
factory for /v1/assistant/ask) — same reasoning as src/tafsir_generation.py's
module docstring. TAFSIR_GENERATION_PROVIDER never silently falls back to stub
when "vertex" is selected but misconfigured/unavailable — it fails loudly, since
a silent fallback in a religious-answer pipeline would be worse than an error.
"""

from functools import lru_cache

from src.config import get_settings
from src.tafsir_generation import GenerationProvider
from src.tafsir_generation_stub import StubGenerationProvider


@lru_cache
def get_tafsir_generation_provider() -> GenerationProvider:
    """Cached per process — a real provider (Vertex AI) must not be constructed
    per-request."""
    settings = get_settings()

    if settings.tafsir_generation_provider == "stub":
        return StubGenerationProvider()

    if settings.tafsir_generation_provider == "vertex":
        from src.tafsir_generation_vertex import VertexGenerationProvider

        return VertexGenerationProvider(
            model_name=settings.tafsir_generation_model,
            temperature=settings.tafsir_generation_temperature,
            max_output_tokens=settings.tafsir_generation_max_output_tokens,
            timeout_seconds=settings.tafsir_generation_timeout_seconds,
            project=settings.google_cloud_project or None,
            location=settings.google_cloud_location or None,
        )

    raise NotImplementedError(
        f"Generation provider '{settings.tafsir_generation_provider}' is not implemented — "
        "supported values are 'stub' and 'vertex'."
    )
