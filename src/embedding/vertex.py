"""Vertex AI (gemini-embedding-001) embedding provider.

Requirements to actually use this in a running process:
- `pip install -e ".[gcp]"` (installs google-cloud-aiplatform)
- Google Application Default Credentials (`gcloud auth application-default login`
  locally, or a service-account-attached identity in Cloud Run/GCE) — no API keys
  in code or config, per project convention.
- GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION set (see .env.example).

Verified against a real Vertex AI endpoint (project mushaf-dev) on 2026-07-17:
returns correctly-shaped 768-dim vectors once output_dimensionality is passed
explicitly (see _embed_batch — gemini-embedding-001 otherwise defaults to
3072 dims, which _validate_dimensions correctly rejected before this was
fixed). Also covered by mocked unit tests (tests/test_embedding_vertex.py)
that inject a fake model object, for the retry/batching/validation logic.

Note: vertexai.language_models.TextEmbeddingModel is marked deprecated by
Google (removal ~June 2026) in favor of the newer google-genai SDK — this
client still works today but will need migrating before that date.
"""

import asyncio
import logging
from typing import Any

from src.embedding.base import EmbeddingClient

logger = logging.getLogger(__name__)

# Vertex AI's embedding batch endpoint documents a limit around this many texts per
# call; keep a safety margin below it rather than probing the exact ceiling.
MAX_BATCH_SIZE = 250
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 1.0

# Used when a caller doesn't specify task_type. SEMANTIC_SIMILARITY is the most
# generically appropriate choice (symmetric text-vs-text comparison) when the
# caller isn't specifically doing asymmetric query/document retrieval.
DEFAULT_TASK_TYPE = "SEMANTIC_SIMILARITY"


class VertexEmbeddingDimensionError(RuntimeError):
    """Raised when Vertex AI returns a vector whose length doesn't match the
    configured dimension — a model/config mismatch that must never be silently
    accepted, since it would corrupt any downstream vector comparison."""


def _load_vertex_sdk() -> tuple[Any, Any]:
    """Lazy import so importing this module (or the rest of the app) never
    requires google-cloud-aiplatform to be installed — only instantiating
    VertexEmbeddingClient without an injected `model` does."""
    try:
        import vertexai
        from vertexai.language_models import TextEmbeddingInput, TextEmbeddingModel
    except ImportError as exc:
        raise ImportError(
            'VertexEmbeddingClient requires google-cloud-aiplatform. Install with '
            '`pip install -e ".[gcp]"`.'
        ) from exc
    return vertexai, (TextEmbeddingInput, TextEmbeddingModel)


class VertexEmbeddingClient(EmbeddingClient):
    provider_name = "vertex"

    def __init__(
        self,
        model_name: str = "gemini-embedding-001",
        dimension: int = 768,
        project: str | None = None,
        location: str | None = None,
        batch_size: int = MAX_BATCH_SIZE,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_seconds: float = RETRY_BACKOFF_SECONDS,
        model: Any | None = None,
    ):
        """`model` is an injection point for tests (a fake object exposing
        `get_embeddings(inputs) -> list[obj-with-.values]`) so the retry/validation/
        batching logic can be exercised without the real SDK installed or any
        network access. Production code should leave it None."""
        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = min(batch_size, MAX_BATCH_SIZE)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds

        if model is not None:
            self._model = model
            self._embedding_input_cls = None  # tests pass pre-built inputs via the fake model
        else:
            vertexai, (text_embedding_input_cls, text_embedding_model_cls) = _load_vertex_sdk()
            if project or location:
                vertexai.init(project=project, location=location)
            # Built once here (dependency-injection friendly) — callers should
            # cache/reuse this client rather than constructing a new one per
            # request, since model loading has real latency/cost.
            self._model = text_embedding_model_cls.from_pretrained(model_name)
            self._embedding_input_cls = text_embedding_input_cls

    async def embed_texts(self, texts: list[str], *, task_type: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        for text in texts:
            if not text or not text.strip():
                raise ValueError("VertexEmbeddingClient received a blank text — refusing to embed it")

        effective_task_type = task_type or DEFAULT_TASK_TYPE
        results: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            results.extend(await self._embed_batch(batch, task_type=effective_task_type))
        return results

    async def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        inputs = self._build_inputs(texts, task_type)

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                # output_dimensionality must be passed explicitly: gemini-embedding-001
                # returns 3072-dim vectors by default (confirmed against a real Vertex AI
                # call) regardless of the `dimension` this client was configured with —
                # without this, every response fails _validate_dimensions below.
                embeddings = await asyncio.wait_for(
                    asyncio.to_thread(self._model.get_embeddings, inputs, output_dimensionality=self.dimension),
                    timeout=self.timeout_seconds,
                )
                vectors = [list(e.values) for e in embeddings]
                self._validate_dimensions(vectors)
                # Log counts/task-type only — never the text content itself.
                logger.debug(
                    "vertex embed_batch task_type=%s count=%d attempt=%d model=%s",
                    task_type, len(texts), attempt, self.model_name,
                )
                return vectors
            except VertexEmbeddingDimensionError:
                raise  # a dimension mismatch is a config error, never worth retrying
            except Exception as exc:  # noqa: BLE001 — deliberately broad: transient network/API errors
                last_error = exc
                logger.warning(
                    "vertex embed_batch failed attempt=%d/%d task_type=%s count=%d error_type=%s",
                    attempt, self.max_retries, task_type, len(texts), type(exc).__name__,
                )
                if attempt < self.max_retries:
                    await asyncio.sleep(self.retry_backoff_seconds * attempt)

        raise RuntimeError(
            f"Vertex AI embedding failed after {self.max_retries} attempts (task_type={task_type})"
        ) from last_error

    def _build_inputs(self, texts: list[str], task_type: str) -> list[Any]:
        if self._embedding_input_cls is not None:
            return [self._embedding_input_cls(text=t, task_type=task_type) for t in texts]
        # Test/injected-model path: pass (text, task_type) tuples so the fake model
        # can assert on task_type without needing the real SDK's input class.
        return [(t, task_type) for t in texts]

    def _validate_dimensions(self, vectors: list[list[float]]) -> None:
        dims = {len(v) for v in vectors}
        if dims - {self.dimension}:
            raise VertexEmbeddingDimensionError(
                f"Vertex AI returned vector(s) with dimension(s) {sorted(dims)} but the "
                f"configured dimension is {self.dimension} — refusing to use a wrong-shaped "
                f"vector (model/config mismatch)."
            )
