"""Vertex AI Gemini generation provider for grounded Tafsir answers.

IMPORTANT — untested against a real Vertex AI endpoint: this project has no GCP
credentials available as of this writing (same constraint as
src/embedding/vertex.py). Follows the documented Vertex AI SDK contract
(GenerativeModel.generate_content with a JSON-mode GenerationConfig) and is
covered by mocked unit tests (tests/test_tafsir_generation_vertex.py) that
inject a fake model object — no test makes a real network call. Verify against a
real GCP project before depending on it in production.
"""

import asyncio
import json
import logging
from collections.abc import Sequence
from typing import Any

from src.tafsir_generation import GeneratedClaim, GeneratedGroundedAnswer, GenerationProvider, GenerationProviderError
from src.tafsir_rag import build_generation_prompt

logger = logging.getLogger(__name__)

DEFAULT_MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS = 1.0
_REQUIRED_FIELDS = {"final_answer", "cited_source_labels", "sufficient_evidence", "language"}


def _load_vertex_sdk() -> tuple[Any, Any, Any]:
    try:
        import vertexai
        from vertexai.generative_models import GenerationConfig, GenerativeModel
    except ImportError as exc:
        raise ImportError(
            'VertexGenerationProvider requires google-cloud-aiplatform. Install with '
            '`pip install -e ".[gcp]"`.'
        ) from exc
    return vertexai, GenerationConfig, GenerativeModel


class VertexGenerationProvider(GenerationProvider):
    provider_name = "vertex"

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.1,
        max_output_tokens: int = 1200,
        timeout_seconds: float = 30.0,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_seconds: float = RETRY_BACKOFF_SECONDS,
        project: str | None = None,
        location: str | None = None,
        model: Any | None = None,
    ):
        """`model` is an injection point for tests (a fake object exposing
        `generate_content(prompt, generation_config=...) -> obj-with-.text`) so
        the parsing/retry/validation logic can be exercised without the real SDK
        installed or any network access. Production code should leave it None."""
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds

        if model is not None:
            self._model = model
            self._generation_config_cls = None
        else:
            vertexai, generation_config_cls, generative_model_cls = _load_vertex_sdk()
            if project or location:
                vertexai.init(project=project, location=location)
            self._model = generative_model_cls(model_name)
            self._generation_config_cls = generation_config_cls

    async def generate_grounded_answer(
        self, *, question: str, context: str, source_labels: Sequence[str], language: str
    ) -> GeneratedGroundedAnswer:
        prompt = build_generation_prompt(question=question, context=context, source_labels=source_labels, language=language)

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                raw_text = await asyncio.wait_for(
                    asyncio.to_thread(self._call_model, prompt), timeout=self.timeout_seconds
                )
                return self._parse_response(raw_text, language)
            except GenerationProviderError:
                raise  # a malformed/invalid structured response isn't worth retrying
            except Exception as exc:  # noqa: BLE001 — deliberately broad: transient network/API errors
                last_error = exc
                logger.warning(
                    "vertex generation failed attempt=%d/%d model=%s error_type=%s",
                    attempt, self.max_retries, self.model_name, type(exc).__name__,
                )
                if attempt < self.max_retries:
                    await asyncio.sleep(self.retry_backoff_seconds * attempt)

        raise GenerationProviderError(
            f"Vertex AI generation failed after {self.max_retries} attempts"
        ) from last_error

    def _call_model(self, prompt: str) -> str:
        if self._generation_config_cls is not None:
            generation_config = self._generation_config_cls(
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
                response_mime_type="application/json",
            )
            response = self._model.generate_content(prompt, generation_config=generation_config)
        else:
            response = self._model.generate_content(prompt)
        return response.text

    def _parse_response(self, raw_text: str, language: str) -> GeneratedGroundedAnswer:
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise GenerationProviderError(f"Vertex AI returned non-JSON output ({type(exc).__name__})") from exc

        if not isinstance(data, dict):
            raise GenerationProviderError("Vertex AI response JSON is not an object")

        missing = _REQUIRED_FIELDS - data.keys()
        if missing:
            raise GenerationProviderError(f"Vertex AI response missing required field(s): {sorted(missing)}")

        claims = tuple(
            GeneratedClaim(text=str(c.get("text", "")), source_labels=tuple(c.get("source_labels", [])))
            for c in data.get("claims", [])
            if isinstance(c, dict)
        )

        return GeneratedGroundedAnswer(
            claims=claims,
            final_answer=str(data["final_answer"]),
            cited_source_labels=tuple(data["cited_source_labels"]),
            sufficient_evidence=bool(data["sufficient_evidence"]),
            refusal_reason=data.get("refusal_reason"),
            language=str(data.get("language") or language),
        )
