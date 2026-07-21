"""Unit tests for VertexGenerationProvider. All calls are mocked via the
`model=` injection point — no google-cloud-aiplatform install and no network
access is required or exercised anywhere in this file."""

import json
import sys

import pytest

from src.tafsir_generation import GenerationProviderError
from src.tafsir_generation_vertex import VertexGenerationProvider, _load_vertex_sdk

VALID_RESPONSE = {
    "claims": [{"text": "آية الكرسي عظيمة", "source_labels": ["S1"]}],
    "final_answer": "آية الكرسي من أعظم آيات القرآن [S1].",
    "cited_source_labels": ["S1"],
    "sufficient_evidence": True,
    "refusal_reason": None,
    "language": "ar",
}


class _FakeResponse:
    def __init__(self, text: str):
        self.text = text


class _FakeModel:
    def __init__(self, response_text: str | None = None, fail_times: int = 0):
        self._response_text = response_text if response_text is not None else json.dumps(VALID_RESPONSE, ensure_ascii=False)
        self.fail_times = fail_times
        self.calls: list[str] = []

    def generate_content(self, prompt: str, generation_config=None):
        self.calls.append(prompt)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise ConnectionError("simulated transient Vertex AI error")
        return _FakeResponse(self._response_text)


def make_provider(**kwargs) -> tuple[VertexGenerationProvider, _FakeModel]:
    model = kwargs.pop("model", None) or _FakeModel()
    provider = VertexGenerationProvider(model=model, max_retries=3, retry_backoff_seconds=0.001, **kwargs)
    return provider, model


@pytest.mark.asyncio
async def test_parses_valid_structured_success_response():
    provider, model = make_provider()
    result = await provider.generate_grounded_answer(
        question="ما فضل آية الكرسي؟", context="...", source_labels=["S1"], language="ar"
    )
    assert result.sufficient_evidence is True
    assert result.cited_source_labels == ("S1",)
    assert result.claims[0].text == "آية الكرسي عظيمة"
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_parses_valid_structured_refusal_response():
    refusal = {
        "claims": [], "final_answer": "", "cited_source_labels": [], "sufficient_evidence": False,
        "refusal_reason": "insufficient_source_detail", "language": "ar",
    }
    provider, _ = make_provider(model=_FakeModel(json.dumps(refusal, ensure_ascii=False)))
    result = await provider.generate_grounded_answer(question="q", context="c", source_labels=["S1"], language="ar")
    assert result.sufficient_evidence is False
    assert result.refusal_reason == "insufficient_source_detail"


@pytest.mark.asyncio
async def test_rejects_non_json_response():
    provider, _ = make_provider(model=_FakeModel("this is not json"))
    with pytest.raises(GenerationProviderError):
        await provider.generate_grounded_answer(question="q", context="c", source_labels=["S1"], language="ar")


@pytest.mark.asyncio
async def test_rejects_response_missing_required_fields():
    incomplete = {"final_answer": "answer only, missing other fields"}
    provider, _ = make_provider(model=_FakeModel(json.dumps(incomplete)))
    with pytest.raises(GenerationProviderError):
        await provider.generate_grounded_answer(question="q", context="c", source_labels=["S1"], language="ar")


@pytest.mark.asyncio
async def test_rejects_non_object_json():
    provider, _ = make_provider(model=_FakeModel(json.dumps(["not", "an", "object"])))
    with pytest.raises(GenerationProviderError):
        await provider.generate_grounded_answer(question="q", context="c", source_labels=["S1"], language="ar")


@pytest.mark.asyncio
async def test_malformed_response_is_not_retried():
    model = _FakeModel("not json")
    provider, _ = make_provider(model=model)
    with pytest.raises(GenerationProviderError):
        await provider.generate_grounded_answer(question="q", context="c", source_labels=["S1"], language="ar")
    assert len(model.calls) == 1  # never retried -- it's a config/response-shape error


@pytest.mark.asyncio
async def test_transient_failure_is_retried_and_succeeds():
    model = _FakeModel(fail_times=2)
    provider, _ = make_provider(model=model)
    result = await provider.generate_grounded_answer(question="q", context="c", source_labels=["S1"], language="ar")
    assert result.sufficient_evidence is True
    assert len(model.calls) == 3


@pytest.mark.asyncio
async def test_exhausted_retries_raise_generation_provider_error():
    model = _FakeModel(fail_times=10)
    provider, _ = make_provider(model=model)
    with pytest.raises(GenerationProviderError):
        await provider.generate_grounded_answer(question="q", context="c", source_labels=["S1"], language="ar")
    assert len(model.calls) == 3


def test_missing_sdk_raises_clear_import_error(monkeypatch):
    """Forces the "vertexai" import to fail regardless of whether
    google-cloud-aiplatform is actually installed in this environment --
    see the identical fix/rationale in tests/test_embedding_vertex.py."""
    monkeypatch.setitem(sys.modules, "vertexai", None)
    with pytest.raises(ImportError, match="google-cloud-aiplatform"):
        _load_vertex_sdk()


@pytest.mark.asyncio
async def test_generation_never_logs_full_prompt_or_response(caplog):
    import logging

    caplog.set_level(logging.DEBUG, logger="src.tafsir_generation_vertex")
    provider, _ = make_provider()
    secret_question = "سؤال حساس لا يجب أن يظهر في السجلات"
    await provider.generate_grounded_answer(question=secret_question, context="سياق سري", source_labels=["S1"], language="ar")
    assert secret_question not in caplog.text
    assert "سياق سري" not in caplog.text
