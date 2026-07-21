"""Unit tests for VertexEmbeddingClient. All calls are mocked via the `model=`
injection point (see src/embedding/vertex.py) — no google-cloud-aiplatform install
and no network access is required or exercised anywhere in this file."""

import sys

import pytest

from src.embedding.vertex import (
    DEFAULT_TASK_TYPE,
    VertexEmbeddingClient,
    VertexEmbeddingDimensionError,
    _load_vertex_sdk,
)


class _FakeEmbedding:
    def __init__(self, values: list[float]):
        self.values = values


class _FakeModel:
    """Stands in for vertexai.language_models.TextEmbeddingModel. get_embeddings is
    synchronous, matching the real SDK (the client wraps it in asyncio.to_thread)."""

    def __init__(self, dimension: int = 768, fail_times: int = 0, wrong_dimension: bool = False):
        self.dimension = dimension
        self.fail_times = fail_times
        self.wrong_dimension = wrong_dimension
        self.calls: list[list[tuple[str, str]]] = []
        self.requested_dimensionalities: list[int | None] = []

    def get_embeddings(
        self, inputs: list[tuple[str, str]], *, output_dimensionality: int | None = None
    ) -> list[_FakeEmbedding]:
        self.calls.append(inputs)
        self.requested_dimensionalities.append(output_dimensionality)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise ConnectionError("simulated transient Vertex AI error")
        dim = self.dimension - 1 if self.wrong_dimension else self.dimension
        return [_FakeEmbedding([0.1] * dim) for _ in inputs]


def make_client(**kwargs) -> tuple[VertexEmbeddingClient, _FakeModel]:
    model = kwargs.pop("model", None) or _FakeModel()
    client = VertexEmbeddingClient(model=model, max_retries=3, retry_backoff_seconds=0.001, **kwargs)
    return client, model


@pytest.mark.asyncio
async def test_embed_texts_uses_default_task_type_when_not_specified():
    client, model = make_client()
    vectors = await client.embed_texts(["ما معنى الصمد؟"])
    assert len(vectors) == 1
    assert len(vectors[0]) == 768
    (inputs,) = model.calls
    assert inputs[0][1] == DEFAULT_TASK_TYPE


@pytest.mark.asyncio
async def test_embed_texts_passes_through_explicit_task_type():
    client, model = make_client()
    await client.embed_texts(["chunk one", "chunk two"], task_type="RETRIEVAL_DOCUMENT")
    (inputs,) = model.calls
    assert all(task_type == "RETRIEVAL_DOCUMENT" for _, task_type in inputs)


@pytest.mark.asyncio
async def test_embed_texts_empty_input_returns_empty_without_calling_model():
    client, model = make_client()
    assert await client.embed_texts([]) == []
    assert model.calls == []


@pytest.mark.asyncio
async def test_embed_texts_rejects_blank_text():
    client, _ = make_client()
    with pytest.raises(ValueError):
        await client.embed_texts(["real text", "   "])


@pytest.mark.asyncio
async def test_embed_texts_batches_respecting_batch_size():
    model = _FakeModel()
    client, _ = make_client(model=model, batch_size=2)
    texts = [f"chunk {i}" for i in range(5)]
    vectors = await client.embed_texts(texts)
    assert len(vectors) == 5
    assert len(model.calls) == 3  # 2 + 2 + 1
    assert [len(c) for c in model.calls] == [2, 2, 1]


@pytest.mark.asyncio
async def test_embed_texts_preserves_order():
    model = _FakeModel()
    client, _ = make_client(model=model, batch_size=2)
    texts = [f"chunk-{i}" for i in range(5)]
    await client.embed_texts(texts)
    flattened_inputs = [t for batch in model.calls for t, _ in batch]
    assert flattened_inputs == texts


@pytest.mark.asyncio
async def test_transient_failure_is_retried_and_succeeds():
    model = _FakeModel(fail_times=2)
    client, _ = make_client(model=model)
    vectors = await client.embed_texts(["test"])
    assert len(vectors[0]) == 768
    assert len(model.calls) == 3


@pytest.mark.asyncio
async def test_exhausted_retries_raise_runtime_error():
    model = _FakeModel(fail_times=10)
    client, _ = make_client(model=model)
    with pytest.raises(RuntimeError):
        await client.embed_texts(["test"])
    assert len(model.calls) == 3


@pytest.mark.asyncio
async def test_dimension_mismatch_raises_immediately_without_retry():
    model = _FakeModel(wrong_dimension=True)
    client, _ = make_client(model=model)
    with pytest.raises(VertexEmbeddingDimensionError):
        await client.embed_texts(["test"])
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_embed_texts_requests_configured_output_dimensionality():
    """gemini-embedding-001 returns 3072-dim vectors by default regardless of
    the client's configured `dimension` -- output_dimensionality must be
    passed explicitly on every call, confirmed against a real Vertex AI
    endpoint (returned 3072 dims when this parameter was omitted)."""
    model = _FakeModel(dimension=768)
    client, _ = make_client(model=model, dimension=768)
    await client.embed_texts(["ما معنى الصمد؟"])
    assert model.requested_dimensionalities == [768]


def test_missing_sdk_raises_clear_import_error(monkeypatch):
    """Forces the "vertexai" import to fail regardless of whether
    google-cloud-aiplatform is actually installed in this environment --
    otherwise this test would silently stop testing anything once the `gcp`
    extra is installed (as it now is, for real ingestion runs)."""
    monkeypatch.setitem(sys.modules, "vertexai", None)
    with pytest.raises(ImportError, match="google-cloud-aiplatform"):
        _load_vertex_sdk()


@pytest.mark.asyncio
async def test_embed_batch_never_logs_raw_text(caplog):
    import logging

    caplog.set_level(logging.DEBUG, logger="src.embedding.vertex")
    client, _ = make_client()
    secret_text = "هذا نص لا يجب أن يظهر في السجلات"
    await client.embed_texts([secret_text])
    assert secret_text not in caplog.text
