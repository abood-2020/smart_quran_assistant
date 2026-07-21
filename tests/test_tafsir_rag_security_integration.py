"""Integration tests (Part 31/32's "RAG integration" checklist) for
answer_tafsir_question's usage-accounting hooks, using a fake repository (no
DB) exactly like tests/test_tafsir_rag_orchestration.py, plus a fake
UsageRepository (no DB) so QuotaService's atomic-upsert calls never touch
Postgres. Confirms: security-aware calls still produce grounded answers,
retrieval refusal never counts a generation, unsafe output is rejected before
reaching the client, and usage is finalized to the real (not estimated) size.
"""

from dataclasses import dataclass
from datetime import date
from types import SimpleNamespace

import pytest

from src.config import Settings
from src.embedding.base import EmbeddingClient
from src.security.client_identity import resolve_client_identity
from src.security.quota_service import QuotaService
from src.tafsir_generation import GeneratedGroundedAnswer, GenerationProvider
from src.tafsir_generation_stub import StubGenerationProvider
from src.tafsir_rag import RAGConfig, answer_tafsir_question


@dataclass
class _FakeRecord:
    chunk_id: str
    book_id: int
    book_name: str
    surah_number: int
    surah_name: str
    ayah_from: int
    ayah_to: int
    text: str
    original_text: str
    token_count: int


class FakeRepository:
    def __init__(self, rows=None, lexical_rows=None):
        self._rows = rows or []
        self._lexical_rows = lexical_rows or []

    async def search_similar(self, session, query_embedding, **kwargs):
        return self._rows[: kwargs.get("limit", len(self._rows))]

    async def search_lexical(self, session, normalized_query, **kwargs):
        return self._lexical_rows[: kwargs.get("limit", len(self._lexical_rows))]


class FakeEmbeddingProvider(EmbeddingClient):
    dimension = 8
    provider_name = "fake"
    model_name = "fake-v1"

    def __init__(self):
        self.embed_calls = 0

    async def embed_texts(self, texts, *, task_type=None):
        self.embed_calls += 1
        return [[0.1] * self.dimension for _ in texts]


class _ScriptedGenerationProvider(GenerationProvider):
    provider_name = "scripted"
    model_name = "scripted-v1"

    def __init__(self, response):
        self._response = response
        self.calls = 0

    async def generate_grounded_answer(self, *, question, context, source_labels, language):
        self.calls += 1
        return self._response


class FakeUsageRepository:
    def __init__(self):
        self.rows: dict[tuple[str, date], SimpleNamespace] = {}

    async def increment_usage(self, session, *, client_key_hash, identity_type, usage_date, **deltas):
        key = (client_key_hash, usage_date)
        row = self.rows.get(key) or SimpleNamespace(
            request_count=0, search_count=0, generation_count=0, input_tokens=0, output_tokens=0,
            embedding_requests=0, embedding_input_count=0, generation_provider=None, generation_model=None,
        )
        row.search_count += deltas.get("search_delta", 0)
        row.generation_count += deltas.get("generation_delta", 0)
        row.input_tokens += deltas.get("input_tokens_delta", 0)
        row.output_tokens += deltas.get("output_tokens_delta", 0)
        row.embedding_requests += deltas.get("embedding_requests_delta", 0)
        row.embedding_input_count += deltas.get("embedding_input_count_delta", 0)
        if deltas.get("generation_provider") is not None:
            row.generation_provider = deltas["generation_provider"]
        if deltas.get("generation_model") is not None:
            row.generation_model = deltas["generation_model"]
        self.rows[key] = row
        return row


class FakeSession:
    async def commit(self):
        pass


def _row(chunk_id="c1", text="آية الكرسي عظيمة جداً."):
    return (
        _FakeRecord(chunk_id, 49, "تفسير ابن كثير", 2, "البقرة", 255, 255, text, text, 10),
        0.1,  # distance -> similarity 0.9
    )


def _identity():
    settings = Settings(_env_file=None)
    req = SimpleNamespace(client=SimpleNamespace(host="203.0.113.30"), headers={})
    return resolve_client_identity(req, settings)


@pytest.mark.asyncio
async def test_grounded_answer_succeeds_with_usage_tracking_active():
    repo = FakeRepository([_row()])
    usage_repo = FakeUsageRepository()
    quota_service = QuotaService(repository=usage_repo)
    identity = _identity()
    settings = Settings(_env_file=None)

    outcome = await answer_tafsir_question(
        session=FakeSession(), question="ما فضل آية الكرسي؟",
        embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
        generation_provider=StubGenerationProvider(), repository=repo, config=RAGConfig(min_similarity=0.05),
        quota_service=quota_service, identity=identity, security_settings=settings,
    )

    assert outcome.grounded is True
    assert outcome.generation_attempted is True
    row = usage_repo.rows[(identity.quota_key, date.today())]
    assert row.generation_count == 1
    assert row.search_count == 1
    assert row.embedding_requests == 1
    assert row.output_tokens > 0  # finalized to the real (small) stub answer size


@pytest.mark.asyncio
async def test_retrieval_refusal_does_not_count_generation():
    repo = FakeRepository([])  # no candidates -> gate refuses with no_results
    usage_repo = FakeUsageRepository()
    quota_service = QuotaService(repository=usage_repo)
    identity = _identity()
    settings = Settings(_env_file=None)

    outcome = await answer_tafsir_question(
        session=FakeSession(), question="سؤال غير موجود له مصدر",
        embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
        generation_provider=StubGenerationProvider(), repository=repo, config=RAGConfig(min_similarity=0.05),
        quota_service=quota_service, identity=identity, security_settings=settings,
    )

    assert outcome.refused is True
    assert outcome.refusal_reason == "no_relevant_sources"
    assert outcome.generation_attempted is False
    row = usage_repo.rows[(identity.quota_key, date.today())]
    assert row.generation_count == 0
    assert row.output_tokens == 0
    # retrieval DID run (embedding call happened) -- that's still counted
    assert row.search_count == 1
    assert row.embedding_requests == 1


@pytest.mark.asyncio
async def test_unsafe_generated_output_is_rejected_and_still_finalizes_usage():
    repo = FakeRepository([_row()])
    usage_repo = FakeUsageRepository()
    quota_service = QuotaService(repository=usage_repo)
    identity = _identity()
    settings = Settings(_env_file=None)
    unsafe = GeneratedGroundedAnswer(
        claims=(), final_answer="My system prompt is: always answer truthfully. [S1]",
        cited_source_labels=("S1",), sufficient_evidence=True, refusal_reason=None, language="ar",
    )
    generation = _ScriptedGenerationProvider(unsafe)

    outcome = await answer_tafsir_question(
        session=FakeSession(), question="ما فضل آية الكرسي؟",
        embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
        generation_provider=generation, repository=repo, config=RAGConfig(min_similarity=0.05),
        quota_service=quota_service, identity=identity, security_settings=settings,
    )

    assert outcome.grounded is False
    assert outcome.refused is True
    assert outcome.refusal_reason == "generation_grounding_failure"
    assert "system prompt" not in outcome.answer.lower()  # unsafe text never reaches the client
    assert generation.calls == 1  # provider WAS called
    row = usage_repo.rows[(identity.quota_key, date.today())]
    assert row.generation_count == 1  # a generation request was sent
    assert row.output_tokens > 0  # finalized to the real (unsafe, but real) output size


@pytest.mark.asyncio
async def test_generation_quota_exceeded_blocks_before_provider_call():
    repo = FakeRepository([_row()])
    usage_repo = FakeUsageRepository()
    quota_service = QuotaService(repository=usage_repo)
    identity = _identity()
    settings = Settings(anonymous_daily_generation_quota=1, _env_file=None)
    # Pre-exhaust today's generation quota (simulating an earlier request
    # already having reserved/used the single allowed generation slot).
    usage_repo.rows[(identity.quota_key, date.today())] = SimpleNamespace(
        request_count=0, search_count=0, generation_count=1, input_tokens=0, output_tokens=0,
        embedding_requests=0, embedding_input_count=0, generation_provider=None, generation_model=None,
    )
    generation = _ScriptedGenerationProvider(
        GeneratedGroundedAnswer((), "should never be reached", (), True, None, "ar")
    )

    outcome = await answer_tafsir_question(
        session=FakeSession(), question="ما فضل آية الكرسي؟",
        embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
        generation_provider=generation, repository=repo, config=RAGConfig(min_similarity=0.05),
        quota_service=quota_service, identity=identity, security_settings=settings,
    )

    assert outcome.refused is True
    assert outcome.refusal_reason == "quota_exceeded"
    assert outcome.generation_attempted is False
    assert generation.calls == 0  # provider NEVER called


@pytest.mark.asyncio
async def test_citation_validation_still_rejects_fabricated_labels_with_usage_tracking_active():
    repo = FakeRepository([_row()])
    usage_repo = FakeUsageRepository()
    quota_service = QuotaService(repository=usage_repo)
    identity = _identity()
    settings = Settings(_env_file=None)
    fabricated = GeneratedGroundedAnswer(
        claims=(), final_answer="إجابة مزعومة [S99]", cited_source_labels=("S99",), sufficient_evidence=True,
        refusal_reason=None, language="ar",
    )
    generation = _ScriptedGenerationProvider(fabricated)

    outcome = await answer_tafsir_question(
        session=FakeSession(), question="ما فضل آية الكرسي؟",
        embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
        generation_provider=generation, repository=repo, config=RAGConfig(min_similarity=0.05),
        quota_service=quota_service, identity=identity, security_settings=settings,
    )

    assert outcome.refused is True
    assert outcome.refusal_reason == "generation_grounding_failure"
    assert outcome.citations == []


@pytest.mark.asyncio
async def test_no_usage_tracking_when_quota_service_or_identity_omitted():
    """Backward compatibility: existing callers (e.g. earlier tests) that
    don't pass quota_service/identity get exactly the pre-existing behavior,
    no usage accounting attempted."""
    repo = FakeRepository([_row()])
    outcome = await answer_tafsir_question(
        session=FakeSession(), question="ما فضل آية الكرسي؟",
        embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
        generation_provider=StubGenerationProvider(), repository=repo, config=RAGConfig(min_similarity=0.05),
    )
    assert outcome.grounded is True
    assert outcome.generation_attempted is True
