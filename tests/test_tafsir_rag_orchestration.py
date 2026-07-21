"""Tests for answer_tafsir_question (src/tafsir_rag.py) using a fake repository
that never touches PostgreSQL — search_similar() returns canned rows directly, so
the full orchestration flow (validate -> retrieve -> gate -> dedup -> context ->
label -> format -> generate -> validate output -> validate citations -> outcome)
is exercised without a database connection. See
tests/test_tafsir_rag_integration.py for the real-DB end-to-end counterpart."""

from dataclasses import dataclass

import pytest

from src.embedding.base import EmbeddingClient
from src.tafsir_generation import GeneratedGroundedAnswer, GenerationProvider, GenerationProviderError
from src.tafsir_generation_stub import StubGenerationProvider
from src.tafsir_rag import QuestionValidationError, RAGConfig, answer_tafsir_question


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
    """Implements search_similar() (dense) and search_lexical() -- the two
    methods the hybrid retrieval pipeline calls -- returning fixed rows
    regardless of the query vector/text, so tests can control retrieval output
    precisely without a database connection. lexical_rows defaults to empty (no
    lexical matches), which is fine for tests that only care about dense-path
    behavior; tests exercising lexical/fusion pass it explicitly."""

    def __init__(self, rows: list[tuple[_FakeRecord, float]], lexical_rows: list[tuple[_FakeRecord, float]] | None = None):
        self._rows = rows
        self._lexical_rows = lexical_rows or []
        self.calls: list[dict] = []
        self.lexical_calls: list[dict] = []

    async def search_similar(self, session, query_embedding, **kwargs):
        self.calls.append(kwargs)
        return self._rows[: kwargs.get("limit", len(self._rows))]

    async def search_lexical(self, session, normalized_query, **kwargs):
        self.lexical_calls.append(kwargs)
        return self._lexical_rows[: kwargs.get("limit", len(self._lexical_rows))]


class FakeEmbeddingProvider(EmbeddingClient):
    dimension = 8
    provider_name = "fake"
    model_name = "fake-v1"

    async def embed_texts(self, texts, *, task_type=None):
        return [[0.1] * self.dimension for _ in texts]


class _ScriptedGenerationProvider(GenerationProvider):
    provider_name = "scripted"
    model_name = "scripted-v1"

    def __init__(self, response: GeneratedGroundedAnswer | Exception):
        self._response = response
        self.calls = 0

    async def generate_grounded_answer(self, *, question, context, source_labels, language):
        self.calls += 1
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def _row(chunk_id="c1", book_id=49, surah_number=2, ayah_from=255, ayah_to=255, text="آية الكرسي عظيمة جداً."):
    return (
        _FakeRecord(
            chunk_id=chunk_id, book_id=book_id, book_name="تفسير ابن كثير", surah_number=surah_number,
            surah_name="البقرة", ayah_from=ayah_from, ayah_to=ayah_to, text=text, original_text=text, token_count=10,
        ),
        0.1,  # distance -> similarity 0.9
    )


@pytest.mark.asyncio
async def test_successful_grounded_answer():
    repo = FakeRepository([_row()])
    outcome = await answer_tafsir_question(
        session=None, question="ما فضل آية الكرسي؟",
        embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
        generation_provider=StubGenerationProvider(), repository=repo,
        config=RAGConfig(min_similarity=0.5),
    )
    assert outcome.grounded is True
    assert outcome.refused is False
    assert outcome.language == "ar"
    assert len(outcome.citations) == 1
    assert outcome.citations[0].label == "S1"
    assert outcome.retrieval_count == 1


@pytest.mark.asyncio
async def test_early_refusal_before_generation_when_no_results():
    repo = FakeRepository([])
    generation = _ScriptedGenerationProvider(GeneratedGroundedAnswer((), "", (), False, None, "ar"))

    outcome = await answer_tafsir_question(
        session=None, question="سؤال غير موجود له مصدر",
        embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
        generation_provider=generation, repository=repo, config=RAGConfig(min_similarity=0.5),
    )
    assert outcome.refused is True
    assert outcome.refusal_reason == "no_relevant_sources"
    assert generation.calls == 0  # never called -- gate refused first


@pytest.mark.asyncio
async def test_early_refusal_when_similarity_below_threshold():
    low_similarity_row = (
        _FakeRecord("c1", 49, "تفسير ابن كثير", 2, "البقرة", 255, 255, "نص غير ذي صلة", "نص غير ذي صلة", 5),
        0.9,  # distance -> similarity 0.1
    )
    repo = FakeRepository([low_similarity_row])
    generation = _ScriptedGenerationProvider(GeneratedGroundedAnswer((), "", (), False, None, "ar"))

    outcome = await answer_tafsir_question(
        session=None, question="سؤال",
        embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
        generation_provider=generation, repository=repo, config=RAGConfig(min_similarity=0.5),
    )
    assert outcome.refused is True
    assert outcome.refusal_reason == "low_retrieval_confidence"
    assert generation.calls == 0


@pytest.mark.asyncio
async def test_generation_provider_failure_becomes_refusal_not_exception():
    repo = FakeRepository([_row()])
    generation = _ScriptedGenerationProvider(GenerationProviderError("simulated provider failure"))

    outcome = await answer_tafsir_question(
        session=None, question="ما فضل آية الكرسي؟",
        embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
        generation_provider=generation, repository=repo, config=RAGConfig(min_similarity=0.5),
    )
    assert outcome.refused is True
    assert outcome.refusal_reason == "provider_unavailable"


@pytest.mark.asyncio
async def test_citation_validation_failure_becomes_refusal():
    repo = FakeRepository([_row()])
    fabricated = GeneratedGroundedAnswer(
        claims=(), final_answer="إجابة مزعومة [S99]", cited_source_labels=("S99",), sufficient_evidence=True,
        refusal_reason=None, language="ar",
    )
    generation = _ScriptedGenerationProvider(fabricated)

    outcome = await answer_tafsir_question(
        session=None, question="ما فضل آية الكرسي؟",
        embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
        generation_provider=generation, repository=repo, config=RAGConfig(min_similarity=0.5),
    )
    assert outcome.refused is True
    assert outcome.refusal_reason == "generation_grounding_failure"
    assert outcome.citations == []


@pytest.mark.asyncio
async def test_metadata_filters_are_passed_through_to_retrieval():
    repo = FakeRepository([_row()])
    await answer_tafsir_question(
        session=None, question="ما فضل آية الكرسي؟",
        embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
        generation_provider=StubGenerationProvider(), repository=repo, config=RAGConfig(min_similarity=0.5),
        book_ids=[49], surah_number=2, ayah_from=255, ayah_to=255,
    )
    assert repo.calls[0]["book_ids"] == [49]
    assert repo.calls[0]["surah_number"] == 2
    assert repo.calls[0]["ayah_from"] == 255
    assert repo.calls[0]["ayah_to"] == 255


@pytest.mark.asyncio
async def test_invalid_question_propagates_as_validation_error_not_refusal():
    repo = FakeRepository([_row()])
    with pytest.raises(QuestionValidationError):
        await answer_tafsir_question(
            session=None, question="!!!",
            embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
            generation_provider=StubGenerationProvider(), repository=repo,
        )


@pytest.mark.asyncio
async def test_no_embeddings_exposed_in_outcome():
    repo = FakeRepository([_row()])
    outcome = await answer_tafsir_question(
        session=None, question="ما فضل آية الكرسي؟",
        embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
        generation_provider=StubGenerationProvider(), repository=repo, config=RAGConfig(min_similarity=0.5),
    )
    for citation in outcome.citations:
        assert not hasattr(citation, "embedding")


@pytest.mark.asyncio
async def test_respects_explicit_language_override():
    repo = FakeRepository([_row(text="Ayat al-Kursi is a great verse of the Quran.")])
    outcome = await answer_tafsir_question(
        session=None, question="What is the virtue of this verse?",
        embedding_provider=FakeEmbeddingProvider(), embedding_model="fake-v1", embedding_dimensions=8,
        generation_provider=StubGenerationProvider(), repository=repo, config=RAGConfig(min_similarity=0.5),
        language="en",
    )
    assert outcome.language == "en"
