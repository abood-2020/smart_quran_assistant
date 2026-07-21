"""Unit tests for src/tafsir_retrieval.py: RRF fusion, the dense/lexical
retriever adapters (against a fake repository, no DB), and deterministic query
analysis."""

from dataclasses import dataclass

import pytest

from src.embedding.base import EmbeddingClient
from src.tafsir_retrieval import (
    DenseRetriever,
    HybridRetriever,
    LexicalRetriever,
    RetrievalCandidate,
    RetrievalRequest,
    analyze_query,
    fuse_candidates,
)


def _candidate(chunk_id, *, dense_rank=None, lexical_rank=None, sources=()):
    return RetrievalCandidate(
        chunk_id=chunk_id, book_id=49, book_name="كتاب", surah_number=2, surah_name="البقرة",
        ayah_from=1, ayah_to=1, text=f"text-{chunk_id}", original_text=f"text-{chunk_id}",
        dense_rank=dense_rank, lexical_rank=lexical_rank, retrieval_sources=sources,
    )


# --- fuse_candidates (RRF) -----------------------------------------------------------


def test_candidate_found_by_both_channels_ranks_above_single_channel():
    dense = [_candidate("a", dense_rank=1, sources=("dense",)), _candidate("shared", dense_rank=2, sources=("dense",))]
    lexical = [_candidate("shared", lexical_rank=1, sources=("lexical",)), _candidate("b", lexical_rank=2, sources=("lexical",))]

    fused = fuse_candidates(dense, lexical, rrf_k=60)

    assert fused[0].chunk_id == "shared"
    assert fused[0].dense_rank == 2 and fused[0].lexical_rank == 1
    assert set(fused[0].retrieval_sources) == {"dense", "lexical"}


def test_single_channel_candidates_keep_only_their_own_rank():
    dense = [_candidate("a", dense_rank=1, sources=("dense",))]
    lexical = [_candidate("b", lexical_rank=1, sources=("lexical",))]

    fused = fuse_candidates(dense, lexical, rrf_k=60)
    by_id = {c.chunk_id: c for c in fused}

    assert by_id["a"].lexical_rank is None
    assert by_id["b"].dense_rank is None
    assert by_id["a"].fusion_score == pytest.approx(1 / 61)
    assert by_id["b"].fusion_score == pytest.approx(1 / 61)


def test_fusion_score_formula_is_sum_of_reciprocal_ranks():
    dense = [_candidate("shared", dense_rank=3, sources=("dense",))]
    lexical = [_candidate("shared", lexical_rank=5, sources=("lexical",))]

    fused = fuse_candidates(dense, lexical, rrf_k=10)

    assert fused[0].fusion_score == pytest.approx(1 / 13 + 1 / 15)


def test_deterministic_tie_break_by_chunk_id_ascending():
    dense = [_candidate("z", dense_rank=1, sources=("dense",)), _candidate("a", dense_rank=1, sources=("dense",))]
    fused = fuse_candidates(dense, [], rrf_k=60)
    assert [c.chunk_id for c in fused] == ["a", "z"]


def test_empty_inputs_produce_empty_output():
    assert fuse_candidates([], [], rrf_k=60) == []


def test_unsupported_fusion_method_raises():
    with pytest.raises(ValueError, match="unsupported fusion method"):
        fuse_candidates([], [], method="weighted_sum")


def test_non_positive_rrf_k_raises():
    with pytest.raises(ValueError, match="rrf_k must be positive"):
        fuse_candidates([], [], rrf_k=0)


# --- DenseRetriever / LexicalRetriever (fake repository, no DB) -----------------------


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


class _FakeEmbeddingProvider(EmbeddingClient):
    dimension = 8
    provider_name = "fake"
    model_name = "fake-v1"

    async def embed_texts(self, texts, *, task_type=None):
        return [[0.1] * self.dimension for _ in texts]


class _FakeRepository:
    def __init__(self, similar_rows=None, lexical_rows=None):
        self._similar_rows = similar_rows or []
        self._lexical_rows = lexical_rows or []
        self.lexical_calls = []

    async def search_similar(self, session, query_embedding, **kwargs):
        return self._similar_rows[: kwargs.get("limit", len(self._similar_rows))]

    async def search_lexical(self, session, normalized_query, **kwargs):
        self.lexical_calls.append(normalized_query)
        return self._lexical_rows[: kwargs.get("limit", len(self._lexical_rows))]


def _record(chunk_id="c1"):
    return _FakeRecord(chunk_id, 49, "كتاب", 2, "البقرة", 1, 1, "نص المقطع", "نص المقطع", 10)


@pytest.mark.asyncio
async def test_dense_retriever_converts_results_with_rank_and_similarity():
    repo = _FakeRepository(similar_rows=[(_record("c1"), 0.1), (_record("c2"), 0.3)])
    retriever = DenseRetriever(_FakeEmbeddingProvider(), "fake-v1", 8, repo)

    candidates = await retriever.search(None, RetrievalRequest(query="سؤال", dense_top_k=5, lexical_top_k=5))

    assert [c.chunk_id for c in candidates] == ["c1", "c2"]
    assert candidates[0].dense_rank == 1
    assert candidates[0].dense_similarity == pytest.approx(0.9)
    assert candidates[0].retrieval_sources == ("dense",)
    assert candidates[0].lexical_rank is None


@pytest.mark.asyncio
async def test_lexical_retriever_converts_results_and_filters_zero_scores():
    repo = _FakeRepository(lexical_rows=[(_record("c1"), 0.8), (_record("c2"), 0.0)])
    retriever = LexicalRetriever("fake", "fake-v1", 8, repo)

    candidates = await retriever.search(None, RetrievalRequest(query="الصمد", dense_top_k=5, lexical_top_k=5))

    assert [c.chunk_id for c in candidates] == ["c1"]
    assert candidates[0].lexical_rank == 1
    assert candidates[0].lexical_score == pytest.approx(0.8)
    assert candidates[0].retrieval_sources == ("lexical",)


@pytest.mark.asyncio
async def test_lexical_retriever_normalizes_query_before_searching():
    repo = _FakeRepository(lexical_rows=[])
    retriever = LexicalRetriever("fake", "fake-v1", 8, repo)

    await retriever.search(None, RetrievalRequest(query="الصَّمَد", dense_top_k=5, lexical_top_k=5))

    assert repo.lexical_calls == ["الصمد"]


@pytest.mark.asyncio
async def test_lexical_retriever_skips_repository_call_when_normalized_query_is_empty():
    repo = _FakeRepository(lexical_rows=[(_record("c1"), 0.5)])
    retriever = LexicalRetriever("fake", "fake-v1", 8, repo)

    candidates = await retriever.search(None, RetrievalRequest(query="   ", dense_top_k=5, lexical_top_k=5))

    assert candidates == []
    assert repo.lexical_calls == []


@pytest.mark.asyncio
async def test_hybrid_retriever_composes_dense_and_lexical_then_fuses():
    repo = _FakeRepository(
        similar_rows=[(_record("shared"), 0.1)],
        lexical_rows=[(_record("shared"), 0.9), (_record("only_lexical"), 0.5)],
    )
    hybrid = HybridRetriever(
        DenseRetriever(_FakeEmbeddingProvider(), "fake-v1", 8, repo),
        LexicalRetriever("fake", "fake-v1", 8, repo),
    )

    candidates = await hybrid.search(None, RetrievalRequest(query="سؤال", dense_top_k=5, lexical_top_k=5))

    assert candidates[0].chunk_id == "shared"
    assert set(candidates[0].retrieval_sources) == {"dense", "lexical"}
    assert any(c.chunk_id == "only_lexical" for c in candidates)


# --- analyze_query --------------------------------------------------------------------


def test_analyze_query_detects_numeric_ayah_reference():
    analysis = analyze_query("ما معنى 2:255؟", language="ar")
    assert analysis.detected_ayah_number == 255


def test_analyze_query_detects_ayah_word_reference():
    analysis = analyze_query("ما تفسير آية 255 من سورة البقرة؟", language="ar")
    assert analysis.detected_ayah_number == 255


def test_analyze_query_never_detects_surah_number():
    analysis = analyze_query("ما تفسير آية 255 من سورة البقرة؟", language="ar")
    assert analysis.detected_surah_number is None


def test_analyze_query_extracts_keywords_excluding_stopwords():
    analysis = analyze_query("ما معنى الصمد؟", language="ar")
    assert "الصمد" in analysis.extracted_keywords
    assert "ما" not in analysis.extracted_keywords
    assert "معني" not in analysis.extracted_keywords


def test_analyze_query_passes_through_explicit_book_ids():
    analysis = analyze_query("سؤال", language="ar", book_ids=[49, 12])
    assert analysis.explicit_book_ids == [49, 12]


def test_analyze_query_no_book_ids_gives_empty_list():
    analysis = analyze_query("سؤال", language="ar")
    assert analysis.explicit_book_ids == []
