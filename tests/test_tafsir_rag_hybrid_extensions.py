"""Unit tests for the parts of src/tafsir_rag.py added for hybrid
retrieval + reranking: apply_retrieval_gate's rerank-aware checks, and
select_context's per-book source-diversity backfill. See
tests/test_tafsir_rag.py for the pre-existing dense-only gate/context tests."""

import pytest

from src.tafsir_rag import REASON_RERANK_SCORE_TOO_LOW, apply_retrieval_gate, assign_source_labels, select_context
from src.tafsir_retrieval import RetrievalCandidate


def _candidate(
    chunk_id="c1", book_id=49, similarity=None, rerank_score=None, text="نص المصدر هنا وله محتوى كافٍ.",
) -> RetrievalCandidate:
    return RetrievalCandidate(
        chunk_id=chunk_id, book_id=book_id, book_name="تفسير ابن كثير", surah_number=2, surah_name="البقرة",
        ayah_from=255, ayah_to=255, text=text, original_text=text,
        dense_similarity=similarity, rerank_score=rerank_score,
        retrieval_sources=("dense",) if similarity is not None else ("lexical",),
    )


# --- apply_retrieval_gate: rerank-aware checks ------------------------------------------


def test_gate_skips_dense_check_for_lexical_only_candidates():
    candidates = [_candidate("c1", similarity=None, rerank_score=0.9)]
    decision = apply_retrieval_gate(candidates, min_similarity=0.9)
    assert decision.allowed is True
    assert decision.top_similarity is None


def test_gate_min_rerank_score_rejects_when_below_threshold():
    candidates = [_candidate("c1", similarity=0.9, rerank_score=0.2)]
    decision = apply_retrieval_gate(candidates, min_similarity=0.5, min_rerank_score=0.5)
    assert decision.allowed is False
    assert decision.reason == REASON_RERANK_SCORE_TOO_LOW
    assert decision.top_rerank_score == 0.2


def test_gate_min_rerank_score_allows_when_above_threshold():
    candidates = [_candidate("c1", similarity=0.9, rerank_score=0.8)]
    decision = apply_retrieval_gate(candidates, min_similarity=0.5, min_rerank_score=0.5)
    assert decision.allowed is True


def test_gate_min_rerank_score_skipped_when_no_candidate_has_a_rerank_score():
    candidates = [_candidate("c1", similarity=0.9, rerank_score=None)]
    decision = apply_retrieval_gate(candidates, min_similarity=0.5, min_rerank_score=0.9)
    assert decision.allowed is True


def test_gate_require_rerank_match_rejects_when_none_reranked():
    candidates = [_candidate("c1", similarity=0.9, rerank_score=None)]
    decision = apply_retrieval_gate(candidates, min_similarity=0.5, require_rerank_match=True)
    assert decision.allowed is False
    assert decision.reason == REASON_RERANK_SCORE_TOO_LOW


def test_gate_require_rerank_match_allows_when_at_least_one_reranked():
    candidates = [_candidate("c1", similarity=0.9, rerank_score=0.6)]
    decision = apply_retrieval_gate(candidates, min_similarity=0.5, require_rerank_match=True)
    assert decision.allowed is True


def test_gate_top_rerank_score_is_max_across_candidates():
    candidates = [
        _candidate("c1", similarity=0.9, rerank_score=0.3),
        _candidate("c2", similarity=0.9, rerank_score=0.7),
    ]
    decision = apply_retrieval_gate(candidates, min_similarity=0.5)
    assert decision.top_rerank_score == 0.7


def test_gate_no_results_has_none_top_rerank_score():
    decision = apply_retrieval_gate([], min_similarity=0.5)
    assert decision.allowed is False
    assert decision.top_rerank_score is None


# --- assign_source_labels: rerank_score fallback for lexical-only candidates -----------


def test_assign_source_labels_falls_back_to_rerank_score_when_no_dense_similarity():
    candidates = [_candidate("c1", similarity=None, rerank_score=0.7)]
    sources = assign_source_labels(candidates)
    assert sources[0].similarity == 0.7


def test_assign_source_labels_defaults_to_zero_when_neither_score_present():
    candidates = [_candidate("c1", similarity=None, rerank_score=None)]
    sources = assign_source_labels(candidates)
    assert sources[0].similarity == 0.0


def test_assign_source_labels_prefers_dense_similarity_over_rerank_score():
    candidates = [_candidate("c1", similarity=0.4, rerank_score=0.9)]
    sources = assign_source_labels(candidates)
    assert sources[0].similarity == 0.4


# --- select_context: source-diversity two-pass backfill ---------------------------------


def _book_candidate(chunk_id, book_id):
    return _candidate(chunk_id, book_id=book_id, similarity=0.9, text=f"نص المصدر رقم {chunk_id} وله محتوى كافٍ.")


def test_diversity_caps_per_book_when_max_chunks_is_reached_before_backfill():
    candidates = [
        _book_candidate("a1", book_id=1), _book_candidate("a2", book_id=1), _book_candidate("a3", book_id=1),
        _book_candidate("b1", book_id=2),
    ]
    result = select_context(
        candidates, max_chunks=2, max_context_tokens=10_000,
        enable_source_diversity=True, max_chunks_per_book=1,
    )
    book_ids = [c.book_id for c in result.selected]
    assert book_ids.count(1) == 1
    assert book_ids.count(2) == 1
    assert [c.chunk_id for c in result.selected] == ["a1", "b1"]


def test_diversity_backfills_from_skipped_when_slots_remain_and_no_other_source():
    """Only one book is genuinely relevant -- diversity must not shrink the
    context below what that single source could have filled."""
    candidates = [_book_candidate(f"a{i}", book_id=1) for i in range(4)]
    result = select_context(
        candidates, max_chunks=4, max_context_tokens=10_000,
        enable_source_diversity=True, max_chunks_per_book=1,
    )
    assert len(result.selected) == 4
    assert [c.chunk_id for c in result.selected] == ["a0", "a1", "a2", "a3"]


def test_diversity_backfill_preserves_original_relative_order():
    candidates = [
        _book_candidate("a1", book_id=1), _book_candidate("b1", book_id=2),
        _book_candidate("a2", book_id=1), _book_candidate("a3", book_id=1),
    ]
    result = select_context(
        candidates, max_chunks=4, max_context_tokens=10_000,
        enable_source_diversity=True, max_chunks_per_book=1,
    )
    assert [c.chunk_id for c in result.selected] == ["a1", "b1", "a2", "a3"]


def test_diversity_disabled_ignores_per_book_cap():
    candidates = [_book_candidate(f"a{i}", book_id=1) for i in range(3)]
    result = select_context(candidates, max_chunks=3, max_context_tokens=10_000, enable_source_diversity=False)
    assert len(result.selected) == 3


def test_diversity_requires_positive_max_chunks_per_book():
    candidates = [_book_candidate("a1", book_id=1)]
    with pytest.raises(ValueError, match="max_chunks_per_book"):
        select_context(candidates, max_chunks=3, max_context_tokens=10_000, enable_source_diversity=True)
