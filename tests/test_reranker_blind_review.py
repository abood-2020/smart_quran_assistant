"""Unit tests for scripts/reranker_blind_review.py -- blind A/B pairing,
label validation, and decode/summary logic. No network/DB."""

import pytest

from scripts.reranker_blind_review import (
    InvalidLabelError,
    PairwiseReview,
    RelevanceLabel,
    create_blind_pairs,
    decode_pairwise_reviews,
    summarize_pairwise_reviews,
    validate_confidence,
    validate_pairwise_verdict,
    validate_relevance_score,
)


# --- Blind A/B mapping is randomized and reversible; mode identity hidden --------------


def test_create_blind_pairs_covers_every_question():
    pairs = create_blind_pairs(["A1", "A2", "A3"], ("current_default", "minimum"), seed=1)
    assert set(pairs) == {"A1", "A2", "A3"}
    for pair in pairs.values():
        assert {pair.a_is_mode, pair.b_is_mode} == {"current_default", "minimum"}


def test_create_blind_pairs_is_randomized_not_always_the_same_order():
    pairs = create_blind_pairs([f"Q{i}" for i in range(20)], ("current_default", "minimum"), seed=7)
    a_assignments = {pair.a_is_mode for pair in pairs.values()}
    # with 20 questions and a real shuffle, both modes should appear as "A" at least once
    assert a_assignments == {"current_default", "minimum"}


def test_create_blind_pairs_is_reproducible_given_same_seed():
    pairs1 = create_blind_pairs(["A1", "A2"], ("current_default", "minimum"), seed=42)
    pairs2 = create_blind_pairs(["A1", "A2"], ("current_default", "minimum"), seed=42)
    assert {k: (v.a_is_mode, v.b_is_mode) for k, v in pairs1.items()} == {
        k: (v.a_is_mode, v.b_is_mode) for k, v in pairs2.items()
    }


def test_create_blind_pairs_rejects_wrong_mode_count():
    with pytest.raises(ValueError, match="exactly two modes"):
        create_blind_pairs(["A1"], ("current_default", "minimum", "disabled"), seed=1)


def test_decode_reveals_real_mode_only_after_scoring():
    pairs = create_blind_pairs(["A1"], ("current_default", "minimum"), seed=1)
    review = PairwiseReview(
        qid="A1", verdict="A_BETTER", confidence="high", reason="more direct evidence",
        a_has_irrelevant_or_misleading=False, b_has_irrelevant_or_misleading=False,
        a_insufficient_evidence=False, b_insufficient_evidence=False,
    )
    decoded = decode_pairwise_reviews([review], pairs)
    assert decoded[0]["winner_mode"] == pairs["A1"].a_is_mode


def test_decode_equivalent_verdict_has_no_winner_mode():
    pairs = create_blind_pairs(["A1"], ("current_default", "minimum"), seed=1)
    review = PairwiseReview(
        qid="A1", verdict="EQUIVALENT", confidence="medium", reason="same evidence set",
        a_has_irrelevant_or_misleading=False, b_has_irrelevant_or_misleading=False,
        a_insufficient_evidence=False, b_insufficient_evidence=False,
    )
    decoded = decode_pairwise_reviews([review], pairs)
    assert decoded[0]["winner_mode"] == "EQUIVALENT"


def test_summarize_pairwise_reviews_counts_and_percentages():
    pairs = create_blind_pairs(["Q1", "Q2", "Q3", "Q4"], ("current_default", "minimum"), seed=3)
    reviews = [
        PairwiseReview("Q1", "A_BETTER", "high", "r", False, False, False, False),
        PairwiseReview("Q2", "B_BETTER", "high", "r", False, False, False, False),
        PairwiseReview("Q3", "EQUIVALENT", "medium", "r", False, False, False, False),
        PairwiseReview("Q4", "EQUIVALENT", "medium", "r", False, False, False, False),
    ]
    decoded = decode_pairwise_reviews(reviews, pairs)
    summary = summarize_pairwise_reviews(decoded, "current_default", "minimum")
    assert summary["total"] == 4
    assert summary["counts"]["EQUIVALENT"] == 2
    assert sum(summary["counts"].values()) == 4
    assert summary["percentages"]["EQUIVALENT"] == pytest.approx(50.0)


# --- Human score validation accepts only defined values --------------------------------


@pytest.mark.parametrize("score", [0, 1, 2, 3])
def test_validate_relevance_score_accepts_defined_values(score):
    assert validate_relevance_score(score) == score


@pytest.mark.parametrize("bad_score", [-1, 4, 2.5, "2", None, True, False])
def test_validate_relevance_score_rejects_undefined_values(bad_score):
    with pytest.raises(InvalidLabelError):
        validate_relevance_score(bad_score)


def test_relevance_label_dataclass_validates_on_construction():
    RelevanceLabel(
        position=1, relevance=3, authoritative=True, directly_citable=True, duplicate_or_redundant=False,
        adds_unique_evidence=True, potentially_misleading=False, correct_topic=True,
    )
    with pytest.raises(InvalidLabelError):
        RelevanceLabel(
            position=1, relevance=9, authoritative=True, directly_citable=True, duplicate_or_redundant=False,
            adds_unique_evidence=True, potentially_misleading=False, correct_topic=True,
        )


def test_validate_pairwise_verdict_rejects_undefined_value():
    with pytest.raises(InvalidLabelError):
        validate_pairwise_verdict("A_MUCH_BETTER")
    assert validate_pairwise_verdict("A_BETTER") == "A_BETTER"


def test_validate_confidence_rejects_undefined_value():
    with pytest.raises(InvalidLabelError):
        validate_confidence("very-high")
    assert validate_confidence("high") == "high"
