"""Unit tests for scripts/reranker_eval_metrics.py -- pure functions, no
network/DB. Correctness is checked against hand-computed expected values
(documented inline), not just internal self-consistency."""

import math

import pytest

from scripts.reranker_eval_metrics import (
    highly_relevant_precision_at_k,
    jaccard_similarity,
    mrr_first_relevant,
    ndcg_at_k_graded,
    ordering_changes,
    position_weighted_overlap,
    precision_at_k_graded,
    rank_biased_overlap,
    replaced_candidates,
    top_1_agreement,
)

# --- Proxy/stability metrics: identical lists -----------------------------------------


def test_identical_lists_score_maximum_on_all_proxy_metrics():
    a = ["p1", "p2", "p3", "p4", "p5"]
    assert jaccard_similarity(a, a) == 1.0
    assert rank_biased_overlap(a, a) == pytest.approx(1.0)
    assert position_weighted_overlap(a, a) == pytest.approx(1.0)
    assert top_1_agreement(a, a) is True
    assert replaced_candidates(a, a) == 0
    assert ordering_changes(a, a) == 0


def test_disjoint_lists_score_minimum_on_all_proxy_metrics():
    a = ["p1", "p2", "p3"]
    b = ["p4", "p5", "p6"]
    assert jaccard_similarity(a, b) == 0.0
    assert rank_biased_overlap(a, b) == pytest.approx(0.0)
    assert position_weighted_overlap(a, b) == pytest.approx(0.0)
    assert top_1_agreement(a, b) is False
    assert replaced_candidates(a, b) == 3
    assert ordering_changes(a, b) == 0  # no common items to have changed order


def test_both_empty_lists_defined_as_identical():
    assert jaccard_similarity([], []) == 1.0
    assert rank_biased_overlap([], []) == pytest.approx(1.0)
    assert position_weighted_overlap([], []) == pytest.approx(1.0)


# --- Proxy metrics: hand-computed partial-overlap case ---------------------------------
#
# list_a = [p1,p2,p3,p4,p5], list_b = [p1,p3,p2,p6,p7] -- worked by hand in the
# PR description / commit history of this task; see module docstring math.


def test_partial_overlap_hand_computed_values():
    a = ["p1", "p2", "p3", "p4", "p5"]
    b = ["p1", "p3", "p2", "p6", "p7"]

    assert jaccard_similarity(a, b) == pytest.approx(3 / 7)
    assert top_1_agreement(a, b) is True
    assert replaced_candidates(a, b) == 2  # p4, p5 not in b
    assert ordering_changes(a, b) == 2  # p2 and p3 swapped rank; p1 unchanged
    assert position_weighted_overlap(a, b) == pytest.approx(1 / (1 + 1 / 2 + 1 / 3 + 1 / 4 + 1 / 5))
    assert rank_biased_overlap(a, b, p=0.9) == pytest.approx(0.78154, abs=1e-4)


# --- Ground-truth metrics: hand-computed graded NDCG/Precision/MRR ---------------------
#
# Judgment pool (all candidates, not just top-5): {a: 3, b: 2, c: 0, d: 1}
# Retrieved (top 3, in order): [a, c, b]


_POOL = {"a": 3, "b": 2, "c": 0, "d": 1}
_RETRIEVED = ["a", "c", "b"]


def test_ndcg_at_k_graded_matches_hand_computed_value():
    # DCG = gain(a=3)/log2(2) + gain(c=0)/log2(3) + gain(b=2)/log2(4)
    #     = 7/1 + 0/log2(3) + 3/2 = 8.5
    # Ideal order (top 3 of sorted [3,2,1,0]) = [3,2,1] -> gains [7,3,1]
    # IDCG = 7/log2(2) + 3/log2(3) + 1/log2(4) = 7 + 3/log2(3) + 0.5
    expected_dcg = 7.0 + 0.0 + 1.5
    expected_idcg = 7.0 + 3.0 / math.log2(3) + 0.5
    expected = expected_dcg / expected_idcg

    assert ndcg_at_k_graded(_RETRIEVED, _POOL, k=3) == pytest.approx(expected)


def test_ndcg_at_k_graded_perfect_ranking_is_one():
    ideal_order = ["a", "b", "d", "c"]  # sorted by relevance desc: 3,2,1,0
    assert ndcg_at_k_graded(ideal_order, _POOL, k=4) == pytest.approx(1.0)


def test_ndcg_at_k_graded_all_zero_relevance_is_zero():
    pool = {"a": 0, "b": 0, "c": 0}
    assert ndcg_at_k_graded(["a", "b", "c"], pool, k=3) == 0.0


def test_precision_at_k_graded_relevant_or_better_threshold():
    # relevant (>=2): {a, b}. retrieved top 3 = [a, c, b] -> hits = 2/3.
    assert precision_at_k_graded(_RETRIEVED, _POOL, k=3, threshold=2) == pytest.approx(2 / 3)


def test_highly_relevant_precision_at_k_threshold_three():
    # highly relevant (==3): {a}. retrieved top 3 = [a, c, b] -> hits = 1/3.
    assert highly_relevant_precision_at_k(_RETRIEVED, _POOL, k=3) == pytest.approx(1 / 3)


def test_mrr_first_relevant_finds_first_highly_relevant_rank():
    # first highly-relevant (==3) item "a" is at rank 1 -> RR = 1.0
    assert mrr_first_relevant(_RETRIEVED, _POOL, threshold=3) == pytest.approx(1.0)


def test_mrr_first_relevant_returns_zero_when_none_meet_threshold():
    pool = {"a": 1, "b": 1, "c": 0}
    assert mrr_first_relevant(["a", "b", "c"], pool, threshold=3) == 0.0


# --- Unsupported metrics must not be silently reported as valid ------------------------


def test_ndcg_graded_with_empty_relevance_pool_is_zero_not_fabricated():
    """No labels at all for this question -- must not return a
    misleadingly-plausible nonzero score."""
    assert ndcg_at_k_graded(["a", "b", "c"], {}, k=3) == 0.0


def test_precision_graded_with_empty_pool_is_zero_not_fabricated():
    assert precision_at_k_graded(["a", "b", "c"], {}, k=3, threshold=2) == 0.0
