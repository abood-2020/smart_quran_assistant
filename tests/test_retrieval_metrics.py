"""Unit tests for src/retrieval_metrics.py -- pure functions, fixed lists,
no DB and no embeddings involved."""

from src.retrieval_metrics import hit_rate_at_k, ndcg_at_k, precision_at_k, reciprocal_rank, recall_at_k


def test_recall_at_k_counts_relevant_ids_within_top_k():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"c", "z"}
    assert recall_at_k(retrieved, relevant, 2) == 0.0
    assert recall_at_k(retrieved, relevant, 3) == 0.5
    assert recall_at_k(retrieved, relevant, 4) == 0.5


def test_recall_at_k_returns_none_for_no_relevant_ids():
    assert recall_at_k(["a", "b"], set(), 5) is None


def test_precision_at_k_divides_by_k_not_by_relevant_count():
    retrieved = ["a", "b", "c"]
    relevant = {"a", "c", "z"}
    assert precision_at_k(retrieved, relevant, 3) == 2 / 3


def test_precision_at_k_empty_retrieved_is_zero():
    assert precision_at_k([], {"a"}, 5) == 0.0


def test_reciprocal_rank_first_hit_position():
    assert reciprocal_rank(["a", "b", "c"], {"c"}) == 1 / 3
    assert reciprocal_rank(["a", "b", "c"], {"a"}) == 1.0


def test_reciprocal_rank_zero_when_no_match():
    assert reciprocal_rank(["a", "b"], {"z"}) == 0.0


def test_hit_rate_at_k_binary():
    retrieved = ["a", "b", "c"]
    assert hit_rate_at_k(retrieved, {"c"}, 2) == 0.0
    assert hit_rate_at_k(retrieved, {"c"}, 3) == 1.0


def test_ndcg_at_k_perfect_ranking_is_one():
    retrieved = ["a", "b", "c"]
    relevant = {"a", "b"}
    assert ndcg_at_k(retrieved, relevant, 3) == 1.0


def test_ndcg_at_k_penalizes_lower_rank_hits():
    relevant = {"c"}
    top_first = ndcg_at_k(["c", "a", "b"], relevant, 3)
    bottom_last = ndcg_at_k(["a", "b", "c"], relevant, 3)
    assert top_first == 1.0
    assert bottom_last < top_first


def test_ndcg_at_k_no_relevant_ids_is_zero():
    assert ndcg_at_k(["a", "b"], set(), 2) == 0.0


def test_all_metrics_handle_empty_retrieved_list():
    relevant = {"a"}
    assert recall_at_k([], relevant, 5) == 0.0
    assert precision_at_k([], relevant, 5) == 0.0
    assert reciprocal_rank([], relevant) == 0.0
    assert hit_rate_at_k([], relevant, 5) == 0.0
    assert ndcg_at_k([], relevant, 5) == 0.0
