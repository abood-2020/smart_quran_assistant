"""Unit tests for scripts/reranker_eval_report.py aggregation functions,
using small synthetic fixtures -- no network/DB/live run required."""

import pytest

from scripts.reranker_blind_review import RelevanceLabel
from scripts.reranker_eval_report import (
    ground_truth_summary,
    human_relevance_summary,
    latency_by_category,
    latency_summary,
    stability_by_category,
    stability_row,
)


def _row(qid, mode, rep, duration, success=True, retried=False, thinking_tokens=100, warmup=False,
         selected=(1, 2, 3, 4, 5)):
    return {
        "qid": qid, "mode": mode, "rep": rep, "duration_s": duration, "success": success, "retried": retried,
        "thinking_tokens": thinking_tokens, "warmup": warmup, "selected_positions": list(selected),
    }


# --- latency_summary ------------------------------------------------------------------


def test_latency_summary_basic_stats():
    rows = [_row("Q1", "minimum", 0, 1.0), _row("Q1", "minimum", 1, 2.0), _row("Q1", "minimum", 2, 3.0)]
    summary = latency_summary(rows, "minimum")
    assert summary["n"] == 3
    assert summary["min"] == 1.0
    assert summary["median"] == 2.0
    assert summary["mean"] == pytest.approx(2.0)
    assert summary["max"] == 3.0
    assert summary["failures"] == 0
    assert summary["retries"] == 0


def test_latency_summary_excludes_warmup_and_wrong_mode():
    rows = [
        _row("Q1", "minimum", 0, 1.0, warmup=True),  # excluded: warmup
        _row("Q1", "current_default", 0, 99.0),  # excluded: wrong mode
        _row("Q1", "minimum", 1, 2.0),
    ]
    summary = latency_summary(rows, "minimum")
    assert summary["n"] == 1
    assert summary["mean"] == 2.0


def test_latency_summary_counts_failures_and_retries_separately_from_n():
    rows = [
        _row("Q1", "minimum", 0, 1.0),
        _row("Q1", "minimum", 1, 0.0, success=False),
        _row("Q1", "minimum", 2, 5.0, retried=True),
    ]
    summary = latency_summary(rows, "minimum")
    assert summary["n"] == 2  # only successful durations counted
    assert summary["failures"] == 1
    assert summary["retries"] == 1


def test_latency_summary_empty_reports_zero_n_not_a_crash():
    summary = latency_summary([], "minimum")
    assert summary["n"] == 0


def test_latency_by_category_groups_correctly():
    rows = [_row("A1", "minimum", 0, 1.0), _row("B1", "minimum", 0, 5.0)]
    manifest = [{"qid": "A1", "category": "direct"}, {"qid": "B1", "category": "ambiguous"}]
    by_cat = latency_by_category(rows, manifest, "minimum")
    assert by_cat["direct"]["mean"] == 1.0
    assert by_cat["ambiguous"]["mean"] == 5.0


# --- stability_row / stability_by_category ----------------------------------------------


def test_stability_row_identical_selection_is_perfect_overlap():
    rows = [_row("Q1", "current_default", 0, 10.0, selected=(1, 2, 3, 4, 5)),
            _row("Q1", "minimum", 0, 1.0, selected=(1, 2, 3, 4, 5))]
    result = stability_row(rows, "Q1", "current_default", "minimum")
    assert result["jaccard"] == 1.0
    assert result["top_1_agreement"] is True
    assert result["ordering_changes"] == 0
    assert result["replaced_candidates"] == 0


def test_stability_row_returns_none_when_a_mode_missing():
    rows = [_row("Q1", "current_default", 0, 10.0)]
    assert stability_row(rows, "Q1", "current_default", "minimum") is None


def test_stability_by_category_averages_correctly():
    rows = [
        _row("A1", "current_default", 0, 10.0, selected=(1, 2, 3, 4, 5)),
        _row("A1", "minimum", 0, 1.0, selected=(1, 2, 3, 4, 5)),
        _row("A2", "current_default", 0, 10.0, selected=(1, 2, 3, 4, 5)),
        _row("A2", "minimum", 0, 1.0, selected=(6, 7, 8, 9, 10)),
    ]
    manifest = [{"qid": "A1", "category": "direct"}, {"qid": "A2", "category": "direct"}]
    summary = stability_by_category(rows, manifest, "current_default", "minimum")
    assert summary["direct"]["questions"] == 2
    assert summary["direct"]["avg_jaccard"] == pytest.approx((1.0 + 0.0) / 2)


# --- human_relevance_summary -------------------------------------------------------------


def _label(pos, relevance, citable=True):
    return RelevanceLabel(
        position=pos, relevance=relevance, authoritative=True, directly_citable=citable,
        duplicate_or_redundant=False, adds_unique_evidence=True, potentially_misleading=False, correct_topic=True,
    )


def test_human_relevance_summary_computes_expected_aggregates():
    labels_by_qid = {"Q1": {1: _label(1, 3), 2: _label(2, 2), 3: _label(3, 0)}}
    selected = {("Q1", "minimum"): [1, 2, 3]}
    summary = human_relevance_summary(labels_by_qid, selected)
    assert summary["minimum"]["n_questions"] == 1
    assert summary["minimum"]["avg_top1"] == 3
    assert summary["minimum"]["avg_top5_total"] == 5  # 3+2+0
    assert summary["minimum"]["avg_relevant_or_better"] == 2  # scores >=2: 3 and 2
    assert summary["minimum"]["avg_irrelevant"] == 1  # one score==0


def test_human_relevance_summary_skips_unlabeled_positions_not_fabricating_zero():
    labels_by_qid = {"Q1": {1: _label(1, 3)}}  # position 2 never labeled
    selected = {("Q1", "minimum"): [1, 2]}
    summary = human_relevance_summary(labels_by_qid, selected)
    # only position 1's score counted -- position 2 silently skipped, not treated as 0
    assert summary["minimum"]["avg_top5_total"] == 3


def test_human_relevance_summary_returns_empty_for_fully_unlabeled_question():
    summary = human_relevance_summary({}, {("Q1", "minimum"): [1, 2, 3]})
    assert summary == {}


# --- ground_truth_summary: only computed with COMPLETE 12-label sets ---------------------


def test_ground_truth_summary_requires_all_12_labels():
    labels_by_qid = {"Q1": {i: _label(i, 1) for i in range(1, 12)}}  # only 11 labels
    selected = {("Q1", "minimum"): [1, 2, 3, 4, 5]}
    summary = ground_truth_summary(labels_by_qid, selected, full12_qids={"Q1"})
    assert summary == {}  # incomplete -- must not fabricate a partial NDCG


def test_ground_truth_summary_computes_with_complete_labels():
    labels_by_qid = {"Q1": {i: _label(i, 3 if i == 1 else 0) for i in range(1, 13)}}
    selected = {("Q1", "minimum"): [1, 2, 3, 4, 5]}
    summary = ground_truth_summary(labels_by_qid, selected, full12_qids={"Q1"})
    assert summary["minimum"]["n_questions"] == 1
    assert summary["minimum"]["ndcg_at_5"] == pytest.approx(1.0)  # position 1 (only relevant item) ranked first


def test_ground_truth_summary_excludes_non_full12_questions():
    labels_by_qid = {"Q1": {i: _label(i, 1) for i in range(1, 13)}}
    selected = {("Q1", "minimum"): [1, 2, 3, 4, 5]}
    summary = ground_truth_summary(labels_by_qid, selected, full12_qids=set())  # Q1 not in full12 set
    assert summary == {}
