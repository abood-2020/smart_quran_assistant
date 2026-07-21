"""Aggregation/analysis functions turning raw benchmark rows + relevance
labels into the tables required by the final report (Sections 15, 22). Pure,
dependency-free, no network/DB."""

import statistics
from collections import defaultdict

from scripts.reranker_apply_labels import relevance_by_id_for_question
from scripts.reranker_eval_metrics import (
    highly_relevant_precision_at_k,
    jaccard_similarity,
    mrr_first_relevant,
    ndcg_at_k_graded,
    ordering_changes,
    precision_at_k_graded,
    rank_biased_overlap,
    replaced_candidates,
    top_1_agreement,
)

_OUTLIER_Z = 2.0  # a run is flagged an outlier if it's >2 std devs from the mode's mean


def latency_summary(rows: list[dict], mode: str) -> dict:
    mode_rows = [r for r in rows if r["mode"] == mode and not r["warmup"]]
    successes = [r for r in mode_rows if r["success"]]
    durations = [r["duration_s"] for r in successes]
    failures = [r for r in mode_rows if not r["success"]]
    retries = [r for r in mode_rows if r["retried"]]
    thinking_tokens = [r["thinking_tokens"] for r in successes if r["thinking_tokens"] is not None]

    if not durations:
        return {"mode": mode, "n": 0, "failures": len(failures), "retries": len(retries)}

    mean = statistics.mean(durations)
    stdev = statistics.stdev(durations) if len(durations) > 1 else 0.0
    outliers = sum(1 for d in durations if stdev > 0 and abs(d - mean) > _OUTLIER_Z * stdev)

    return {
        "mode": mode, "n": len(durations), "min": min(durations), "median": statistics.median(durations),
        "mean": mean, "max": max(durations), "stdev": stdev, "outliers": outliers,
        "retries": len(retries), "failures": len(failures),
        "thinking_tokens_mean": statistics.mean(thinking_tokens) if thinking_tokens else None,
        "thinking_tokens_min": min(thinking_tokens) if thinking_tokens else None,
        "thinking_tokens_max": max(thinking_tokens) if thinking_tokens else None,
    }


def latency_by_category(rows: list[dict], manifest: list[dict], mode: str) -> dict[str, dict]:
    category_by_qid = {m["qid"]: m["category"] for m in manifest}
    by_category: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        cat = category_by_qid.get(r["qid"])
        if cat is not None:
            by_category[cat].append(r)
    return {cat: latency_summary(cat_rows, mode) for cat, cat_rows in by_category.items()}


def stability_row(rows: list[dict], qid: str, mode_a: str, mode_b: str) -> dict | None:
    """One row of the "ranking stability" table for a single question --
    compares the rep=0 selection of both modes. None if either mode is
    missing a successful rep=0 result."""
    a = next((r for r in rows if r["qid"] == qid and r["mode"] == mode_a and r["rep"] == 0 and r["success"]), None)
    b = next((r for r in rows if r["qid"] == qid and r["mode"] == mode_b and r["rep"] == 0 and r["success"]), None)
    if a is None or b is None:
        return None
    pos_a, pos_b = a["selected_positions"], b["selected_positions"]
    return {
        "qid": qid,
        "jaccard": jaccard_similarity(pos_a, pos_b),
        "rbo": rank_biased_overlap(pos_a, pos_b),
        "top_1_agreement": top_1_agreement(pos_a, pos_b),
        "ordering_changes": ordering_changes(pos_a, pos_b),
        "replaced_candidates": replaced_candidates(pos_a, pos_b),
    }


def stability_by_category(rows: list[dict], manifest: list[dict], mode_a: str, mode_b: str) -> dict[str, dict]:
    category_by_qid = {m["qid"]: m["category"] for m in manifest}
    per_row = [stability_row(rows, m["qid"], mode_a, mode_b) for m in manifest]
    per_row = [r for r in per_row if r is not None]

    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in per_row:
        cat = category_by_qid.get(row["qid"])
        if cat is not None:
            by_category[cat].append(row)

    summary = {}
    for cat, cat_rows in by_category.items():
        summary[cat] = {
            "questions": len(cat_rows),
            "avg_jaccard": statistics.mean(r["jaccard"] for r in cat_rows),
            "top_1_agreement_rate": statistics.mean(1.0 if r["top_1_agreement"] else 0.0 for r in cat_rows),
            "avg_ordering_changes": statistics.mean(r["ordering_changes"] for r in cat_rows),
            "avg_replaced_candidates": statistics.mean(r["replaced_candidates"] for r in cat_rows),
        }
    return summary


def human_relevance_summary(labels_by_qid: dict, selected_by_qid_mode: dict[tuple[str, str], list[int]]) -> dict:
    """`selected_by_qid_mode`: {(qid, mode): [selected positions]}. Only
    positions that were actually labeled are scored -- an unlabeled selected
    position is skipped, never treated as 0 (that would fabricate data)."""
    per_mode: dict[str, list[dict]] = defaultdict(list)
    for (qid, mode), positions in selected_by_qid_mode.items():
        labels = labels_by_qid.get(qid, {})
        scores = [labels[p].relevance for p in positions if p in labels]
        if not scores:
            continue
        citable = sum(1 for p in positions if p in labels and labels[p].directly_citable)
        irrelevant = sum(1 for s in scores if s == 0)
        per_mode[mode].append({
            "qid": qid, "top1": scores[0] if scores else None, "top5_total": sum(scores),
            "relevant_or_better": sum(1 for s in scores if s >= 2), "irrelevant": irrelevant,
            "citable": citable, "sufficient_evidence": sum(1 for s in scores if s >= 2) >= 2,
        })

    summary = {}
    for mode, question_rows in per_mode.items():
        if not question_rows:
            continue
        summary[mode] = {
            "n_questions": len(question_rows),
            "avg_top1": statistics.mean(r["top1"] for r in question_rows if r["top1"] is not None),
            "avg_top5_total": statistics.mean(r["top5_total"] for r in question_rows),
            "avg_relevant_or_better": statistics.mean(r["relevant_or_better"] for r in question_rows),
            "avg_irrelevant": statistics.mean(r["irrelevant"] for r in question_rows),
            "avg_citable": statistics.mean(r["citable"] for r in question_rows),
            "sufficient_evidence_rate": statistics.mean(1.0 if r["sufficient_evidence"] else 0.0 for r in question_rows),
        }
    return summary


def ground_truth_summary(
    full12_labels_by_qid: dict, selected_by_qid_mode: dict[tuple[str, str], list[int]], full12_qids: set[str]
) -> dict:
    """Only computed for questions with a COMPLETE 12-candidate label set --
    never partial (that would silently understate the true ideal ranking)."""
    per_mode: dict[str, list[dict]] = defaultdict(list)
    for (qid, mode), positions in selected_by_qid_mode.items():
        if qid not in full12_qids or qid not in full12_labels_by_qid:
            continue
        relevance_by_id = relevance_by_id_for_question(full12_labels_by_qid[qid])
        if len(relevance_by_id) < 12:
            continue  # incomplete label set for this question -- skip, don't fabricate
        per_mode[mode].append({
            "qid": qid,
            "precision_at_5": precision_at_k_graded(positions, relevance_by_id, 5, threshold=2),
            "highly_relevant_precision_at_5": highly_relevant_precision_at_k(positions, relevance_by_id, 5),
            "ndcg_at_5": ndcg_at_k_graded(positions, relevance_by_id, 5),
            "mrr": mrr_first_relevant(positions, relevance_by_id, threshold=3),
        })

    summary = {}
    for mode, rows in per_mode.items():
        if not rows:
            continue
        summary[mode] = {
            "n_questions": len(rows),
            "precision_at_5": statistics.mean(r["precision_at_5"] for r in rows),
            "highly_relevant_precision_at_5": statistics.mean(r["highly_relevant_precision_at_5"] for r in rows),
            "ndcg_at_5": statistics.mean(r["ndcg_at_5"] for r in rows),
            "mrr": statistics.mean(r["mrr"] for r in rows),
        }
    return summary
