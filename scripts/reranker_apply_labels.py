"""Builds the labeling workload (Sections 8 & 11) from a completed
scripts/benchmark_reranker_quality.py run directory, and applies completed
relevance labels + pairwise-review verdicts to compute the final quality
comparison. No network/DB/Gemini calls -- pure file I/O and analysis over
already-collected safe artifacts.

Workflow:
  1. build_labeling_workload(run_dir) -> for every question, the set of
     frozen-candidate POSITIONS (never real chunk_id) that need a relevance
     label: the union of both modes' selected top-5 for all questions, plus
     ALL 12 positions for questions in FULL_12_LABEL_QIDS. Writes
     labeling_sheet.json (position + safe preview only).
  2. A reviewer (in this task: the AI agent itself, clearly disclosed in the
     final report -- no separate human reviewer is available) fills in
     labels_completed.json using the RelevanceLabel schema from
     scripts/reranker_blind_review.py.
  3. build_blind_review_sheet(run_dir) -> Section 9's A/B sheet, mapping kept
     separate until decode_pairwise_reviews() is called after scoring.
  4. load_labels(...) / compute_ground_truth_metrics(...) turn completed
     labels into NDCG@5 / Precision@5 / MRR once available.
"""

import json
from pathlib import Path

from scripts.reranker_blind_review import BlindPair, RelevanceLabel, create_blind_pairs
from scripts.reranker_eval_dataset import FULL_12_LABEL_QIDS


def _latest_success_by_mode(raw_metrics: list[dict], qid: str) -> dict[str, dict]:
    """Picks rep=0 (or the first successful rep if rep=0 failed) per mode for
    the given question -- the single representative selection used for
    relevance labeling and the blind review (repeated reps are used only for
    the separate stability analysis, not for quality labeling)."""
    by_mode: dict[str, dict] = {}
    for row in raw_metrics:
        if row["qid"] != qid or row["warmup"] or not row["success"]:
            continue
        mode = row["mode"]
        if mode not in by_mode or (by_mode[mode]["rep"] != 0 and row["rep"] == 0):
            by_mode[mode] = row
    return by_mode


def build_labeling_workload(run_dir: Path) -> dict[str, dict]:
    manifest = json.loads((run_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    raw_metrics = [json.loads(line) for line in (run_dir / "raw_metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    workload = {}
    for entry in manifest:
        qid = entry["qid"]
        candidates_path = run_dir / "frozen_candidates" / f"{qid}.json"
        if not candidates_path.exists():
            continue
        candidates = json.loads(candidates_path.read_text(encoding="utf-8"))["candidates"]
        by_position = {c["position"]: c for c in candidates}

        by_mode = _latest_success_by_mode(raw_metrics, qid)
        selected_union: set[int] = set()
        for row in by_mode.values():
            selected_union.update(row["selected_positions"])

        needs_full_12 = qid in FULL_12_LABEL_QIDS
        positions_to_label = set(by_position) if needs_full_12 else selected_union

        workload[qid] = {
            "qid": qid,
            "category": entry["category"],
            "full_12_labeling": needs_full_12,
            "modes_present": sorted(by_mode),
            "selected_by_mode": {mode: row["selected_positions"] for mode, row in by_mode.items()},
            "positions_to_label": sorted(positions_to_label),
            "candidates": [by_position[p] for p in sorted(positions_to_label) if p in by_position],
        }
    return workload


def write_labeling_sheet(run_dir: Path, workload: dict[str, dict]) -> Path:
    out_path = run_dir / "labeling_sheet.json"
    out_path.write_text(json.dumps(workload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def build_blind_review_sheet(run_dir: Path, workload: dict[str, dict], seed: int) -> tuple[dict, dict[str, BlindPair]]:
    """Only questions where BOTH modes have a successful selection are
    eligible for pairwise review."""
    eligible_qids = [qid for qid, w in workload.items() if set(w["modes_present"]) >= {"current_default", "minimum"}]
    pairs = create_blind_pairs(eligible_qids, ("current_default", "minimum"), seed=seed)

    sheet = {}
    for qid in eligible_qids:
        w = workload[qid]
        pair = pairs[qid]
        candidate_by_pos = {c["position"]: c for c in w["candidates"]}
        a_positions = w["selected_by_mode"][pair.a_is_mode]
        b_positions = w["selected_by_mode"][pair.b_is_mode]
        sheet[qid] = {
            "qid": qid, "category": w["category"],
            "system_a": [candidate_by_pos.get(p) for p in a_positions],
            "system_b": [candidate_by_pos.get(p) for p in b_positions],
        }
    return sheet, pairs


def load_labels(run_dir: Path) -> dict[str, dict[int, RelevanceLabel]]:
    path = run_dir / "labels_completed.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    result: dict[str, dict[int, RelevanceLabel]] = {}
    for qid, positions in raw.items():
        result[qid] = {}
        for pos_str, label_dict in positions.items():
            result[qid][int(pos_str)] = RelevanceLabel(**label_dict)
    return result


def relevance_by_id_for_question(labels_for_question: dict[int, RelevanceLabel]) -> dict[int, int]:
    """Position -> relevance score, used directly as the `relevance_by_id`
    argument to scripts/reranker_eval_metrics.py's graded metrics (positions
    double as the safe "id" space here -- never a real chunk_id)."""
    return {pos: label.relevance for pos, label in labels_for_question.items()}
