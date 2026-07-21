"""Unit tests for scripts/reranker_apply_labels.py using synthetic run-
directory fixtures (tmp_path) -- no real benchmark run, no network."""

import json
from pathlib import Path

import pytest

from scripts.reranker_apply_labels import (
    build_blind_review_sheet,
    build_labeling_workload,
    load_labels,
    relevance_by_id_for_question,
    write_labeling_sheet,
)


def _make_run_dir(tmp_path, *, full12_qids=()) -> Path:
    run_dir = tmp_path / "quality_run_fixture"
    (run_dir / "frozen_candidates").mkdir(parents=True)

    manifest = [
        {"qid": "Q1", "category": "direct"},
        {"qid": "Q2", "category": "ambiguous"},
    ]
    (run_dir / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    for qid in ["Q1", "Q2"]:
        candidates = [
            {"position": i, "book_id": 49, "book_name": "b", "surah_number": 2, "surah_name": "s",
             "ayah_from": 1, "ayah_to": 1, "preview": f"preview {qid} {i}"}
            for i in range(1, 13)
        ]
        (run_dir / "frozen_candidates" / f"{qid}.json").write_text(
            json.dumps({"qid": qid, "fingerprint": "abc", "candidates": candidates}), encoding="utf-8"
        )

    rows = [
        {"qid": "Q1", "mode": "current_default", "rep": 0, "warmup": False, "success": True,
         "selected_positions": [1, 2, 3, 4, 5]},
        {"qid": "Q1", "mode": "minimum", "rep": 0, "warmup": False, "success": True,
         "selected_positions": [1, 2, 3, 6, 7]},
        {"qid": "Q2", "mode": "current_default", "rep": 0, "warmup": False, "success": True,
         "selected_positions": [8, 9, 10, 11, 12]},
        {"qid": "Q2", "mode": "minimum", "rep": 0, "warmup": False, "success": False,
         "selected_positions": []},
    ]
    with open(run_dir / "raw_metrics.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    return run_dir


# --- Labeling workload: union vs full-12 --------------------------------------------------


def test_non_full12_question_only_needs_union_of_selected_positions(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.reranker_apply_labels.FULL_12_LABEL_QIDS", ["Q2"])
    run_dir = _make_run_dir(tmp_path)
    workload = build_labeling_workload(run_dir)

    assert workload["Q1"]["full_12_labeling"] is False
    # union of {1,2,3,4,5} and {1,2,3,6,7} = {1,2,3,4,5,6,7}
    assert workload["Q1"]["positions_to_label"] == [1, 2, 3, 4, 5, 6, 7]


def test_full12_question_needs_all_twelve_positions(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.reranker_apply_labels.FULL_12_LABEL_QIDS", ["Q2"])
    run_dir = _make_run_dir(tmp_path)
    workload = build_labeling_workload(run_dir)

    assert workload["Q2"]["full_12_labeling"] is True
    assert workload["Q2"]["positions_to_label"] == list(range(1, 13))


def test_failed_mode_run_excluded_from_modes_present(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.reranker_apply_labels.FULL_12_LABEL_QIDS", [])
    run_dir = _make_run_dir(tmp_path)
    workload = build_labeling_workload(run_dir)
    assert workload["Q2"]["modes_present"] == ["current_default"]  # minimum failed, excluded


def test_write_labeling_sheet_produces_valid_json(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.reranker_apply_labels.FULL_12_LABEL_QIDS", [])
    run_dir = _make_run_dir(tmp_path)
    workload = build_labeling_workload(run_dir)
    out_path = write_labeling_sheet(run_dir, workload)
    assert out_path.exists()
    reloaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert "Q1" in reloaded


def test_labeling_sheet_never_contains_real_chunk_id(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.reranker_apply_labels.FULL_12_LABEL_QIDS", [])
    run_dir = _make_run_dir(tmp_path)
    workload = build_labeling_workload(run_dir)
    serialized = json.dumps(workload, ensure_ascii=False)
    assert "chunk_id" not in serialized


# --- Blind review sheet: only questions where BOTH modes succeeded -----------------------


def test_blind_review_sheet_excludes_questions_missing_a_mode(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.reranker_apply_labels.FULL_12_LABEL_QIDS", [])
    run_dir = _make_run_dir(tmp_path)
    workload = build_labeling_workload(run_dir)
    sheet, pairs = build_blind_review_sheet(run_dir, workload, seed=1)

    assert "Q1" in sheet  # both modes succeeded
    assert "Q2" not in sheet  # minimum failed for Q2


def test_blind_review_sheet_hides_mode_identity_in_the_sheet_itself(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.reranker_apply_labels.FULL_12_LABEL_QIDS", [])
    run_dir = _make_run_dir(tmp_path)
    workload = build_labeling_workload(run_dir)
    sheet, pairs = build_blind_review_sheet(run_dir, workload, seed=1)

    serialized = json.dumps(sheet)
    assert "current_default" not in serialized
    assert "minimum" not in serialized
    assert "system_a" in sheet["Q1"] and "system_b" in sheet["Q1"]


def test_blind_review_pairs_decode_to_correct_selected_positions(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.reranker_apply_labels.FULL_12_LABEL_QIDS", [])
    run_dir = _make_run_dir(tmp_path)
    workload = build_labeling_workload(run_dir)
    sheet, pairs = build_blind_review_sheet(run_dir, workload, seed=1)

    pair = pairs["Q1"]
    a_positions = {c["position"] for c in sheet["Q1"]["system_a"]}
    expected_a_positions = set(workload["Q1"]["selected_by_mode"][pair.a_is_mode])
    assert a_positions == expected_a_positions


# --- Labels round-trip --------------------------------------------------------------------


def test_load_labels_returns_empty_dict_when_file_missing(tmp_path):
    run_dir = tmp_path / "no_labels_yet"
    run_dir.mkdir()
    assert load_labels(run_dir) == {}


def test_load_labels_roundtrip_and_relevance_extraction(tmp_path):
    run_dir = tmp_path / "with_labels"
    run_dir.mkdir()
    labels = {
        "Q1": {
            "1": {"position": 1, "relevance": 3, "authoritative": True, "directly_citable": True,
                  "duplicate_or_redundant": False, "adds_unique_evidence": True,
                  "potentially_misleading": False, "correct_topic": True, "notes": ""},
            "2": {"position": 2, "relevance": 1, "authoritative": True, "directly_citable": False,
                  "duplicate_or_redundant": False, "adds_unique_evidence": False,
                  "potentially_misleading": False, "correct_topic": True, "notes": ""},
        }
    }
    (run_dir / "labels_completed.json").write_text(json.dumps(labels), encoding="utf-8")

    loaded = load_labels(run_dir)
    assert loaded["Q1"][1].relevance == 3
    assert loaded["Q1"][2].relevance == 1

    relevance_map = relevance_by_id_for_question(loaded["Q1"])
    assert relevance_map == {1: 3, 2: 1}


def test_load_labels_rejects_invalid_relevance_value(tmp_path):
    run_dir = tmp_path / "with_bad_labels"
    run_dir.mkdir()
    labels = {"Q1": {"1": {"position": 1, "relevance": 99, "authoritative": True, "directly_citable": True,
                            "duplicate_or_redundant": False, "adds_unique_evidence": True,
                            "potentially_misleading": False, "correct_topic": True, "notes": ""}}}
    (run_dir / "labels_completed.json").write_text(json.dumps(labels), encoding="utf-8")

    from scripts.reranker_blind_review import InvalidLabelError

    with pytest.raises(InvalidLabelError):
        load_labels(run_dir)
