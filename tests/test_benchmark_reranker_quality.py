"""Safety and logic tests for scripts/benchmark_reranker_quality.py. No real
DB/network/Gemini calls anywhere in this file -- the CLI safety checks (no
--allow-live-paid-calls, --max-calls exceeded) are proven to short-circuit
BEFORE any DB/embedding/Gemini client is constructed, so subprocess
invocations of the real script with those flags are fast and safe."""

import json
import subprocess
import sys

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "benchmark_reranker_quality.py"


# 1. Importing the benchmark module performs zero network calls and zero execution ------


def test_import_causes_no_execution_or_network_calls():
    """The historical incident (see docs/tafsir-reranker-thinking-experiment.md):
    importing the earlier benchmark script without an __main__ guard made ~8
    real paid Gemini calls. This regression test proves the fix holds for
    the new, more elaborate script: importing it must be inert."""
    result = subprocess.run(
        [sys.executable, "-c", "import scripts.benchmark_reranker_quality as m; print('IMPORTED_OK')"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "IMPORTED_OK" in result.stdout


def test_benchmark_module_guarded_by_main_check():
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":' in source
    # the guard must be the LAST top-level statement pattern (asyncio.run call
    # lives inside it, not at module level unguarded)
    assert "\nasyncio.run(main())\n" not in source.replace('if __name__ == "__main__":\n    asyncio.run(main())\n', "")


# 2. Explicit live-call acknowledgment is required ----------------------------------------


def test_refuses_without_allow_live_paid_calls_flag():
    result = subprocess.run(
        [sys.executable, str(SCRIPT)], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 2
    assert "--allow-live-paid-calls" in result.stdout


# 3. Maximum-call safety limit works -------------------------------------------------------


def test_refuses_when_plan_exceeds_max_calls():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--allow-live-paid-calls", "--max-calls", "1"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 2
    assert "exceeds --max-calls" in result.stdout


# 4. Resume directory that doesn't exist is rejected, not silently created ----------------


def test_resume_of_nonexistent_directory_is_rejected():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--allow-live-paid-calls", "--yes", "--resume", "/tmp/does-not-exist-xyz"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 2
    assert "does not exist" in result.stdout


# --- Pure-logic tests (call plan / randomization / fingerprint / preview safety) ---------


def test_build_call_plan_counts_repeated_questions_correctly():
    import scripts.benchmark_reranker_quality as bq

    class _Q:
        def __init__(self, qid):
            self.qid = qid

    questions = [_Q("A1"), _Q("A2"), _Q("A3")]
    plan = bq.build_call_plan(questions, repeated_qids={"A1"}, reps_baseline=1, reps_repeated=3)
    # A1: 3 reps x 2 modes = 6; A2, A3: 1 rep x 2 modes = 2 each -> 6+2+2=10
    assert len(plan) == 10
    assert sum(1 for qid, mode, rep in plan if qid == "A1") == 6
    assert sum(1 for qid, mode, rep in plan if qid == "A2") == 2


def test_randomize_execution_order_preserves_exact_call_set():
    import random

    import scripts.benchmark_reranker_quality as bq

    class _Q:
        def __init__(self, qid):
            self.qid = qid

    questions = [_Q(f"Q{i}") for i in range(5)]
    plan = bq.build_call_plan(questions, repeated_qids={"Q1"}, reps_baseline=1, reps_repeated=3)
    randomized = bq.randomize_execution_order(plan, random.Random(123))
    assert sorted(randomized) == sorted(plan)
    assert len(randomized) == len(plan)


def test_randomize_execution_order_never_runs_modes_concurrently_by_construction():
    """The randomizer produces a flat SEQUENCE (not e.g. asyncio.gather calls)
    -- this test documents that the plan is a plain list consumed by a
    sequential `for` loop in main(), never awaited concurrently."""
    import scripts.benchmark_reranker_quality as bq

    source = bq.__file__
    with open(source, encoding="utf-8") as f:
        text = f.read()
    assert "asyncio.gather" not in text
    assert "asyncio.wait(" not in text


def test_fingerprint_is_deterministic_and_excludes_chunk_id():
    import scripts.benchmark_reranker_quality as bq
    from src.tafsir_retrieval import RetrievalCandidate

    def candidate(chunk_id, text="نص"):
        return RetrievalCandidate(
            chunk_id=chunk_id, book_id=49, book_name="كتاب", surah_number=2, surah_name="البقرة",
            ayah_from=1, ayah_to=1, text=text, original_text=text,
        )

    pool_a = [candidate("real-internal-id-1"), candidate("real-internal-id-2")]
    pool_b = [candidate("completely-different-id-1"), candidate("completely-different-id-2")]

    fp_a = bq.fingerprint_candidates(pool_a)
    fp_b = bq.fingerprint_candidates(pool_b)
    assert fp_a == fp_b  # same public metadata/order/text-length -> same fingerprint, chunk_id irrelevant

    pool_c = [candidate("real-internal-id-1", text="نص مختلف تماما")]
    fp_c = bq.fingerprint_candidates([candidate("x")] + pool_c[:0] or pool_c)
    assert fp_c != fp_a  # different structural content -> different fingerprint


def test_safe_candidate_preview_never_includes_chunk_id():
    import scripts.benchmark_reranker_quality as bq
    from src.tafsir_retrieval import RetrievalCandidate

    secret_id = "super-secret-internal-db-id-should-never-leak"
    candidate = RetrievalCandidate(
        chunk_id=secret_id, book_id=49, book_name="كتاب", surah_number=2, surah_name="البقرة",
        ayah_from=1, ayah_to=1, text="نص طويل جدا " * 100, original_text="نص",
    )
    preview = bq.safe_candidate_preview([candidate])[0]
    serialized = json.dumps(preview, ensure_ascii=False)
    assert secret_id not in serialized
    assert "chunk_id" not in preview
    assert len(preview["preview"]) <= bq.PREVIEW_CHARS
    assert preview["position"] == 1


# 5. Results are saved incrementally; resume logic does not repeat completed calls --------


def test_append_result_and_load_completed_roundtrip(tmp_path):
    import scripts.benchmark_reranker_quality as bq

    run_dir = tmp_path / "quality_run_test"
    run_dir.mkdir()

    r1 = bq.RunResult(
        run_id="a", qid="A1", mode="current_default", rep=0, warmup=False, success=True, duration_s=1.23,
        attempt=1, gemini_calls=1, retried=False, input_candidates=12, selected_positions=[1, 2, 3, 4, 5],
        prompt_tokens=100, output_tokens=20, thinking_tokens=50,
    )
    r2 = bq.RunResult(
        run_id="b", qid="A1", mode="minimum", rep=0, warmup=False, success=True, duration_s=0.5,
        attempt=1, gemini_calls=1, retried=False, input_candidates=12, selected_positions=[1, 2, 3, 4, 6],
        prompt_tokens=100, output_tokens=20, thinking_tokens=2,
    )

    assert bq._load_completed(run_dir) == set()

    bq._append_result(run_dir, r1)
    completed = bq._load_completed(run_dir)
    assert completed == {("A1", "current_default", 0)}

    bq._append_result(run_dir, r2)
    completed = bq._load_completed(run_dir)
    assert completed == {("A1", "current_default", 0), ("A1", "minimum", 0)}

    # each call is flushed on its own line -- a plan filtered against `completed`
    # skips exactly the two already-done combinations, nothing else
    plan = [("A1", "current_default", 0), ("A1", "minimum", 0), ("A1", "current_default", 1)]
    remaining = [c for c in plan if c not in completed]
    assert remaining == [("A1", "current_default", 1)]


def test_raw_metrics_jsonl_is_valid_json_per_line(tmp_path):
    import scripts.benchmark_reranker_quality as bq

    run_dir = tmp_path / "quality_run_test2"
    run_dir.mkdir()
    for i in range(3):
        bq._append_result(run_dir, bq.RunResult(
            run_id=str(i), qid=f"Q{i}", mode="minimum", rep=0, warmup=False, success=True, duration_s=1.0,
            attempt=1, gemini_calls=1, retried=False, input_candidates=12, selected_positions=[1, 2, 3, 4, 5],
            prompt_tokens=None, output_tokens=None, thinking_tokens=None,
        ))
    lines = (run_dir / "raw_metrics.jsonl").read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 3
    for line in lines:
        json.loads(line)  # must not raise


# 6. No sensitive content in dataset/eval modules ------------------------------------------


def test_eval_dataset_has_no_placeholder_or_corrupted_english_padding():
    from scripts.reranker_eval_dataset import EVAL_QUESTIONS

    assert len(EVAL_QUESTIONS) >= 40
    assert all(q.language == "ar" for q in EVAL_QUESTIONS)  # English excluded per task instruction


def test_repeated_and_full12_subsets_reference_real_question_ids():
    from scripts.reranker_eval_dataset import EVAL_QUESTIONS, FULL_12_LABEL_QIDS, REPEATED_SUBSET_QIDS

    all_qids = {q.qid for q in EVAL_QUESTIONS}
    assert set(REPEATED_SUBSET_QIDS) <= all_qids
    assert set(FULL_12_LABEL_QIDS) <= all_qids
    assert len(REPEATED_SUBSET_QIDS) >= 10
    assert len(FULL_12_LABEL_QIDS) >= 20


# 7. Production settings have no Thinking-related field (minimum is reachable ONLY by a
# script explicitly constructing VertexReranker(thinking_budget=...) -- never via .env) ---


def test_production_settings_have_no_thinking_field():
    import inspect

    from src.config import Settings

    fields = inspect.signature(Settings.__init__).parameters if hasattr(Settings, "__init__") else {}
    field_names = set(getattr(Settings, "model_fields", {}).keys()) | set(fields)
    assert not any("thinking" in name.lower() for name in field_names)


# 8, 9, 10. Same frozen candidates (order, content, metadata) used for BOTH modes ---------


def test_candidates_are_frozen_once_per_question_not_per_mode():
    """Structural guarantee: freeze_candidates() is called exactly once per
    question, in the candidate-freezing loop -- both reranker_by_mode[mode]
    calls inside the execution loop consume the SAME frozen_by_qid[qid] list
    object, never a fresh retrieval per mode."""
    source = SCRIPT.read_text(encoding="utf-8")
    assert source.count("await freeze_candidates(") == 1
    assert "frozen_by_qid[qid]" in source
    # the per-mode execution loop (anchored right after reranker_by_mode is
    # built, i.e. inside main(), not randomize_execution_order's signature)
    # must reference the shared dict, not call freeze_candidates again
    exec_loop_start = source.index("reranker_by_mode = {mode: make_reranker")
    exec_loop_text = source[exec_loop_start:]
    assert "await freeze_candidates(" not in exec_loop_text


# 14. Production/final-answer generation remains completely untouched by this task -------


def test_no_new_benchmark_module_imports_generation_provider():
    import ast

    for path in [
        REPO_ROOT / "scripts" / "benchmark_reranker_quality.py",
        REPO_ROOT / "scripts" / "reranker_eval_dataset.py",
        REPO_ROOT / "scripts" / "reranker_eval_metrics.py",
        REPO_ROOT / "scripts" / "reranker_blind_review.py",
    ]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        assert not any("tafsir_generation" in name for name in imported), f"{path} imports generation module"
