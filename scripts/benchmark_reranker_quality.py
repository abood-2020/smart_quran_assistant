"""EXPERIMENT-ONLY, safety-hardened quality-validation benchmark: compares
`minimum` Gemini Thinking against `current/default` (model-default dynamic
Thinking) for VertexReranker, across a 43-question evaluation set
(scripts/reranker_eval_dataset.py). Never adopted as a default -- see
docs/tafsir-reranker-thinking-experiment.md and the task's own final report.

Uses the real, unmodified VertexReranker class via its experiment-only
`thinking_budget` constructor seam (src/tafsir_reranker.py) -- both
production code paths (get_tafsir_reranker(), src/tafsir_rag.py) are
untouched and continue to omit thinking_budget entirely.

SAFETY (Section 18 of the task spec):
  - Guarded by `if __name__ == "__main__":` -- importing this module performs
    ZERO network calls and ZERO benchmark execution (regression-tested in
    tests/test_benchmark_reranker_quality.py).
  - Refuses to run without --allow-live-paid-calls.
  - Displays the exact planned call count before running and requires typed
    confirmation (skippable only with --yes, which does NOT bypass
    --allow-live-paid-calls).
  - Enforces --max-calls as a hard ceiling; refuses if the plan exceeds it.
  - Every run gets a unique, timestamped, never-overwritten run directory
    under scripts/benchmark_results/.
  - Results are saved incrementally (one JSON line per completed call,
    flushed immediately) so a Ctrl+C or crash loses at most the in-flight call.
  - --resume <run_dir> skips (qid, mode, rep) combinations already present in
    that run's raw_metrics.jsonl -- retrieval is always re-run on resume
    (cheap, and this task requires "no cache" for retrieval anyway), and the
    freshly-fetched candidates are checked against the original run's saved
    fingerprint before any reranking call is skipped or reused.
  - SIGINT is caught: the in-progress call is allowed to finish (or fail),
    its result is flushed, and the process exits cleanly instead of
    corrupting the incremental log.

Run (from repo root):
  .venv/bin/python scripts/benchmark_reranker_quality.py --allow-live-paid-calls --yes
Resume an interrupted run:
  .venv/bin/python scripts/benchmark_reranker_quality.py --allow-live-paid-calls --yes \
      --resume scripts/benchmark_results/quality_run_<timestamp>
"""

import argparse
import hashlib
import json
import logging
import random
import re
import signal
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.config import get_settings
from src.db.session import async_session_factory
from src.db.tafsir_chunk_repository import TafsirChunkRepository
from src.embedding.factory import get_embedding_client
from src.tafsir_reranker import THINKING_BUDGET_MINIMUM, RerankerError, VertexReranker
from src.tafsir_retrieval import DenseRetriever, HybridRetriever, LexicalRetriever, RetrievalRequest

MODES = ["current_default", "minimum"]  # 'disabled' intentionally excluded -- see task Section 1
MODE_BUDGETS = {"current_default": None, "minimum": THINKING_BUDGET_MINIMUM}

RESULTS_ROOT = Path(__file__).parent / "benchmark_results"
PREVIEW_CHARS = 300  # long enough for relevance judgment, short of dumping full copyrighted paragraphs
RANDOM_SEED = 20260719

_SUCCESS_RE = re.compile(
    r"tafsir_rerank success op=\S+ attempt=(\d+)/(\d+) gemini_calls=(\d+) "
    r"request_duration=([\d.]+)s parsing_duration=([\d.]+)s"
)
_FAILURE_RE = re.compile(r"tafsir_rerank final_failure op=\S+ attempt=(\d+)/(\d+) gemini_calls=(\d+)")
_RETRY_RE = re.compile(r"tafsir_rerank retrying op=\S+")

_interrupted = False


def _handle_sigint(signum, frame):
    global _interrupted
    _interrupted = True
    print("\n[SIGINT] finishing the in-flight call, then stopping cleanly...", file=sys.stderr)


class _LogCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@dataclass
class RunResult:
    run_id: str
    qid: str
    mode: str
    rep: int
    warmup: bool
    success: bool
    duration_s: float
    attempt: int | None
    gemini_calls: int | None
    retried: bool
    input_candidates: int
    selected_positions: list[int]
    prompt_tokens: int | None
    output_tokens: int | None
    thinking_tokens: int | None


def build_call_plan(questions, repeated_qids: set[str], reps_baseline=1, reps_repeated=3):
    """Returns a list of (qid, mode, rep) tuples -- the full set of planned
    reranking calls, excluding warm-up. Order here is NOT execution order
    (that's block-randomized separately); this is just the plan/count."""
    plan = []
    for q in questions:
        n_reps = reps_repeated if q.qid in repeated_qids else reps_baseline
        for mode in MODES:
            for rep in range(n_reps):
                plan.append((q.qid, mode, rep))
    return plan


def randomize_execution_order(plan, rng: random.Random):
    """Groups by (qid, rep) and shuffles MODE order within each group, to
    reduce temporary provider-load bias between modes (Sections 5 & 6) --
    changes only the order calls run in, never which (qid, mode, rep)
    combinations are planned."""
    groups: dict[tuple[str, int], list[str]] = {}
    order: list[tuple[str, int]] = []
    for qid, mode, rep in plan:
        key = (qid, rep)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(mode)

    result = []
    for qid, rep in order:
        modes = groups[(qid, rep)][:]
        rng.shuffle(modes)
        result.extend((qid, mode, rep) for mode in modes)
    return result


def fingerprint_candidates(candidates) -> str:
    """Safe structural fingerprint -- NEVER the real chunk_id. Verifies two
    candidate sets are the same public-metadata structure in the same order,
    without revealing any private/internal identifier."""
    payload = json.dumps(
        [[c.surah_number, c.ayah_from, c.ayah_to, c.book_id, len(c.text)] for c in candidates], sort_keys=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def safe_candidate_preview(candidates) -> list[dict]:
    """Safe, size-capped, position-labeled (never real chunk_id) view of a
    frozen candidate set -- suitable for both the persisted artifact and the
    human/LLM relevance-labeling workflow."""
    return [
        {
            "position": i + 1,
            "book_id": c.book_id,
            "book_name": c.book_name,
            "surah_number": c.surah_number,
            "surah_name": c.surah_name,
            "ayah_from": c.ayah_from,
            "ayah_to": c.ayah_to,
            "preview": c.text[:PREVIEW_CHARS],
        }
        for i, c in enumerate(candidates)
    ]


async def freeze_candidates(settings, embedder, repo, question_text: str):
    dense = DenseRetriever(embedder, settings.embedding_model, settings.embedding_dimensions, repo)
    lexical = LexicalRetriever("vertex", settings.embedding_model, settings.embedding_dimensions, repo)
    hybrid = HybridRetriever(dense, lexical, rrf_k=settings.hybrid_rrf_k)
    async with async_session_factory() as session:
        request = RetrievalRequest(
            query=question_text, dense_top_k=settings.hybrid_dense_top_k, lexical_top_k=settings.hybrid_lexical_top_k
        )
        fused = await hybrid.search(session, request)
    return list(fused[: settings.rerank_candidate_count])


def make_reranker(mode: str, settings) -> VertexReranker:
    return VertexReranker(
        model_name=settings.rerank_model or "gemini-2.5-flash",
        timeout_seconds=settings.rerank_timeout_seconds,
        max_retries=2,
        retry_backoff_seconds=1.0,
        project=settings.google_cloud_project or None,
        location=settings.google_cloud_location or None,
        thinking_budget=MODE_BUDGETS[mode],
    )


async def run_single(reranker: VertexReranker, question_text: str, frozen_candidates, *, qid, mode, rep, warmup):
    metadata_sink: list = []
    reranker._on_response_metadata = metadata_sink.append
    logger = logging.getLogger("src.tafsir_reranker")
    handler = _LogCapture()
    prior_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)

    run_id = uuid.uuid4().hex[:8]
    position_by_chunk_id = {c.chunk_id: i + 1 for i, c in enumerate(frozen_candidates)}

    t0 = time.monotonic()
    success = True
    selected_positions: list[int] = []
    try:
        result = await reranker.rerank(query=question_text, candidates=frozen_candidates, top_n=5)
        selected_positions = [position_by_chunk_id[c.chunk_id] for c in result]
    except RerankerError:
        success = False
    duration = time.monotonic() - t0

    logger.removeHandler(handler)
    logger.setLevel(prior_level)

    attempt = gemini_calls = None
    retried = any(_RETRY_RE.search(m) for m in handler.messages)
    for msg in handler.messages:
        m = _SUCCESS_RE.search(msg) or _FAILURE_RE.search(msg)
        if m:
            groups = m.groups()
            attempt, gemini_calls = int(groups[0]), int(groups[2])

    last_meta = metadata_sink[-1] if metadata_sink else None
    prompt_tokens = getattr(last_meta, "prompt_token_count", None) if last_meta is not None else None
    output_tokens = getattr(last_meta, "candidates_token_count", None) if last_meta is not None else None
    thinking_tokens = getattr(last_meta, "thoughts_token_count", None) if last_meta is not None else None

    return RunResult(
        run_id=run_id, qid=qid, mode=mode, rep=rep, warmup=warmup, success=success, duration_s=duration,
        attempt=attempt, gemini_calls=gemini_calls, retried=retried, input_candidates=len(frozen_candidates),
        selected_positions=selected_positions, prompt_tokens=prompt_tokens, output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
    )


def _load_completed(run_dir: Path) -> set[tuple[str, str, int]]:
    metrics_path = run_dir / "raw_metrics.jsonl"
    if not metrics_path.exists():
        return set()
    completed = set()
    with open(metrics_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            completed.add((row["qid"], row["mode"], row["rep"]))
    return completed


def _append_result(run_dir: Path, result: RunResult) -> None:
    with open(run_dir / "raw_metrics.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
        f.flush()


async def main():
    from scripts.reranker_eval_dataset import EVAL_QUESTIONS, REPEATED_SUBSET_QIDS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-live-paid-calls", action="store_true", help="Required to run live at all.")
    parser.add_argument("--max-calls", type=int, default=200, help="Hard safety ceiling on reranking calls.")
    parser.add_argument("--yes", action="store_true", help="Skip interactive typed confirmation.")
    parser.add_argument("--resume", type=str, default=None, help="Path to an existing run directory to resume.")
    args = parser.parse_args()

    repeated_qids = set(REPEATED_SUBSET_QIDS)
    plan = build_call_plan(EVAL_QUESTIONS, repeated_qids)
    planned_calls = len(plan)
    plan = randomize_execution_order(plan, random.Random(RANDOM_SEED))

    print(f"Planned reranking calls: {planned_calls} (across {len(EVAL_QUESTIONS)} questions, "
          f"{len(repeated_qids)} repeated 3x/mode, rest 1x/mode)")
    print(f"Planned retrieval passes: {len(EVAL_QUESTIONS)} (cheap, no Gemini cost)")

    if not args.allow_live_paid_calls:
        print("Refusing to run: pass --allow-live-paid-calls to acknowledge this makes real paid Gemini calls.")
        sys.exit(2)

    if planned_calls > args.max_calls:
        print(f"Refusing to run: planned {planned_calls} calls exceeds --max-calls={args.max_calls}.")
        sys.exit(2)

    if not args.yes:
        response = input(f"This will make ~{planned_calls} real paid Gemini calls. Type 'yes' to proceed: ")
        if response.strip().lower() != "yes":
            print("Aborted.")
            sys.exit(1)

    if args.resume:
        run_dir = Path(args.resume)
        if not run_dir.exists():
            print(f"Resume directory does not exist: {run_dir}")
            sys.exit(2)
        print(f"Resuming run at {run_dir}")
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = RESULTS_ROOT / f"quality_run_{timestamp}"
        run_dir.mkdir(parents=True, exist_ok=False)  # never overwrite an existing run
        (run_dir / "frozen_candidates").mkdir()
        print(f"New run directory: {run_dir}")

    completed = _load_completed(run_dir)
    if completed:
        print(f"Resuming: {len(completed)} calls already completed, will be skipped.")

    signal.signal(signal.SIGINT, _handle_sigint)

    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()
    embedder = get_embedding_client()
    repo = TafsirChunkRepository()

    # --- freeze candidates (always re-run retrieval; verified against any
    # prior fingerprint on resume; no cache) ---
    frozen_by_qid: dict[str, list] = {}
    dataset_manifest = []
    for q in EVAL_QUESTIONS:
        pool = await freeze_candidates(settings, embedder, repo, q.text)
        fingerprint = fingerprint_candidates(pool)
        fp_path = run_dir / "frozen_candidates" / f"{q.qid}.json"
        if fp_path.exists():
            prior = json.loads(fp_path.read_text(encoding="utf-8"))
            if prior["fingerprint"] != fingerprint:
                print(f"WARNING: {q.qid} candidate fingerprint changed since original run "
                      f"({prior['fingerprint']} -> {fingerprint}); skipping remaining calls for this question.")
                frozen_by_qid[q.qid] = None
                continue
        else:
            fp_path.write_text(
                json.dumps({"qid": q.qid, "fingerprint": fingerprint, "candidates": safe_candidate_preview(pool)},
                           ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        frozen_by_qid[q.qid] = pool
        dataset_manifest.append({
            "qid": q.qid, "category": q.category, "language": q.language, "expected_topic": q.expected_topic,
            "multi_evidence_expected": q.multi_evidence_expected,
            "insufficient_evidence_possible": q.insufficient_evidence_possible, "origin": q.origin,
            "repeated_subset": q.qid in repeated_qids, "candidate_fingerprint": fingerprint,
        })
    (run_dir / "dataset_manifest.json").write_text(
        json.dumps(dataset_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Froze candidates for {sum(1 for v in frozen_by_qid.values() if v is not None)}/{len(EVAL_QUESTIONS)} questions.")

    # --- warm-up (excluded from measured results) ---
    if not completed:
        first_qid = EVAL_QUESTIONS[0].qid
        if frozen_by_qid[first_qid] is not None:
            warmup_reranker = make_reranker("current_default", settings)
            print("Running warm-up call (current_default, first question) -- excluded from results...")
            warmup_result = await run_single(
                warmup_reranker, EVAL_QUESTIONS[0].text, frozen_by_qid[first_qid],
                qid=first_qid, mode="current_default", rep=-1, warmup=True,
            )
            print(f"warm-up: success={warmup_result.success} duration={warmup_result.duration_s:.2f}s (discarded)")

    # --- execution order: block-randomized per (question, rep-pass) ---
    reranker_by_mode = {mode: make_reranker(mode, settings) for mode in MODES}
    question_by_qid = {q.qid: q for q in EVAL_QUESTIONS}

    executed = 0
    for qid, mode, rep in plan:
        if (qid, mode, rep) in completed:
            continue
        if frozen_by_qid.get(qid) is None:
            continue
        if _interrupted:
            print("Stopping due to SIGINT.")
            break

        q = question_by_qid[qid]
        r = await run_single(
            reranker_by_mode[mode], q.text, frozen_by_qid[qid], qid=qid, mode=mode, rep=rep, warmup=False,
        )
        _append_result(run_dir, r)
        executed += 1
        print(
            f"[{executed}] qid={qid:4s} cat={q.category:22s} mode={mode:16s} success={r.success} "
            f"duration={r.duration_s:7.2f}s retried={r.retried} thinking_tokens={r.thinking_tokens} "
            f"selected={r.selected_positions}"
        )

    print(f"\nDone. {executed} new calls executed this run. Run directory: {run_dir}")
    print("Next: run the labeling/analysis pass separately against this run directory.")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
