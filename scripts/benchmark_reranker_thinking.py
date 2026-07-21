"""EXPERIMENT-ONLY benchmark: measures whether Gemini Thinking configuration
materially affects VertexReranker latency/output stability. Never adopted as
a default -- see docs/tafsir-reranker-thinking-experiment.md.

Uses the real, unmodified VertexReranker class (src/tafsir_reranker.py) with
its experiment-only `thinking_budget`/`on_response_metadata` constructor
seam (both default to None in every production code path -- get_tafsir_reranker()
never sets them). This script is the ONLY caller that sets them.

For every question: retrieval runs exactly ONCE (dense+lexical+RRF), the
resulting 12-candidate pool is frozen, and the SAME frozen candidates are
reused verbatim for every Thinking mode and every repeated run -- no mode
ever sees a different candidate set, order, or content than any other.

Safety: never prints/logs real chunk_id, chunk text, or the question text
itself (only question_index and length). Selected candidates are reported
only as their 1-indexed POSITION within the frozen per-question list
(P1..P12), which is stable across modes for the same question but reveals
nothing about real content or identifiers.

Run: .venv/bin/python scripts/benchmark_reranker_thinking.py
"""

import asyncio
import json
import logging
import random
import re
import statistics
import time
import uuid
from dataclasses import dataclass

from src.config import get_settings
from src.db.session import async_session_factory
from src.db.tafsir_chunk_repository import TafsirChunkRepository
from src.embedding.factory import get_embedding_client
from src.tafsir_reranker import (
    THINKING_BUDGET_DISABLED,
    THINKING_BUDGET_MINIMUM,
    RerankerError,
    VertexReranker,
)
from src.tafsir_retrieval import DenseRetriever, HybridRetriever, LexicalRetriever, RetrievalRequest

QUESTIONS = [
    "ما هي اركان الاسلام",
    "ما فضل آية الكرسي؟",
    "ما حكم الصيام في السفر؟",
]

RUNS_PER_MODE = 3
MODE_BUDGETS = {
    "current_default": None,  # untouched -- relies on model default, identical to production
    "minimum": THINKING_BUDGET_MINIMUM,
    "disabled": THINKING_BUDGET_DISABLED,
}
RANDOM_SEED = 20260719  # fixed, only for reproducible mode-order shuffling -- not a quality lever

_SUCCESS_RE = re.compile(
    r"tafsir_rerank success op=\S+ attempt=(\d+)/(\d+) gemini_calls=(\d+) "
    r"request_duration=([\d.]+)s parsing_duration=([\d.]+)s"
)
_FAILURE_RE = re.compile(r"tafsir_rerank final_failure op=\S+ attempt=(\d+)/(\d+) gemini_calls=(\d+)")
_RETRY_RE = re.compile(r"tafsir_rerank retrying op=\S+")


class _LogCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@dataclass
class RunResult:
    run_id: str
    question_index: int
    mode: str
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


async def freeze_candidates(settings, embedder, repo, question: str):
    dense = DenseRetriever(embedder, settings.embedding_model, settings.embedding_dimensions, repo)
    lexical = LexicalRetriever("vertex", settings.embedding_model, settings.embedding_dimensions, repo)
    hybrid = HybridRetriever(dense, lexical, rrf_k=settings.hybrid_rrf_k)
    async with async_session_factory() as session:
        request = RetrievalRequest(
            query=question, dense_top_k=settings.hybrid_dense_top_k, lexical_top_k=settings.hybrid_lexical_top_k
        )
        fused = await hybrid.search(session, request)
    pool = list(fused[: settings.rerank_candidate_count])
    assert len(pool) == settings.rerank_candidate_count, (
        f"expected {settings.rerank_candidate_count} frozen candidates, got {len(pool)}"
    )
    return pool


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


async def run_single(reranker: VertexReranker, question: str, frozen_candidates, *, question_index, mode, warmup):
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
        result = await reranker.rerank(query=question, candidates=frozen_candidates, top_n=5)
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
            attempt, _max_attempt, gemini_calls = int(groups[0]), int(groups[1]), int(groups[2])

    last_meta = metadata_sink[-1] if metadata_sink else None
    prompt_tokens = getattr(last_meta, "prompt_token_count", None) if last_meta is not None else None
    output_tokens = getattr(last_meta, "candidates_token_count", None) if last_meta is not None else None
    thinking_tokens = getattr(last_meta, "thoughts_token_count", None) if last_meta is not None else None

    return RunResult(
        run_id=run_id, question_index=question_index, mode=mode, warmup=warmup, success=success,
        duration_s=duration, attempt=attempt, gemini_calls=gemini_calls, retried=retried,
        input_candidates=len(frozen_candidates), selected_positions=selected_positions,
        prompt_tokens=prompt_tokens, output_tokens=output_tokens, thinking_tokens=thinking_tokens,
    )


async def main():
    logging.basicConfig(level=logging.WARNING)  # only our own capture handler sees DEBUG
    settings = get_settings()
    embedder = get_embedding_client()
    repo = TafsirChunkRepository()
    rng = random.Random(RANDOM_SEED)

    print("=== Reranker Thinking benchmark (experiment-only, not adopted) ===")
    print(f"model={settings.rerank_model or 'gemini-2.5-flash'} candidate_count={settings.rerank_candidate_count} "
          f"top_n={settings.rerank_top_n} runs_per_mode={RUNS_PER_MODE} modes={list(MODE_BUDGETS)}\n")

    # --- freeze candidates once per question (retrieval runs exactly once each) ---
    frozen_by_question = []
    for qi, q in enumerate(QUESTIONS):
        pool = await freeze_candidates(settings, embedder, repo, q)
        frozen_by_question.append(pool)
        print(f"question[{qi}] length={len(q)} chars -> frozen {len(pool)} candidates")

    # --- warm-up (excluded from measured results) ---
    warmup_reranker = make_reranker("current_default", settings)
    print("\nrunning warm-up call (current_default, question[0]) -- excluded from results...")
    warmup_result = await run_single(
        warmup_reranker, QUESTIONS[0], frozen_by_question[0], question_index=0, mode="current_default", warmup=True
    )
    print(f"warm-up: success={warmup_result.success} duration={warmup_result.duration_s:.2f}s (discarded)\n")

    # --- build a shuffled-per-pass run order: RUNS_PER_MODE passes, each pass
    # visits every (question, mode) once in a randomized mode order (a form of
    # block randomization -- equal N per mode, reduced temporal-load bias,
    # never run concurrently) ---
    rerankers = {mode: make_reranker(mode, settings) for mode in MODE_BUDGETS}
    results: list[RunResult] = []

    for pass_index in range(RUNS_PER_MODE):
        for qi in range(len(QUESTIONS)):
            modes_this_pass = list(MODE_BUDGETS)
            rng.shuffle(modes_this_pass)
            for mode in modes_this_pass:
                r = await run_single(
                    rerankers[mode], QUESTIONS[qi], frozen_by_question[qi],
                    question_index=qi, mode=mode, warmup=False,
                )
                results.append(r)
                print(
                    f"pass={pass_index} q={qi} mode={mode:16s} success={r.success} "
                    f"duration={r.duration_s:7.2f}s attempt={r.attempt} gemini_calls={r.gemini_calls} "
                    f"retried={r.retried} thinking_tokens={r.thinking_tokens} selected={r.selected_positions}"
                )

    # --- persist raw results (safe fields only) for the report step ---
    out_path = "/tmp/claude-1000/-home-mahmood-PycharmProjects-quran-assistant-backend/36051154-a423-4675-abfc-625ef72d9bb8/scratchpad/thinking_benchmark_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump([r.__dict__ for r in results], f, ensure_ascii=False, indent=2)
    print(f"\nraw results written to {out_path}")

    # --- aggregate per mode ---
    print("\n=== Per-mode latency summary ===")
    for mode in MODE_BUDGETS:
        durations = [r.duration_s for r in results if r.mode == mode and r.success]
        failures = [r for r in results if r.mode == mode and not r.success]
        retries = [r for r in results if r.mode == mode and r.retried]
        if durations:
            print(
                f"{mode:16s} n={len(durations)} min={min(durations):.2f}s "
                f"median={statistics.median(durations):.2f}s mean={statistics.mean(durations):.2f}s "
                f"max={max(durations):.2f}s retries={len(retries)} failures={len(failures)}"
            )
        else:
            print(f"{mode:16s} n=0 (all failed) failures={len(failures)}")

    # --- overlap vs current_default, per question ---
    print("\n=== Top-5 overlap vs current_default (by frozen position, per question) ===")
    for qi in range(len(QUESTIONS)):
        baseline_runs = [r for r in results if r.question_index == qi and r.mode == "current_default" and r.success]
        if not baseline_runs:
            continue
        baseline_sets = [set(r.selected_positions) for r in baseline_runs]
        for mode in MODE_BUDGETS:
            if mode == "current_default":
                continue
            mode_runs = [r for r in results if r.question_index == qi and r.mode == mode and r.success]
            for r in mode_runs:
                best_overlap = max((len(set(r.selected_positions) & b) for b in baseline_sets), default=0)
                print(
                    f"q={qi} mode={mode:16s} run={r.run_id} overlap_with_baseline={best_overlap}/5 "
                    f"positions={r.selected_positions}"
                )


if __name__ == "__main__":
    asyncio.run(main())
