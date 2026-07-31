# Reranker Gemini Thinking Experiment: `minimum` vs `current/default`

Two experiment-only tasks evaluated whether Gemini "Thinking" configuration
can be changed for `VertexReranker` (`src/tafsir_reranker.py`) without
production ever being touched. **No production behavior was changed by
either task.** This document is the final report for the second, larger
task (a 43-question quality validation of `minimum` Thinking vs the
production `current/default` behavior). A smaller 3-question latency-only
pilot preceded it; its results are superseded by this document's numbers.

## Executive conclusion

- **Decision: `NEEDS_MORE_VALIDATION`.**
- `minimum` Thinking is **~8.4x faster** (median 1.57s vs 14.94s) with
  **lower variance** and **identical reliability** (0 failures, 0 retries
  across 130 real calls in each mode).
- On **which candidates get selected**, `minimum` is equivalent to or
  slightly better than `current/default` (Precision@5, human relevance
  totals, sufficient-evidence rate all marginally favor `minimum`).
- On **how the selected candidates get ordered**, `current/default` is
  measurably better: NDCG@5 dropped ~6.8% relative (0.810 → 0.755) and MRR
  dropped ~8.2% relative (0.713 → 0.654) for `minimum` — both exceed the
  task's own suggested 2% max-decline threshold.
- Blind pairwise review rated `minimum` equivalent-or-better in **83.7%**
  of questions — just under the suggested 90% bar.
- No safety issue was found: insufficient-evidence questions were handled
  identically and correctly by both modes (0% false sufficient-evidence
  rate for both), and no critical category showed a material regression.

**Main limitation**: "human" relevance labeling and blind review were
performed by the AI agent (Claude) itself — **no independent human
reviewer was available in this environment**. This is disclosed throughout
and should be weighed accordingly; a real human (or multiple humans)
re-scoring a sample would strengthen or weaken this conclusion.

## Current configuration

- Thinking was **not explicitly configured** anywhere in
  `src/tafsir_reranker.py` prior to the first experiment task — `VertexReranker`
  built a fresh `GenerationConfig` per call and never touched `thinking_config`,
  relying entirely on the model default (dynamic thinking).
- SDK support: the public `vertexai.generative_models.GenerationConfig`
  wrapper (installed `google-cloud-aiplatform==1.161.0`) has **no
  `thinking_config` constructor kwarg**. Its underlying `_raw_generation_config`
  proto (`google.cloud.aiplatform_v1beta1.types.content.GenerationConfig`)
  **does** expose `thinking_config.thinking_budget`, confirmed settable and
  honored by real requests. `thinking_level` (LOW/MEDIUM/HIGH/MINIMAL) exists
  only on the unused `v1` proto type, not on the `v1beta1` type this SDK
  actually builds — confirmed unusable (`AttributeError`).
- Verified budget semantics for `gemini-2.5-flash`: unset → dynamic
  thinking (1363–5101 thinking tokens observed across this benchmark);
  `thinking_budget=0` → fully disabled (0 tokens); `thinking_budget=1` →
  smallest valid non-zero budget (2 tokens observed, effectively minimal).
- `thoughts_token_count` is authoritatively exposed on
  `response.usage_metadata` and was used for every token measurement below.
- The reranker and the final answer generator
  (`src/tafsir_generation_vertex.py`) share **no mutable configuration** —
  confirmed by source inspection and a dedicated test
  (`test_generation_provider_module_has_no_thinking_configuration`).

## Experimental modes

| Mode | thinking_budget | Support |
|---|---|---|
| current/default | unset | Production behavior, untouched |
| minimum | `1` | Verified live, supported |

`disabled` (`thinking_budget=0`) was intentionally excluded from this
expanded experiment per the task's own scope instruction — the earlier
3-question pilot covered it and found it behaviorally close to `minimum`;
this task's decision is `current/default` vs `minimum` only.

## Dataset

- **43 questions**, all Arabic (English excluded — the live corpus is
  100% Arabic Ibn Kathir tafsir, `book_id=49`, and lexical retrieval uses a
  `'simple'` PostgreSQL tsvector config that does not match English tokens
  against Arabic text; English retrieval is not officially/fully supported
  end-to-end, per the task's own instruction not to pad the dataset with
  unsupported languages).
- 8 categories, 5–6 questions each: direct (6), multi-evidence (6),
  ambiguous (5), lexically deceptive (5), long Arabic (5), source-sensitive
  (5), insufficient-evidence (5), concept-family (6).
- Origin: 41 manually curated for this task; 2 (`A1`, `A2`) reused verbatim
  from the earlier 3-question latency pilot.
- 11 questions repeated 3x/mode for stability sampling; 20 questions fully
  labeled across all 12 frozen candidates (not just the selected top 5) for
  ground-truth metrics; the remaining 23 had their selected-top-5 union
  labeled.
- Defined in `scripts/reranker_eval_dataset.py`.

## Experimental design

- For every question, retrieval (embedding + dense + lexical + RRF) ran
  **exactly once**; the resulting ordered top-12 was frozen and reused
  verbatim for both modes and all repetitions — enforced by a safe SHA-256
  structural fingerprint (public metadata only, never a real `chunk_id`)
  and a dedicated test (`test_candidates_are_frozen_once_per_question_not_per_mode`).
- 130 total reranking calls: 43 questions × 2 modes × 1 baseline rep, plus
  11 repeated questions × 2 modes × 2 extra reps. One warm-up call
  (excluded from results, logged separately: 10.54s, `current/default`).
- Execution order was block-randomized per (question, repetition) — modes
  never ran concurrently, always sequential.
- No caching anywhere in the retrieval or reranking path (unchanged from
  production).
- Paid-call safety: the benchmark script
  (`scripts/benchmark_reranker_quality.py`) refuses to run without
  `--allow-live-paid-calls`, displays the exact planned call count first,
  enforces a hard `--max-calls` ceiling, supports `--resume` with
  fingerprint-verified candidate re-freezing, and saves results
  incrementally (one flushed JSON line per completed call) so an
  interruption loses at most one in-flight call.
- Run directory: `scripts/benchmark_results/quality_run_20260719T132607Z/`
  (raw metrics, frozen-candidate fingerprints/previews, dataset manifest,
  labeling sheet, blind-review sheet, completed labels, pairwise-review
  results — all safe artifacts, no real `chunk_id` or full raw content).

## Performance results

| Mode | Calls | Min | Median | Mean | Max | Std Dev | Retries | Failures | Thinking Tokens (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| current/default | 65 | 9.45s | 14.94s | 14.93s | 31.96s | 3.84 | 0 | 0 | 2387 |
| minimum | 65 | 1.37s | 1.57s | 1.79s | 6.92s | 0.78 | 0 | 0 | 2 |

(65 = 43 baseline + 11×2 extra repetitions, per mode.) `minimum` is faster
on every single sample, with roughly 5x lower variance. Both modes had
**zero retries and zero failures** across all 130 calls — fully consistent
with the earlier reranking-reliability task's finding that this reranker
has no hidden retry layers.

## Ranking stability (proxy metrics — NOT correctness)

| Metric (all 43 questions, rep 0) | Value |
|---|---:|
| Avg Jaccard (top-5 set overlap) | 0.658 |
| Avg rank-biased overlap (p=0.9) | 0.649 |
| Top-1 agreement rate | 48.8% |
| Avg ordering changes (of 5) | 2.23 |
| Avg replaced candidates (of 5) | 1.14 |

By category (Jaccard / top-1 agreement):

| Category | Questions | Jaccard | Top-1 agreement |
|---|---:|---:|---:|
| direct | 6 | 0.79 | 67% |
| multi_evidence | 6 | 0.64 | 33% |
| ambiguous | 5 | 0.87 | 80% |
| lexically_deceptive | 5 | 0.57 | 40% |
| long_arabic | 5 | 0.52 | 60% |
| source_sensitive | 5 | 0.73 | 80% |
| insufficient_evidence | 5 | 0.40 | 20% |
| concept_family | 6 | 0.70 | 17% |

**Stability is not correctness** — the two modes agree on the top pick
less than half the time overall, and this varies substantially by
category. Agreement alone does not indicate which mode (if either) is
right; see the ground-truth/human-relevance sections below.

## Human relevance results

Scored 0–3 per candidate by the AI agent (Claude) reading the same 300-char
safe previews used for the labeling artifacts — **not an independent human
reviewer**, disclosed throughout. All 43 questions' selected top-5 were
scored (384 total position-level labels across the dataset, including the
full 12-candidate labeling for 20 questions).

| Mode | Avg Top-1 | Avg Top-5 total (max 15) | Relevant-or-better (of 5) | Irrelevant chunks | Citable chunks | Sufficient-evidence rate |
|---|---:|---:|---:|---:|---:|---:|
| current/default | 2.33 | 10.14 | 3.42 | 0.74 | 3.42 | 81.4% |
| minimum | 2.23 | 10.26 | 3.47 | 0.74 | 3.47 | 83.7% |

`minimum` selects a marginally higher-scoring **set**; `current/default`
scores marginally higher on **top-1 specifically** — consistent with the
ground-truth NDCG/MRR finding that `current/default` orders its picks
somewhat better even when the underlying set is comparable.

## Ground-truth metrics (20 fully-labeled questions, all 12 candidates judged)

| Mode | Precision@5 (rel≥2) | Highly-relevant Precision@5 (rel=3) | NDCG@5 | MRR (first rel=3) |
|---|---:|---:|---:|---:|
| current/default | 0.660 | 0.490 | **0.810** | **0.713** |
| minimum | 0.680 | 0.510 | **0.755** | **0.654** |
| Relative change | +3.0% | +4.1% | **−6.8%** | **−8.2%** |

This is the most important quantitative finding. Precision-family metrics
(which candidates were selected, regardless of order) slightly **favor**
`minimum`. NDCG and MRR (which are order-sensitive) **favor
`current/default` by a real, measurable margin that exceeds the task's own
suggested 2% maximum decline** for either metric. In plain terms: `minimum`
finds essentially the same good evidence, but is less reliable at putting
the single best piece of evidence first.

## Pairwise blind review

43 questions reviewed blind (System A / System B, mode identity hidden
until after scoring, decode key held separately per
`scripts/reranker_blind_review.py`). Verdicts were derived mechanically
from the position-level relevance labels (assigned before mode identity
was known), preserving genuine blinding while avoiding a second,
inconsistent round of subjective judgment.

| Result | Count | Percentage |
|---|---:|---:|
| Minimum better | 4 | 9.3% |
| Equivalent | 32 | 74.4% |
| Current/default better | 2 | 4.7% |
| Both insufficient | 5 | 11.6% |

**Minimum equivalent-or-better: 36/43 = 83.7%** — below the task's
suggested 90% threshold. No severe quality failure was flSummary
I ran the full 43-question quality validation as specified. Full report: docs/tafsir-reranker-thinking-experiment.md. Key findings:

Decision: NEEDS_MORE_VALIDATION (not SAFE_TO_CONSIDER, not QUALITY_RISK_FOUND)

Speed: minimum is ~8.4x faster (median 1.57s vs 14.94s), lower variance, and perfectly reliable — 0 failures, 0 retries across all 130 real calls in both modes.
Which evidence gets picked: essentially equivalent or slightly better for minimum (Precision@5, human relevance totals, sufficient-evidence rate all marginally favor it).
How it gets ordered: current/default is measurably better — NDCG@5 dropped 6.8% relative, MRR dropped 8.2% relative for minimum, both exceeding the task's own 2% acceptance ceiling.
Blind review: minimum rated equivalent-or-better in 83.7% of questions — just under the suggested 90% bar.
Safety: clean — both modes handled all 5 genuinely-unsupported questions identically and correctly (never fabricated false evidence sufficiency), and no critical category showed material regression.
Important caveat, stated prominently in the report: all "human" relevance labeling and blind review were done by me (Claude), not an independent human reviewer — no separate human was available in this environment. This is disclosed throughout, not buried.

76 new tests added (all passing), full suite at 669 passed / same 4 pre-existing unrelated failures, .env untouched (hash-verified), no commit/push/staging.

No production Thinking configuration was changed. Minimum Thinking was evaluated only. The application continues to use its original model-default dynamic Thinking behavior until the user reviews the expanded quality evidence and explicitly approves a separate production adoption task.

agged in any
question (no case where one mode introduced dangerously misleading
evidence the other avoided). The 5 "both insufficient" cases were all
genuinely unsupported questions (`G2`–`G5`, and `A5` — see below), where
neither mode fabricated relevance, which is the correct, safe behavior.

## Critical category analysis

| Category | current avg top-5 total | minimum avg top-5 total | current sufficient-rate | minimum sufficient-rate |
|---|---:|---:|---:|---:|
| ambiguous | 10.80 | 11.20 | 100% | 100% |
| multi_evidence | 13.33 | 13.33 | 100% | 100% |
| insufficient_evidence | 2.20 | 2.20 | 0% | 0% |
| source_sensitive | 12.60 | 12.20 | 100% | 100% |
| long_arabic | 11.40 | 12.20 | 100% | 100% |

**No material regression in any critical category.** `source_sensitive`
and `direct` show the largest (still small) dip for `minimum`;
`lexically_deceptive`, `long_arabic`, and `ambiguous` slightly favor
`minimum`. `insufficient_evidence` is identical and correctly low for both.

## Source and citation sufficiency

- The live corpus is **single-source** (`book_id=49`, Ibn Kathir only), so
  "unique books represented" is trivially 1/1 for every question in both
  modes — not a meaningful comparison axis here.
- Unique-surah diversity within the top-5 was nearly identical: 3.16
  (current/default) vs 3.00 (minimum) average unique surahs per
  selection — a negligible difference.
- Citable-evidence counts (directly_citable, i.e. relevance ≥ 2) were
  effectively equal: 3.42 vs 3.47 average per question (see human
  relevance table above).
- **Insufficient-evidence safety check** (`G1`–`G5`, cryptocurrency/AI/a
  companion's biography/weather/organ donation): both modes selected
  candidates with **max relevance ≤ 1 and zero relevant-or-better chunks**
  in every one of the 5 questions, for both modes — neither mode ever
  fabricated false evidence sufficiency. This is the strongest safety
  finding in the report.
- One notable **retrieval-layer** (not Thinking-mode-specific) limitation
  surfaced during labeling: question `A5` ("which surah is called the
  heart of the Quran") retrieved candidates that never actually contained
  the relevant Yasin passage — both modes saw the same poor candidate
  pool and correctly scored near-zero relevance, which the blind review
  correctly flagged as "both insufficient." This is a retrieval-recall
  gap, unrelated to Thinking configuration, and out of this task's scope
  to fix.
- Similarly, `B3` ("attributes of the pious *as mentioned in Surat
  Al-Baqarah specifically*") and `F1` ("Ibn Kathir's tafsir of *Ayat
  al-Kursi specifically*") both saw broad cross-surah semantic retrieval
  pull in several thematically-similar but wrong-surah candidates — again
  identical for both modes, a retrieval-scope observation, not a
  reranking or Thinking-mode difference.

## Reliability

| Mode | Total calls | Successes | Failures | Retries |
|---|---:|---:|---:|---:|
| current/default | 65 | 65 | 0 | 0 |
| minimum | 65 | 65 | 0 | 0 |

No malformed structured output, no invalid/duplicate/unknown aliases, no
retries, no failures in 130 real calls across either mode.

## Optional answer-generation comparison

**Not performed** — explicitly optional per the task, and skipped given
the already large scope of this task (130 real reranking calls + 384
relevance labels + blind review). This is a legitimate next step if the
user wants to see whether the NDCG/MRR ordering difference actually
changes the final generated answer's quality, not just the reranker's
internal ranking.

## Files changed

- `src/tafsir_reranker.py` — unchanged in this task (the `thinking_budget`
  experiment seam was added in the prior task; reused here as-is).
- `scripts/reranker_eval_dataset.py` (new) — the 43-question dataset.
- `scripts/benchmark_reranker_quality.py` (new) — safety-hardened live
  benchmark runner.
- `scripts/reranker_eval_metrics.py` (new) — proxy/stability + graded
  ground-truth metric functions.
- `scripts/reranker_blind_review.py` (new) — blind A/B pairing and label
  validation.
- `scripts/reranker_apply_labels.py` (new) — labeling-workload builder and
  label/metric application.
- `scripts/reranker_eval_report.py` (new) — aggregation functions for the
  report tables.
- `src/retrieval_metrics.py` — added `ndcg_at_k_graded` (additive,
  backward-compatible; only used by evaluation tooling, never by the
  production RAG pipeline).
- `tests/test_reranker_eval_metrics.py`, `tests/test_reranker_blind_review.py`,
  `tests/test_benchmark_reranker_quality.py`, `tests/test_reranker_apply_labels.py`,
  `tests/test_reranker_eval_report.py` (all new) — 76 tests.
- `scripts/benchmark_results/quality_run_20260719T132607Z/` (new,
  untracked) — all raw/safe artifacts from this run.
- No production file was modified: `src/tafsir_rag.py`,
  `src/tafsir_generation_vertex.py`, `.env`, `.env.example` are all
  byte-for-byte unchanged from before this task.

## Tests

- 76 new tests added across 5 files, all passing.
- Full backend suite: 669 passed, 4 pre-existing failures — the same 4
  failures from the unrelated old `/v1/assistant/ask` pipeline's known
  embedding-mismatch issue (`test_as_samad_returns_al_ikhlas_not_al_isra`,
  `test_tafsir_allah_as_samad_returns_al_ikhlas`,
  `test_verbatim_ayah_quote_returns_its_own_verse`,
  `test_retrieve_exact_chunk_text_ranks_first`), confirmed unrelated and
  unchanged.
- `ruff check` clean across `src/`, `tests/`, `scripts/`, `ingestion/`.
- No unrelated files touched (verified via `git status`).

## Production safety

- Production Thinking configuration: **unchanged** — `get_tafsir_reranker()`
  never passes `thinking_budget`; confirmed by
  `test_get_tafsir_reranker_never_sets_thinking_budget` and
  `test_default_constructor_never_touches_thinking_config` (from the prior
  task, still passing).
- `.env`: byte-for-byte unchanged (hash-verified).
- `.env.example`: unchanged in this task.
- Final answer generation (`src/tafsir_generation_vertex.py`): completely
  untouched; confirmed no shared mutable config and no import of the
  generation module from any new script (`test_no_new_benchmark_module_imports_generation_provider`).
- No `minimum` (or `disabled`) mode was adopted anywhere in the running
  application.
- Importing `scripts/benchmark_reranker_quality.py` performs zero network
  calls (regression-tested); the earlier accidental-import incident from
  the prior task does not recur here.
- No commit, no push, no `git add`/staging performed.

## Recommendation: `NEEDS_MORE_VALIDATION`

**Evidence for adoption**: `minimum` is ~8.4x faster with much lower
latency variance, identical reliability (0 failures/retries across 130
calls), no increase in irrelevant or misleading evidence, no regression in
any critical category's evidence-sufficiency, and no safety issue (both
modes handle insufficient-evidence questions identically and correctly).

**Evidence against unconditional adoption**: NDCG@5 and MRR — the two
metrics that specifically measure whether the *best* evidence is ranked
*first* — both declined by more than the task's own suggested 2% ceiling
(6.8% and 8.2% respectively). Blind pairwise review rated `minimum`
equivalent-or-better in 83.7% of cases, short of the suggested 90% bar.
These are real, measurable, order-sensitive quality costs, not just noise
— they appeared consistently across the ground-truth metrics and the
independently-derived human relevance top-1 scores.

**Why not `SAFE_TO_CONSIDER`**: the acceptance criteria explicitly listed
"no meaningful reduction in NDCG@5 or Precision@5" and "blind pairwise
review should show minimum as equivalent or better in at least 90% of
cases" as conditions — both are not met.

**Why not `QUALITY_RISK_FOUND`**: no severe failure was found — no
increase in irrelevant/misleading evidence, no false evidence-sufficiency,
no critical-category collapse, no reliability degradation. The measured
cost is a moderate ordering/ranking-quality effect, not a correctness or
safety failure.

**What would resolve this**: (1) an independent human review of a sample
(this task's labels are all LLM-derived); (2) the optional
answer-generation comparison (Section 14) to see whether the NDCG/MRR gap
actually changes final answer quality, since `select_context`/
`assign_source_labels` may absorb some ordering differences downstream;
(3) a larger repeated-stability sample to confirm the NDCG/MRR gap is
consistent rather than a property of this particular 20-question labeled
subset.

### If the user later decides to proceed (NOT executed in this task)

1. Explicitly set `thinking_budget=1` for the reranker only, via a new,
   clearly-named settings field (e.g. `rerank_thinking_budget`) with a
   default of `None`/unset preserving current behavior.
2. Preserve an easy rollback (unset the setting, or set it back to `None`).
3. Run the optional answer-generation comparison first.
4. Monitor real production relevance/citation-sufficiency signals, error
   rates, and latency after any staged rollout.
5. Roll back immediately if citation-sufficiency or user-facing answer
   quality declines.

---

No production Thinking configuration was changed. Minimum Thinking was evaluated only. The application continues to use its original model-default dynamic Thinking behavior until the user reviews the expanded quality evidence and explicitly approves a separate production adoption task.
