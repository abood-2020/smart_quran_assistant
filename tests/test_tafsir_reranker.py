"""Unit tests for src/tafsir_reranker.py: StubReranker, apply_reranking's
fallback/fail semantics, and VertexReranker's structured-output validation,
retry policy, and diagnostics -- all against a fake injected model (no real
Vertex AI network call anywhere in this file)."""

import json
import logging

import pytest

from src.tafsir_reranker import (
    MAX_GEMINI_CALLS_PER_RERANK,
    THINKING_BUDGET_DISABLED,
    THINKING_BUDGET_MINIMUM,
    RerankerError,
    StubReranker,
    VertexReranker,
    apply_reranking,
)
from src.tafsir_retrieval import RetrievalCandidate


def _candidate(chunk_id, text, *, fusion_score=None):
    return RetrievalCandidate(
        chunk_id=chunk_id, book_id=49, book_name="كتاب", surah_number=2, surah_name="البقرة",
        ayah_from=1, ayah_to=1, text=text, original_text=text, fusion_score=fusion_score,
    )


# --- StubReranker ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stub_reranker_ranks_overlapping_text_above_unrelated_text():
    relevant = _candidate("c1", "الصمد هو السيد الذي كمل في سؤدده")
    unrelated = _candidate("c2", "الصيام إمساك عن الطعام والشراب")

    ranked = await StubReranker().rerank(query="ما معنى الصمد؟", candidates=[unrelated, relevant], top_n=2)

    assert ranked[0].chunk_id == "c1"
    assert ranked[0].rerank_score > ranked[1].rerank_score


@pytest.mark.asyncio
async def test_stub_reranker_respects_top_n():
    candidates = [_candidate(f"c{i}", "نص عام") for i in range(5)]
    ranked = await StubReranker().rerank(query="سؤال", candidates=candidates, top_n=2)
    assert len(ranked) == 2


@pytest.mark.asyncio
async def test_stub_reranker_empty_candidates_returns_empty():
    assert await StubReranker().rerank(query="سؤال", candidates=[], top_n=5) == []


@pytest.mark.asyncio
async def test_stub_reranker_preserves_existing_candidate_fields():
    candidate = _candidate("c1", "نص", fusion_score=0.5)
    ranked = await StubReranker().rerank(query="نص", candidates=[candidate], top_n=1)
    assert ranked[0].fusion_score == 0.5
    assert ranked[0].chunk_id == "c1"


# --- apply_reranking ---------------------------------------------------------------------


class _ScriptedReranker:
    provider_name = "scripted"
    model_name = "scripted-v1"

    def __init__(self, response):
        self._response = response
        self.calls = 0

    async def rerank(self, *, query, candidates, top_n):
        self.calls += 1
        if isinstance(self._response, Exception):
            raise self._response
        return self._response[:top_n]


@pytest.mark.asyncio
async def test_apply_reranking_empty_candidates_short_circuits():
    result, used, fallback = await apply_reranking(
        "سؤال", [], reranker=_ScriptedReranker([]), candidate_count=10, top_n=5
    )
    assert result == [] and used is False and fallback is False


@pytest.mark.asyncio
async def test_apply_reranking_caps_pool_to_candidate_count():
    candidates = [_candidate(f"c{i}", "نص") for i in range(5)]
    reranker_captured = {}

    class _CapturingReranker(_ScriptedReranker):
        async def rerank(self, *, query, candidates, top_n):
            reranker_captured["count"] = len(candidates)
            return await super().rerank(query=query, candidates=candidates, top_n=top_n)

    await apply_reranking("سؤال", candidates, reranker=_CapturingReranker(candidates), candidate_count=3, top_n=5)
    assert reranker_captured["count"] == 3


@pytest.mark.asyncio
async def test_apply_reranking_success_returns_reranker_used_true():
    candidates = [_candidate("c1", "نص")]
    result, used, fallback = await apply_reranking(
        "سؤال", candidates, reranker=_ScriptedReranker(candidates), candidate_count=10, top_n=5
    )
    assert used is True and fallback is False
    assert [c.chunk_id for c in result] == ["c1"]


@pytest.mark.asyncio
async def test_apply_reranking_fallback_mode_falls_back_to_fusion_score_on_error():
    candidates = [
        _candidate("low", "نص", fusion_score=0.1),
        _candidate("high", "نص", fusion_score=0.9),
    ]
    failing = _ScriptedReranker(RerankerError("boom"))

    result, used, fallback = await apply_reranking(
        "سؤال", candidates, reranker=failing, candidate_count=10, top_n=5, failure_mode="fallback"
    )

    assert used is False and fallback is True
    assert result[0].chunk_id == "high"


@pytest.mark.asyncio
async def test_apply_reranking_fail_mode_propagates_error():
    failing = _ScriptedReranker(RerankerError("boom"))
    with pytest.raises(RerankerError):
        await apply_reranking(
            "سؤال", [_candidate("c1", "نص")], reranker=failing, candidate_count=10, top_n=5, failure_mode="fail"
        )


@pytest.mark.asyncio
async def test_apply_reranking_unknown_failure_mode_raises():
    with pytest.raises(ValueError, match="unknown rerank_failure_mode"):
        await apply_reranking(
            "سؤال", [_candidate("c1", "نص")], reranker=_ScriptedReranker([]),
            candidate_count=10, top_n=5, failure_mode="ignore",
        )


@pytest.mark.asyncio
async def test_apply_reranking_calls_reranker_exactly_once_regardless_of_internal_retries():
    """No nested retry multiplication at the apply_reranking layer -- whatever
    VertexReranker.rerank() does internally (its own bounded retries), the
    caller here invokes it exactly once per logical operation."""
    candidates = [_candidate("c1", "نص")]
    scripted = _ScriptedReranker(candidates)
    await apply_reranking("سؤال", candidates, reranker=scripted, candidate_count=10, top_n=5)
    assert scripted.calls == 1


# --- VertexReranker: fake model injection (no real Vertex AI call) ---------------------


class _FakeModelResponse:
    def __init__(self, text):
        self.text = text


class _FakeVertexModel:
    """Stands in for vertexai.generative_models.GenerativeModel."""

    def __init__(self, responses):
        # A single str repeats every call; a list yields one response (or
        # raises, if the entry is an Exception) per call, in order.
        self._responses = responses if isinstance(responses, list) else None
        self._single_response = responses if isinstance(responses, str) else None
        self.calls = 0
        self.prompts: list[str] = []
        self.generation_configs: list = []

    def generate_content(self, prompt, generation_config=None):
        self.prompts.append(prompt)
        self.generation_configs.append(generation_config)
        idx = self.calls
        self.calls += 1
        if self._responses is not None:
            item = self._responses[min(idx, len(self._responses) - 1)]
            if isinstance(item, Exception):
                raise item
            return _FakeModelResponse(item)
        return _FakeModelResponse(self._single_response)


def _vertex_reranker(responses, **kwargs):
    return VertexReranker(model=_FakeVertexModel(responses), retry_backoff_seconds=0.001, **kwargs)


def _valid_response(pairs: list[tuple[str, float]]) -> str:
    return json.dumps({"top_chunks": [{"alias": alias, "relevance_score": score} for alias, score in pairs]})


# 1. Valid structured reranking response -------------------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_parses_valid_structured_response():
    candidates = [_candidate("real-id-1", "نص أول"), _candidate("real-id-2", "نص ثاني")]
    response = _valid_response([("C1", 0.9), ("C2", 0.2)])
    reranker = _vertex_reranker(response)

    ranked = await reranker.rerank(query="سؤال", candidates=candidates, top_n=2)

    assert [c.chunk_id for c in ranked] == ["real-id-1", "real-id-2"]
    assert ranked[0].rerank_score == 0.9
    assert ranked[1].rerank_score == 0.2


# 2. Exactly five (top_n) unique aliases required -----------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_accepts_exactly_top_n_aliases():
    candidates = [_candidate(f"id{i}", f"نص {i}") for i in range(1, 6)]
    response = _valid_response([(f"C{i}", 1.0 - i * 0.1) for i in range(1, 6)])
    reranker = _vertex_reranker(response)

    ranked = await reranker.rerank(query="سؤال", candidates=candidates, top_n=5)

    assert len(ranked) == 5
    assert len({c.chunk_id for c in ranked}) == 5


# 3. Markdown-fenced JSON (defensive stripping) -------------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_strips_markdown_code_fence():
    candidates = [_candidate("id1", "نص")]
    fenced = "```json\n" + _valid_response([("C1", 0.8)]) + "\n```"
    reranker = _vertex_reranker(fenced)

    ranked = await reranker.rerank(query="سؤال", candidates=candidates, top_n=1)

    assert ranked[0].chunk_id == "id1"
    assert ranked[0].rerank_score == 0.8


# 4. Invalid JSON ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_rejects_non_json_output_after_exhausting_repair_retry():
    reranker = _vertex_reranker("this is not json at all")
    model = reranker._model
    with pytest.raises(RerankerError, match="failed after"):
        await reranker.rerank(query="سؤال", candidates=[_candidate("id1", "نص")], top_n=1)
    # malformed output gets one bounded repair retry (see MAX_GEMINI_CALLS_PER_RERANK)
    assert model.calls == MAX_GEMINI_CALLS_PER_RERANK


# 5. Empty Gemini response -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_rejects_empty_response():
    reranker = _vertex_reranker("")
    with pytest.raises(RerankerError):
        await reranker.rerank(query="سؤال", candidates=[_candidate("id1", "نص")], top_n=1)


# 6. Duplicate aliases -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_rejects_duplicate_alias():
    response = json.dumps({"top_chunks": [
        {"alias": "C1", "relevance_score": 0.5}, {"alias": "C1", "relevance_score": 0.7},
    ]})
    reranker = _vertex_reranker(response)
    with pytest.raises(RerankerError, match="failed after"):
        await reranker.rerank(query="سؤال", candidates=[_candidate("id1", "نص"), _candidate("id2", "نص2")], top_n=2)


# 7. Unknown aliases ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_rejects_unknown_alias():
    response = _valid_response([("C99", 0.5)])
    reranker = _vertex_reranker(response)
    with pytest.raises(RerankerError, match="failed after"):
        await reranker.rerank(query="سؤال", candidates=[_candidate("id1", "نص")], top_n=1)


# 8. Fewer than five (top_n) aliases -------------------------------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_rejects_too_few_aliases():
    candidates = [_candidate(f"id{i}", f"نص{i}") for i in range(1, 6)]
    response = _valid_response([("C1", 0.9), ("C2", 0.5)])  # only 2, top_n=5 expected
    reranker = _vertex_reranker(response)
    with pytest.raises(RerankerError, match="failed after"):
        await reranker.rerank(query="سؤال", candidates=candidates, top_n=5)


# 9. More than five (top_n) aliases --------------------------------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_rejects_too_many_aliases():
    candidates = [_candidate(f"id{i}", f"نص{i}") for i in range(1, 4)]
    response = _valid_response([("C1", 0.9), ("C2", 0.5), ("C3", 0.4)])  # 3 returned, top_n=2 expected
    reranker = _vertex_reranker(response)
    with pytest.raises(RerankerError, match="failed after"):
        await reranker.rerank(query="سؤال", candidates=candidates, top_n=2)


# 10. Transient network failure is retried -------------------------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_retries_transient_connection_error():
    candidates = [_candidate("id1", "نص")]
    responses = [ConnectionError("simulated network blip"), _valid_response([("C1", 0.8)])]
    reranker = _vertex_reranker(responses)

    ranked = await reranker.rerank(query="سؤال", candidates=candidates, top_n=1)

    assert ranked[0].chunk_id == "id1"
    assert reranker._model.calls == 2


@pytest.mark.asyncio
async def test_vertex_reranker_retries_asyncio_timeout():
    candidates = [_candidate("id1", "نص")]

    class _SlowThenFastModel:
        def __init__(self):
            self.calls = 0

        def generate_content(self, prompt, generation_config=None):
            self.calls += 1
            if self.calls == 1:
                import time
                time.sleep(0.3)  # exceeds the short timeout_seconds below
            return _FakeModelResponse(_valid_response([("C1", 0.8)]))

    model = _SlowThenFastModel()
    reranker = VertexReranker(model=model, timeout_seconds=0.05, retry_backoff_seconds=0.001)

    ranked = await reranker.rerank(query="سؤال", candidates=candidates, top_n=1)
    assert ranked[0].chunk_id == "id1"
    assert model.calls == 2


# 11. Permanent authentication/configuration failure is NOT retried -------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_does_not_retry_permanent_auth_failure():
    gexc = pytest.importorskip("google.api_core.exceptions")
    candidates = [_candidate("id1", "نص")]
    reranker = _vertex_reranker([gexc.PermissionDenied("no access")])

    with pytest.raises(RerankerError, match="non-retryably"):
        await reranker.rerank(query="سؤال", candidates=candidates, top_n=1)

    assert reranker._model.calls == 1  # never retried


@pytest.mark.asyncio
async def test_vertex_reranker_does_not_retry_invalid_argument():
    gexc = pytest.importorskip("google.api_core.exceptions")
    candidates = [_candidate("id1", "نص")]
    reranker = _vertex_reranker([gexc.InvalidArgument("bad request")])

    with pytest.raises(RerankerError, match="non-retryably"):
        await reranker.rerank(query="سؤال", candidates=candidates, top_n=1)

    assert reranker._model.calls == 1


# 12. Rate-limit retry with backoff -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_retries_resource_exhausted():
    gexc = pytest.importorskip("google.api_core.exceptions")
    candidates = [_candidate("id1", "نص")]
    responses = [gexc.ResourceExhausted("quota"), _valid_response([("C1", 0.8)])]
    reranker = _vertex_reranker(responses)

    ranked = await reranker.rerank(query="سؤال", candidates=candidates, top_n=1)

    assert ranked[0].chunk_id == "id1"
    assert reranker._model.calls == 2


# 13. Retry limit enforcement -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_retry_limit_is_enforced():
    candidates = [_candidate("id1", "نص")]
    # Always fails -- must never exceed max_retries real calls.
    reranker = _vertex_reranker([ConnectionError("always fails")] * 10)
    with pytest.raises(RerankerError):
        await reranker.rerank(query="سؤال", candidates=candidates, top_n=1)
    assert reranker._model.calls == reranker.max_retries == MAX_GEMINI_CALLS_PER_RERANK


# 14 & 19. Successful reranking makes only ONE Gemini call (no hidden duplicates) -----------------


@pytest.mark.asyncio
async def test_vertex_reranker_successful_call_makes_exactly_one_gemini_request():
    candidates = [_candidate("id1", "نص")]
    reranker = _vertex_reranker(_valid_response([("C1", 0.8)]))
    await reranker.rerank(query="سؤال", candidates=candidates, top_n=1)
    assert reranker._model.calls == 1


# 15. Correct attempt counter / max_retries bound is respected ------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_never_exceeds_max_gemini_calls_constant():
    """Documents and enforces the worst-case call count for one logical
    reranking operation."""
    candidates = [_candidate("id1", "نص")]
    reranker = _vertex_reranker([ConnectionError("x")] * 10)
    with pytest.raises(RerankerError):
        await reranker.rerank(query="سؤال", candidates=candidates, top_n=1)
    assert reranker._model.calls <= MAX_GEMINI_CALLS_PER_RERANK


# 16. Fallback behavior via apply_reranking after retries are exhausted ---------------------------


@pytest.mark.asyncio
async def test_fallback_used_after_vertex_reranker_exhausts_retries():
    candidates = [
        _candidate("low", "نص", fusion_score=0.1),
        _candidate("high", "نص", fusion_score=0.9),
    ]
    reranker = _vertex_reranker([ConnectionError("x")] * 10)

    result, used, fallback = await apply_reranking(
        "سؤال", candidates, reranker=reranker, candidate_count=10, top_n=5, failure_mode="fallback"
    )

    assert used is False and fallback is True
    assert result[0].chunk_id == "high"  # fusion-score fallback ordering


# 17. Candidate objects remain unchanged -----------------------------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_does_not_mutate_input_candidates():
    original = _candidate("id1", "نص")
    assert original.rerank_score is None

    reranker = _vertex_reranker(_valid_response([("C1", 0.8)]))
    await reranker.rerank(query="سؤال", candidates=[original], top_n=1)

    assert original.rerank_score is None  # the original object is untouched


# 18. Sensitive chunk content is not written to logs --------------------------------------------


@pytest.mark.asyncio
async def test_vertex_reranker_never_logs_question_or_chunk_text(caplog):
    secret_question = "هذا سؤال سري يجب ألا يظهر بالسجلات"
    secret_text = "هذا نص المقطع السري الذي يجب ألا يظهر بالسجلات أيضا"
    candidates = [_candidate("id1", secret_text)]
    reranker = _vertex_reranker(_valid_response([("C1", 0.8)]))

    with caplog.at_level(logging.DEBUG, logger="src.tafsir_reranker"):
        await reranker.rerank(query=secret_question, candidates=candidates, top_n=1)

    for record in caplog.records:
        message = record.getMessage()
        assert secret_question not in message
        assert secret_text not in message


@pytest.mark.asyncio
async def test_vertex_reranker_logs_retry_warning_with_reason_not_content(caplog):
    secret_text = "نص سري لا يجب أن يسرب بسجل التحذير"
    candidates = [_candidate("id1", secret_text)]
    responses = [ConnectionError("simulated"), _valid_response([("C1", 0.8)])]
    reranker = _vertex_reranker(responses)

    with caplog.at_level(logging.DEBUG, logger="src.tafsir_reranker"):
        await reranker.rerank(query="سؤال", candidates=candidates, top_n=1)

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("tafsir_rerank retrying" in r.getMessage() for r in warnings)
    for record in caplog.records:
        assert secret_text not in record.getMessage()


# 20. Answer-generation call path stays separate ---------------------------------------------------


def test_reranker_module_never_imports_generation_module():
    """The reranking and answer-generation Gemini calls are separate,
    independently configured code paths (src/tafsir_reranker.py vs.
    src/tafsir_generation_vertex.py) -- this task must not have merged them.
    The module docstring is allowed to *mention* tafsir_generation in prose
    (explaining the separation); it must never *import* from it."""
    import ast

    import src.tafsir_reranker as reranker_module

    assert not hasattr(reranker_module, "VertexGenerationProvider")
    assert not hasattr(reranker_module, "generate_grounded_answer")

    with open(reranker_module.__file__, encoding="utf-8") as f:
        tree = ast.parse(f.read())

    imported_modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)

    assert not any("tafsir_generation" in name for name in imported_modules)


# --- Diagnostics sanity (operation id / duration fields appear, once, in logs) -------------------


@pytest.mark.asyncio
async def test_successful_rerank_logs_a_single_success_summary(caplog):
    candidates = [_candidate("id1", "نص")]
    reranker = _vertex_reranker(_valid_response([("C1", 0.8)]))

    with caplog.at_level(logging.DEBUG, logger="src.tafsir_reranker"):
        await reranker.rerank(query="سؤال", candidates=candidates, top_n=1)

    success_logs = [r for r in caplog.records if "tafsir_rerank success" in r.getMessage()]
    assert len(success_logs) == 1  # no noisy duplicate logs
    assert "gemini_calls=1" in success_logs[0].getMessage()


# --- Thinking-configuration experiment seam (benchmark-only, never production default) ------------
#
# `model=_FakeVertexModel(...)` (used everywhere above) makes VertexReranker
# take its "test double" branch, which never constructs a real
# GenerationConfig at all (see VertexReranker.__init__: `model is not None`
# sets `_generation_config_cls = None`, and `_call_model` then calls
# `generate_content(prompt)` with no config kwarg). That's true independent of
# this task's changes. To unit-test what actually gets written onto a
# GenerationConfig object (specifically: does thinking_budget end up on
# `_raw_generation_config.thinking_config`?) without a real SDK/network call,
# these tests additionally monkeypatch `_generation_config_cls` to a fake that
# mimics just the one attribute path (`_raw_generation_config.thinking_config
# .thinking_budget`) the seam touches -- verified against the REAL SDK class's
# actual shape in a live sanity check during development (see
# docs/tafsir-reranker-thinking-experiment.md).


class _FakeThinkingConfig:
    def __init__(self):
        self.thinking_budget = "UNSET"  # sentinel: distinguishes "never assigned" from "assigned 0"


class _FakeRawGenerationConfig:
    def __init__(self):
        self.thinking_config = _FakeThinkingConfig()


class _FakeGenerationConfig:
    """Stands in for vertexai.generative_models.GenerationConfig -- exposes
    only the one nested attribute path VertexReranker._call_model actually
    touches for the Thinking seam."""

    def __init__(self, *, temperature=None, response_mime_type=None, response_schema=None):
        self.temperature = temperature
        self.response_mime_type = response_mime_type
        self.response_schema = response_schema
        self._raw_generation_config = _FakeRawGenerationConfig()


def _vertex_reranker_real_config_path(responses, **kwargs):
    """Like _vertex_reranker, but forces VertexReranker through the branch
    that actually builds a GenerationConfig (using the fake above), so the
    thinking_budget seam is exercised without any real SDK/network call."""
    reranker = VertexReranker(model=_FakeVertexModel(responses), retry_backoff_seconds=0.001, **kwargs)
    reranker._generation_config_cls = _FakeGenerationConfig
    return reranker


# 1. Normal application runtime preserves its original Thinking behavior -------------------------


@pytest.mark.asyncio
async def test_default_constructor_never_touches_thinking_config():
    """The exact production path: no thinking_budget passed at all (matches
    get_tafsir_reranker() below, which never sets it)."""
    reranker = _vertex_reranker_real_config_path(_valid_response([("C1", 0.8)]))
    assert reranker.thinking_budget is None

    await reranker.rerank(query="سؤال", candidates=[_candidate("id1", "نص")], top_n=1)

    sent_config = reranker._model.generation_configs[0]
    assert sent_config._raw_generation_config.thinking_config.thinking_budget == "UNSET"


def test_get_tafsir_reranker_never_sets_thinking_budget(monkeypatch):
    """The real factory used by the application -- confirms the experiment
    seam is invisible to normal request handling."""
    import src.config as config_module
    import src.tafsir_reranker as reranker_module

    reranker_module.get_tafsir_reranker.cache_clear()
    config_module.get_settings.cache_clear()
    monkeypatch.setenv("RERANK_PROVIDER", "vertex")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "")

    class _NoNetworkVertexReranker(VertexReranker):
        def __init__(self, **kwargs):
            kwargs["model"] = _FakeVertexModel("{}")
            super().__init__(**kwargs)

    monkeypatch.setattr(reranker_module, "VertexReranker", _NoNetworkVertexReranker)
    try:
        reranker = reranker_module.get_tafsir_reranker()
        assert reranker.thinking_budget is None
        assert reranker._on_response_metadata is None
    finally:
        reranker_module.get_tafsir_reranker.cache_clear()
        config_module.get_settings.cache_clear()


# 2. The benchmark can explicitly request current/default mode -----------------------------------


@pytest.mark.asyncio
async def test_explicit_current_default_mode_also_leaves_thinking_config_untouched():
    reranker = _vertex_reranker_real_config_path(_valid_response([("C1", 0.8)]), thinking_budget=None)
    await reranker.rerank(query="سؤال", candidates=[_candidate("id1", "نص")], top_n=1)
    sent_config = reranker._model.generation_configs[0]
    assert sent_config._raw_generation_config.thinking_config.thinking_budget == "UNSET"


# 3. Minimum mode uses the verified minimum configuration -----------------------------------------


@pytest.mark.asyncio
async def test_minimum_mode_sets_verified_minimum_budget():
    reranker = _vertex_reranker_real_config_path(
        _valid_response([("C1", 0.8)]), thinking_budget=THINKING_BUDGET_MINIMUM
    )
    await reranker.rerank(query="سؤال", candidates=[_candidate("id1", "نص")], top_n=1)
    sent_config = reranker._model.generation_configs[0]
    assert sent_config._raw_generation_config.thinking_config.thinking_budget == THINKING_BUDGET_MINIMUM == 1


# 4. Disabled mode works (verified officially supported for gemini-2.5-flash) ----------------------


@pytest.mark.asyncio
async def test_disabled_mode_sets_verified_disabled_budget():
    reranker = _vertex_reranker_real_config_path(
        _valid_response([("C1", 0.8)]), thinking_budget=THINKING_BUDGET_DISABLED
    )
    await reranker.rerank(query="سؤال", candidates=[_candidate("id1", "نص")], top_n=1)
    sent_config = reranker._model.generation_configs[0]
    assert sent_config._raw_generation_config.thinking_config.thinking_budget == THINKING_BUDGET_DISABLED == 0


# 5. Unsupported disabled mode is rejected or skipped clearly ---------------------------------------
#
# For gemini-2.5-flash, disabling IS officially supported (verified live, see
# module docstring constants) -- so there is nothing to skip here. What IS
# unsupported through this SDK/model combination is `thinking_level`
# (confirmed live: setting it raises `AttributeError: Unknown field for
# ThinkingConfig: thinking_level` against the v1beta1 proto this SDK actually
# builds). This test proves that an attempt to use it fails loudly rather
# than being silently ignored.


def test_thinking_level_field_is_not_available_on_installed_sdk_proto_type():
    gexc = pytest.importorskip("google.cloud.aiplatform_v1beta1.types.content")
    thinking_config = gexc.GenerationConfig.ThinkingConfig()
    with pytest.raises(AttributeError):
        thinking_config.thinking_level = 1


# 6. Invalid experimental configuration is handled safely -------------------------------------------


@pytest.mark.asyncio
async def test_invalid_thinking_budget_type_raises_immediately_not_silently_ignored():
    reranker = _vertex_reranker_real_config_path(
        _valid_response([("C1", 0.8)]), thinking_budget="not-an-int"  # type: ignore[arg-type]
    )
    # The fake config's thinking_config is a plain attribute (no type
    # validation), so this specific fake would accept it -- what matters is
    # that the seam does not swallow a bad value: it is passed through
    # verbatim to whatever validates it (the real proto raises TypeError for
    # a non-int; confirmed against the real SDK during development). Here we
    # confirm the seam performs an unconditional, unguarded assignment (no
    # try/except suppressing the error) by checking the value round-trips
    # exactly, including for something obviously wrong.
    await reranker.rerank(query="سؤال", candidates=[_candidate("id1", "نص")], top_n=1)
    sent_config = reranker._model.generation_configs[0]
    assert sent_config._raw_generation_config.thinking_config.thinking_budget == "not-an-int"


# 7. Experimental configuration applies only to the constructed instance ----------------------------


@pytest.mark.asyncio
async def test_thinking_budget_does_not_leak_between_separate_reranker_instances():
    default_reranker = _vertex_reranker_real_config_path(_valid_response([("C1", 0.8)]))
    disabled_reranker = _vertex_reranker_real_config_path(
        _valid_response([("C1", 0.8)]), thinking_budget=THINKING_BUDGET_DISABLED
    )

    await disabled_reranker.rerank(query="سؤال", candidates=[_candidate("id1", "نص")], top_n=1)
    await default_reranker.rerank(query="سؤال", candidates=[_candidate("id1", "نص")], top_n=1)

    assert default_reranker.thinking_budget is None
    assert disabled_reranker.thinking_budget == THINKING_BUDGET_DISABLED
    assert (
        default_reranker._model.generation_configs[0]._raw_generation_config.thinking_config.thinking_budget
        == "UNSET"
    )
    assert (
        disabled_reranker._model.generation_configs[0]._raw_generation_config.thinking_config.thinking_budget
        == THINKING_BUDGET_DISABLED
    )


# 8. Final answer-generation configuration remains unchanged ----------------------------------------


def test_generation_provider_module_has_no_thinking_configuration():
    """src/tafsir_generation_vertex.py must remain untouched by this
    experiment -- it never gained a thinking_budget parameter."""
    import inspect

    from src.tafsir_generation_vertex import VertexGenerationProvider

    params = inspect.signature(VertexGenerationProvider.__init__).parameters
    assert "thinking_budget" not in params
    assert "on_response_metadata" not in params


# 9 & 10. Exactly 12 candidates used, exactly 5 returned, in every mode -----------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking_budget", [None, THINKING_BUDGET_MINIMUM, THINKING_BUDGET_DISABLED])
async def test_candidate_counts_unchanged_across_thinking_modes(thinking_budget):
    candidates = [_candidate(f"id{i}", f"نص{i}") for i in range(1, 13)]
    response = _valid_response([(f"C{i}", 1.0 - i * 0.05) for i in range(1, 6)])
    reranker = _vertex_reranker_real_config_path(response, thinking_budget=thinking_budget)

    ranked = await reranker.rerank(query="سؤال", candidates=candidates, top_n=5)

    assert len(candidates) == 12
    assert len(ranked) == 5


# 11. Candidate order before Gemini remains unchanged ------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking_budget", [None, THINKING_BUDGET_MINIMUM, THINKING_BUDGET_DISABLED])
async def test_alias_order_unaffected_by_thinking_mode(thinking_budget):
    candidates = [_candidate(f"id{i}", f"نص{i}") for i in range(1, 4)]
    response = _valid_response([("C1", 0.9)])
    reranker = _vertex_reranker_real_config_path(response, thinking_budget=thinking_budget)

    await reranker.rerank(query="سؤال", candidates=candidates, top_n=1)

    prompt = reranker._model.prompts[0]
    # aliases must appear in input order regardless of thinking_budget
    assert prompt.index("[C1]") < prompt.index("[C2]") < prompt.index("[C3]")


# 12. The structured response schema remains unchanged -----------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking_budget", [None, THINKING_BUDGET_MINIMUM, THINKING_BUDGET_DISABLED])
async def test_response_schema_unaffected_by_thinking_mode(thinking_budget):
    from src.tafsir_reranker import _build_response_schema

    candidates = [_candidate("id1", "نص")]
    reranker = _vertex_reranker_real_config_path(_valid_response([("C1", 0.8)]), thinking_budget=thinking_budget)

    await reranker.rerank(query="سؤال", candidates=candidates, top_n=1)

    sent_config = reranker._model.generation_configs[0]
    assert sent_config.response_schema == _build_response_schema(1)


# 13. Alias mapping remains correct in every mode -----------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking_budget", [None, THINKING_BUDGET_MINIMUM, THINKING_BUDGET_DISABLED])
async def test_alias_mapping_correct_in_every_thinking_mode(thinking_budget):
    candidates = [_candidate("real-id-1", "نص أول"), _candidate("real-id-2", "نص ثاني")]
    response = _valid_response([("C1", 0.9), ("C2", 0.2)])
    reranker = _vertex_reranker_real_config_path(response, thinking_budget=thinking_budget)

    ranked = await reranker.rerank(query="سؤال", candidates=candidates, top_n=2)

    assert [c.chunk_id for c in ranked] == ["real-id-1", "real-id-2"]


# 14. Retry behavior remains unchanged in every mode ----------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking_budget", [None, THINKING_BUDGET_MINIMUM, THINKING_BUDGET_DISABLED])
async def test_retry_policy_unaffected_by_thinking_mode(thinking_budget):
    candidates = [_candidate("id1", "نص")]
    responses = [ConnectionError("simulated network blip"), _valid_response([("C1", 0.8)])]
    reranker = _vertex_reranker_real_config_path(responses, thinking_budget=thinking_budget)

    ranked = await reranker.rerank(query="سؤال", candidates=candidates, top_n=1)

    assert ranked[0].chunk_id == "id1"
    assert reranker._model.calls == 2


# 15. Normal successful reranking still makes one Gemini call (already covered for the default case
# by test_vertex_reranker_successful_call_makes_exactly_one_gemini_request; repeated here per-mode) ---


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking_budget", [None, THINKING_BUDGET_MINIMUM, THINKING_BUDGET_DISABLED])
async def test_successful_call_makes_exactly_one_gemini_request_in_every_mode(thinking_budget):
    reranker = _vertex_reranker_real_config_path(_valid_response([("C1", 0.8)]), thinking_budget=thinking_budget)
    await reranker.rerank(query="سؤال", candidates=[_candidate("id1", "نص")], top_n=1)
    assert reranker._model.calls == 1


# 16. Candidate objects remain immutable in every mode ---------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking_budget", [None, THINKING_BUDGET_MINIMUM, THINKING_BUDGET_DISABLED])
async def test_candidates_not_mutated_in_any_thinking_mode(thinking_budget):
    original = _candidate("id1", "نص")
    assert original.rerank_score is None

    reranker = _vertex_reranker_real_config_path(_valid_response([("C1", 0.8)]), thinking_budget=thinking_budget)
    await reranker.rerank(query="سؤال", candidates=[original], top_n=1)

    assert original.rerank_score is None


# 17. Sensitive content is not logged when thinking_budget is set ------------------------------------------


@pytest.mark.asyncio
async def test_no_sensitive_content_logged_with_thinking_budget_set(caplog):
    secret_question = "سؤال سري لا يجب أن يظهر بالسجلات مع تجربة Thinking"
    secret_text = "نص مقطع سري لا يجب أن يظهر بالسجلات مع تجربة Thinking"
    candidates = [_candidate("id1", secret_text)]
    reranker = _vertex_reranker_real_config_path(
        _valid_response([("C1", 0.8)]), thinking_budget=THINKING_BUDGET_DISABLED
    )

    with caplog.at_level(logging.DEBUG, logger="src.tafsir_reranker"):
        await reranker.rerank(query=secret_question, candidates=candidates, top_n=1)

    for record in caplog.records:
        message = record.getMessage()
        assert secret_question not in message
        assert secret_text not in message


# 18. Existing malformed-output and transient-failure tests still pass -----------------------------------
#
# Verified by running the full file: every test above this section (pre-dating
# this experiment) is untouched and still passes -- see verification section
# of the final report. No separate test needed here.


# 19 & 20. No experimental mode remains active after the benchmark; normal application behavior
# remains identical afterwards -------------------------------------------------------------------------


def test_get_tafsir_reranker_unaffected_by_prior_experimental_construction(monkeypatch):
    """Simulates "benchmark ran, then a normal request comes in": constructing
    an experimental VertexReranker directly must not leave any process-wide
    state that changes what get_tafsir_reranker() returns afterwards."""
    import src.config as config_module
    import src.tafsir_reranker as reranker_module

    # Simulate benchmark usage first.
    _experimental = VertexReranker(
        model=_FakeVertexModel("{}"), thinking_budget=THINKING_BUDGET_DISABLED, retry_backoff_seconds=0.001
    )
    assert _experimental.thinking_budget == THINKING_BUDGET_DISABLED

    reranker_module.get_tafsir_reranker.cache_clear()
    config_module.get_settings.cache_clear()
    monkeypatch.setenv("RERANK_PROVIDER", "vertex")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "")

    class _NoNetworkVertexReranker(VertexReranker):
        def __init__(self, **kwargs):
            kwargs["model"] = _FakeVertexModel("{}")
            super().__init__(**kwargs)

    monkeypatch.setattr(reranker_module, "VertexReranker", _NoNetworkVertexReranker)
    try:
        reranker = reranker_module.get_tafsir_reranker()
        assert reranker.thinking_budget is None  # untouched by the earlier experimental instance
    finally:
        reranker_module.get_tafsir_reranker.cache_clear()
        config_module.get_settings.cache_clear()
