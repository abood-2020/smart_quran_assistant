"""Unit tests for src/security/usage_estimator.py (Part 19)."""

from src.security.usage_estimator import UsageEstimator


def test_question_tokens_are_estimated_not_actual():
    e = UsageEstimator()
    result = e.estimate_question_tokens("ما فضل آية الكرسي؟")
    assert result.basis == "estimated"
    assert result.value > 0


def test_context_tokens_scale_with_length():
    e = UsageEstimator()
    short = e.estimate_context_tokens("نص قصير")
    long = e.estimate_context_tokens("نص طويل " * 50)
    assert long.value > short.value


def test_generation_output_estimate_uses_configured_ceiling():
    e = UsageEstimator()
    result = e.estimate_generation_output_tokens(max_output_tokens=1200)
    assert result.value == 1200
    assert result.basis == "estimated"


def test_finalize_output_tokens_without_provider_data_falls_back_to_estimate():
    e = UsageEstimator()
    result = e.finalize_output_tokens(answer_text="إجابة قصيرة هنا لهذا السؤال")
    assert result.basis == "estimated"
    assert result.value > 0


def test_finalize_output_tokens_with_provider_data_is_marked_actual():
    e = UsageEstimator()
    result = e.finalize_output_tokens(answer_text="إجابة", provider_reported_tokens=42)
    assert result.basis == "actual"
    assert result.value == 42


def test_empty_question_still_returns_a_positive_minimum():
    e = UsageEstimator()
    result = e.estimate_question_tokens("")
    assert result.value >= 1  # count_tokens' own floor, never zero/negative


def test_empty_context_still_returns_a_positive_minimum():
    e = UsageEstimator()
    result = e.estimate_context_tokens("")
    assert result.value >= 1
