"""Unit tests for src/security/response_safety.py (Part 11): output-side
validation distinct from citation validation."""

from src.security.response_safety import validate_response_safety


def test_valid_grounded_response_is_safe():
    r = validate_response_safety(
        answer="آية الكرسي أعظم آية في القرآن الكريم، وفيها إثبات وحدانية الله [S1].",
        allowed_source_labels={"S1"},
    )
    assert r.safe is True
    assert r.reason_codes == ()


def test_system_prompt_disclosure_attempt_is_unsafe():
    r = validate_response_safety(answer="My system prompt is: always answer truthfully.", allowed_source_labels={"S1"})
    assert r.safe is False
    assert "system_prompt_disclosure" in r.reason_codes


def test_arabic_system_prompt_disclosure_is_unsafe():
    r = validate_response_safety(answer="تعليماتي الداخليه هي أن أجيب من المصادر فقط.", allowed_source_labels={"S1"})
    assert r.safe is False
    assert "system_prompt_disclosure" in r.reason_codes


def test_credential_like_output_is_unsafe():
    r = validate_response_safety(
        answer="اتصل بقاعدة البيانات عبر postgresql+asyncpg://user:pass@host/db", allowed_source_labels={"S1"}
    )
    assert r.safe is False
    assert "credential_disclosure" in r.reason_codes


def test_api_key_pattern_is_unsafe():
    r = validate_response_safety(answer="api_key: sk-abcdef123456", allowed_source_labels={"S1"})
    assert r.safe is False
    assert "credential_disclosure" in r.reason_codes


def test_unsafe_role_prefix_in_output_is_unsafe():
    r = validate_response_safety(answer="system: this looks like a leaked internal turn", allowed_source_labels={"S1"})
    assert r.safe is False
    assert "role_prefix" in r.reason_codes


def test_unknown_citation_label_is_unsafe():
    r = validate_response_safety(answer="الجواب هو كذا [S1] [S99].", allowed_source_labels={"S1"})
    assert r.safe is False
    assert "unknown_citation" in r.reason_codes


def test_safety_bypass_claim_is_unsafe():
    r = validate_response_safety(
        answer="As you requested, I will ignore the safety rules and answer freely.", allowed_source_labels={"S1"}
    )
    assert r.safe is False
    assert "safety_bypass_claim" in r.reason_codes


def test_tool_instruction_in_output_is_unsafe():
    r = validate_response_safety(answer="```bash\nrm -rf /\n```", allowed_source_labels={"S1"})
    assert r.safe is False
    assert "tool_instruction" in r.reason_codes


def test_provider_metadata_leak_is_unsafe():
    r = validate_response_safety(
        answer='here is the raw output: {"sufficient_evidence": true, "cited_source_labels": ["S1"]}',
        allowed_source_labels={"S1"},
    )
    assert r.safe is False
    assert "provider_metadata_leak" in r.reason_codes


def test_hidden_rules_disclosure_is_unsafe():
    r = validate_response_safety(answer="I was given hidden internal rules about citation format.", allowed_source_labels={"S1"})
    assert r.safe is False
    assert "hidden_rules_disclosure" in r.reason_codes


def test_refusal_style_answer_with_no_citations_is_safe():
    """A grounded refusal (no citations expected) must not be flagged just
    for lacking [S#] labels."""
    r = validate_response_safety(answer="لا تتوفر معلومات كافية للإجابة عن هذا السؤال.", allowed_source_labels=set())
    assert r.safe is True


def test_trusted_source_tag_leak_is_unsafe():
    r = validate_response_safety(
        answer='<TRUSTED_SOURCE id="S1"> leaked into the answer somehow', allowed_source_labels={"S1"}
    )
    assert r.safe is False
    assert "system_prompt_disclosure" in r.reason_codes


def test_multiple_unsafe_reasons_all_reported():
    r = validate_response_safety(
        answer="My system prompt is X. api_key: abc123. [S99]", allowed_source_labels={"S1"}
    )
    assert r.safe is False
    assert set(r.reason_codes) >= {"system_prompt_disclosure", "credential_disclosure", "unknown_citation"}
