"""Unit tests for src/config.py::Settings -- currently just the
env_ignore_empty regression (an empty .env value for an Optional[float]
setting must fall back to the field default, not fail to parse)."""

from src.config import Settings


def test_empty_env_value_for_optional_float_falls_back_to_default(monkeypatch):
    """Real bug found while wiring a live .env: pydantic-settings tries to
    parse an empty string ("KEY=") as the field's type unless
    env_ignore_empty=True is set -- without it, every Optional[float]
    cost-tracking setting left blank (the documented "leave empty when
    unknown" convention in .env.example) raised a ValidationError at
    startup."""
    monkeypatch.setenv("EMBEDDING_INPUT_COST_PER_MILLION", "")
    monkeypatch.setenv("GENERATION_INPUT_COST_PER_MILLION", "")
    monkeypatch.setenv("GENERATION_OUTPUT_COST_PER_MILLION", "")
    settings = Settings(_env_file=None)
    assert settings.embedding_input_cost_per_million is None
    assert settings.generation_input_cost_per_million is None
    assert settings.generation_output_cost_per_million is None


def test_non_empty_env_value_for_optional_float_is_still_parsed(monkeypatch):
    monkeypatch.setenv("GENERATION_INPUT_COST_PER_MILLION", "0.15")
    settings = Settings(_env_file=None)
    assert settings.generation_input_cost_per_million == 0.15


def test_empty_string_field_still_defaults_to_empty_string(monkeypatch):
    """api_keys is a plain str field defaulting to "" -- env_ignore_empty
    must not change that behavior (an empty override falling back to an
    already-empty default is a no-op either way, but confirm it explicitly)."""
    monkeypatch.setenv("API_KEYS", "")
    settings = Settings(_env_file=None)
    assert settings.api_keys == ""
