"""Unit tests for src/text_utils.py::normalize_arabic_for_search -- the
search-time normalization used by the lexical (full-text) retriever and
replicated in the Alembic backfill migration."""

from src.text_utils import normalize_arabic, normalize_arabic_for_search


def test_strips_diacritics_and_tatweel():
    assert normalize_arabic_for_search("الصَّمَد") == normalize_arabic("الصمد")


def test_unifies_alef_ya_ta_marbuta_variants():
    assert normalize_arabic_for_search("أكتب إكتب آكتب اكتب") == "اكتب اكتب اكتب اكتب"
    assert normalize_arabic_for_search("هدى") == normalize_arabic_for_search("هدي")
    assert normalize_arabic_for_search("رحمة") == normalize_arabic_for_search("رحمه")


def test_removes_invisible_characters():
    text_with_lrm = "قال‎ تعالى"
    text_with_rlm = "قال‏ تعالى"
    text_with_bom = "﻿قال تعالى"
    clean = normalize_arabic_for_search("قال تعالى")
    assert normalize_arabic_for_search(text_with_lrm) == clean
    assert normalize_arabic_for_search(text_with_rlm) == clean
    assert normalize_arabic_for_search(text_with_bom) == clean


def test_collapses_and_strips_whitespace():
    assert normalize_arabic_for_search("  الصمد   إذاً  ") == normalize_arabic_for_search("الصمد إذاً").strip()
    assert normalize_arabic_for_search("قال\n\nتعالى") == "قال تعالي"


def test_empty_and_whitespace_only_input():
    assert normalize_arabic_for_search("") == ""
    assert normalize_arabic_for_search("   ") == ""


def test_full_example_matches_expected_output():
    result = normalize_arabic_for_search("قال‎ تعالى‏:   الصَّمَد ـــ إذاً")
    assert result == "قال تعالي: الصمد اذا"
