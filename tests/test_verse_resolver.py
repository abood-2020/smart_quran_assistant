"""Regression tests for verse-text -> (surah, ayah) resolution and metadata-
constrained retrieval. Integration tests against the real local DB (same pattern as
tests/test_retriever.py) — the verse index is built from the already-ingested
corpus, not a separate dataset."""

import pytest

from src.assistant.retriever import retrieve_by_verse
from src.assistant.verse_resolver import extract_candidate_verse_text, resolve_verse
from src.db.session import async_session_factory


def test_extract_candidate_verse_text_strips_trigger_and_punctuation():
    assert extract_candidate_verse_text("تفسير اية قل هو الله أحد") == "قل هو الله احد"
    assert extract_candidate_verse_text("ما معنى قوله تعالى اهدنا الصراط المستقيم؟") == "اهدنا الصراط المستقيم"


def test_extract_candidate_verse_text_none_for_non_tafsir_question():
    assert extract_candidate_verse_text("ما معنى الصمد؟") is None  # single word after trigger, too short
    assert extract_candidate_verse_text("من فاز بكأس العالم؟") is None  # no trigger at all


@pytest.mark.asyncio
async def test_resolve_explicit_verse_quote():
    """Test 1: the exact reported failure case."""
    async with async_session_factory() as session:
        match = await resolve_verse(session, "تفسير اية قل هو الله أحد")
    assert match is not None
    assert not match.ambiguous
    assert (match.surah, match.ayah) == (112, 1)


@pytest.mark.asyncio
async def test_resolve_verse_without_diacritics_or_hamza_variant():
    """Test 2."""
    async with async_session_factory() as session:
        match = await resolve_verse(session, "تفسير قل هو الله احد")
    assert match is not None
    assert (match.surah, match.ayah) == (112, 1)


@pytest.mark.asyncio
async def test_resolve_different_surah_not_hardcoded():
    """Test 3: must generalize beyond Al-Ikhlas."""
    async with async_session_factory() as session:
        match = await resolve_verse(session, "تفسير إنا أعطيناك الكوثر")
    assert match is not None
    assert (match.surah, match.ayah) == (108, 1)


@pytest.mark.asyncio
async def test_retrieve_by_verse_returns_only_matching_surah():
    """Core fix for the reported bug: retrieval must never return a different
    surah's tafsir once a verse has been confidently resolved."""
    async with async_session_factory() as session:
        chunks = await retrieve_by_verse(session, surah=112, ayah=1, lang="ar")
    assert chunks
    assert all(c.surah == 112 for c in chunks)
    assert all(c.start_ayah <= 1 <= c.end_ayah for c in chunks)


@pytest.mark.asyncio
async def test_retrieve_by_verse_no_match_returns_empty():
    """Test 6: an ayah number with no corresponding record — must not silently
    fall back to unrelated content."""
    async with async_session_factory() as session:
        chunks = await retrieve_by_verse(session, surah=112, ayah=99, lang="ar")
    assert chunks == []


@pytest.mark.asyncio
async def test_short_verse_word_does_not_false_positive_inside_longer_word():
    """Regression for the "الم" (opener of several surahs) vs "المستقيم" bug found
    during investigation — character-level substring matching let a 3-letter verse
    falsely match inside an unrelated longer word, producing a bogus 7-way
    ambiguous result for a query that unambiguously meant Al-Fatiha 6."""
    async with async_session_factory() as session:
        match = await resolve_verse(session, "فسر قوله تعالى اهدنا الصراط المستقيم")
    assert match is not None
    assert not match.ambiguous
    assert (match.surah, match.ayah) == (1, 6)


@pytest.mark.asyncio
async def test_non_verse_question_falls_through_to_general_retrieval():
    """Ensures the verse router doesn't hijack ordinary definitional questions that
    happen to start with a trigger-like word but aren't a verse quote."""
    async with async_session_factory() as session:
        match = await resolve_verse(session, "ما معنى الصمد؟")
    assert match is None
