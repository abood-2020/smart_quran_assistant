"""Detects an explicit "tafsir of this verse" request and resolves the quoted verse
text to (surah, ayah) using the corpus-derived index in verse_index.py. Generic —
works for any verse, nothing hardcoded to a specific surah.
"""

import re
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from src.assistant.verse_index import VerseEntry, get_verse_index
from src.text_utils import normalize_arabic

# Ordered so more specific triggers are tried before the generic "تفسير".
TAFSIR_TRIGGER_PATTERNS = [
    r"^تفسير\s+اي[ةه]\s+",
    r"^تفسير\s+قوله\s+تعالي\s*:?\s*",
    r"^ما\s+معني\s+قوله\s+تعالي\s*:?\s*",
    r"^ما\s+معني\s+",
    r"^اشرح\s+(لي\s+)?(اي[ةه]\s+)?",
    r"^فسر\s+(لي\s+)?(اي[ةه]\s+)?(قوله\s+تعالي\s*:?\s*)?",
    r"^تفسير\s+",
]
TAFSIR_TRIGGER_RE = re.compile("|".join(TAFSIR_TRIGGER_PATTERNS))

MIN_FRAGMENT_WORDS = 2


@dataclass
class VerseMatch:
    surah: int
    ayah: int
    ambiguous: bool
    candidates: list[tuple[int, int]]  # populated when ambiguous


TRAILING_PUNCTUATION_RE = re.compile(r"[؟?.!,،؛:]+$")


def extract_candidate_verse_text(question: str) -> str | None:
    """If the question looks like an explicit tafsir request, return the remaining
    text after stripping the trigger phrase (the presumed verse quote); else None."""
    normalized = normalize_arabic(question).strip()
    match = TAFSIR_TRIGGER_RE.match(normalized)
    if not match:
        return None
    remainder = normalized[match.end() :].strip()
    remainder = TRAILING_PUNCTUATION_RE.sub("", remainder).strip()
    if len(remainder.split()) < MIN_FRAGMENT_WORDS:
        return None
    return remainder


def _contains_word_sequence(haystack_words: list[str], needle_words: list[str]) -> bool:
    """Whole-word, contiguous containment — NOT character-level substring. Plain
    string "in" would let a short word like "الم" (the opener of several surahs)
    falsely match inside an unrelated longer word like "المستقيم" ("الم" + "ستقيم"
    happen to share a character prefix) — verified empirically, this caused a
    7-way false "ambiguous verse" result for a query that only ever meant Al-Fatiha
    6. Word-boundary matching can't make that mistake."""
    n, m = len(needle_words), len(haystack_words)
    if n == 0 or n > m:
        return False
    return any(haystack_words[i : i + n] == needle_words for i in range(m - n + 1))


def _find_matches(fragment_normalized: str, index: list[VerseEntry]) -> list[VerseEntry]:
    exact = [e for e in index if e.normalized_text == fragment_normalized]
    if exact:
        return exact

    fragment_words = fragment_normalized.split()
    # Containment either direction, at word granularity: query may quote a verse
    # partially, or include a trailing/leading word the trigger-stripping missed.
    return [
        e
        for e in index
        if _contains_word_sequence(fragment_words, e.normalized_text.split())
        or _contains_word_sequence(e.normalized_text.split(), fragment_words)
    ]


async def resolve_verse(session: AsyncSession, question: str) -> VerseMatch | None:
    """Returns None if the question doesn't look like an explicit verse-tafsir
    request at all (caller should fall back to general retrieval unchanged).
    Returns a VerseMatch with ambiguous=True if the fragment matches more than one
    distinct (surah, ayah)."""
    fragment = extract_candidate_verse_text(question)
    if fragment is None:
        return None

    index = await get_verse_index(session)
    matches = _find_matches(fragment, index)
    if not matches:
        return None

    distinct = {(m.surah, m.ayah) for m in matches}
    if len(distinct) == 1:
        surah, ayah = next(iter(distinct))
        return VerseMatch(surah=surah, ayah=ayah, ambiguous=False, candidates=[])

    return VerseMatch(surah=0, ayah=0, ambiguous=True, candidates=sorted(distinct))
