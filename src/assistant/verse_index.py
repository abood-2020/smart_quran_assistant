"""Builds a verse-text -> (surah, ayah) index directly from the already-ingested
tafsir corpus — no external Quran dataset needed. Ibn Kathir's tafsir wraps each
quoted ayah in "{ ayah text } ( ayah_number )" (e.g. "{ قل هو الله أحد } ( 1 )"),
and RagDocument.ref already gives the surah for that document. This lets us resolve
"a user quoted this verse" -> "surah, ayah" using data we already have.
"""

import re
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import RagDocument
from src.text_utils import normalize_arabic

VERSE_FRAGMENT_RE = re.compile(r"\{\s*([^{}]+?)\s*\}\s*\(\s*(\d+)\s*\)")
REF_SURAH_RE = re.compile(r"^(\d+):")


@dataclass(frozen=True)
class VerseEntry:
    surah: int
    ayah: int
    text: str
    normalized_text: str


_verse_index_cache: list[VerseEntry] | None = None


def _extract_verses(ref: str, text: str) -> list[VerseEntry]:
    surah_match = REF_SURAH_RE.match(ref)
    if not surah_match:
        return []
    surah = int(surah_match.group(1))

    entries = []
    for verse_text, ayah_str in VERSE_FRAGMENT_RE.findall(text):
        cleaned = verse_text.strip()
        if not cleaned:
            continue
        entries.append(
            VerseEntry(surah=surah, ayah=int(ayah_str), text=cleaned, normalized_text=normalize_arabic(cleaned))
        )
    return entries


async def build_verse_index(session: AsyncSession) -> list[VerseEntry]:
    rows = (await session.execute(select(RagDocument.ref, RagDocument.text))).all()
    entries: list[VerseEntry] = []
    for ref, text in rows:
        entries.extend(_extract_verses(ref, text))
    return entries


async def get_verse_index(session: AsyncSession) -> list[VerseEntry]:
    """Cached for the lifetime of the process — the ingested corpus doesn't change
    during a running session. Mirrors the file-cached IDF stats pattern."""
    global _verse_index_cache
    if _verse_index_cache is None:
        _verse_index_cache = await build_verse_index(session)
    return _verse_index_cache
