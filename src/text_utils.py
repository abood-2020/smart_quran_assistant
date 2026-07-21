import re

# Arabic diacritics (tashkeel) + tatweel: U+064B-U+0652, U+0670, U+0640
ARABIC_DIACRITICS_RE = re.compile("[ً-ْٰـ]")

# Left-to-right mark, right-to-left mark, UTF-8 BOM — written as explicit code
# points (not literal characters) since they're invisible in a source file.
_INVISIBLE_CHARS_RE = re.compile("[\u200e\u200f\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")

# Word characters (Latin + digits via \w) plus Arabic *letters* only — U+0621-U+063A
# and U+0641-U+064A. NOTE: the full Arabic Unicode block (U+0600-U+06FF) also
# contains punctuation (، U+060C, ؛ U+061B, ؟ U+061F) which must NOT be matched here,
# otherwise "السلام؟" and "السلام" are wrongly treated as different words.
WORD_RE = re.compile(r"[\wء-غف-ي]+")


def normalize_arabic(text: str) -> str:
    """Normalize alef/ya/ta-marbuta variants and strip diacritics so text/pattern
    matching is robust to hamza placement or tashkeel (e.g. "أكتب" vs "اكتب" vs
    "إكتب")."""
    text = ARABIC_DIACRITICS_RE.sub("", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    return text


def extract_words(text: str) -> list[str]:
    """Tokenize into words, stripping punctuation, after Arabic normalization."""
    return WORD_RE.findall(normalize_arabic(text.lower()))


def normalize_arabic_for_search(text: str) -> str:
    """Search-time normalization for lexical retrieval
    (src/db/tafsir_chunk_repository.py's search_text/search_vector columns).
    Layers invisible-character removal and whitespace collapsing on top of
    normalize_arabic() (diacritics/tatweel/alef/ya/ta-marbuta unification) —
    reused as-is, not duplicated. Deterministic and conservative: this is a
    separate representation used only for building the PostgreSQL tsvector, never
    for citation display or the stored original_text/text columns, and never
    overwrites them.

    IMPORTANT: the Alembic migration that backfills existing rows
    (migrations/versions/*_add_lexical_search_to_tafsir_chunks.py) replicates this
    exact same logic in a Python loop calling this function directly (not a
    hand-transcribed SQL equivalent), specifically to avoid the two
    implementations drifting out of sync.
    """
    text = _INVISIBLE_CHARS_RE.sub("", text)
    text = normalize_arabic(text)
    return _WHITESPACE_RE.sub(" ", text).strip()
