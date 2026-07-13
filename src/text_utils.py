import re

# Arabic diacritics (tashkeel) + tatweel: U+064B-U+0652, U+0670, U+0640
ARABIC_DIACRITICS_RE = re.compile("[ً-ْٰـ]")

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
