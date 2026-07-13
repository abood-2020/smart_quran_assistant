"""Small, curated concept-alias dictionary for well-known Islamic terminology where
a common modern paraphrase uses different words than the canonical source wording
(e.g. "أركان الإسلام" vs. the hadith's own "بني الإسلام على خمس"). This is general,
reusable IR infrastructure (a synonym thesaurus, standard practice in search
systems) — not a special case for one question. It only WIDENS retrieval recall by
generating extra search variants; it never fabricates or injects answer content,
and final relevance scoring still happens against real retrieved chunk text.

Extend this dictionary as more vocabulary-mismatch cases are found. Keys must be
normalize_arabic()'d (see src/text_utils.py) since matching happens against the
normalized query; values are natural Arabic (normalized the same way downstream,
same as any query).
"""

from src.text_utils import normalize_arabic

CONCEPT_ALIASES: dict[str, list[str]] = {
    normalize_arabic("أركان الإسلام"): [
        "بني الإسلام على خمس",
        "دعائم الإسلام",
    ],
    normalize_arabic("أركان الإيمان"): [
        "الإيمان بالله وملائكته وكتبه ورسله واليوم الآخر والقدر",
        "حديث جبريل",
    ],
}


def expand_query(query: str) -> list[str]:
    """Return [original_query] plus any triggered alias expansions."""
    normalized = normalize_arabic(query)
    variants = [query]
    for trigger, aliases in CONCEPT_ALIASES.items():
        if trigger in normalized:
            variants.extend(aliases)
    return variants
