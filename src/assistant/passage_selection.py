"""Deterministic post-retrieval passage selection.

Given the chunks retrieval already returned (unchanged), this picks the single
best-matching *sentence-level passage* across all of them, instead of naively
returning the whole first chunk. It reuses the same lexical/phrase-overlap scoring
already validated in src/assistant/retriever.py — just applied at sentence
granularity — plus a deterministic "looks like an enumerated list" bonus, so a
passage that actually lists all requested items outranks one that only mentions the
topic in passing.

This is NOT semantic understanding. It cannot classify meaning, synthesize prose, or
verify claims the way an LLM could — it is honest, lexical, and rule-based. It
covers the concrete case fixed in this session: preferring a passage that literally
enumerates N items over one that merely name-drops the topic.
"""

import re
from dataclasses import dataclass

from src.assistant.concept_expansion import expand_query
from src.assistant.retriever import _lexical_overlap_score, _phrase_overlap_score
from src.assistant.schemas import RetrievedChunk
from src.embedding.idf import load_idf_stats, tokenize
from src.text_utils import normalize_arabic

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.؟!؛])\s+")
MIN_PASSAGE_WORDS = 4
MIN_PASSAGE_SCORE = 0.5
# item_count / word_count threshold for a passage to count as genuinely
# list-shaped rather than merely containing a couple of incidental "، و"
# conjunctions -- see the calibration note in select_best_passage().
MIN_ENUMERATION_DENSITY = 0.08

# "، و" — comma followed by the conjunction "و" ("and") — the standard connector
# between items in an Arabic enumerated list ("...، وإقام الصلاة، وإيتاء الزكاة...").
ENUM_SEPARATOR_RE = re.compile(r"،\s*و")

ARABIC_NUMBER_WORDS = {
    "اثنين": 2, "اثنان": 2, "اثنتين": 2,
    "ثلاثه": 3, "ثلاث": 3,
    "اربعه": 4, "اربع": 4,
    "خمسه": 5, "خمس": 5,
    "سته": 6, "ست": 6,
    "سبعه": 7, "سبع": 7,
    "ثمانيه": 8, "ثمان": 8,
    "تسعه": 9, "تسع": 9,
    "عشره": 10, "عشر": 10,
}


@dataclass
class PassageSelection:
    text: str
    chunk: RetrievedChunk
    item_count: int
    score: float


def detect_expected_item_count(query_tokens: list[str]) -> int | None:
    """Best-effort, generic (not question-specific) detection of a requested list
    size from a number word in the query — e.g. "الخمسة" -> 5, "الثلاثة" -> 3.
    Strips a leading definite article ("ال") since Arabic attaches it to the word
    rather than tokenizing it separately ("الخمسة" is one token, not "ال" + "خمسة")."""
    for token in query_tokens:
        bare = token[2:] if token.startswith("ال") and len(token) > 2 else token
        if bare in ARABIC_NUMBER_WORDS:
            return ARABIC_NUMBER_WORDS[bare]
        if token in ARABIC_NUMBER_WORDS:
            return ARABIC_NUMBER_WORDS[token]
    return None


def count_enumerated_items(text: str) -> int:
    separators = len(ENUM_SEPARATOR_RE.findall(text))
    if separators:
        return separators + 1
    return 1 if text.strip() else 0


def segment_into_passages(chunk_text: str) -> list[str]:
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(chunk_text) if s.strip()]
    return [s for s in sentences if len(s.split()) >= MIN_PASSAGE_WORDS]


def select_best_passage(chunks: list[RetrievedChunk], query: str) -> PassageSelection | None:
    """Score every sentence-level passage in every retrieved chunk against the
    query; return the single best one, or None if nothing clears a minimum bar
    (callers should treat None the same as "no confident evidence").

    Scores each passage against the original query *and* any concept-expansion
    variants (src/assistant/concept_expansion.py — the same alias dictionary
    retrieval already uses), taking the best match. This operates purely on text
    already fetched by retrieval; it fetches nothing new from the database."""
    idf_stats = load_idf_stats()
    idf, max_idf = idf_stats["idf"], idf_stats["max_idf"]

    variants = expand_query(query)
    variant_tokens = [tokenize(v) for v in variants]
    variant_word_sets = [set(t) for t in variant_tokens]
    expected_count = detect_expected_item_count(variant_tokens[0])

    best: PassageSelection | None = None
    for chunk in chunks:
        for passage_text in segment_into_passages(chunk.chunk_text):
            normalized_passage = normalize_arabic(passage_text)
            passage_words = set(tokenize(passage_text))

            best_overlap = 0.0
            best_phrase_overlap = 0.0
            for v_tokens, v_words in zip(variant_tokens, variant_word_sets):
                overlap = _lexical_overlap_score(v_words, passage_words, idf, max_idf)
                phrase_overlap = _phrase_overlap_score(v_tokens, normalized_passage, idf)
                best_overlap = max(best_overlap, overlap)
                best_phrase_overlap = max(best_phrase_overlap, phrase_overlap)

            item_count = count_enumerated_items(passage_text)
            passage_word_count = len(passage_text.split())
            # A passage must be genuinely *list-shaped* -- not just contain a
            # couple of "، و" separators somewhere -- to earn an enumeration bonus.
            # Found in production: a long passage comparing the Prophet's eloquence
            # to Musaylimah's ("بأقواله الركيكة... وأفعاله... وقرآنه...") has 4
            # incidental "، و" conjunctions describing Musaylimah -- unrelated to
            # the query -- while *also* containing a verbatim quote of the actual
            # answer (a different verse, quoted as a rhetorical comparison)
            # elsewhere in the same 113-word passage. That gave it item_count=4 and
            # a false +1.2 bonus, letting it outrank the real source passage
            # (which had no incidental enumeration at all) despite both being tied
            # on raw lexical/phrase overlap. Density (item_count / word_count)
            # cleanly separates the two: a real list like "بني الإسلام على خمس:
            # شهادة... وإقام الصلاة... وإيتاء الزكاة..." scores ~0.14; the false
            # positive above scored ~0.035.
            is_list_shaped = item_count > 1 and (item_count / passage_word_count) >= MIN_ENUMERATION_DENSITY
            score = best_overlap + 2.0 * best_phrase_overlap

            # Enumeration bonuses are a tiebreaker among already-topically-relevant
            # passages, never a substitute for relevance — a list-shaped passage
            # about an unrelated topic must not win just because it looks like a
            # list (verified empirically: without this guard, an "أربعة أركان
            # الماء" passage with zero query overlap still out-scored the minimum
            # bar on enumeration shape alone for a completely unrelated query).
            if best_overlap > 0 and is_list_shaped:
                if expected_count is not None:
                    if item_count >= expected_count:
                        score += 3.0  # looks like a complete enumeration of the requested size
                    else:
                        score += 0.5 * (item_count / expected_count)  # partial credit, smaller boost
                else:
                    # No explicit count detected in the query (e.g. "أركان الإسلام"
                    # with no "الخمسة") — still give a general, capped credit for
                    # passages that look like enumerations, since a list-shaped
                    # answer is more likely to be complete than a passing mention.
                    score += min(item_count, 6) * 0.3

            if best is None or score > best.score:
                best = PassageSelection(text=passage_text, chunk=chunk, item_count=item_count, score=score)

    if best is None or best.score < MIN_PASSAGE_SCORE:
        return None
    return best
