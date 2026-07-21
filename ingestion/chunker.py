import re
from dataclasses import dataclass

# Target/limit sizing calibrated for semantic retrieval (smaller than the previous
# 350/50 size-based-only defaults) -- see docs/embedding-and-retrieval.md for how
# retrieval consumes these chunks.
TARGET_CHUNK_WORDS = 180
MAX_CHUNK_WORDS = 250
MIN_CHUNK_WORDS = 60
OVERLAP_WORDS = 25

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.؟!])\s+")

# Heading/section-boundary detection. Calibrated empirically against the real Ibn
# Kathir dataset (ingestion/raw/tafseer_49.json): scanning every paragraph <= 6
# words with no terminal punctuation found ~70 unique examples, and the large
# majority (isnad/hadith-grading remarks like "رواه البخاري", "تفرد به أحمد",
# "وهذا حديث غريب") are NOT headings -- so short length + missing punctuation alone
# is not a safe signal. A leading heading-prefix word is therefore *required*. The
# five prefixes below (فصل/باب/ذكر/تفسير/آخر) were all directly confirmed as real
# section markers in that scan (e.g. "فصل في فضلها", "باب ما جاء في الشهرة", "ذكر
# أقوال السلف في الحمد", "تفسير سورة الحجر", "آخر تفسير سورة الذاريات"); the rest are
# common classical-Arabic-book section markers kept for forward compatibility with
# other tafsir/fiqh sources. Extend this tuple as more real heading patterns are
# found in future ingested books -- do not add a length-only fallback without
# re-running the same kind of corpus scan, since that's exactly what produced false
# positives here.
HEADING_PREFIXES: tuple[str, ...] = (
    "فصل", "باب", "ذكر", "تفسير", "آخر",
    "مسألة", "تنبيه", "فائدة", "تعريف", "خاتمة", "تمهيد", "قاعدة",
)
HEADING_MAX_WORDS = 8
HEADING_SENTENCE_END_CHARS = (".", "؟", "!", ":")
# "بسم الله الرحمن الرحيم" doesn't fit the prefix pattern (it's not a topic label)
# but is a real, frequent (81x in book 49) structural marker for the start of a new
# surah's discussion -- matched as a whole phrase, not a prefix.
HEADING_EXACT_PHRASES: frozenset[str] = frozenset({"بسم الله الرحمن الرحيم"})


@dataclass
class ParsedDocument:
    source_book: str
    ref: str
    lang: str
    text: str
    metadata: dict
    paragraphs: list[str]


@dataclass
class ChunkMeta:
    """A chunk plus the metadata callers need for provenance/debugging -- kept
    separate from ParsedDocument (which describes the whole source entry, not an
    individual chunk)."""

    text: str
    chunk_index: int
    total_chunks: int
    word_count: int
    is_heading_started: bool


@dataclass
class ChunkingStats:
    """Aggregate counters for validating chunking behavior against a real dataset
    (see ingestion/build_chunks.py's summary output) -- not needed for normal
    ingestion, only for inspection/tuning."""

    total_chunks: int = 0
    heading_triggered_chunks: int = 0
    oversized_sentences_split: int = 0
    trailing_chunks_merged: int = 0


def format_ref(sora_no: str, ayat_from: str, ayat_to: str) -> str:
    if ayat_from == ayat_to:
        return f"{sora_no}:{ayat_from}"
    return f"{sora_no}:{ayat_from}-{ayat_to}"


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_entry(entry: dict, source_book: str, lang: str = "ar") -> ParsedDocument:
    paragraphs = [clean_text(p) for p in entry.get("detail_without_tashkeel", []) if clean_text(p)]
    ref = format_ref(entry["sora_no"], entry["ayat_from"], entry["ayat_to"])
    return ParsedDocument(
        source_book=source_book,
        ref=ref,
        lang=lang,
        text=" ".join(paragraphs),
        metadata={
            "tafseer_id": entry.get("tafseer_id"),
            "page_from": entry.get("page_from"),
            "page_to": entry.get("page_to"),
            "part": entry.get("part"),
        },
        paragraphs=paragraphs,
    )


def is_likely_heading(paragraph: str) -> bool:
    """Conservative section-heading / topic-boundary detector -- see the
    HEADING_PREFIXES comment above for the empirical justification. A paragraph is
    treated as a heading only if it's short, has no terminal sentence punctuation,
    and either exactly matches a known structural phrase or starts with a known
    heading-prefix word."""
    text = paragraph.strip()
    if not text:
        return False

    if text.strip(" .") in HEADING_EXACT_PHRASES:
        return True

    if text.endswith(HEADING_SENTENCE_END_CHARS):
        return False

    words = text.split()
    if not words or len(words) > HEADING_MAX_WORDS:
        return False

    return any(words[0].startswith(prefix) for prefix in HEADING_PREFIXES)


def split_long_sentence(sentence: str, max_words: int) -> list[str]:
    """Safely splits a single sentence that alone exceeds max_words into
    word-count-bounded pieces. Last-resort fallback -- only used when sentence-level
    grouping (split_oversized_paragraph) can't keep a piece under the limit any
    other way."""
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def split_oversized_paragraph(
    paragraph: str, max_words: int, stats: ChunkingStats | None = None
) -> list[str]:
    """Breaks a paragraph exceeding max_words into sentence-grouped pieces, each
    strictly <= max_words. Every individual sentence is first guaranteed to fit
    (via split_long_sentence) before grouping, so no piece this function returns can
    ever exceed max_words -- fixing the previous version, which could still emit an
    oversized piece if a single sentence alone was longer than max_words."""
    words = paragraph.split()
    if len(words) <= max_words:
        return [paragraph]

    sentences = [s for s in SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
    if len(sentences) <= 1:
        if stats is not None:
            stats.oversized_sentences_split += 1
        return split_long_sentence(paragraph, max_words)

    safe_sentences: list[str] = []
    for sentence in sentences:
        sentence_words = sentence.split()
        if len(sentence_words) > max_words:
            if stats is not None:
                stats.oversized_sentences_split += 1
            safe_sentences.extend(split_long_sentence(sentence, max_words))
        else:
            safe_sentences.append(sentence)

    pieces: list[str] = []
    current_words: list[str] = []
    for sentence in safe_sentences:
        sentence_words = sentence.split()
        if current_words and len(current_words) + len(sentence_words) > max_words:
            pieces.append(" ".join(current_words))
            current_words = []
        current_words.extend(sentence_words)
    if current_words:
        pieces.append(" ".join(current_words))
    return pieces


def build_sentence_overlap(chunk_text: str, max_overlap_words: int) -> str:
    """Builds overlap text from the tail of chunk_text using complete sentences,
    treating max_overlap_words as an upper bound, not an exact target -- so the next
    chunk continues from a natural sentence boundary instead of an arbitrary word
    cut (which previously could open mid-quotation, mid-hadith-narration, or
    mid-attribution). Falls back to a word-level tail only when the single last
    sentence alone already exceeds the overlap budget."""
    if max_overlap_words <= 0:
        return ""

    sentences = [s for s in SENTENCE_SPLIT_RE.split(chunk_text) if s.strip()]
    if not sentences:
        return ""

    last_sentence_words = sentences[-1].split()
    if len(last_sentence_words) > max_overlap_words:
        return " ".join(last_sentence_words[-max_overlap_words:])

    selected: list[str] = []
    word_count = 0
    for sentence in reversed(sentences):
        sentence_words = sentence.split()
        if word_count + len(sentence_words) > max_overlap_words:
            break
        selected.insert(0, sentence)
        word_count += len(sentence_words)

    return " ".join(selected)


def _shrink_to_budget(overlap_text: str, budget: int) -> str:
    """Trims overlap_text down to at most `budget` words, dropping whole leading
    sentences first (staying sentence-aligned) and only cutting mid-sentence as a
    last resort. Used to guarantee overlap + the next piece never exceeds
    max_words, per the strict size requirement."""
    if budget <= 0:
        return ""
    words = overlap_text.split()
    if len(words) <= budget:
        return overlap_text

    sentences = [s for s in SENTENCE_SPLIT_RE.split(overlap_text) if s.strip()]
    while len(sentences) > 1 and sum(len(s.split()) for s in sentences) > budget:
        sentences = sentences[1:]
    candidate = " ".join(sentences)
    candidate_words = candidate.split()
    if len(candidate_words) <= budget:
        return candidate
    return " ".join(candidate_words[-budget:])


def _merge_undersized_trailing_chunk(
    raw_chunks: list[tuple[str, bool]], min_words: int, max_words: int, stats: ChunkingStats
) -> list[tuple[str, bool]]:
    """Merges a too-small final chunk into the previous one, but only when doing so
    doesn't cross a heading boundary (the trailing chunk itself started a new
    topic) and doesn't push the merged chunk over max_words. Only the trailing
    chunk is considered, per spec -- undersized chunks elsewhere in the sequence are
    presumed to exist for a legitimate reason (a genuine topic boundary right
    before them) and are left alone to avoid harming topic coherence."""
    if len(raw_chunks) < 2:
        return raw_chunks

    last_text, last_started_with_heading = raw_chunks[-1]
    if len(last_text.split()) >= min_words or last_started_with_heading:
        return raw_chunks

    prev_text, prev_started_with_heading = raw_chunks[-2]
    merged_text = f"{prev_text} {last_text}"
    if len(merged_text.split()) > max_words:
        return raw_chunks

    stats.trailing_chunks_merged += 1
    return raw_chunks[:-2] + [(merged_text, prev_started_with_heading)]


def _build_raw_chunks(
    pieces: list[tuple[str, bool]],
    target_words: int,
    max_words: int,
    overlap_words: int,
    stats: ChunkingStats,
) -> list[tuple[str, bool]]:
    """Core grouping loop: walks normalized (piece, is_heading) pairs and decides,
    per piece, whether to keep growing the current chunk or start a new one.
    Returns (chunk_text, started_with_heading) pairs -- metadata/merging/joining
    into plain strings happens in the caller."""
    raw_chunks: list[tuple[str, bool]] = []
    current_parts: list[str] = []
    current_word_count = 0
    current_started_with_heading = False

    for piece, is_heading in pieces:
        piece_word_count = len(piece.split())

        if not current_parts:
            # Very first piece overall (or immediately after a heading-triggered
            # flush below, which always leaves current_parts non-empty again by
            # the end of its own iteration -- so this branch only ever fires once
            # per chunk, at the true start of that chunk).
            current_started_with_heading = is_heading
        elif is_heading:
            # Never merge a heading into the previous topic -- start clean, no
            # overlap carried over, since overlap would re-introduce the previous
            # topic's tail into what should be a fresh section.
            raw_chunks.append((" ".join(current_parts), current_started_with_heading))
            current_parts = []
            current_word_count = 0
            current_started_with_heading = True
        elif current_word_count + piece_word_count > max_words or current_word_count >= target_words:
            # Size-triggered continuation -- explicitly NOT a heading start, even
            # if an earlier chunk in this same document was (that flag must never
            # leak forward past a size-based boundary).
            raw_chunks.append((" ".join(current_parts), current_started_with_heading))
            overlap_text = build_sentence_overlap(" ".join(current_parts), overlap_words)
            overlap_text = _shrink_to_budget(overlap_text, max_words - piece_word_count)
            current_parts = [overlap_text] if overlap_text else []
            current_word_count = len(overlap_text.split()) if overlap_text else 0
            current_started_with_heading = False

        current_parts.append(piece)
        current_word_count += piece_word_count

    if current_parts:
        raw_chunks.append((" ".join(current_parts), current_started_with_heading))

    stats.heading_triggered_chunks = sum(1 for _, started in raw_chunks if started)
    return raw_chunks


def chunk_paragraphs_with_metadata(
    paragraphs: list[str],
    target_words: int = TARGET_CHUNK_WORDS,
    max_words: int = MAX_CHUNK_WORDS,
    min_words: int = MIN_CHUNK_WORDS,
    overlap_words: int = OVERLAP_WORDS,
) -> tuple[list[ChunkMeta], ChunkingStats]:
    """Groups paragraphs into chunks up to max_words (strictly enforced), preferring
    sizes near target_words, starting a new chunk before detected section headings,
    carrying sentence-aware overlap across non-heading boundaries, and merging an
    undersized trailing chunk into its predecessor when safe. Returns both the
    chunks (with per-chunk metadata) and aggregate stats for dataset validation."""
    stats = ChunkingStats()

    cleaned = [clean_text(p) for p in paragraphs if clean_text(p)]
    if not cleaned:
        return [], stats

    pieces: list[tuple[str, bool]] = []
    for paragraph in cleaned:
        if is_likely_heading(paragraph):
            pieces.append((paragraph, True))
        else:
            for piece in split_oversized_paragraph(paragraph, max_words, stats):
                pieces.append((piece, False))

    raw_chunks = _build_raw_chunks(pieces, target_words, max_words, overlap_words, stats)
    raw_chunks = _merge_undersized_trailing_chunk(raw_chunks, min_words, max_words, stats)
    # Re-derive heading-triggered count after merging, since a merge can only ever
    # remove a *non*-heading trailing chunk (merges are refused when the trailing
    # chunk started a heading), so this is safe and keeps the stat accurate.
    stats.heading_triggered_chunks = sum(1 for _, started in raw_chunks if started)

    total = len(raw_chunks)
    stats.total_chunks = total
    metas = [
        ChunkMeta(
            text=text,
            chunk_index=i,
            total_chunks=total,
            word_count=len(text.split()),
            is_heading_started=started_with_heading,
        )
        for i, (text, started_with_heading) in enumerate(raw_chunks)
    ]
    return metas, stats


def chunk_paragraphs(
    paragraphs: list[str],
    target_words: int = TARGET_CHUNK_WORDS,
    max_words: int = MAX_CHUNK_WORDS,
    min_words: int = MIN_CHUNK_WORDS,
    overlap_words: int = OVERLAP_WORDS,
) -> list[str]:
    """Plain-text convenience wrapper around chunk_paragraphs_with_metadata --
    kept for backward compatibility with existing callers (ingestion/upsert.py,
    ingestion/build_chunks.py) that only need chunk text."""
    metas, _stats = chunk_paragraphs_with_metadata(paragraphs, target_words, max_words, min_words, overlap_words)
    return [m.text for m in metas]


def build_embedding_text(chunk_text: str, document: ParsedDocument) -> str:
    """Enriches chunk_text with document-level context (source book, reference,
    language, part) for embedding generation only. Only present, non-empty fields
    are included. The original chunk_text is never modified -- this enriched text
    is used solely as embedding input; citations and generated answers keep using
    the plain chunk_text."""
    lines = []
    if document.source_book:
        lines.append(f"Source book: {document.source_book}")
    if document.ref:
        lines.append(f"Reference: {document.ref}")
    if document.lang:
        lines.append(f"Language: {document.lang}")
    part = (document.metadata or {}).get("part")
    if part:
        lines.append(f"Part: {part}")

    if not lines:
        return chunk_text
    return "\n".join(lines) + "\n\n" + chunk_text
