"""Sentence-first Arabic chunking baseline for Tafsir documents.

This is a standalone module, deliberately separate from ingestion/chunker.py (the
paragraph-first pipeline that currently powers real ingestion -- see
ingestion/upsert.py). The two differ structurally, not just in defaults:

- chunker.py operates on paragraphs already segmented by the source API
  (`detail_without_tashkeel`), falling back to sentence-splitting only for an
  oversized paragraph. This module splits the *whole* document into sentences
  first, then groups sentences into chunks -- useful when the source text isn't
  pre-segmented into paragraphs, or when a purely sentence-based pipeline is
  wanted for comparison.
- The document shape here (TafsirDocument: typed book_id/surah_number/ayah_from/
  ayah_to) is different from chunker.py's ParsedDocument (a single "ref" string).

This module implements ONLY the baseline phase: cleaning, sentence splitting,
short-fragment merging, size-based chunking, and sentence-based overlap. Semantic
(embedding-similarity-based) chunking, embedding generation, vector storage, and
retrieval are explicitly out of scope here and land in later work.
"""

import html
import re
from dataclasses import dataclass

# --- Cleaning ----------------------------------------------------------------

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_INVISIBLE_CHARS_RE = re.compile("[\u200e\u200f\ufeff]")
_REPEATED_SPACE_RE = re.compile(r"[ \t]+")
_BLANK_LINES_RE = re.compile(r"\n{2,}")


def clean_arabic_text(text: str) -> str:
    """Conservative cleaning: decodes HTML entities, strips HTML tags, removes
    invisible formatting characters, and normalizes whitespace/blank lines.

    Deliberately does NOT touch diacritics, Quranic symbols, ayah references,
    parentheses, Arabic punctuation, narrator names, or phrases like "قال تعالى"
    -- and does NOT unify alef/hamza/ta-marbuta variants. That normalization
    already exists as a clearly separate layer (src/text_utils.py::normalize_arabic)
    used only for search matching, never applied to source/citation text.
    """
    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _INVISIBLE_CHARS_RE.sub("", text)
    text = _REPEATED_SPACE_RE.sub(" ", text)

    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


# --- Sentence splitting --------------------------------------------------------

# Stanza was considered (per the brief) but not added: it pulls in torch as a
# transitive dependency (hundreds of MB) and requires a one-time model download
# over the network, neither of which fits this project's established
# local-first/deterministic approach (the same reasoning that's kept every other
# NLP step in this codebase regex/rule-based rather than ML-based until real GCP
# infrastructure is available). If Stanza is added later, this function's
# signature is the swap point -- no caller needs to change.
#
# Sentence-ending punctuation: period, Arabic question mark, exclamation mark,
# and Arabic semicolon (classical texts use "؛" to separate related complete
# clauses -- the same character set src/assistant/passage_selection.py already
# treats as a sentence boundary). Deliberately excludes commas and colons:
# Tafsir prose uses "، و" enumeration and "قال:" attribution constantly, and
# splitting there would shred a single sentence into meaningless fragments.
_SENTENCE_END_RE = re.compile(r"(?<=[.؟!؛])\s+")
_PARAGRAPH_BOUNDARY_RE = re.compile(r"\n+")


def split_arabic_sentences(text: str) -> list[str]:
    """Rule-based Arabic sentence splitter (see module comment above for why this
    is a fallback rather than a Stanza-based splitter). Splits on paragraph/line
    boundaries and on sentence-ending punctuation followed by whitespace. Never
    returns empty strings."""
    if not text.strip():
        return []

    sentences: list[str] = []
    for paragraph in _PARAGRAPH_BOUNDARY_RE.split(text):
        for piece in _SENTENCE_END_RE.split(paragraph):
            piece = piece.strip()
            if piece:
                sentences.append(piece)
    return sentences


def merge_short_sentences(sentences: list[str], min_characters: int = 50) -> list[str]:
    """Merges fragments shorter than min_characters into neighboring text, so a
    splitter artifact like "قال:" or "رضي الله عنه." never stands alone as its own
    chunk-worthy sentence. Short fragments accumulate forward; a still-short
    trailing fragment merges backward into the last emitted sentence. Never drops
    content or returns an empty string."""
    if not sentences:
        return []
    if min_characters <= 0:
        raise ValueError(f"min_characters must be positive, got {min_characters}")

    merged: list[str] = []
    buffer = ""
    for sentence in sentences:
        buffer = f"{buffer} {sentence}".strip() if buffer else sentence
        if len(buffer) >= min_characters:
            merged.append(buffer)
            buffer = ""

    if buffer:
        if merged:
            merged[-1] = f"{merged[-1]} {buffer}".strip()
        else:
            merged.append(buffer)

    return merged


# --- Token counting -------------------------------------------------------------

# Temporary estimate, isolated behind this function so it can be swapped for the
# real tokenizer associated with the Vertex AI embedding model later without
# touching any caller. NOT an exact token count -- whitespace-word-count * a
# fixed factor, calibrated loosely for Arabic (which tends to pack more
# sub-tokens per whitespace-word than English under most tokenizers).
TOKEN_ESTIMATE_FACTOR = 1.4


def count_tokens(text: str) -> int:
    """Approximate token count for local development. See TOKEN_ESTIMATE_FACTOR."""
    word_count = len(text.split())
    return max(1, round(word_count * TOKEN_ESTIMATE_FACTOR))


# --- Size-based chunking --------------------------------------------------------


def create_size_based_chunks(
    sentences: list[str],
    target_tokens: int = 400,
    max_tokens: int = 600,
    min_tokens: int = 150,
) -> list[list[str]]:
    """Groups complete sentences into chunks, targeting target_tokens and never
    exceeding max_tokens (except for a single sentence that alone exceeds
    max_tokens -- see the note below). Returns chunks as lists of sentences
    (rather than joined strings) so overlap can be added without ever cutting
    inside a sentence.

    A too-small final chunk is merged into the previous one when that doesn't
    push the merged chunk over max_tokens."""
    if not (0 < min_tokens <= target_tokens <= max_tokens):
        raise ValueError(
            "invalid chunking config: require 0 < min_tokens <= target_tokens <= max_tokens, "
            f"got min_tokens={min_tokens} target_tokens={target_tokens} max_tokens={max_tokens}"
        )
    if not sentences:
        return []

    chunks: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sentence_tokens = count_tokens(sentence)

        if current and (current_tokens + sentence_tokens > max_tokens or current_tokens >= target_tokens):
            # NOTE: if `sentence` alone exceeds max_tokens, it still gets appended
            # below as the sole member of a fresh chunk -- it is never truncated or
            # dropped, only isolated. Flagging this case more richly (e.g. a
            # dedicated "oversized" marker in TafsirChunk) is left for a later
            # task; for now a chunk of length 1 whose token_count > max_tokens is
            # the structural signal.
            chunks.append(current)
            current = []
            current_tokens = 0

        current.append(sentence)
        current_tokens += sentence_tokens

    if current:
        chunks.append(current)

    if len(chunks) >= 2:
        last_tokens = sum(count_tokens(s) for s in chunks[-1])
        if last_tokens < min_tokens:
            merged_tokens = sum(count_tokens(s) for s in chunks[-2]) + last_tokens
            if merged_tokens <= max_tokens:
                chunks[-2] = chunks[-2] + chunks[-1]
                chunks.pop()

    return chunks


# --- Sentence-based overlap ------------------------------------------------------


def add_sentence_overlap(chunks: list[list[str]], overlap_sentences: int = 1) -> list[list[str]]:
    """Prepends the final overlap_sentences sentences of each chunk onto the next
    chunk, using complete sentences (never a character/word slice). The first
    chunk is never modified. Overlap is capped at the previous chunk's own length,
    and a sentence already present in the target chunk is never duplicated."""
    if overlap_sentences < 0:
        raise ValueError(f"overlap_sentences must not be negative, got {overlap_sentences}")
    if overlap_sentences == 0 or len(chunks) <= 1:
        return [list(chunk) for chunk in chunks]

    result: list[list[str]] = [list(chunks[0])]
    for i in range(1, len(chunks)):
        previous, current = chunks[i - 1], chunks[i]
        n = min(overlap_sentences, len(previous))
        overlap = [s for s in previous[-n:] if s not in current]
        result.append(overlap + list(current))

    return result


# --- Document / chunk models -----------------------------------------------------


@dataclass
class TafsirDocument:
    book_id: int
    book_name: str
    surah_number: int
    surah_name: str
    ayah_from: int
    ayah_to: int
    text: str


@dataclass
class ChunkingConfig:
    min_sentence_characters: int = 50
    target_tokens: int = 400
    max_tokens: int = 600
    min_tokens: int = 150
    overlap_sentences: int = 1


@dataclass
class TafsirChunk:
    chunk_id: str
    book_id: int
    book_name: str
    surah_number: int
    surah_name: str
    ayah_from: int
    ayah_to: int
    chunk_index: int
    text: str
    original_text: str
    token_count: int
    sentence_count: int
    overlap_sentence_count: int


def _build_chunk_id(document: TafsirDocument, chunk_index: int) -> str:
    return (
        f"book-{document.book_id}_surah-{document.surah_number}_"
        f"ayah-{document.ayah_from}-{document.ayah_to}_chunk-{chunk_index}"
    )


# --- Orchestration ----------------------------------------------------------------


def chunk_tafsir_document(document: TafsirDocument, config: ChunkingConfig | None = None) -> list[TafsirChunk]:
    """Runs the baseline pipeline: clean -> split into sentences -> merge short
    fragments -> size-based chunks -> sentence overlap -> structured chunk
    records. `original_text` on every chunk is the document's full raw text (not
    a precise per-chunk substring -- cleaning removes/collapses characters, so
    there's no exact offset mapping back into the raw text once it's been
    cleaned): a traceable pointer to the source, not a reconstructed slice."""
    config = config or ChunkingConfig()

    cleaned_text = clean_arabic_text(document.text)
    sentences = split_arabic_sentences(cleaned_text)
    sentences = merge_short_sentences(sentences, min_characters=config.min_sentence_characters)
    base_chunks = create_size_based_chunks(
        sentences,
        target_tokens=config.target_tokens,
        max_tokens=config.max_tokens,
        min_tokens=config.min_tokens,
    )
    overlapped_chunks = add_sentence_overlap(base_chunks, overlap_sentences=config.overlap_sentences)

    chunks: list[TafsirChunk] = []
    for index, (base, overlapped) in enumerate(zip(base_chunks, overlapped_chunks)):
        chunk_text = " ".join(overlapped)
        chunks.append(
            TafsirChunk(
                chunk_id=_build_chunk_id(document, index),
                book_id=document.book_id,
                book_name=document.book_name,
                surah_number=document.surah_number,
                surah_name=document.surah_name,
                ayah_from=document.ayah_from,
                ayah_to=document.ayah_to,
                chunk_index=index,
                text=chunk_text,
                original_text=document.text,
                token_count=count_tokens(chunk_text),
                sentence_count=len(overlapped),
                overlap_sentence_count=len(overlapped) - len(base),
            )
        )
    return chunks
