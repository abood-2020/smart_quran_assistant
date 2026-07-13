import re
from dataclasses import dataclass

MAX_CHUNK_WORDS = 350
OVERLAP_WORDS = 50

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.؟!])\s+")


@dataclass
class ParsedDocument:
    source_book: str
    ref: str
    lang: str
    text: str
    metadata: dict
    paragraphs: list[str]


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


def split_oversized_paragraph(paragraph: str, max_words: int) -> list[str]:
    """Break a single paragraph that exceeds max_words on its own (e.g. a long hadith
    narration returned by islamweb as one block) into sentence-level pieces."""
    words = paragraph.split()
    if len(words) <= max_words:
        return [paragraph]

    sentences = [s for s in SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
    if len(sentences) <= 1:
        return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]

    pieces: list[str] = []
    current_words: list[str] = []
    for sentence in sentences:
        sentence_words = sentence.split()
        if current_words and len(current_words) + len(sentence_words) > max_words:
            pieces.append(" ".join(current_words))
            current_words = []
        current_words.extend(sentence_words)
    if current_words:
        pieces.append(" ".join(current_words))
    return pieces


def chunk_paragraphs(
    paragraphs: list[str],
    max_words: int = MAX_CHUNK_WORDS,
    overlap_words: int = OVERLAP_WORDS,
) -> list[str]:
    """Group paragraphs into chunks up to max_words, respecting paragraph/sentence
    boundaries, carrying the last overlap_words words of each chunk into the next
    for context continuity."""
    if not paragraphs:
        return []

    normalized_paragraphs = [
        piece for paragraph in paragraphs for piece in split_oversized_paragraph(paragraph, max_words)
    ]

    chunks: list[str] = []
    current_words: list[str] = []

    for paragraph in normalized_paragraphs:
        paragraph_words = paragraph.split()

        if current_words and len(current_words) + len(paragraph_words) > max_words:
            chunks.append(" ".join(current_words))
            current_words = current_words[-overlap_words:] if overlap_words else []

        current_words.extend(paragraph_words)

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks
