import json
from pathlib import Path

from ingestion.chunker import ChunkingStats, chunk_paragraphs_with_metadata, parse_entry
from ingestion.fetch_tafseer import TAFSEER_BOOKS

RAW_DIR = Path(__file__).parent / "raw"


def build_chunks_for_book(book_no: int) -> tuple[list[dict], ChunkingStats]:
    source_book = TAFSEER_BOOKS[book_no]
    raw_path = RAW_DIR / f"tafseer_{book_no}.json"
    entries = json.loads(raw_path.read_text(encoding="utf-8"))

    documents = []
    book_stats = ChunkingStats()
    for entry in entries:
        doc = parse_entry(entry, source_book=source_book)
        metas, stats = chunk_paragraphs_with_metadata(doc.paragraphs)
        book_stats.total_chunks += stats.total_chunks
        book_stats.heading_triggered_chunks += stats.heading_triggered_chunks
        book_stats.oversized_sentences_split += stats.oversized_sentences_split
        book_stats.trailing_chunks_merged += stats.trailing_chunks_merged
        documents.append(
            {
                "source_book": doc.source_book,
                "ref": doc.ref,
                "lang": doc.lang,
                "text": doc.text,
                "metadata": doc.metadata,
                # Kept as list[str] for backward compatibility with
                # ingestion/upsert.py, which only ever needed chunk text.
                "chunks": [m.text for m in metas],
                # Additive: per-chunk provenance, not consumed by upsert.py today.
                "chunk_metadata": [
                    {
                        "chunk_index": m.chunk_index,
                        "total_chunks": m.total_chunks,
                        "word_count": m.word_count,
                        "is_heading_started": m.is_heading_started,
                    }
                    for m in metas
                ],
            }
        )
    return documents, book_stats


def main() -> None:
    for book_no in TAFSEER_BOOKS:
        documents, book_stats = build_chunks_for_book(book_no)
        total_chunks = sum(len(d["chunks"]) for d in documents)
        chunk_word_counts = [len(c.split()) for d in documents for c in d["chunks"]]

        print(f"book {book_no} ({TAFSEER_BOOKS[book_no]}):")
        print(f"  documents: {len(documents)}")
        print(f"  chunks: {total_chunks}")
        if chunk_word_counts:
            print(f"  avg words/chunk: {sum(chunk_word_counts) / len(chunk_word_counts):.0f}")
            print(f"  max words/chunk: {max(chunk_word_counts)}")
            print(f"  min words/chunk: {min(chunk_word_counts)}")
        print(f"  heading-triggered chunks: {book_stats.heading_triggered_chunks}")
        print(f"  oversized sentences split: {book_stats.oversized_sentences_split}")
        print(f"  undersized trailing chunks merged: {book_stats.trailing_chunks_merged}")

        out_path = RAW_DIR / f"chunks_{book_no}.json"
        out_path.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
