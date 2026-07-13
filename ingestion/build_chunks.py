import json
from pathlib import Path

from ingestion.chunker import chunk_paragraphs, parse_entry
from ingestion.fetch_tafseer import TAFSEER_BOOKS

RAW_DIR = Path(__file__).parent / "raw"


def build_chunks_for_book(book_no: int) -> list[dict]:
    source_book = TAFSEER_BOOKS[book_no]
    raw_path = RAW_DIR / f"tafseer_{book_no}.json"
    entries = json.loads(raw_path.read_text(encoding="utf-8"))

    documents = []
    for entry in entries:
        doc = parse_entry(entry, source_book=source_book)
        chunks = chunk_paragraphs(doc.paragraphs)
        documents.append(
            {
                "source_book": doc.source_book,
                "ref": doc.ref,
                "lang": doc.lang,
                "text": doc.text,
                "metadata": doc.metadata,
                "chunks": chunks,
            }
        )
    return documents


def main() -> None:
    for book_no in TAFSEER_BOOKS:
        documents = build_chunks_for_book(book_no)
        total_chunks = sum(len(d["chunks"]) for d in documents)
        chunk_word_counts = [len(c.split()) for d in documents for c in d["chunks"]]

        print(f"book {book_no} ({TAFSEER_BOOKS[book_no]}):")
        print(f"  documents: {len(documents)}")
        print(f"  chunks: {total_chunks}")
        if chunk_word_counts:
            print(f"  avg words/chunk: {sum(chunk_word_counts) / len(chunk_word_counts):.0f}")
            print(f"  max words/chunk: {max(chunk_word_counts)}")
            print(f"  min words/chunk: {min(chunk_word_counts)}")

        out_path = RAW_DIR / f"chunks_{book_no}.json"
        out_path.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
