import json
from pathlib import Path

from ingestion.fetch_tafseer import TAFSEER_BOOKS
from src.embedding.idf import build_idf_stats, save_idf_stats

RAW_DIR = Path(__file__).parent / "raw"


def main() -> None:
    all_chunk_texts: list[str] = []
    for book_no in TAFSEER_BOOKS:
        documents = json.loads((RAW_DIR / f"chunks_{book_no}.json").read_text(encoding="utf-8"))
        for document in documents:
            all_chunk_texts.extend(document["chunks"])

    stats = build_idf_stats(all_chunk_texts)
    save_idf_stats(stats)
    print(f"Built IDF table from {len(all_chunk_texts)} chunks — {len(stats['idf'])} unique terms")


if __name__ == "__main__":
    main()
