"""Bulk-ingests the real, already-fetched Ibn Kathir tafsir corpus
(ingestion/raw/tafseer_{book_no}.json) into tafsir_chunks using the NEWER
hybrid semantic chunking pipeline (ingestion/semantic_chunker.py) — one
TafsirDocument per raw (surah, ayah-range) entry, one call to
ingest_tafsir_document per document (idempotent: safe to re-run, unchanged
chunks are skipped, stale ones from a prior run of the same source are
deleted).

Distinct from ingestion/build_chunks.py + ingestion/upsert.py, which populate
the OLDER rag_chunks/rag_documents tables behind /v1/assistant/ask (untouched
here) — and from ingestion/ingest_sample_tafsir.py, which only ingests a
small synthetic 2-paragraph example, not the real corpus.

Usage:
    python -m ingestion.ingest_tafsir_corpus --provider stub --surah 112
    python -m ingestion.ingest_tafsir_corpus --provider vertex --surah 112
    python -m ingestion.ingest_tafsir_corpus --provider vertex
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

from ingestion.sentence_chunker import TafsirDocument
from ingestion.surah_names import surah_name
from ingestion.tafsir_ingestion import ingest_tafsir_document
from src.config import get_settings
from src.db.session import async_session_factory
from src.db.tafsir_chunk_repository import TafsirChunkRepository
from src.embedding.base import EmbeddingClient
from src.embedding.stub import StubEmbeddingClient

RAW_DIR = Path(__file__).parent / "raw"
BOOK_ID = 49
BOOK_NAME = "تفسير ابن كثير"


def _build_provider(name: str) -> EmbeddingClient:
    if name == "stub":
        return StubEmbeddingClient(dimension=get_settings().embedding_dimensions)
    if name == "vertex":
        from src.embedding.vertex import VertexEmbeddingClient

        settings = get_settings()
        return VertexEmbeddingClient(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dimensions,
            project=settings.google_cloud_project or None,
            location=settings.google_cloud_location or None,
        )
    raise ValueError(f"unknown provider: {name!r}")


def _load_entries(book_no: int) -> list[dict]:
    raw_path = RAW_DIR / f"tafseer_{book_no}.json"
    if not raw_path.exists():
        raise FileNotFoundError(f"{raw_path} not found — run ingestion/fetch_tafseer.py first")
    return json.loads(raw_path.read_text(encoding="utf-8"))


def _entry_to_document(entry: dict) -> TafsirDocument:
    surah_number = int(entry["sora_no"])
    ayah_from = int(entry["ayat_from"])
    ayah_to = int(entry["ayat_to"])
    paragraphs = entry.get("detail_without_tashkeel") or []
    text = "\n\n".join(p.strip() for p in paragraphs if p.strip())
    return TafsirDocument(
        book_id=BOOK_ID, book_name=BOOK_NAME, surah_number=surah_number,
        surah_name=surah_name(surah_number), ayah_from=ayah_from, ayah_to=ayah_to, text=text,
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=["stub", "vertex"], default="stub")
    parser.add_argument("--book-no", type=int, default=BOOK_ID)
    parser.add_argument("--surah", type=int, default=None, help="only ingest this surah number (1-114)")
    parser.add_argument("--limit", type=int, default=None, help="only ingest the first N entries (after --surah filter)")
    parser.add_argument("--chunking-method", choices=["semantic", "size_based"], default="semantic")
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args()

    settings = get_settings()
    provider = _build_provider(args.provider)
    embedding_model = settings.embedding_model if args.provider == "vertex" else "stub"

    entries = _load_entries(args.book_no)
    if args.surah is not None:
        entries = [e for e in entries if int(e["sora_no"]) == args.surah]
    if args.limit is not None:
        entries = entries[: args.limit]

    if not entries:
        print("No matching entries — nothing to do.")
        return

    print(
        f"provider={args.provider} model={embedding_model} dimensions={settings.embedding_dimensions} "
        f"chunking_method={args.chunking_method} entries={len(entries)}\n"
    )

    repo = TafsirChunkRepository()
    total_inserted = total_updated = total_skipped = total_deleted = total_chunks = 0
    failures: list[tuple[int, int, int, str]] = []
    start = time.monotonic()

    async with async_session_factory() as session:
        for i, entry in enumerate(entries, start=1):
            document = _entry_to_document(entry)
            if not document.text.strip():
                continue  # a small number of raw entries have empty tafsir text -- nothing to chunk

            try:
                result = await ingest_tafsir_document(
                    session, document,
                    embedding_provider=provider, embedding_model=embedding_model,
                    embedding_dimensions=settings.embedding_dimensions, chunk_repository=repo,
                    chunking_method=args.chunking_method,
                )
            except Exception as exc:  # noqa: BLE001 — record and continue; one bad entry must not abort the whole run
                failures.append((document.surah_number, document.ayah_from, document.ayah_to, str(exc)))
                print(f"  [{i}/{len(entries)}] FAILED surah={document.surah_number} ayah={document.ayah_from}-{document.ayah_to}: {exc}")
                continue

            total_inserted += result.inserted
            total_updated += result.updated
            total_skipped += result.skipped_unchanged
            total_deleted += result.deleted_stale
            total_chunks += result.total_generated_chunks

            if i % args.progress_every == 0 or i == len(entries):
                elapsed = time.monotonic() - start
                print(
                    f"  [{i}/{len(entries)}] surah={document.surah_number} ayah={document.ayah_from}-{document.ayah_to} "
                    f"chunks_so_far={total_chunks} elapsed={elapsed:.0f}s"
                )

    elapsed = time.monotonic() - start
    print()
    print(f"done in {elapsed:.0f}s")
    print(f"documents processed: {len(entries) - len(failures)}/{len(entries)}")
    print(f"total_generated_chunks: {total_chunks}")
    print(f"inserted: {total_inserted}  updated: {total_updated}  skipped_unchanged: {total_skipped}  deleted_stale: {total_deleted}")
    if failures:
        print(f"\n{len(failures)} failures (first 20 shown):")
        for surah, ayah_from, ayah_to, err in failures[:20]:
            print(f"  surah={surah} ayah={ayah_from}-{ayah_to}: {err}")


if __name__ == "__main__":
    asyncio.run(main())
