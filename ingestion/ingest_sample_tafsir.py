"""Ingests one small Arabic Tafsir-like sample document into tafsir_chunks, for
local development/testing of the storage + retrieval layer.

Usage:
    python -m ingestion.ingest_sample_tafsir --provider stub
    python -m ingestion.ingest_sample_tafsir --provider vertex
"""

import argparse
import asyncio
import logging

from ingestion.sentence_chunker import TafsirDocument
from ingestion.tafsir_ingestion import ingest_tafsir_document
from src.config import get_settings
from src.db.session import async_session_factory
from src.embedding.base import EmbeddingClient
from src.embedding.stub import StubEmbeddingClient

SAMPLE_TEXT = """
الصلاة عمود الدين ومن أقامها فقد أقام الدين ومن هدمها فقد هدم الدين. الصلاة فرضت
على المسلمين خمس مرات في اليوم والليلة، وهي أول ما يحاسب عليه العبد يوم القيامة.
قال رسول الله صلى الله عليه وسلم إن أول ما يحاسب به العبد يوم القيامة صلاته فإن
صلحت صلح سائر عمله وإن فسدت فسد سائر عمله.

الزكاة ركن من أركان الإسلام الخمسة وهي حق معلوم في مال الأغنياء يعطى للفقراء
والمساكين. تجب الزكاة على من ملك النصاب وحال عليه الحول، وهي تطهر المال وتزكي
النفس من الشح والبخل. قال تعالى خذ من أموالهم صدقة تطهرهم وتزكيهم بها.
""".strip()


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


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["stub", "vertex"], default="stub")
    parser.add_argument("--chunking-method", choices=["semantic", "size_based"], default="semantic")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    settings = get_settings()
    provider = _build_provider(args.provider)

    document = TafsirDocument(
        book_id=49, book_name="تفسير ابن كثير", surah_number=2, surah_name="البقرة",
        ayah_from=43, ayah_to=43, text=SAMPLE_TEXT,
    )

    async with async_session_factory() as session:
        result = await ingest_tafsir_document(
            session, document,
            embedding_provider=provider,
            embedding_model=settings.embedding_model if args.provider == "vertex" else "stub",
            embedding_dimensions=settings.embedding_dimensions,
            chunking_method=args.chunking_method,
        )

    print(f"source_identifier: {result.source_identifier}")
    print(f"chunking_method: {args.chunking_method}")
    print(f"embedding: provider={result.embedding_provider} model={result.embedding_model} "
          f"dimensions={result.embedding_dimensions}")
    print(f"total_generated_chunks: {result.total_generated_chunks}")
    print(f"inserted: {result.inserted}")
    print(f"updated: {result.updated}")
    print(f"skipped_unchanged: {result.skipped_unchanged}")
    print(f"deleted_stale: {result.deleted_stale}")
    print("\nRun again with the same command to see skipped_unchanged == total_generated_chunks (idempotency).")


if __name__ == "__main__":
    asyncio.run(main())
