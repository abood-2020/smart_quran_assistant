import asyncio
import json
from pathlib import Path

from sqlalchemy import delete

from ingestion.fetch_tafseer import TAFSEER_BOOKS
from src.db.models import RagChunk, RagDocument
from src.db.session import async_session_factory
from src.embedding.factory import get_embedding_client
from src.text_utils import normalize_arabic

RAW_DIR = Path(__file__).parent / "raw"
EMBED_BATCH_SIZE = 100
COMMIT_EVERY = 100


async def embed_in_batches(embedder, texts: list[str]) -> list[list[float]]:
    results: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        results.extend(await embedder.embed_texts(batch))
    return results


async def upsert_book(book_no: int) -> None:
    source_book = TAFSEER_BOOKS[book_no]
    chunks_path = RAW_DIR / f"chunks_{book_no}.json"
    documents_data = json.loads(chunks_path.read_text(encoding="utf-8"))

    embedder = get_embedding_client()

    async with async_session_factory() as session:
        await session.execute(delete(RagDocument).where(RagDocument.source_book == source_book))
        await session.commit()

        total_chunks = 0
        for i, doc_data in enumerate(documents_data, start=1):
            document = RagDocument(
                source_book=doc_data["source_book"],
                ref=doc_data["ref"],
                lang=doc_data["lang"],
                text=doc_data["text"],
                doc_metadata=doc_data["metadata"],
            )
            session.add(document)
            await session.flush()

            chunk_texts = doc_data["chunks"]
            embeddings = await embed_in_batches(embedder, chunk_texts)

            for chunk_text, embedding in zip(chunk_texts, embeddings):
                session.add(
                    RagChunk(
                        document_id=document.id,
                        chunk_text=chunk_text,
                        normalized_text=normalize_arabic(chunk_text),
                        embedding=embedding,
                    )
                )
                total_chunks += 1

            if i % COMMIT_EVERY == 0:
                await session.commit()
                print(f"  upserted {i}/{len(documents_data)} documents ({total_chunks} chunks so far)")

        await session.commit()
        print(f"Done: {len(documents_data)} documents, {total_chunks} chunks upserted for book {book_no}")


async def main() -> None:
    for book_no in TAFSEER_BOOKS:
        print(f"Upserting book {book_no} ({TAFSEER_BOOKS[book_no]})...")
        await upsert_book(book_no)


if __name__ == "__main__":
    asyncio.run(main())
