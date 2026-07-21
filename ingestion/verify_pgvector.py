"""Verifies the local PostgreSQL + pgvector setup is ready for tafsir_chunks:
connection, the vector extension, the table, and the embedding column's
dimension. Exits non-zero with a clear message on the first failed check.

Usage:
    python -m ingestion.verify_pgvector
"""

import asyncio
import sys

from sqlalchemy import text

from src.db.models import EMBEDDING_DIM
from src.db.session import async_session_factory


async def main() -> int:
    print("1. PostgreSQL connection...")
    try:
        async with async_session_factory() as session:
            await session.execute(text("SELECT 1"))
    except Exception as exc:
        print(f"   FAILED — cannot connect: {exc}")
        print("   Start the local database: docker compose up -d db")
        return 1
    print("   OK")

    async with async_session_factory() as session:
        print("2. pgvector extension...")
        row = (await session.execute(text("SELECT extname FROM pg_extension WHERE extname = 'vector'"))).first()
        if row is None:
            print("   FAILED — the 'vector' extension is not enabled on this database.")
            print("   Run: python -m alembic upgrade head")
            print("   (or manually: CREATE EXTENSION IF NOT EXISTS vector;)")
            return 1
        print("   OK")

        print("3. tafsir_chunks table...")
        row = (
            await session.execute(
                text("SELECT to_regclass('public.tafsir_chunks') IS NOT NULL AS exists")
            )
        ).first()
        if not row or not row[0]:
            print("   FAILED — the tafsir_chunks table does not exist.")
            print("   Run: python -m alembic upgrade head")
            return 1
        print("   OK")

        print("4. embedding column dimension...")
        row = (
            await session.execute(
                text(
                    "SELECT atttypmod FROM pg_attribute "
                    "WHERE attrelid = 'tafsir_chunks'::regclass AND attname = 'embedding'"
                )
            )
        ).first()
        actual_dim = row[0] if row else None
        if actual_dim != EMBEDDING_DIM:
            print(f"   FAILED — column dimension is {actual_dim}, expected {EMBEDDING_DIM} (src.db.models.EMBEDDING_DIM).")
            return 1
        print(f"   OK ({actual_dim})")

    print("\nAll checks passed — tafsir_chunks is ready.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
