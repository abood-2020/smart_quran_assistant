"""Local demonstration of the grounded Tafsir RAG pipeline (src/tafsir_rag.py).

Usage:
    python -m ingestion.ask_tafsir "ما فضل آية الكرسي؟" --generation-provider stub
    python -m ingestion.ask_tafsir "ما فضل آية الكرسي؟" --generation-provider vertex

Embedding stays on the configured EMBEDDING_PROVIDER (default: stub, no
credentials needed) — only --generation-provider is overridden here, so you can
mix a free local embedding search with a real Vertex AI generation call, or vice
versa, without editing .env.
"""

import argparse
import asyncio

from src.config import get_settings
from src.db.session import async_session_factory
from src.embedding.base import EmbeddingClient
from src.embedding.stub import StubEmbeddingClient
from src.tafsir_generation import GenerationProvider
from src.tafsir_generation_stub import StubGenerationProvider
from src.tafsir_rag import QuestionValidationError, RAGConfig, answer_tafsir_question
from src.tafsir_search import InvalidSearchRequestError


def _build_embedding_provider(name: str) -> EmbeddingClient:
    if name == "stub":
        return StubEmbeddingClient(dimension=get_settings().embedding_dimensions)
    if name == "vertex":
        from src.embedding.vertex import VertexEmbeddingClient

        settings = get_settings()
        return VertexEmbeddingClient(
            model_name=settings.embedding_model, dimension=settings.embedding_dimensions,
            project=settings.google_cloud_project or None, location=settings.google_cloud_location or None,
        )
    raise ValueError(f"unknown embedding provider: {name!r}")


def _build_generation_provider(name: str) -> GenerationProvider:
    if name == "stub":
        return StubGenerationProvider()
    if name == "vertex":
        from src.tafsir_generation_vertex import VertexGenerationProvider

        settings = get_settings()
        return VertexGenerationProvider(
            model_name=settings.tafsir_generation_model,
            temperature=settings.tafsir_generation_temperature,
            max_output_tokens=settings.tafsir_generation_max_output_tokens,
            timeout_seconds=settings.tafsir_generation_timeout_seconds,
            project=settings.google_cloud_project or None, location=settings.google_cloud_location or None,
        )
    raise ValueError(f"unknown generation provider: {name!r}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--embedding-provider", choices=["stub", "vertex"], default=None)
    parser.add_argument("--generation-provider", choices=["stub", "vertex"], default="stub")
    parser.add_argument("--language", choices=["ar", "en"], default=None)
    parser.add_argument("--book-id", type=int, action="append", dest="book_ids", default=None)
    parser.add_argument("--surah", type=int, default=None)
    args = parser.parse_args()

    settings = get_settings()
    embedding_provider_name = args.embedding_provider or settings.embedding_provider
    embedder = _build_embedding_provider(embedding_provider_name)
    generator = _build_generation_provider(args.generation_provider)

    config = RAGConfig(
        retrieval_top_k=settings.rag_retrieval_top_k,
        context_max_chunks=settings.rag_context_max_chunks,
        context_max_tokens=settings.rag_context_max_tokens,
        min_similarity=settings.rag_min_similarity,
        question_min_characters=settings.question_min_characters,
        question_max_characters=settings.question_max_characters,
    )

    print(f"Question: {args.question}")
    print(f"Embedding provider: {embedding_provider_name} | Generation provider: {args.generation_provider}\n")

    async with async_session_factory() as session:
        try:
            outcome = await answer_tafsir_question(
                session, args.question,
                embedding_provider=embedder, embedding_model=settings.embedding_model,
                embedding_dimensions=settings.embedding_dimensions, generation_provider=generator,
                language=args.language, config=config, book_ids=args.book_ids, surah_number=args.surah,
            )
        except (QuestionValidationError, InvalidSearchRequestError) as exc:
            print(f"Invalid request: {exc}")
            return

    print(f"retrieval_count: {outcome.retrieval_count}")
    print(f"selected_source_count: {len(outcome.citations) if outcome.grounded else 0}")
    print(f"grounded: {outcome.grounded} | refused: {outcome.refused} | refusal_reason: {outcome.refusal_reason}")
    print(f"language: {outcome.language}\n")
    print(f"Answer:\n{outcome.answer}\n")

    if outcome.citations:
        print("Citations:")
        for c in outcome.citations:
            print(f"  [{c.label}] similarity={c.similarity:.4f} {c.book_name} — surah {c.surah_number} ayah {c.ayah_from}-{c.ayah_to}")
            print(f"       chunk_id={c.chunk_id}")


if __name__ == "__main__":
    asyncio.run(main())
