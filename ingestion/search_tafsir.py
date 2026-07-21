"""Search over tafsir_chunks from the command line: dense (pgvector), lexical
(PostgreSQL full-text), hybrid (RRF fusion of both), or hybrid+reranked.

Usage:
    python -m ingestion.search_tafsir "ما فضل آية الكرسي؟" --mode dense
    python -m ingestion.search_tafsir "ما فضل آية الكرسي؟" --mode lexical
    python -m ingestion.search_tafsir "ما فضل آية الكرسي؟" --mode hybrid
    python -m ingestion.search_tafsir "ما فضل آية الكرسي؟" --mode hybrid-reranked --rerank-provider stub
"""

import argparse
import asyncio

from src.config import get_settings
from src.db.session import async_session_factory
from src.db.tafsir_chunk_repository import TafsirChunkRepository
from src.embedding.base import EmbeddingClient
from src.embedding.stub import StubEmbeddingClient
from src.tafsir_reranker import Reranker, StubReranker, apply_reranking
from src.tafsir_retrieval import (
    DenseRetriever,
    HybridRetriever,
    LexicalRetriever,
    RetrievalCandidate,
    RetrievalRequest,
)
from src.tafsir_search import InvalidSearchRequestError, search_tafsir_chunks

EXCERPT_MAX_CHARS = 160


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


def _build_reranker(name: str) -> Reranker:
    if name == "stub":
        return StubReranker()
    if name == "vertex":
        from src.tafsir_reranker import VertexReranker

        settings = get_settings()
        return VertexReranker(
            model_name=settings.rerank_model or "gemini-2.5-flash",
            timeout_seconds=settings.rerank_timeout_seconds,
            project=settings.google_cloud_project or None,
            location=settings.google_cloud_location or None,
        )
    raise ValueError(f"unknown rerank provider: {name!r}")


def _excerpt(text: str) -> str:
    stripped = " ".join(text.split())
    if len(stripped) <= EXCERPT_MAX_CHARS:
        return stripped
    truncated = stripped[:EXCERPT_MAX_CHARS]
    last_space = truncated.rfind(" ")
    if last_space > 0:
        truncated = truncated[:last_space]
    return truncated.rstrip(" ،,") + " …"


def _print_candidates(candidates: list[RetrievalCandidate]) -> None:
    if not candidates:
        print("No results.")
        return
    for rank, c in enumerate(candidates, start=1):
        sources = "+".join(c.retrieval_sources) if c.retrieval_sources else "-"
        score_parts = []
        if c.dense_similarity is not None:
            score_parts.append(f"dense={c.dense_similarity:.4f}")
        if c.lexical_score is not None:
            score_parts.append(f"lexical={c.lexical_score:.4f}")
        if c.fusion_score is not None:
            score_parts.append(f"fusion={c.fusion_score:.4f}")
        if c.rerank_score is not None:
            score_parts.append(f"rerank={c.rerank_score:.4f}")
        print(f"#{rank} source={sources} {' '.join(score_parts)}")
        print(f"    {c.book_name} — surah {c.surah_number} ayah {c.ayah_from}-{c.ayah_to} (chunk_id={c.chunk_id})")
        print(f"    {_excerpt(c.text)}")
        print()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query")
    parser.add_argument("--provider", choices=["stub", "vertex"], default="stub", help="embedding provider")
    parser.add_argument("--mode", choices=["dense", "lexical", "hybrid", "hybrid-reranked"], default="dense")
    parser.add_argument("--top-k", type=int, default=5, help="final number of results to display")
    parser.add_argument("--min-similarity", type=float, default=None, help="dense mode only")
    parser.add_argument("--book-id", type=int, action="append", dest="book_ids", default=None)
    parser.add_argument("--surah", type=int, default=None)
    parser.add_argument("--ayah-from", type=int, default=None)
    parser.add_argument("--ayah-to", type=int, default=None)
    parser.add_argument("--dense-top-k", type=int, default=None, help="hybrid modes: dense candidates before fusion")
    parser.add_argument("--lexical-top-k", type=int, default=None, help="hybrid modes: lexical candidates before fusion")
    parser.add_argument("--rrf-k", type=int, default=None, help="hybrid modes: RRF rank constant")
    parser.add_argument("--rerank-provider", choices=["stub", "vertex"], default=None)
    parser.add_argument("--rerank-candidate-count", type=int, default=None, help="hybrid-reranked: candidates fed to the reranker")
    parser.add_argument("--rerank-failure-mode", choices=["fallback", "fail"], default=None)
    args = parser.parse_args()

    settings = get_settings()
    embedding_provider = _build_provider(args.provider)
    embedding_model = settings.embedding_model if args.provider == "vertex" else "stub"
    embedding_provider_name = getattr(embedding_provider, "provider_name", type(embedding_provider).__name__)

    dense_top_k = args.dense_top_k or settings.hybrid_dense_top_k
    lexical_top_k = args.lexical_top_k or settings.hybrid_lexical_top_k
    rrf_k = args.rrf_k or settings.hybrid_rrf_k
    rerank_provider = args.rerank_provider or settings.rerank_provider
    rerank_candidate_count = args.rerank_candidate_count or settings.rerank_candidate_count
    rerank_failure_mode = args.rerank_failure_mode or settings.rerank_failure_mode

    repository = TafsirChunkRepository()

    print(f"query={args.query!r} provider={args.provider} model={embedding_model} mode={args.mode}\n")

    async with async_session_factory() as session:
        try:
            if args.mode == "dense":
                results = await search_tafsir_chunks(
                    session, args.query,
                    embedding_provider=embedding_provider,
                    embedding_model=embedding_model,
                    embedding_dimensions=settings.embedding_dimensions,
                    repository=repository,
                    top_k=args.top_k,
                    max_top_k=settings.retrieval_max_top_k,
                    min_similarity=args.min_similarity if args.min_similarity is not None else settings.retrieval_min_similarity,
                    book_ids=args.book_ids,
                    surah_number=args.surah,
                    ayah_from=args.ayah_from,
                    ayah_to=args.ayah_to,
                )
                if not results:
                    print("No results.")
                    return
                for rank, r in enumerate(results, start=1):
                    print(f"#{rank} similarity={r.similarity:.4f} distance={r.distance:.4f}")
                    print(f"    {r.book_name} — surah {r.surah_number} ayah {r.ayah_from}-{r.ayah_to} (chunk_id={r.chunk_id})")
                    print(f"    {_excerpt(r.text)}")
                    print()
                return

            request = RetrievalRequest(
                query=args.query, dense_top_k=dense_top_k, lexical_top_k=lexical_top_k,
                book_ids=args.book_ids, surah_number=args.surah, ayah_from=args.ayah_from, ayah_to=args.ayah_to,
            )

            if args.mode == "lexical":
                lexical_retriever = LexicalRetriever(embedding_provider_name, embedding_model, settings.embedding_dimensions, repository)
                candidates = await lexical_retriever.search(session, request)
                _print_candidates(candidates[: args.top_k])
                return

            dense_retriever = DenseRetriever(embedding_provider, embedding_model, settings.embedding_dimensions, repository)
            lexical_retriever = LexicalRetriever(embedding_provider_name, embedding_model, settings.embedding_dimensions, repository)
            hybrid_retriever = HybridRetriever(dense_retriever, lexical_retriever, fusion_method="rrf", rrf_k=rrf_k)
            candidates = await hybrid_retriever.search(session, request)

            if args.mode == "hybrid":
                _print_candidates(candidates[: args.top_k])
                return

            # hybrid-reranked
            reranker = _build_reranker(rerank_provider)
            reranked, reranker_used, fallback_used = await apply_reranking(
                args.query, candidates, reranker=reranker,
                candidate_count=rerank_candidate_count, top_n=args.top_k, failure_mode=rerank_failure_mode,
            )
            print(f"reranker_provider={rerank_provider} reranker_used={reranker_used} fallback_used={fallback_used}\n")
            _print_candidates(reranked)
        except InvalidSearchRequestError as exc:
            print(f"Invalid request: {exc}")
            return


if __name__ == "__main__":
    asyncio.run(main())
