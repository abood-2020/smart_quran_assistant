"""Local retrieval-quality evaluation for the hybrid Tafsir pipeline.

Ingests the small SYNTHETIC evaluation corpus (ingestion/eval_dataset.py -- see
that module's docstring, this is NOT real sourced tafsir text) and compares
dense-only, lexical-only, hybrid (RRF), and hybrid+reranked retrieval on
Recall@K, Precision@K, MRR, and Hit Rate@K.

This is a small (10 topics / 14 queries), fully local, stub-embedding-by-default
dataset meant to sanity-check retrieval behavior during development -- it is
NOT a statistically significant benchmark, and results will shift if the eval
corpus, chunking config, or IDF stats change. Treat the numbers as directional.

Usage:
    python -m ingestion.evaluate_retrieval --provider stub
    python -m ingestion.evaluate_retrieval --provider stub --rerank-provider stub --top-k 5
    python -m ingestion.evaluate_retrieval --provider stub --skip-ingest   # corpus already loaded
"""

import argparse
import asyncio
import statistics
from dataclasses import dataclass

from ingestion.eval_dataset import EVAL_TOPICS
from ingestion.sentence_chunker import ChunkingConfig, chunk_tafsir_document
from ingestion.tafsir_ingestion import ingest_tafsir_document
from src.config import get_settings
from src.db.session import async_session_factory
from src.db.tafsir_chunk_repository import TafsirChunkRepository
from src.embedding.base import EmbeddingClient
from src.embedding.stub import StubEmbeddingClient
from src.retrieval_metrics import hit_rate_at_k, precision_at_k, reciprocal_rank, recall_at_k
from src.tafsir_reranker import Reranker, StubReranker, apply_reranking
from src.tafsir_retrieval import DenseRetriever, HybridRetriever, LexicalRetriever, RetrievalRequest

MODES = ("dense", "lexical", "hybrid", "hybrid-reranked")


def _build_embedding_provider(name: str) -> EmbeddingClient:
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


@dataclass(frozen=True)
class EvalQuery:
    topic_key: str
    query: str
    relevant_chunk_ids: frozenset[str]


def _build_eval_queries() -> list[EvalQuery]:
    """Derives each topic's ground-truth chunk_id(s) by actually running the
    same baseline chunker + config that ingestion uses, instead of hardcoding
    IDs -- stays correct even if chunking behavior changes."""
    queries: list[EvalQuery] = []
    for topic in EVAL_TOPICS:
        chunks = chunk_tafsir_document(topic.document, ChunkingConfig())
        relevant_ids = frozenset(c.chunk_id for c in chunks)
        for query_text in topic.queries:
            queries.append(EvalQuery(topic_key=topic.key, query=query_text, relevant_chunk_ids=relevant_ids))
    return queries


async def _ingest_corpus(session, provider, embedding_model, dimensions, repository) -> None:
    for topic in EVAL_TOPICS:
        await ingest_tafsir_document(
            session, topic.document,
            embedding_provider=provider, embedding_model=embedding_model, embedding_dimensions=dimensions,
            chunk_repository=repository, chunking_method="size_based",
        )


async def _retrieve_ranked_ids(
    mode: str, session, query: str, *, dense_retriever, lexical_retriever, hybrid_retriever, reranker,
    top_k: int, rerank_candidate_count: int,
) -> list[str]:
    request = RetrievalRequest(query=query, dense_top_k=max(top_k, 20), lexical_top_k=max(top_k, 20))
    if mode == "dense":
        candidates = await dense_retriever.search(session, request)
    elif mode == "lexical":
        candidates = await lexical_retriever.search(session, request)
    elif mode == "hybrid":
        candidates = await hybrid_retriever.search(session, request)
    elif mode == "hybrid-reranked":
        fused = await hybrid_retriever.search(session, request)
        candidates, _reranker_used, _fallback_used = await apply_reranking(
            query, fused, reranker=reranker, candidate_count=rerank_candidate_count,
            top_n=top_k, failure_mode="fallback",
        )
    else:
        raise ValueError(f"unknown mode: {mode!r}")
    return [c.chunk_id for c in candidates[:top_k]]


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=["stub", "vertex"], default="stub", help="embedding provider")
    parser.add_argument("--rerank-provider", choices=["stub", "vertex"], default="stub")
    parser.add_argument("--top-k", type=int, default=5, help="K used for Recall@K/Precision@K/HitRate@K")
    parser.add_argument("--rerank-candidate-count", type=int, default=10)
    parser.add_argument("--skip-ingest", action="store_true", help="assume the eval corpus is already ingested")
    args = parser.parse_args()

    settings = get_settings()
    embedding_provider = _build_embedding_provider(args.provider)
    embedding_model = settings.embedding_model if args.provider == "vertex" else "stub"
    embedding_provider_name = getattr(embedding_provider, "provider_name", type(embedding_provider).__name__)
    repository = TafsirChunkRepository()

    eval_queries = _build_eval_queries()
    per_mode_metrics = {mode: {"recall": [], "precision": [], "rr": [], "hit": []} for mode in MODES}

    async with async_session_factory() as session:
        if not args.skip_ingest:
            await _ingest_corpus(session, embedding_provider, embedding_model, settings.embedding_dimensions, repository)

        dense_retriever = DenseRetriever(embedding_provider, embedding_model, settings.embedding_dimensions, repository)
        lexical_retriever = LexicalRetriever(embedding_provider_name, embedding_model, settings.embedding_dimensions, repository)
        hybrid_retriever = HybridRetriever(dense_retriever, lexical_retriever, fusion_method="rrf", rrf_k=settings.hybrid_rrf_k)
        reranker = _build_reranker(args.rerank_provider)

        print(f"Evaluation corpus: {len(EVAL_TOPICS)} topics, {len(eval_queries)} queries")
        print(
            f"embedding_provider={args.provider} model={embedding_model} "
            f"rerank_provider={args.rerank_provider} top_k={args.top_k}\n"
        )

        for eq in eval_queries:
            print(f"query: {eq.query!r} (topic={eq.topic_key}, relevant={sorted(eq.relevant_chunk_ids)})")
            for mode in MODES:
                retrieved = await _retrieve_ranked_ids(
                    mode, session, eq.query,
                    dense_retriever=dense_retriever, lexical_retriever=lexical_retriever,
                    hybrid_retriever=hybrid_retriever, reranker=reranker,
                    top_k=args.top_k, rerank_candidate_count=args.rerank_candidate_count,
                )
                recall = recall_at_k(retrieved, eq.relevant_chunk_ids, args.top_k)
                precision = precision_at_k(retrieved, eq.relevant_chunk_ids, args.top_k)
                rr = reciprocal_rank(retrieved, eq.relevant_chunk_ids)
                hit = hit_rate_at_k(retrieved, eq.relevant_chunk_ids, args.top_k)

                per_mode_metrics[mode]["recall"].append(recall if recall is not None else 0.0)
                per_mode_metrics[mode]["precision"].append(precision)
                per_mode_metrics[mode]["rr"].append(rr)
                per_mode_metrics[mode]["hit"].append(hit)

                print(
                    f"    {mode:16s} recall@{args.top_k}={recall:.2f} precision@{args.top_k}={precision:.2f} "
                    f"rr={rr:.2f} hit@{args.top_k}={hit:.2f} retrieved={retrieved}"
                )
            print()

    print("=== Summary (averaged across all queries) ===")
    print(f"{'mode':16s} {'Recall@K':>10s} {'Precision@K':>12s} {'MRR':>8s} {'HitRate@K':>10s}")
    for mode in MODES:
        m = per_mode_metrics[mode]
        print(
            f"{mode:16s} {statistics.mean(m['recall']):>10.3f} {statistics.mean(m['precision']):>12.3f} "
            f"{statistics.mean(m['rr']):>8.3f} {statistics.mean(m['hit']):>10.3f}"
        )


if __name__ == "__main__":
    asyncio.run(main())
