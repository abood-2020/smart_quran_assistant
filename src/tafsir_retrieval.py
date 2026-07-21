"""Hybrid retrieval architecture over tafsir_chunks: dense (pgvector) + lexical
(PostgreSQL full-text) retrieval, merged by Reciprocal Rank Fusion.

Reuses src/tafsir_search.py::search_tafsir_chunks (dense) and
src/db/tafsir_chunk_repository.py::search_lexical (lexical) rather than
duplicating retrieval SQL — this module only adds the RetrievalCandidate schema,
the two retriever adapters, fusion, lightweight query analysis, and diagnostics.
Reranking lives in src/tafsir_reranker.py; orchestration wiring (when hybrid
retrieval is used vs. plain dense-only search_tafsir_chunks) lives in
src/tafsir_rag.py.
"""

import dataclasses
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession

from src.db.tafsir_chunk_repository import TafsirChunkRepository
from src.embedding.base import EmbeddingClient
from src.tafsir_search import search_tafsir_chunks
from src.text_utils import extract_words, normalize_arabic_for_search

logger = logging.getLogger(__name__)


# --- Unified candidate schema ---------------------------------------------------------


@dataclass(frozen=True)
class RetrievalCandidate:
    chunk_id: str
    book_id: int
    book_name: str
    surah_number: int
    surah_name: str | None
    ayah_from: int
    ayah_to: int
    text: str
    original_text: str

    dense_rank: int | None = None
    dense_similarity: float | None = None
    lexical_rank: int | None = None
    lexical_score: float | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None

    # Which retriever(s) actually found this candidate -- "dense" and/or
    # "lexical" (both present means it was found by both channels; there is no
    # separate literal "both" value stored, that's just how the combination
    # reads in prose).
    retrieval_sources: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RetrievalRequest:
    query: str
    dense_top_k: int
    lexical_top_k: int
    book_ids: list[int] | None = None
    surah_number: int | None = None
    ayah_from: int | None = None
    ayah_to: int | None = None


# --- Dense retriever (reuses src/tafsir_search.py) --------------------------------------


class DenseRetriever:
    """Thin adapter around the existing search_tafsir_chunks() — the dense
    retriever is NOT rewritten, only wrapped to produce RetrievalCandidate
    instead of TafsirSearchResult. Embedding-configuration isolation (provider +
    model + dimensions) is enforced by search_tafsir_chunks itself, unchanged."""

    def __init__(
        self,
        embedding_provider: EmbeddingClient,
        embedding_model: str,
        embedding_dimensions: int,
        repository: TafsirChunkRepository | None = None,
    ):
        self._embedding_provider = embedding_provider
        self._embedding_model = embedding_model
        self._embedding_dimensions = embedding_dimensions
        self._repository = repository or TafsirChunkRepository()

    async def search(self, session: AsyncSession, request: RetrievalRequest) -> list[RetrievalCandidate]:
        results = await search_tafsir_chunks(
            session,
            request.query,
            embedding_provider=self._embedding_provider,
            embedding_model=self._embedding_model,
            embedding_dimensions=self._embedding_dimensions,
            repository=self._repository,
            top_k=request.dense_top_k,
            max_top_k=max(request.dense_top_k, 50),
            book_ids=request.book_ids,
            surah_number=request.surah_number,
            ayah_from=request.ayah_from,
            ayah_to=request.ayah_to,
        )
        return [
            RetrievalCandidate(
                chunk_id=r.chunk_id, book_id=r.book_id, book_name=r.book_name, surah_number=r.surah_number,
                surah_name=r.surah_name, ayah_from=r.ayah_from, ayah_to=r.ayah_to, text=r.text,
                original_text=r.original_text, dense_rank=i + 1, dense_similarity=r.similarity,
                retrieval_sources=("dense",),
            )
            for i, r in enumerate(results)
        ]


# --- Lexical retriever ----------------------------------------------------------------


class LexicalRetriever:
    """PostgreSQL full-text search over tafsir_chunks.search_vector
    (src/db/tafsir_chunk_repository.py::search_lexical). Scoped to the same
    embedding configuration as the dense retriever purely for hybrid-pipeline
    consistency (see search_lexical's docstring) -- lexical matching itself
    doesn't depend on embeddings."""

    def __init__(
        self,
        embedding_provider_name: str,
        embedding_model: str,
        embedding_dimensions: int,
        repository: TafsirChunkRepository | None = None,
    ):
        self._embedding_provider_name = embedding_provider_name
        self._embedding_model = embedding_model
        self._embedding_dimensions = embedding_dimensions
        self._repository = repository or TafsirChunkRepository()

    async def search(self, session: AsyncSession, request: RetrievalRequest) -> list[RetrievalCandidate]:
        normalized_query = normalize_arabic_for_search(request.query)
        if not normalized_query:
            return []

        rows = await self._repository.search_lexical(
            session,
            normalized_query,
            embedding_provider=self._embedding_provider_name,
            embedding_model=self._embedding_model,
            embedding_dimensions=self._embedding_dimensions,
            limit=request.lexical_top_k,
            book_ids=request.book_ids,
            surah_number=request.surah_number,
            ayah_from=request.ayah_from,
            ayah_to=request.ayah_to,
        )
        return [
            RetrievalCandidate(
                chunk_id=record.chunk_id, book_id=record.book_id, book_name=record.book_name,
                surah_number=record.surah_number, surah_name=record.surah_name, ayah_from=record.ayah_from,
                ayah_to=record.ayah_to, text=record.text, original_text=record.original_text,
                lexical_rank=i + 1, lexical_score=float(score), retrieval_sources=("lexical",),
            )
            for i, (record, score) in enumerate(rows)
            if score > 0  # plainto_tsquery can match with a zero cover-density rank in edge cases
        ]


# --- Candidate fusion (Reciprocal Rank Fusion) -------------------------------------------


def fuse_candidates(
    dense_candidates: Sequence[RetrievalCandidate],
    lexical_candidates: Sequence[RetrievalCandidate],
    *,
    method: str = "rrf",
    rrf_k: int = 60,
) -> list[RetrievalCandidate]:
    """Merges by chunk_id. Uses RANKS, not raw dense-similarity/lexical-score
    values, specifically because those two scores live on different, unrelated
    scales and are not directly comparable -- RRF's whole point is combining
    ranked lists without needing that normalization.

    RRF score = sum(1 / (rrf_k + rank)) across every channel a candidate appears
    in. A candidate found by only one retriever gets one term; found by both,
    two terms (summed) -- naturally rewarding agreement between channels without
    an arbitrary weighting formula.

    Deterministic tie-break: fusion_score descending, then chunk_id ascending
    (never relies on dict/set iteration order).
    """
    if method != "rrf":
        raise ValueError(f"unsupported fusion method: {method!r} (only 'rrf' is currently implemented)")
    if rrf_k <= 0:
        raise ValueError(f"rrf_k must be positive, got {rrf_k}")

    merged: dict[str, RetrievalCandidate] = {}
    for candidate in dense_candidates:
        merged[candidate.chunk_id] = candidate

    for candidate in lexical_candidates:
        existing = merged.get(candidate.chunk_id)
        if existing is None:
            merged[candidate.chunk_id] = candidate
        else:
            merged[candidate.chunk_id] = dataclasses.replace(
                existing,
                lexical_rank=candidate.lexical_rank,
                lexical_score=candidate.lexical_score,
                retrieval_sources=tuple(dict.fromkeys((*existing.retrieval_sources, "lexical"))),
            )

    scored: list[RetrievalCandidate] = []
    for candidate in merged.values():
        score = 0.0
        if candidate.dense_rank is not None:
            score += 1.0 / (rrf_k + candidate.dense_rank)
        if candidate.lexical_rank is not None:
            score += 1.0 / (rrf_k + candidate.lexical_rank)
        scored.append(dataclasses.replace(candidate, fusion_score=score))

    scored.sort(key=lambda c: (-c.fusion_score, c.chunk_id))
    return scored


class HybridRetriever:
    def __init__(self, dense: DenseRetriever, lexical: LexicalRetriever, fusion_method: str = "rrf", rrf_k: int = 60):
        self._dense = dense
        self._lexical = lexical
        self._fusion_method = fusion_method
        self._rrf_k = rrf_k

    async def search(self, session: AsyncSession, request: RetrievalRequest) -> list[RetrievalCandidate]:
        dense_candidates = await self._dense.search(session, request)
        lexical_candidates = await self._lexical.search(session, request)
        return fuse_candidates(dense_candidates, lexical_candidates, method=self._fusion_method, rrf_k=self._rrf_k)


# --- Lightweight deterministic query analysis (Part 18) -----------------------------------

_AYAH_REFERENCE_RE = re.compile(r"\b(\d{1,3}):(\d{1,3})\b")  # e.g. "2:255"
_AYAH_WORD_RE = re.compile(r"(?:آية|ايه|الآية)\s*(\d{1,3})\b")  # e.g. "آية 255"

# Stopwords excluded from extracted_keywords, in normalize_arabic()'d form (e.g.
# "معني" not "معنى", "متي" not "متى" -- extract_words() returns already-normalized
# tokens, so an unnormalized entry here would silently never match). Reuses the
# same validated set as src/assistant/retriever.py's QUESTION_STOPWORDS,
# duplicated here (not imported) since that module belongs to the other,
# untouched retrieval pipeline and this module must not depend on it.
_QUESTION_STOPWORDS = {
    "ما", "ماذا", "من", "هل", "كيف", "لماذا", "متي", "اين", "اي", "كم",
    "هو", "هي", "هم", "انت", "انا", "نحن", "معني", "في", "علي", "الي",
}


@dataclass(frozen=True)
class RetrievalQueryAnalysis:
    normalized_query: str
    language: str
    detected_surah_number: int | None
    detected_ayah_number: int | None
    explicit_book_ids: list[int]
    extracted_keywords: list[str]


def analyze_query(query: str, *, language: str, book_ids: Sequence[int] | None = None) -> RetrievalQueryAnalysis:
    """Deterministic only -- no LLM, no query rewriting, no autonomous agent.
    detected_surah_number is NOT implemented (no reliable, already-existing
    surah-name lookup table to reuse without inventing possibly-wrong mappings)
    -- always None, documented as future work (see docs/tafsir-hybrid-retrieval.md).
    detected_ayah_number only catches explicit numeric references ("2:255",
    "آية 255"), not verse text matching (that's src/assistant/verse_resolver.py's
    job, for the other pipeline). These detections are informational only --
    orchestration never lets them override an explicit user-supplied filter."""
    normalized = normalize_arabic_for_search(query)

    detected_ayah_number = None
    ref_match = _AYAH_REFERENCE_RE.search(query)
    if ref_match:
        detected_ayah_number = int(ref_match.group(2))
    else:
        word_match = _AYAH_WORD_RE.search(normalized)
        if word_match:
            detected_ayah_number = int(word_match.group(1))

    keywords = [w for w in extract_words(query) if w not in _QUESTION_STOPWORDS and len(w) > 1]

    return RetrievalQueryAnalysis(
        normalized_query=normalized,
        language=language,
        detected_surah_number=None,
        detected_ayah_number=detected_ayah_number,
        explicit_book_ids=list(book_ids) if book_ids else [],
        extracted_keywords=keywords,
    )


# --- Retrieval diagnostics (Part 21) -------------------------------------------------------


@dataclass
class RetrievalDiagnostics:
    dense_candidate_count: int = 0
    lexical_candidate_count: int = 0
    fused_candidate_count: int = 0
    reranked_candidate_count: int = 0
    selected_context_count: int = 0

    dense_top_similarity: float | None = None
    lexical_top_score: float | None = None
    top_fusion_score: float | None = None
    top_rerank_score: float | None = None

    reranker_used: bool = False
    reranker_fallback_used: bool = False
    refusal_reason: str | None = None
