"""Endpoints over tafsir_chunks: read-only semantic search, and grounded
question answering (src/tafsir_rag.py).

Deliberately NOT exposing an ingestion endpoint: this project has no admin-auth
convention yet, and unauthenticated public ingestion would let anyone write
arbitrary content into the database — use ingestion/ingest_sample_tafsir.py (a
local CLI script) instead. Both endpoints here remain unauthenticated by
default (see API_AUTH_ENABLED in docs/tafsir-security.md), matching the
existing precedent of /v1/assistant/debug-retrieval (development-only, not for
non-local deployment) — but both now go through the request-security lifecycle
(src/security/orchestration.py): client identity, rate limiting, and (for
/ask) daily usage quotas + prompt-injection screening.
"""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import get_settings
from src.db.session import get_db
from src.embedding.factory import get_embedding_client
from src.security.orchestration import enforce_request_security, enforce_search_rate_limit
from src.security.quota_service import QuotaService
from src.tafsir_generation_factory import get_tafsir_generation_provider
from src.tafsir_rag import RAGConfig, QuestionValidationError, answer_tafsir_question
from src.tafsir_reranker import get_tafsir_reranker
from src.tafsir_search import InvalidSearchRequestError, search_tafsir_chunks

router = APIRouter(prefix="/v1/tafsir", tags=["tafsir"])
EXCERPT_MAX_CHARS = 220


class TafsirSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(5, ge=1, le=50)
    book_ids: list[int] | None = None
    surah_number: int | None = Field(None, ge=1, le=114)
    ayah_from: int | None = Field(None, ge=1)
    ayah_to: int | None = Field(None, ge=1)
    min_similarity: float | None = Field(None, ge=-1.0, le=1.0)


class TafsirSearchResultItem(BaseModel):
    chunk_id: str
    book_id: int
    book_name: str
    surah_number: int
    surah_name: str
    ayah_from: int
    ayah_to: int
    text: str
    original_text: str
    token_count: int
    similarity: float
    distance: float


class TafsirSearchResponse(BaseModel):
    results: list[TafsirSearchResultItem]
    embedding_provider: str
    embedding_model: str


@router.post("/search", response_model=TafsirSearchResponse)
async def search(
    request: TafsirSearchRequest, http_request: Request, session: AsyncSession = Depends(get_db)
) -> TafsirSearchResponse:
    settings = get_settings()
    await enforce_search_rate_limit(http_request, settings=settings, route="/v1/tafsir/search")
    embedder = get_embedding_client()
    provider_name = getattr(embedder, "provider_name", type(embedder).__name__)

    min_similarity = (
        request.min_similarity if request.min_similarity is not None else settings.retrieval_min_similarity
    )

    try:
        results = await search_tafsir_chunks(
            session,
            request.query,
            embedding_provider=embedder,
            embedding_model=settings.embedding_model,
            embedding_dimensions=settings.embedding_dimensions,
            top_k=request.top_k,
            max_top_k=settings.retrieval_max_top_k,
            min_similarity=min_similarity,
            book_ids=request.book_ids,
            surah_number=request.surah_number,
            ayah_from=request.ayah_from,
            ayah_to=request.ayah_to,
        )
    except InvalidSearchRequestError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return TafsirSearchResponse(
        results=[TafsirSearchResultItem(**r.__dict__) for r in results],
        embedding_provider=provider_name,
        embedding_model=settings.embedding_model,
    )


# --- Grounded question answering --------------------------------------------------------


class TafsirQuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    language: Literal["ar", "en"] | None = None
    top_k: int = Field(8, ge=1, le=50)
    book_ids: list[int] | None = Field(None, max_length=20)
    surah_number: int | None = Field(None, ge=1, le=114)
    ayah_from: int | None = Field(None, ge=1)
    ayah_to: int | None = Field(None, ge=1)

    @field_validator("book_ids")
    @classmethod
    def _no_duplicate_book_ids(cls, value: list[int] | None) -> list[int] | None:
        if value is not None and len(value) != len(set(value)):
            raise ValueError("book_ids must not contain duplicates")
        return value

    @model_validator(mode="after")
    def _ayah_range_is_ordered(self) -> "TafsirQuestionRequest":
        if self.ayah_to is not None and self.ayah_from is None:
            raise ValueError("ayah_from is required when ayah_to is given")
        if self.ayah_from is not None and self.ayah_to is not None and self.ayah_to < self.ayah_from:
            raise ValueError("ayah_to must be >= ayah_from")
        return self

    @model_validator(mode="after")
    def _within_configurable_request_limits(self) -> "TafsirQuestionRequest":
        """REQUEST_MAX_BOOK_IDS / REQUEST_MAX_TOP_K (Part 5) — deliberately
        checked here via a dynamic settings lookup rather than a static
        Pydantic Field bound, since these must stay configurable at runtime
        (unlike the static book_ids max_length=20 / top_k le=50 bounds below,
        which are fixed structural ceilings, not the operator-tunable limits
        this task adds)."""
        settings = get_settings()
        if self.book_ids is not None and len(self.book_ids) > settings.request_max_book_ids:
            raise ValueError(f"book_ids must not exceed {settings.request_max_book_ids} entries")
        if self.top_k > settings.request_max_top_k:
            raise ValueError(f"top_k must not exceed {settings.request_max_top_k}")
        return self


class TafsirCitation(BaseModel):
    source_label: str
    chunk_id: str
    book_id: int
    book_name: str
    surah_number: int
    surah_name: str | None
    ayah_from: int
    ayah_to: int
    excerpt: str | None
    similarity: float


class TafsirAnswerResponse(BaseModel):
    answer: str
    citations: list[TafsirCitation]
    grounded: bool
    refused: bool
    refusal_reason: str | None
    language: str
    retrieval_count: int
    # generation_provider/model deliberately excluded — internal diagnostics, not
    # a public API contract field (matches the existing AskResponse design at
    # /v1/assistant/ask, which doesn't expose them either).


def _build_excerpt(text: str) -> str:
    stripped = " ".join(text.split())
    if len(stripped) <= EXCERPT_MAX_CHARS:
        return stripped
    truncated = stripped[:EXCERPT_MAX_CHARS]
    last_space = truncated.rfind(" ")
    if last_space > 0:
        truncated = truncated[:last_space]
    return truncated.rstrip(" ،,") + " …"


@router.post("/ask", response_model=TafsirAnswerResponse)
async def ask(
    request: TafsirQuestionRequest, http_request: Request, session: AsyncSession = Depends(get_db)
) -> TafsirAnswerResponse:
    settings = get_settings()
    quota_service = QuotaService()
    security_context = await enforce_request_security(
        http_request, request.question, settings=settings, session=session, route="/v1/tafsir/ask",
        quota_service=quota_service,
    )

    embedder = get_embedding_client()
    generation_provider = get_tafsir_generation_provider()
    reranker = get_tafsir_reranker() if settings.rerank_enabled else None
    # rag_min_dense_similarity is the hybrid-path dense floor; rag_min_similarity
    # remains the floor for the dense-only path (hybrid_retrieval_enabled=False)
    # — see the comment on rag_min_dense_similarity in src/config.py.
    min_similarity = settings.rag_min_dense_similarity if settings.hybrid_retrieval_enabled else settings.rag_min_similarity

    config = RAGConfig(
        retrieval_top_k=request.top_k,
        context_max_chunks=settings.rag_context_max_chunks,
        context_max_tokens=settings.rag_context_max_tokens,
        min_similarity=min_similarity,
        question_min_characters=settings.question_min_characters,
        question_max_characters=settings.question_max_characters,
        hybrid_retrieval_enabled=settings.hybrid_retrieval_enabled,
        dense_top_k=settings.hybrid_dense_top_k,
        lexical_top_k=settings.hybrid_lexical_top_k,
        fusion_method=settings.hybrid_fusion_method,
        rrf_k=settings.hybrid_rrf_k,
        rerank_enabled=settings.rerank_enabled,
        rerank_candidate_count=settings.rerank_candidate_count,
        rerank_top_n=settings.rerank_top_n,
        rerank_failure_mode=settings.rerank_failure_mode,
        min_rerank_score=settings.rag_min_rerank_score,
        require_rerank_match=settings.rag_require_rerank_match,
        context_enable_source_diversity=settings.context_enable_source_diversity,
        context_max_chunks_per_book=settings.context_max_chunks_per_book,
    )

    try:
        outcome = await answer_tafsir_question(
            session,
            # Use the (possibly sanitized) effective_question, never the raw
            # request.question -- see src/security/injection_policy.py.
            security_context.effective_question,
            embedding_provider=embedder,
            embedding_model=settings.embedding_model,
            embedding_dimensions=settings.embedding_dimensions,
            generation_provider=generation_provider,
            reranker=reranker,
            language=request.language,
            config=config,
            book_ids=request.book_ids,
            surah_number=request.surah_number,
            ayah_from=request.ayah_from,
            ayah_to=request.ayah_to,
            quota_service=quota_service,
            identity=security_context.identity,
            security_settings=settings,
        )
    except QuestionValidationError as exc:
        raise HTTPException(status_code=422, detail={"code": exc.reason, "message": str(exc)}) from exc
    except InvalidSearchRequestError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return TafsirAnswerResponse(
        answer=outcome.answer,
        citations=[
            TafsirCitation(
                source_label=c.label,
                chunk_id=c.chunk_id,
                book_id=c.book_id,
                book_name=c.book_name,
                surah_number=c.surah_number,
                surah_name=c.surah_name,
                ayah_from=c.ayah_from,
                ayah_to=c.ayah_to,
                excerpt=_build_excerpt(c.text),
                similarity=c.similarity,
            )
            for c in outcome.citations
        ],
        grounded=outcome.grounded,
        refused=outcome.refused,
        refusal_reason=outcome.refusal_reason,
        language=outcome.language,
        retrieval_count=outcome.retrieval_count,
    )
