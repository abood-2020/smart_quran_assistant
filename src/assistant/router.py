from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from src.assistant.cache import get_cached_answer, set_cached_answer
from src.assistant.generator import NOT_FOUND_MESSAGE, generate_answer
from src.assistant.grounding import check_grounding, is_not_found_message
from src.assistant.guardrails import check_input
from src.assistant.retriever import is_confident_match, retrieve, retrieve_by_verse
from src.assistant.schemas import (
    AskRequest,
    AskResponse,
    Citation,
    DebugRetrievalRequest,
    DebugRetrievalResponse,
    DebugRetrievalResultItem,
)
from src.assistant.verse_resolver import resolve_verse
from src.config import get_settings
from src.db.session import get_db
from src.embedding.factory import get_embedding_client
from src.middleware.rate_limiter import enforce_rate_limit
from src.security.api_keys import require_api_key

router = APIRouter(prefix="/v1/assistant", tags=["assistant"])

TOP_K = 5


@router.post("/ask", response_model=AskResponse, dependencies=[Depends(enforce_rate_limit)])
async def ask(request: AskRequest, session: AsyncSession = Depends(get_db)) -> AskResponse:
    guard = check_input(request.question, request.lang)
    if not guard.allowed:
        raise HTTPException(status_code=422, detail={"code": "input_rejected", "message": guard.message})

    cached = await get_cached_answer(request.question, request.lang)
    if cached is not None:
        return cached

    # Explicit "tafsir of this verse" requests are routed by metadata (resolved
    # surah/ayah), not embedding similarity — a confidently-identified verse must
    # never fall back to unconstrained corpus-wide retrieval, since that's exactly
    # what let an unrelated Surah rank for a specific verse quote. Ambiguous
    # fragments (matching more than one verse) and questions that aren't explicit
    # verse quotes at all fall through to the general path unchanged.
    verse_match = await resolve_verse(session, request.question)
    if verse_match is not None and not verse_match.ambiguous:
        context_chunks = await retrieve_by_verse(session, verse_match.surah, verse_match.ayah, request.lang)
    elif verse_match is not None and verse_match.ambiguous:
        context_chunks = []
    else:
        context_chunks = await retrieve(session, query=request.question, lang=request.lang, top_k=TOP_K)
        if not is_confident_match(context_chunks, get_settings().rag_min_similarity_score):
            context_chunks = []  # no chunk is a confident enough match — treat as "not found", not a weak guess

    generated = await generate_answer(question=request.question, lang=request.lang, context_chunks=context_chunks)

    # Note: outOfScope stays False here — the question already passed the input
    # guardrail's scope check (that's what a 422 is for). Insufficient retrieved
    # evidence for an in-scope question is a different state, previously
    # mislabeled as "out of scope" — see AskResponse.status.
    if not context_chunks or is_not_found_message(generated.text, request.lang):
        return AskResponse(
            text=generated.text, citations=[], grounded=False, outOfScope=False, status="INSUFFICIENT_EVIDENCE"
        )

    if not check_grounding(generated.text, request.lang, generated.used_chunks):
        refusal = NOT_FOUND_MESSAGE.get(request.lang, NOT_FOUND_MESSAGE["ar"])
        return AskResponse(
            text=refusal, citations=[], grounded=False, outOfScope=False, status="INSUFFICIENT_EVIDENCE"
        )

    # Cite only the chunks the answer actually relies on — not every retrieved
    # candidate (item 11 of the post-retrieval investigation): a chunk that merely
    # ranked in the top-K but wasn't the source of the final answer text must not be
    # presented as if it supports that answer.
    citations = [
        Citation(
            book=chunk.source_book,
            surah=chunk.surah,
            startAyah=chunk.start_ayah,
            endAyah=chunk.end_ayah,
            lang=chunk.lang,
            snippet=chunk.chunk_text,
        )
        for chunk in generated.used_chunks
    ]
    response = AskResponse(
        text=generated.text, citations=citations, grounded=True, outOfScope=False, status="ANSWERED"
    )
    await set_cached_answer(request.question, request.lang, response)
    return response


@router.post(
    "/debug-retrieval", response_model=DebugRetrievalResponse, dependencies=[Depends(require_api_key)]
)
async def debug_retrieval(
    request: DebugRetrievalRequest, session: AsyncSession = Depends(get_db)
) -> DebugRetrievalResponse:
    """Development-only diagnostic endpoint — bypasses guardrails/cache/rate-limit
    on purpose so it always reflects raw retrieval behavior. Protected by
    src.security.api_keys.require_api_key (request-security hardening task,
    Part 26) — a no-op locally while API_AUTH_ENABLED=false (the default),
    but requires a valid API key once that's set to true for any non-local
    deployment. See docs/tafsir-security.md."""
    settings = get_settings()
    embedder = get_embedding_client()
    results = await retrieve(session, query=request.question, lang=request.lang, top_k=request.top_k)

    return DebugRetrievalResponse(
        retrieval_method="TF-IDF-weighted hashing-trick embedding (pgvector cosine) + IDF-weighted lexical rerank",
        embedding_model=type(embedder).__name__,
        vector_dimension=embedder.dimension,
        minimum_similarity=settings.rag_min_similarity_score,
        results=[
            DebugRetrievalResultItem(
                rank=rank,
                chunk_id=chunk.chunk_id,
                score=chunk.score,
                distance=chunk.distance,
                source_book=chunk.source_book,
                surah=chunk.surah,
                verse_start=chunk.start_ayah,
                verse_end=chunk.end_ayah,
                preview=chunk.chunk_text[:150],
            )
            for rank, chunk in enumerate(results, start=1)
        ],
    )
