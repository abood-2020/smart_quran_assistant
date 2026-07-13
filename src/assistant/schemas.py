from typing import Literal

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    chunk_id: str
    chunk_text: str
    source_book: str
    ref: str
    lang: str
    surah: int
    start_ayah: int
    end_ayah: int
    distance: float  # raw cosine distance from pgvector — lower is better
    lexical_overlap: float  # IDF-weighted fraction of query vocabulary literally present — 0..1
    phrase_overlap: float  # fraction of query bigrams/trigrams literally adjacent in the chunk — 0..1
    score: float  # final rerank score (similarity + lexical + phrase boost) — higher is better


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    lang: Literal["ar", "en"] = "ar"


class Citation(BaseModel):
    book: str
    surah: int
    startAyah: int
    endAyah: int
    lang: str
    snippet: str


ResponseStatus = Literal["ANSWERED", "INSUFFICIENT_EVIDENCE", "OUT_OF_SCOPE"]


class AskResponse(BaseModel):
    text: str
    citations: list[Citation]
    grounded: bool
    outOfScope: bool
    # Additive, more granular status alongside the original grounded/outOfScope
    # booleans (kept for API-contract compatibility). Distinguishes a question that
    # is genuinely out of scope (rejected earlier, at the input guardrail, as a 422)
    # from one that passed scope-checking but simply lacks strong enough retrieved
    # evidence to answer confidently — these were previously conflated under
    # outOfScope=true, which is misleading: the question was never out of scope.
    status: ResponseStatus


class DebugRetrievalRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    lang: Literal["ar", "en"] = "ar"
    top_k: int = Field(10, ge=1, le=100)


class DebugRetrievalResultItem(BaseModel):
    rank: int
    chunk_id: str
    score: float
    distance: float
    source_book: str
    surah: int
    verse_start: int
    verse_end: int
    preview: str


class DebugRetrievalResponse(BaseModel):
    retrieval_method: str
    embedding_model: str
    vector_dimension: int
    minimum_similarity: float
    results: list[DebugRetrievalResultItem]
