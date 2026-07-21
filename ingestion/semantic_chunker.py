"""Semantic (embedding-similarity-based) chunking, extending the baseline
sentence-first pipeline in ingestion/sentence_chunker.py.

Reused from ingestion/sentence_chunker.py: TafsirDocument, TafsirChunk,
clean_arabic_text, split_arabic_sentences, merge_short_sentences, count_tokens,
add_sentence_overlap. The baseline pipeline (chunk_tafsir_document) is untouched —
this module only adds a parallel, embedding-aware path.

Reused from src/embedding/: EmbeddingClient (the project's existing embedding
provider abstraction — StubEmbeddingClient / VertexEmbeddingClient / whatever
get_embedding_client() returns), rather than introducing a second, parallel
Protocol. EmbeddingClient.embed_texts() already accepts a batch of texts and an
optional task_type, which is exactly the shape this module needs.

Scope: sentence embeddings, adjacent-sentence similarity, semantic boundary
detection, and hybrid semantic+size chunk construction. No database, no vector
storage, no retrieval — those are explicitly out of scope here.
"""

import hashlib
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from ingestion.sentence_chunker import (
    TafsirChunk,
    TafsirDocument,
    add_sentence_overlap,
    clean_arabic_text,
    count_tokens,
    merge_short_sentences,
    split_arabic_sentences,
)
from src.embedding.base import EmbeddingClient

logger = logging.getLogger(__name__)


# --- Sentence embedding records ---------------------------------------------------


@dataclass(frozen=True)
class EmbeddedSentence:
    index: int
    text: str
    token_count: int
    embedding: tuple[float, ...]


# --- Cosine similarity -------------------------------------------------------------


def cosine_similarity(vector_a: Sequence[float], vector_b: Sequence[float]) -> float:
    """Standard cosine similarity, stdlib-only (no ML framework needed for this).
    Raises rather than silently returning NaN/0.0 for degenerate inputs — a
    zero-magnitude vector has no direction, so "similarity" is genuinely undefined,
    not incidentally 0.0."""
    if len(vector_a) == 0 or len(vector_b) == 0:
        raise ValueError("cosine_similarity requires non-empty vectors")
    if len(vector_a) != len(vector_b):
        raise ValueError(f"vector dimension mismatch: {len(vector_a)} != {len(vector_b)}")

    dot = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))

    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("cosine_similarity is undefined for a zero-magnitude vector")

    return dot / (norm_a * norm_b)


# --- Adjacent-sentence similarity ---------------------------------------------------


@dataclass(frozen=True)
class SentenceBoundaryScore:
    left_sentence_index: int
    right_sentence_index: int
    similarity: float


def calculate_adjacent_similarities(
    embedded_sentences: Sequence[EmbeddedSentence],
) -> list[SentenceBoundaryScore]:
    """Similarity between each sentence and the one immediately after it — N
    sentences produce N-1 scores. Does not compare non-adjacent sentences (no
    clustering/global segmentation here — see create_semantic_chunks)."""
    if len(embedded_sentences) < 2:
        return []

    scores = []
    for i in range(len(embedded_sentences) - 1):
        left, right = embedded_sentences[i], embedded_sentences[i + 1]
        similarity = cosine_similarity(left.embedding, right.embedding)
        scores.append(
            SentenceBoundaryScore(
                left_sentence_index=left.index, right_sentence_index=right.index, similarity=similarity
            )
        )
    return scores


# --- Semantic boundary detection -----------------------------------------------------


class SemanticBoundaryStrategy(str, Enum):
    FIXED = "fixed"
    PERCENTILE = "percentile"


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Linear-interpolation percentile (no numpy dependency)."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (percentile / 100) * (len(ordered) - 1)
    lower, upper = math.floor(rank), math.ceil(rank)
    if lower == upper:
        return ordered[int(rank)]
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def detect_semantic_boundaries(
    scores: Sequence[SentenceBoundaryScore],
    strategy: SemanticBoundaryStrategy = SemanticBoundaryStrategy.PERCENTILE,
    *,
    fixed_threshold: float = 0.60,
    percentile: float = 20.0,
) -> tuple[float | None, list[int]]:
    """Returns (selected_threshold, boundary_indexes).

    boundary_indexes are LEFT-sentence indexes: index i means "there is a
    candidate chunk boundary between sentence i and sentence i+1" (the next chunk
    would start at sentence i+1). A candidate boundary is only actually used to
    split a chunk by create_semantic_chunks once size constraints allow it.

    EXPERIMENTAL: fixed_threshold=0.60 and percentile=20.0 are untested starting
    points, not universally correct values — see docs/semantic-chunking.md.
    """
    if not scores:
        return None, []

    similarities = [s.similarity for s in scores]

    if strategy == SemanticBoundaryStrategy.FIXED:
        threshold = fixed_threshold
    elif strategy == SemanticBoundaryStrategy.PERCENTILE:
        if not (0.0 <= percentile <= 100.0):
            raise ValueError(f"percentile must be between 0 and 100, got {percentile}")
        threshold = _percentile(similarities, percentile)
    else:
        raise ValueError(f"unknown boundary strategy: {strategy}")

    # Strict less-than: when every score is identical (or too few to have real
    # variance), the threshold equals every score and nothing qualifies — avoids
    # manufacturing a "boundary" out of pure numerical noise.
    boundary_indexes = [s.left_sentence_index for s in scores if s.similarity < threshold]
    return threshold, boundary_indexes


# --- Hybrid semantic + size chunking ---------------------------------------------------


def create_semantic_chunks(
    embedded_sentences: Sequence[EmbeddedSentence],
    boundary_indexes: set[int],
    *,
    min_tokens: int = 150,
    target_tokens: int = 400,
    max_tokens: int = 600,
) -> list[list[EmbeddedSentence]]:
    """Groups embedded sentences into chunks using both semantic boundaries and
    token-size constraints.

    boundary_indexes uses LEFT-sentence indexing (see detect_semantic_boundaries):
    index i means "prefer closing the chunk between sentence i and sentence i+1".

    Decision per sentence (mirrors the flow in the task spec):
    1. If adding it would exceed max_tokens, force-close the current chunk first
       (except when the current chunk is empty -- a single oversized sentence is
       kept whole as its own chunk, never truncated or dropped).
    2. Else, if the previous sentence sits at a semantic boundary AND the current
       chunk already satisfies min_tokens AND has reached target_tokens, close the
       chunk there (preferring a semantic split once the chunk is "big enough").
    3. Otherwise keep accumulating.

    A semantic boundary alone, before min_tokens or target_tokens is reached,
    never closes a chunk -- this is what "hybrid" means here: semantics chooses
    *where* among otherwise-acceptable points to prefer splitting, size limits
    decide whether a split is *allowed* at all.
    """
    if not (0 < min_tokens <= target_tokens <= max_tokens):
        raise ValueError(
            "invalid chunking config: require 0 < min_tokens <= target_tokens <= max_tokens, "
            f"got min_tokens={min_tokens} target_tokens={target_tokens} max_tokens={max_tokens}"
        )
    if not embedded_sentences:
        return []

    chunks: list[list[EmbeddedSentence]] = []
    current: list[EmbeddedSentence] = []
    current_tokens = 0

    for sentence in embedded_sentences:
        if current:
            would_exceed_max = current_tokens + sentence.token_count > max_tokens
            at_semantic_boundary = current[-1].index in boundary_indexes
            meets_min = current_tokens >= min_tokens
            at_or_above_target = current_tokens >= target_tokens

            should_close = would_exceed_max or (at_semantic_boundary and meets_min and at_or_above_target)
            if should_close:
                chunks.append(current)
                current = []
                current_tokens = 0

        current.append(sentence)
        current_tokens += sentence.token_count

    if current:
        chunks.append(current)

    if len(chunks) >= 2:
        last_tokens = sum(s.token_count for s in chunks[-1])
        if last_tokens < min_tokens:
            merged_tokens = sum(s.token_count for s in chunks[-2]) + last_tokens
            if merged_tokens <= max_tokens:
                chunks[-2] = chunks[-2] + chunks[-1]
                chunks.pop()

    return chunks


# --- Batch embedding utility ----------------------------------------------------------


async def batch_embed_texts(
    provider: EmbeddingClient,
    texts: Sequence[str],
    batch_size: int = 32,
    *,
    task_type: str | None = None,
) -> list[list[float]]:
    """Reusable batching utility: calls provider.embed_texts() in batches of at
    most batch_size, preserving input order. Validates that each batch returns
    exactly one vector per input text and that every returned vector shares the
    same dimension. Never logs the actual text content on failure -- only batch
    position and counts."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if not texts:
        return []

    results: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = list(texts[i : i + batch_size])
        vectors = await provider.embed_texts(batch, task_type=task_type)
        if len(vectors) != len(batch):
            raise ValueError(
                f"embedding provider returned {len(vectors)} vector(s) for {len(batch)} "
                f"input text(s) in batch starting at index {i} — refusing a misaligned result"
            )
        results.extend(vectors)

    dims = {len(v) for v in results}
    if len(dims) > 1:
        raise ValueError(f"embedding provider returned vectors with inconsistent dimensions: {sorted(dims)}")

    return results


# --- Local embedding cache (optional, dev-only) -----------------------------------------


def _cache_key(provider_name: str, model_name: str, dimension: int, task_type: str | None, text: str) -> str:
    text_hash = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
    key_source = "|".join([provider_name, model_name, str(dimension), task_type or "-", text_hash])
    return hashlib.sha256(key_source.encode("utf-8")).hexdigest()


class LocalEmbeddingCache:
    """File-based (one small JSON file per cache key) local cache to avoid
    repeated Vertex AI calls for the same text during local development. Never
    used in production retrieval -- purely a dev-time cost/latency saver. The key
    never uses raw text as a filename (see _cache_key: provider + model +
    dimension + task_type + a hash of the normalized text)."""

    def __init__(self, cache_dir: str = ".cache/embeddings"):
        self._dir = Path(cache_dir)

    def get(
        self, provider_name: str, model_name: str, dimension: int, task_type: str | None, text: str
    ) -> list[float] | None:
        path = self._path_for(provider_name, model_name, dimension, task_type, text)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data["embedding"]
        except (json.JSONDecodeError, KeyError, OSError) as exc:
            raise RuntimeError(
                f"embedding cache file at {path} is corrupted ({type(exc).__name__}) — "
                "delete this file (or the whole cache directory) and retry."
            ) from exc

    def set(
        self,
        provider_name: str,
        model_name: str,
        dimension: int,
        task_type: str | None,
        text: str,
        embedding: list[float],
    ) -> None:
        path = self._path_for(provider_name, model_name, dimension, task_type, text)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"embedding": embedding}), encoding="utf-8")

    def _path_for(
        self, provider_name: str, model_name: str, dimension: int, task_type: str | None, text: str
    ) -> Path:
        key = _cache_key(provider_name, model_name, dimension, task_type, text)
        return self._dir / f"{key}.json"


class CachedEmbeddingClient(EmbeddingClient):
    """Wraps any EmbeddingClient with LocalEmbeddingCache -- same embed_texts()
    interface, so it's a drop-in replacement anywhere an EmbeddingClient is
    expected. Only texts missing from the cache are actually sent to the inner
    provider."""

    def __init__(self, inner: EmbeddingClient, provider_name: str, model_name: str, cache: LocalEmbeddingCache):
        self._inner = inner
        self._provider_name = provider_name
        self._model_name = model_name
        self._cache = cache
        self.dimension = inner.dimension

    async def embed_texts(self, texts: list[str], *, task_type: str | None = None) -> list[list[float]]:
        if not texts:
            return []

        results: list[list[float] | None] = [None] * len(texts)
        missing_indexes: list[int] = []
        for i, text in enumerate(texts):
            cached = self._cache.get(self._provider_name, self._model_name, self.dimension, task_type, text)
            if cached is None:
                missing_indexes.append(i)
            else:
                results[i] = cached

        if missing_indexes:
            missing_texts = [texts[i] for i in missing_indexes]
            fresh_vectors = await self._inner.embed_texts(missing_texts, task_type=task_type)
            for idx, text, vector in zip(missing_indexes, missing_texts, fresh_vectors):
                results[idx] = vector
                self._cache.set(self._provider_name, self._model_name, self.dimension, task_type, text, vector)

        return results  # type: ignore[return-value]  # every slot is filled by this point


# --- Configuration -----------------------------------------------------------------


@dataclass
class SemanticChunkingConfig:
    embedding_batch_size: int = 32

    boundary_strategy: SemanticBoundaryStrategy = SemanticBoundaryStrategy.PERCENTILE
    # EXPERIMENTAL starting points — not universally correct, must be evaluated on
    # real Tafsir content (see docs/semantic-chunking.md).
    fixed_similarity_threshold: float = 0.60
    boundary_percentile: float = 20.0

    min_sentence_characters: int = 50
    min_tokens: int = 150
    target_tokens: int = 400
    max_tokens: int = 600

    overlap_sentences: int = 1
    embed_final_chunks: bool = False

    enable_embedding_cache: bool = True
    embedding_cache_path: str = ".cache/embeddings"

    def __post_init__(self) -> None:
        if self.embedding_batch_size <= 0:
            raise ValueError(f"embedding_batch_size must be positive, got {self.embedding_batch_size}")
        if not (-1.0 <= self.fixed_similarity_threshold <= 1.0):
            raise ValueError(
                f"fixed_similarity_threshold must be within [-1, 1] (cosine similarity range), "
                f"got {self.fixed_similarity_threshold}"
            )
        if not (0.0 <= self.boundary_percentile <= 100.0):
            raise ValueError(f"boundary_percentile must be within [0, 100], got {self.boundary_percentile}")
        if not (0 < self.min_tokens <= self.target_tokens <= self.max_tokens):
            raise ValueError(
                "invalid token config: require 0 < min_tokens <= target_tokens <= max_tokens, "
                f"got min_tokens={self.min_tokens} target_tokens={self.target_tokens} max_tokens={self.max_tokens}"
            )
        if self.overlap_sentences < 0:
            raise ValueError(f"overlap_sentences must not be negative, got {self.overlap_sentences}")


# --- Chunk-level embeddings and diagnostics -----------------------------------------


@dataclass
class EmbeddedChunk:
    """A final chunk's own embedding — distinct from EmbeddedSentence, which is an
    intermediate value used only for semantic boundary detection. Intended for
    later vector-retrieval use; not stored anywhere by this module."""

    chunk: TafsirChunk
    embedding: list[float]


@dataclass
class ChunkDiagnostics:
    """Semantic debugging metadata, kept OUT of TafsirChunk itself (Part 13:
    "do not overload the production schema") — returned alongside the chunks in
    SemanticChunkingResult instead."""

    chunk_id: str
    chunking_method: str
    boundary_strategy: str
    semantic_threshold: float | None
    average_internal_similarity: float | None
    minimum_internal_similarity: float | None


@dataclass
class SemanticChunkingResult:
    chunks: list[TafsirChunk]
    sentence_count: int
    similarities: list[SentenceBoundaryScore]
    selected_threshold: float | None
    boundary_indexes: list[int]
    boundary_strategy: SemanticBoundaryStrategy
    diagnostics: list[ChunkDiagnostics] = field(default_factory=list)
    embedded_chunks: list[EmbeddedChunk] | None = None


def _build_semantic_chunk_id(document: TafsirDocument, chunk_index: int) -> str:
    # The "semantic" segment deliberately distinguishes these from
    # chunk_tafsir_document's baseline IDs (book-X_surah-Y_ayah-A-B_chunk-N) --
    # same document/index would otherwise collide despite different content, since
    # semantic and size-based chunking rarely produce the same boundaries.
    return (
        f"book-{document.book_id}_surah-{document.surah_number}_"
        f"ayah-{document.ayah_from}-{document.ayah_to}_semantic_chunk-{chunk_index}"
    )


# --- Orchestration -------------------------------------------------------------------


async def semantic_chunk_tafsir_document(
    document: TafsirDocument,
    embedding_provider: EmbeddingClient,
    config: SemanticChunkingConfig | None = None,
) -> SemanticChunkingResult:
    """Runs the full semantic chunking pipeline for a single TafsirDocument:
    clean -> split sentences -> merge short fragments -> embed sentences ->
    adjacent similarity -> boundary detection -> hybrid semantic+size chunks ->
    sentence overlap -> chunk records -> optional final-chunk embeddings.

    Source-document boundaries (book/surah/ayah) are preserved automatically:
    this function only ever chunks one document's own sentences, so content from
    a different book/surah/ayah range can never be merged into the same chunk —
    call it once per TafsirDocument, never with concatenated text from several.
    """
    config = config or SemanticChunkingConfig()

    cleaned_text = clean_arabic_text(document.text)
    sentences = split_arabic_sentences(cleaned_text)
    sentences = merge_short_sentences(sentences, min_characters=config.min_sentence_characters)

    if not sentences:
        return SemanticChunkingResult(
            chunks=[],
            sentence_count=0,
            similarities=[],
            selected_threshold=None,
            boundary_indexes=[],
            boundary_strategy=config.boundary_strategy,
        )

    provider: EmbeddingClient = embedding_provider
    if config.enable_embedding_cache:
        provider = CachedEmbeddingClient(
            inner=embedding_provider,
            provider_name=getattr(embedding_provider, "provider_name", type(embedding_provider).__name__),
            model_name=getattr(embedding_provider, "model_name", "unknown"),
            cache=LocalEmbeddingCache(config.embedding_cache_path),
        )

    vectors = await batch_embed_texts(
        provider, sentences, config.embedding_batch_size, task_type="SEMANTIC_SIMILARITY"
    )
    embedded_sentences = [
        EmbeddedSentence(index=i, text=s, token_count=count_tokens(s), embedding=tuple(v))
        for i, (s, v) in enumerate(zip(sentences, vectors))
    ]

    similarities = calculate_adjacent_similarities(embedded_sentences)
    threshold, boundary_index_list = detect_semantic_boundaries(
        similarities,
        strategy=config.boundary_strategy,
        fixed_threshold=config.fixed_similarity_threshold,
        percentile=config.boundary_percentile,
    )
    boundary_indexes_set = set(boundary_index_list)

    sentence_groups = create_semantic_chunks(
        embedded_sentences,
        boundary_indexes_set,
        min_tokens=config.min_tokens,
        target_tokens=config.target_tokens,
        max_tokens=config.max_tokens,
    )

    base_text_groups = [[s.text for s in group] for group in sentence_groups]
    overlapped_text_groups = add_sentence_overlap(base_text_groups, overlap_sentences=config.overlap_sentences)

    chunks: list[TafsirChunk] = []
    diagnostics: list[ChunkDiagnostics] = []
    for index, (group, base_texts, overlapped_texts) in enumerate(
        zip(sentence_groups, base_text_groups, overlapped_text_groups)
    ):
        chunk_text = " ".join(overlapped_texts)
        chunk_id = _build_semantic_chunk_id(document, index)
        chunks.append(
            TafsirChunk(
                chunk_id=chunk_id,
                book_id=document.book_id,
                book_name=document.book_name,
                surah_number=document.surah_number,
                surah_name=document.surah_name,
                ayah_from=document.ayah_from,
                ayah_to=document.ayah_to,
                chunk_index=index,
                text=chunk_text,
                original_text=document.text,
                token_count=count_tokens(chunk_text),
                sentence_count=len(overlapped_texts),
                overlap_sentence_count=len(overlapped_texts) - len(base_texts),
            )
        )

        internal_similarities = [
            cosine_similarity(group[i].embedding, group[i + 1].embedding) for i in range(len(group) - 1)
        ]
        diagnostics.append(
            ChunkDiagnostics(
                chunk_id=chunk_id,
                chunking_method="semantic",
                boundary_strategy=config.boundary_strategy.value,
                semantic_threshold=threshold,
                average_internal_similarity=(
                    sum(internal_similarities) / len(internal_similarities) if internal_similarities else None
                ),
                minimum_internal_similarity=min(internal_similarities) if internal_similarities else None,
            )
        )

    embedded_chunks: list[EmbeddedChunk] | None = None
    if config.embed_final_chunks:
        chunk_texts = [c.text for c in chunks]
        chunk_vectors = await batch_embed_texts(
            provider, chunk_texts, config.embedding_batch_size, task_type="RETRIEVAL_DOCUMENT"
        )
        embedded_chunks = [EmbeddedChunk(chunk=c, embedding=v) for c, v in zip(chunks, chunk_vectors)]

    logger.info(
        "semantic_chunk_tafsir_document book_id=%s surah=%s ayah=%s-%s sentence_count=%d chunk_count=%d "
        "boundary_strategy=%s selected_threshold=%s boundary_count=%d",
        document.book_id,
        document.surah_number,
        document.ayah_from,
        document.ayah_to,
        len(sentences),
        len(chunks),
        config.boundary_strategy.value,
        threshold,
        len(boundary_index_list),
    )

    return SemanticChunkingResult(
        chunks=chunks,
        sentence_count=len(sentences),
        similarities=similarities,
        selected_threshold=threshold,
        boundary_indexes=boundary_index_list,
        boundary_strategy=config.boundary_strategy,
        diagnostics=diagnostics,
        embedded_chunks=embedded_chunks,
    )


# --- Local diagnostics (chunk shape only — NOT a retrieval-quality measure) -----------


@dataclass
class ChunkingDiagnosticsSummary:
    total_chunks: int
    average_tokens: float
    min_tokens: int
    max_tokens: int
    percent_below_min: float
    percent_above_max: float
    average_sentences_per_chunk: float


def summarize_chunking(
    chunks: Sequence[TafsirChunk], *, min_tokens: int, max_tokens: int
) -> ChunkingDiagnosticsSummary:
    """Describes chunk SIZE/COUNT distribution only — NOT a measure of retrieval
    quality. Whether this chunking actually helps answer questions correctly
    requires retrieval tests, human review, ground-truth questions, citation
    correctness, and answer relevance — none of which this function measures.
    That evaluation is deferred to a later task (see docs/semantic-chunking.md)."""
    if not chunks:
        return ChunkingDiagnosticsSummary(0, 0.0, 0, 0, 0.0, 0.0, 0.0)

    token_counts = [c.token_count for c in chunks]
    sentence_counts = [c.sentence_count for c in chunks]
    n = len(chunks)

    return ChunkingDiagnosticsSummary(
        total_chunks=n,
        average_tokens=sum(token_counts) / n,
        min_tokens=min(token_counts),
        max_tokens=max(token_counts),
        percent_below_min=100.0 * sum(1 for t in token_counts if t < min_tokens) / n,
        percent_above_max=100.0 * sum(1 for t in token_counts if t > max_tokens) / n,
        average_sentences_per_chunk=sum(sentence_counts) / n,
    )
