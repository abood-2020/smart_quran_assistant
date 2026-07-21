"""Tests for ingestion/semantic_chunker.py. No real Vertex AI call is made
anywhere in this file — FakeEmbeddingProvider is a deterministic, category-based
fake implementing the same EmbeddingClient interface real providers use."""

import pytest

from ingestion.semantic_chunker import (
    CachedEmbeddingClient,
    ChunkingDiagnosticsSummary,
    EmbeddedSentence,
    LocalEmbeddingCache,
    SemanticBoundaryStrategy,
    SemanticChunkingConfig,
    SentenceBoundaryScore,
    batch_embed_texts,
    calculate_adjacent_similarities,
    cosine_similarity,
    create_semantic_chunks,
    detect_semantic_boundaries,
    semantic_chunk_tafsir_document,
    summarize_chunking,
)
from ingestion.sentence_chunker import TafsirDocument
from src.embedding.base import EmbeddingClient

# --- Fake deterministic embedding provider --------------------------------------

CATEGORY_VECTORS = {
    "prayer": [1.0, 0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
    "zakat": [0.0, 0.0, 0.0, 1.0, 0.9, 0.1, 0.0, 0.0],
    "unrelated": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.9],
}


class FakeEmbeddingProvider(EmbeddingClient):
    dimension = 8
    provider_name = "fake"
    model_name = "fake-category-v1"

    def __init__(self, category_map: dict[str, str] | None = None):
        self._category_map = category_map or {}
        self.calls: list[tuple[list[str], str | None]] = []

    async def embed_texts(self, texts: list[str], *, task_type: str | None = None) -> list[list[float]]:
        self.calls.append((list(texts), task_type))
        return [list(CATEGORY_VECTORS[self._category_map.get(t, "unrelated")]) for t in texts]


class _WrongCountProvider(EmbeddingClient):
    dimension = 4

    async def embed_texts(self, texts, *, task_type=None):
        return [[0.0] * 4] * (len(texts) - 1) if texts else []


class _InconsistentDimensionProvider(EmbeddingClient):
    dimension = 4

    async def embed_texts(self, texts, *, task_type=None):
        return [[0.0] * (4 + i) for i in range(len(texts))]


# --- cosine_similarity ---------------------------------------------------------


def test_cosine_similarity_identical_vectors():
    assert cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_similarity_opposite_vectors():
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


def test_cosine_similarity_rejects_different_dimensions():
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])


def test_cosine_similarity_rejects_zero_vector():
    with pytest.raises(ValueError):
        cosine_similarity([0.0, 0.0], [1.0, 0.0])


def test_cosine_similarity_rejects_empty_vector():
    with pytest.raises(ValueError):
        cosine_similarity([], [])


# --- calculate_adjacent_similarities -----------------------------------------------


def _embedded(index: int, category: str) -> EmbeddedSentence:
    return EmbeddedSentence(index=index, text=f"sentence-{index}", token_count=5, embedding=tuple(CATEGORY_VECTORS[category]))


def test_adjacent_similarities_correct_count_and_indexes():
    sentences = [_embedded(0, "prayer"), _embedded(1, "prayer"), _embedded(2, "zakat"), _embedded(3, "zakat")]
    scores = calculate_adjacent_similarities(sentences)
    assert len(scores) == 3
    assert [(s.left_sentence_index, s.right_sentence_index) for s in scores] == [(0, 1), (1, 2), (2, 3)]


def test_adjacent_similarities_one_sentence_returns_empty():
    assert calculate_adjacent_similarities([_embedded(0, "prayer")]) == []


def test_adjacent_similarities_empty_input_returns_empty():
    assert calculate_adjacent_similarities([]) == []


def test_adjacent_similarities_detects_topic_shift():
    sentences = [_embedded(0, "prayer"), _embedded(1, "prayer"), _embedded(2, "zakat")]
    scores = calculate_adjacent_similarities(sentences)
    assert scores[0].similarity > scores[1].similarity  # prayer-prayer more similar than prayer-zakat


# --- detect_semantic_boundaries ------------------------------------------------------


def test_fixed_threshold_strategy():
    scores = [
        SentenceBoundaryScore(0, 1, 0.9),
        SentenceBoundaryScore(1, 2, 0.85),
        SentenceBoundaryScore(2, 3, 0.3),
    ]
    threshold, boundaries = detect_semantic_boundaries(scores, SemanticBoundaryStrategy.FIXED, fixed_threshold=0.6)
    assert threshold == 0.6
    assert boundaries == [2]


def test_percentile_threshold_strategy():
    scores = [SentenceBoundaryScore(i, i + 1, sim) for i, sim in enumerate([0.9, 0.85, 0.88, 0.2, 0.91])]
    threshold, boundaries = detect_semantic_boundaries(scores, SemanticBoundaryStrategy.PERCENTILE, percentile=20.0)
    assert 3 in boundaries  # the 0.2 score (left index 3) is the clear outlier


def test_identical_scores_produce_no_boundaries():
    scores = [SentenceBoundaryScore(i, i + 1, 0.75) for i in range(5)]
    threshold, boundaries = detect_semantic_boundaries(scores, SemanticBoundaryStrategy.PERCENTILE, percentile=20.0)
    assert boundaries == []


def test_too_few_scores_returns_no_boundaries():
    threshold, boundaries = detect_semantic_boundaries([])
    assert threshold is None
    assert boundaries == []


def test_invalid_percentile_raises():
    scores = [SentenceBoundaryScore(0, 1, 0.5)]
    with pytest.raises(ValueError):
        detect_semantic_boundaries(scores, SemanticBoundaryStrategy.PERCENTILE, percentile=150.0)


# --- create_semantic_chunks -----------------------------------------------------------


def _sentence(index: int, n_tokens: int) -> EmbeddedSentence:
    return EmbeddedSentence(index=index, text=f"s{index}", token_count=n_tokens, embedding=(1.0, 0.0))


def test_splits_at_strong_semantic_boundary_once_min_and_target_met():
    sentences = [_sentence(i, 60) for i in range(6)]  # 60 tokens each
    # boundary at index 2 (between sentence 2 and 3); by then accumulated = 180
    chunks = create_semantic_chunks(sentences, {2}, min_tokens=100, target_tokens=150, max_tokens=400)
    assert [s.index for s in chunks[0]] == [0, 1, 2]
    assert [s.index for s in chunks[1]] == [3, 4, 5]


def test_does_not_close_below_min_tokens_from_boundary_alone():
    sentences = [_sentence(i, 10) for i in range(6)]  # tiny sentences
    # boundary at index 1, but chunk only has 20 tokens, far below min_tokens
    chunks = create_semantic_chunks(sentences, {1}, min_tokens=100, target_tokens=150, max_tokens=400)
    assert len(chunks) == 1  # boundary ignored, everything stays together (60 tokens total < max)


def test_respects_max_tokens_even_without_semantic_boundary():
    sentences = [_sentence(i, 50) for i in range(10)]
    chunks = create_semantic_chunks(sentences, set(), min_tokens=10, target_tokens=100, max_tokens=120)
    for chunk in chunks:
        total = sum(s.token_count for s in chunk)
        assert total <= 120


def test_preserves_sentence_order_and_loses_nothing():
    sentences = [_sentence(i, 30) for i in range(12)]
    chunks = create_semantic_chunks(sentences, {3, 7}, min_tokens=20, target_tokens=60, max_tokens=200)
    flattened = [s.index for chunk in chunks for s in chunk]
    assert flattened == list(range(12))


def test_handles_one_oversized_sentence_without_truncating():
    sentences = [_sentence(0, 10), _sentence(1, 1000), _sentence(2, 10)]
    chunks = create_semantic_chunks(sentences, set(), min_tokens=5, target_tokens=50, max_tokens=100)
    assert any(len(chunk) == 1 and chunk[0].index == 1 for chunk in chunks)
    flattened = [s.index for chunk in chunks for s in chunk]
    assert flattened == [0, 1, 2]


def test_merges_small_final_chunk_when_safe():
    sentences = [_sentence(0, 90), _sentence(1, 90), _sentence(2, 5)]
    chunks = create_semantic_chunks(sentences, set(), min_tokens=50, target_tokens=200, max_tokens=300)
    assert len(chunks) == 1


def test_empty_input_returns_empty_list():
    assert create_semantic_chunks([], set()) == []


def test_validates_token_config_ordering():
    with pytest.raises(ValueError):
        create_semantic_chunks([_sentence(0, 10)], set(), min_tokens=100, target_tokens=50, max_tokens=200)


# --- batch_embed_texts -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_batch_embed_exact_batch_size():
    provider = FakeEmbeddingProvider()
    texts = [f"t{i}" for i in range(6)]
    vectors = await batch_embed_texts(provider, texts, batch_size=6)
    assert len(vectors) == 6
    assert len(provider.calls) == 1


@pytest.mark.asyncio
async def test_batch_embed_multiple_batches_preserves_order():
    provider = FakeEmbeddingProvider({"cat-a": "prayer", "cat-b": "zakat"})
    texts = ["cat-a"] * 5 + ["cat-b"] * 5
    vectors = await batch_embed_texts(provider, texts, batch_size=4)
    assert len(vectors) == 10
    assert len(provider.calls) == 3  # 4 + 4 + 2
    assert vectors[0] == CATEGORY_VECTORS["prayer"]
    assert vectors[-1] == CATEGORY_VECTORS["zakat"]


@pytest.mark.asyncio
async def test_batch_embed_final_partial_batch():
    provider = FakeEmbeddingProvider()
    texts = [f"t{i}" for i in range(7)]
    vectors = await batch_embed_texts(provider, texts, batch_size=3)
    assert len(vectors) == 7
    assert [len(c[0]) for c in provider.calls] == [3, 3, 1]


@pytest.mark.asyncio
async def test_batch_embed_empty_input_returns_empty():
    provider = FakeEmbeddingProvider()
    assert await batch_embed_texts(provider, [], batch_size=8) == []
    assert provider.calls == []


@pytest.mark.asyncio
async def test_batch_embed_rejects_non_positive_batch_size():
    with pytest.raises(ValueError):
        await batch_embed_texts(FakeEmbeddingProvider(), ["a"], batch_size=0)


@pytest.mark.asyncio
async def test_batch_embed_validates_output_count():
    with pytest.raises(ValueError):
        await batch_embed_texts(_WrongCountProvider(), ["a", "b", "c"], batch_size=10)


@pytest.mark.asyncio
async def test_batch_embed_validates_consistent_dimensions():
    with pytest.raises(ValueError):
        await batch_embed_texts(_InconsistentDimensionProvider(), ["a", "b"], batch_size=10)


# --- Local embedding cache ---------------------------------------------------------------


def test_cache_miss_then_hit(tmp_path):
    cache = LocalEmbeddingCache(str(tmp_path))
    assert cache.get("fake", "model-v1", 8, "SEMANTIC_SIMILARITY", "hello") is None
    cache.set("fake", "model-v1", 8, "SEMANTIC_SIMILARITY", "hello", [1.0, 2.0])
    assert cache.get("fake", "model-v1", 8, "SEMANTIC_SIMILARITY", "hello") == [1.0, 2.0]


def test_cache_key_distinguishes_provider_model_dimension_task_type(tmp_path):
    cache = LocalEmbeddingCache(str(tmp_path))
    cache.set("fake", "model-v1", 8, "SEMANTIC_SIMILARITY", "hello", [1.0])
    assert cache.get("other-provider", "model-v1", 8, "SEMANTIC_SIMILARITY", "hello") is None
    assert cache.get("fake", "model-v2", 8, "SEMANTIC_SIMILARITY", "hello") is None
    assert cache.get("fake", "model-v1", 16, "SEMANTIC_SIMILARITY", "hello") is None
    assert cache.get("fake", "model-v1", 8, "RETRIEVAL_DOCUMENT", "hello") is None


def test_cache_does_not_use_raw_text_as_filename(tmp_path):
    cache = LocalEmbeddingCache(str(tmp_path))
    cache.set("fake", "model-v1", 8, None, "بعض النص العربي الحساس", [1.0])
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 1
    assert "بعض" not in files[0].name


def test_cache_corruption_raises_clear_error(tmp_path):
    cache = LocalEmbeddingCache(str(tmp_path))
    cache.set("fake", "model-v1", 8, None, "hello", [1.0])
    # Corrupt the single cache file that was just written.
    corrupted_file = next(tmp_path.rglob("*.json"))
    corrupted_file.write_text("not valid json{{{", encoding="utf-8")
    with pytest.raises(RuntimeError):
        cache.get("fake", "model-v1", 8, None, "hello")


@pytest.mark.asyncio
async def test_cached_client_only_fetches_missing_texts(tmp_path):
    inner = FakeEmbeddingProvider({"a": "prayer", "b": "zakat"})
    cache = LocalEmbeddingCache(str(tmp_path))
    client = CachedEmbeddingClient(inner, provider_name="fake", model_name="fake-category-v1", cache=cache)

    first = await client.embed_texts(["a", "b"])
    assert len(inner.calls) == 1
    assert inner.calls[0][0] == ["a", "b"]

    second = await client.embed_texts(["a", "b", "a"])
    assert first[0] == second[0] == second[2]
    # Only "a"/"b" were fetched once each in the first call; the second call
    # should hit the cache entirely and make no further provider calls.
    assert len(inner.calls) == 1


@pytest.mark.asyncio
async def test_cached_client_empty_input():
    inner = FakeEmbeddingProvider()
    client = CachedEmbeddingClient(inner, "fake", "model", LocalEmbeddingCache(".cache/unused"))
    assert await client.embed_texts([]) == []
    assert inner.calls == []


# --- Full pipeline ----------------------------------------------------------------------


def _document(text: str) -> TafsirDocument:
    return TafsirDocument(
        book_id=49, book_name="Tafsir Ibn Kathir", surah_number=2, surah_name="Al-Baqarah",
        ayah_from=255, ayah_to=255, text=text,
    )


PRAYER_TEXT = (
    "الصلاة عمود الدين ومن أقامها فقد أقام الدين. الصلاة فرضت على المسلمين خمس مرات في اليوم. "
    "وأول ما يحاسب عليه العبد يوم القيامة الصلاة."
)
ZAKAT_TEXT = (
    "الزكاة ركن من أركان الإسلام الخمسة وهي حق معلوم في المال. تجب الزكاة على من ملك النصاب وحال عليه الحول. "
    "والزكاة تطهر المال وتزكي النفس من الشح."
)


def _category_map_for(text: str, category: str) -> dict[str, str]:
    from ingestion.sentence_chunker import clean_arabic_text, merge_short_sentences, split_arabic_sentences

    sentences = merge_short_sentences(split_arabic_sentences(clean_arabic_text(text)), min_characters=5)
    return {s: category for s in sentences}


@pytest.mark.asyncio
async def test_pipeline_end_to_end_with_fake_provider():
    combined_text = f"{PRAYER_TEXT} {ZAKAT_TEXT}"
    category_map = {**_category_map_for(PRAYER_TEXT, "prayer"), **_category_map_for(ZAKAT_TEXT, "zakat")}
    provider = FakeEmbeddingProvider(category_map)
    document = _document(combined_text)
    config = SemanticChunkingConfig(
        enable_embedding_cache=False, min_sentence_characters=5,
        min_tokens=1, target_tokens=5, max_tokens=200, boundary_percentile=40.0,
    )

    result = await semantic_chunk_tafsir_document(document, provider, config)

    assert result.sentence_count == 6
    assert len(result.similarities) == 5
    assert result.selected_threshold is not None
    # A boundary should land between the prayer sentences (0-2) and zakat sentences (3-5).
    assert 2 in result.boundary_indexes


@pytest.mark.asyncio
async def test_pipeline_reports_correct_metadata_and_stable_indexes():
    provider = FakeEmbeddingProvider()
    document = _document(PRAYER_TEXT)
    config = SemanticChunkingConfig(enable_embedding_cache=False, min_sentence_characters=5, min_tokens=1, target_tokens=3, max_tokens=100)

    result = await semantic_chunk_tafsir_document(document, provider, config)

    assert [c.chunk_index for c in result.chunks] == list(range(len(result.chunks)))
    for chunk in result.chunks:
        assert chunk.book_id == document.book_id
        assert chunk.book_name == document.book_name
        assert chunk.surah_number == document.surah_number
        assert chunk.ayah_from == document.ayah_from
        assert chunk.original_text == document.text
        assert "semantic_chunk-" in chunk.chunk_id


@pytest.mark.asyncio
async def test_pipeline_empty_document_returns_no_chunks():
    result = await semantic_chunk_tafsir_document(_document(""), FakeEmbeddingProvider())
    assert result.chunks == []
    assert result.sentence_count == 0
    assert result.selected_threshold is None


@pytest.mark.asyncio
async def test_pipeline_does_not_embed_final_chunks_by_default():
    provider = FakeEmbeddingProvider()
    result = await semantic_chunk_tafsir_document(
        _document(PRAYER_TEXT), provider, SemanticChunkingConfig(enable_embedding_cache=False, min_sentence_characters=5)
    )
    assert result.embedded_chunks is None


@pytest.mark.asyncio
async def test_pipeline_embeds_final_chunks_when_enabled():
    provider = FakeEmbeddingProvider()
    config = SemanticChunkingConfig(
        enable_embedding_cache=False, min_sentence_characters=5, embed_final_chunks=True,
        min_tokens=1, target_tokens=3, max_tokens=100,
    )
    result = await semantic_chunk_tafsir_document(_document(PRAYER_TEXT), provider, config)
    assert result.embedded_chunks is not None
    assert len(result.embedded_chunks) == len(result.chunks)
    for embedded in result.embedded_chunks:
        assert len(embedded.embedding) == provider.dimension


@pytest.mark.asyncio
async def test_pipeline_uses_cache_by_default_between_calls(tmp_path):
    provider = FakeEmbeddingProvider()
    config = SemanticChunkingConfig(
        enable_embedding_cache=True, embedding_cache_path=str(tmp_path), min_sentence_characters=5,
    )
    document = _document(PRAYER_TEXT)
    await semantic_chunk_tafsir_document(document, provider, config)
    first_call_count = len(provider.calls)
    await semantic_chunk_tafsir_document(document, provider, config)
    # Second run should hit the cache for every sentence -- no new provider calls.
    assert len(provider.calls) == first_call_count


# --- Config validation --------------------------------------------------------------------


def test_config_rejects_non_positive_batch_size():
    with pytest.raises(ValueError):
        SemanticChunkingConfig(embedding_batch_size=0)


def test_config_rejects_out_of_range_fixed_threshold():
    with pytest.raises(ValueError):
        SemanticChunkingConfig(fixed_similarity_threshold=1.5)


def test_config_rejects_out_of_range_percentile():
    with pytest.raises(ValueError):
        SemanticChunkingConfig(boundary_percentile=200.0)


def test_config_rejects_bad_token_ordering():
    with pytest.raises(ValueError):
        SemanticChunkingConfig(min_tokens=500, target_tokens=100, max_tokens=200)


def test_config_rejects_negative_overlap():
    with pytest.raises(ValueError):
        SemanticChunkingConfig(overlap_sentences=-1)


# --- summarize_chunking --------------------------------------------------------------------


def test_summarize_chunking_reports_expected_fields():
    from ingestion.sentence_chunker import TafsirChunk

    chunks = [
        TafsirChunk("id1", 1, "b", 2, "s", 1, 1, 0, "t1", "o1", 100, 3, 0),
        TafsirChunk("id2", 1, "b", 2, "s", 1, 1, 1, "t2", "o1", 700, 10, 1),
    ]
    summary = summarize_chunking(chunks, min_tokens=150, max_tokens=600)
    assert isinstance(summary, ChunkingDiagnosticsSummary)
    assert summary.total_chunks == 2
    assert summary.percent_below_min == 50.0
    assert summary.percent_above_max == 50.0


def test_summarize_chunking_empty_input():
    summary = summarize_chunking([], min_tokens=150, max_tokens=600)
    assert summary.total_chunks == 0
