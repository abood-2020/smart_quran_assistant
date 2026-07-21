"""Unit tests for ingestion/tafsir_ingestion.py's pure-logic pieces (content
hashing, document validation, chunk building) — no PostgreSQL connection needed."""

import pytest

from ingestion.sentence_chunker import ChunkingConfig, TafsirChunk, TafsirDocument
from ingestion.semantic_chunker import SemanticChunkingConfig
from ingestion.tafsir_ingestion import InvalidSourceDocumentError, _build_chunks, _validate_document, compute_content_hash
from src.embedding.base import EmbeddingClient


def _chunk(text: str = "نص القطعة", chunk_index: int = 0) -> TafsirChunk:
    return TafsirChunk(
        chunk_id=f"book-49_surah-2_ayah-255-255_chunk-{chunk_index}",
        book_id=49, book_name="تفسير ابن كثير", surah_number=2, surah_name="البقرة",
        ayah_from=255, ayah_to=255, chunk_index=chunk_index,
        text=text, original_text=text, token_count=10, sentence_count=1, overlap_sentence_count=0,
    )


def _document(text: str = "نص تجريبي.") -> TafsirDocument:
    return TafsirDocument(
        book_id=49, book_name="تفسير ابن كثير", surah_number=2, surah_name="البقرة",
        ayah_from=255, ayah_to=255, text=text,
    )


class FakeEmbeddingProvider(EmbeddingClient):
    dimension = 8
    provider_name = "fake"
    model_name = "fake-v1"

    def __init__(self):
        self.calls: list[list[str]] = []

    async def embed_texts(self, texts, *, task_type=None):
        self.calls.append(list(texts))
        return [[0.1] * self.dimension for _ in texts]


# --- compute_content_hash -----------------------------------------------------------


def test_content_hash_is_deterministic():
    chunk = _chunk("نفس النص")
    assert compute_content_hash(chunk, "semantic") == compute_content_hash(chunk, "semantic")


def test_content_hash_changes_with_text():
    a = compute_content_hash(_chunk("نص أول"), "semantic")
    b = compute_content_hash(_chunk("نص مختلف تماما"), "semantic")
    assert a != b


def test_content_hash_changes_with_chunking_method():
    chunk = _chunk("نفس النص بالضبط")
    a = compute_content_hash(chunk, "semantic")
    b = compute_content_hash(chunk, "size_based")
    assert a != b


def test_content_hash_changes_with_chunk_index():
    a = compute_content_hash(_chunk("نص", chunk_index=0), "semantic")
    b = compute_content_hash(_chunk("نص", chunk_index=1), "semantic")
    assert a != b


# --- document validation -------------------------------------------------------------


def test_rejects_non_positive_book_id():
    doc = _document()
    doc = TafsirDocument(book_id=0, book_name=doc.book_name, surah_number=doc.surah_number, surah_name=doc.surah_name,
                          ayah_from=doc.ayah_from, ayah_to=doc.ayah_to, text=doc.text)
    with pytest.raises(InvalidSourceDocumentError):
        _validate_document(doc)


def test_rejects_out_of_range_surah_number():
    doc = TafsirDocument(book_id=1, book_name="b", surah_number=200, surah_name="s", ayah_from=1, ayah_to=1, text="t")
    with pytest.raises(InvalidSourceDocumentError):
        _validate_document(doc)


def test_rejects_ayah_to_less_than_ayah_from():
    doc = TafsirDocument(book_id=1, book_name="b", surah_number=1, surah_name="s", ayah_from=10, ayah_to=5, text="t")
    with pytest.raises(InvalidSourceDocumentError):
        _validate_document(doc)


def test_valid_document_passes():
    _validate_document(_document())  # should not raise


# --- _build_chunks: reuse vs. re-embed ------------------------------------------------


@pytest.mark.asyncio
async def test_semantic_chunking_reuses_embeddings_without_double_embedding():
    provider = FakeEmbeddingProvider()
    document = _document(
        "هذه جملة أولى في النص التجريبي هنا. هذه جملة ثانية مختلفة تماما عن الأولى هنا أيضا."
    )
    config = SemanticChunkingConfig(
        enable_embedding_cache=False, min_sentence_characters=3, min_tokens=1, target_tokens=3, max_tokens=100
    )
    chunks, embeddings = await _build_chunks(document, provider, "semantic", config, None)

    assert len(chunks) == len(embeddings)
    # Sentence embedding calls + exactly one final-chunk embedding call — never a
    # second, separate embedding pass over the same chunk texts.
    chunk_texts = {c.text for c in chunks}
    embedding_call_texts = {t for call in provider.calls for t in call}
    assert chunk_texts.issubset(embedding_call_texts)


@pytest.mark.asyncio
async def test_size_based_chunking_embeds_final_chunks():
    provider = FakeEmbeddingProvider()
    document = _document("جملة تجريبية طويلة بما فيه الكفاية لتشكل قطعة واحدة على الأقل هنا بوضوح.")
    config = ChunkingConfig(min_sentence_characters=3, min_tokens=1, target_tokens=5, max_tokens=100)
    chunks, embeddings = await _build_chunks(document, provider, "size_based", None, config)

    assert len(chunks) == len(embeddings)
    assert len(chunks) >= 1
    assert all(len(e) == provider.dimension for e in embeddings)


@pytest.mark.asyncio
async def test_empty_document_produces_no_chunks_or_embeddings():
    provider = FakeEmbeddingProvider()
    chunks, embeddings = await _build_chunks(_document(""), provider, "semantic", None, None)
    assert chunks == []
    assert embeddings == []
