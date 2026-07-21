"""Local comparison: baseline size-based chunking (ingestion/sentence_chunker.py)
vs. semantic chunking (ingestion/semantic_chunker.py), on Arabic Tafsir-like text
covering two clearly different topics (prayer, then charity/zakat) so semantic
boundary detection has something real to find.

No cloud service or database is required for the default run.

Usage:
    python -m ingestion.compare_chunking --provider fake
    python -m ingestion.compare_chunking --provider vertex
"""

import argparse
import asyncio
import logging

from ingestion.semantic_chunker import (
    SemanticBoundaryStrategy,
    SemanticChunkingConfig,
    semantic_chunk_tafsir_document,
    summarize_chunking,
)
from ingestion.sentence_chunker import ChunkingConfig, TafsirDocument, chunk_tafsir_document
from src.config import get_settings
from src.embedding.base import EmbeddingClient
from src.embedding.stub import StubEmbeddingClient

# Two clearly different topics so a real semantic boundary should appear between
# them regardless of which embedding provider is used.
SAMPLE_TAFSIR_TEXT = """
الصلاة عمود الدين ومن أقامها فقد أقام الدين ومن هدمها فقد هدم الدين. الصلاة فرضت
على المسلمين خمس مرات في اليوم والليلة، وهي أول ما يحاسب عليه العبد يوم القيامة.
قال رسول الله صلى الله عليه وسلم إن أول ما يحاسب به العبد يوم القيامة صلاته فإن
صلحت صلح سائر عمله وإن فسدت فسد سائر عمله. والصلاة صلة بين العبد وربه، يناجيه
فيها ويدعوه ويطلب منه العون والهداية.

الزكاة ركن من أركان الإسلام الخمسة وهي حق معلوم في مال الأغنياء يعطى للفقراء
والمساكين. تجب الزكاة على من ملك النصاب وحال عليه الحول، وهي تطهر المال وتزكي
النفس من الشح والبخل. قال تعالى خذ من أموالهم صدقة تطهرهم وتزكيهم بها وصل عليهم
إن صلاتك سكن لهم. والزكاة من أعظم أسباب محبة الفقراء للأغنياء وزوال الحقد من
قلوبهم، وهي سبب لبركة المال ونمائه لا نقصانه كما يظن بعض الناس.
""".strip()


def _build_document() -> TafsirDocument:
    return TafsirDocument(
        book_id=49, book_name="تفسير ابن كثير", surah_number=2, surah_name="البقرة",
        ayah_from=43, ayah_to=43, text=SAMPLE_TAFSIR_TEXT,
    )


def _build_provider(name: str) -> EmbeddingClient:
    if name == "fake":
        # StubEmbeddingClient: real project code, fully local/deterministic
        # TF-IDF-weighted hashing embedding — no credentials, no network.
        return StubEmbeddingClient(dimension=256)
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


def _print_chunks(title: str, chunks, diagnostics_by_id: dict | None = None) -> None:
    print(f"\n=== {title}: {len(chunks)} chunk(s) ===")
    for chunk in chunks:
        diag = (diagnostics_by_id or {}).get(chunk.chunk_id)
        method = diag.chunking_method if diag else "size-based"
        print(f"--- chunk {chunk.chunk_index} ({method}) ---")
        print(f"  chunk_id: {chunk.chunk_id}")
        print(f"  token_count={chunk.token_count} sentence_count={chunk.sentence_count} "
              f"overlap_sentence_count={chunk.overlap_sentence_count}")
        if diag:
            print(f"  semantic_threshold={diag.semantic_threshold} "
                  f"avg_internal_similarity={diag.average_internal_similarity} "
                  f"min_internal_similarity={diag.minimum_internal_similarity}")
        print(f"  text: {chunk.text}")


def _print_summary(label: str, summary) -> None:
    print(
        f"{label:<12} total={summary.total_chunks:>3} avg_tokens={summary.average_tokens:>6.1f} "
        f"min={summary.min_tokens:>4} max={summary.max_tokens:>4} "
        f"below_min%={summary.percent_below_min:>5.1f} above_max%={summary.percent_above_max:>5.1f} "
        f"avg_sentences={summary.average_sentences_per_chunk:>4.1f}"
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["fake", "vertex"], default="fake")
    parser.add_argument("--boundary-strategy", choices=["fixed", "percentile"], default="percentile")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)

    document = _build_document()

    baseline_config = ChunkingConfig(min_sentence_characters=5, min_tokens=40, target_tokens=80, max_tokens=200)
    baseline_chunks = chunk_tafsir_document(document, baseline_config)
    _print_chunks("BASELINE (size-based)", baseline_chunks)

    try:
        provider = _build_provider(args.provider)
    except ImportError as exc:
        print(f"\nSkipping semantic comparison — {exc}")
        return

    semantic_config = SemanticChunkingConfig(
        min_sentence_characters=5,
        boundary_strategy=SemanticBoundaryStrategy(args.boundary_strategy),
        enable_embedding_cache=(args.provider == "vertex"),  # cache is most useful for the slow/paid path
        # Scaled down from the 150/400/600 production defaults so a semantic
        # boundary can actually produce a visible split on this short two-topic
        # sample (~190 tokens total) -- production documents are much longer.
        min_tokens=40,
        target_tokens=80,
        max_tokens=200,
    )
    result = await semantic_chunk_tafsir_document(document, provider, semantic_config)

    print(f"\n=== Adjacent-sentence similarities ({args.provider}) ===")
    for score in result.similarities:
        marker = "  <-- semantic boundary" if score.left_sentence_index in result.boundary_indexes else ""
        print(f"  sentence {score.left_sentence_index} <-> {score.right_sentence_index}: "
              f"{score.similarity:.4f}{marker}")
    print(f"selected_threshold={result.selected_threshold} boundary_strategy={args.boundary_strategy}")
    print(f"boundary_indexes={result.boundary_indexes}")

    diagnostics_by_id = {d.chunk_id: d for d in result.diagnostics}
    _print_chunks(f"SEMANTIC ({args.provider})", result.chunks, diagnostics_by_id)

    baseline_summary = summarize_chunking(
        baseline_chunks, min_tokens=semantic_config.min_tokens, max_tokens=semantic_config.max_tokens
    )
    semantic_summary = summarize_chunking(
        result.chunks, min_tokens=semantic_config.min_tokens, max_tokens=semantic_config.max_tokens
    )
    print("\n=== Diagnostic comparison (chunk SHAPE only) ===")
    _print_summary("baseline", baseline_summary)
    _print_summary("semantic", semantic_summary)
    print(f"{'semantic':<12} boundaries_detected={len(result.boundary_indexes)}")
    print(
        "\nNOTE: these metrics describe chunk size/count distribution only. They do NOT\n"
        "prove retrieval quality. Real evaluation requires retrieval tests, human review,\n"
        "ground-truth questions, citation correctness, and answer relevance — deferred to\n"
        "a later task."
    )


if __name__ == "__main__":
    asyncio.run(main())
