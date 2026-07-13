import logging
import re

from sqlalchemy import or_, select, union
from sqlalchemy.ext.asyncio import AsyncSession

from src.assistant.concept_expansion import expand_query
from src.assistant.schemas import RetrievedChunk
from src.config import get_settings
from src.db.models import RagChunk, RagDocument
from src.embedding.factory import get_embedding_client
from src.embedding.idf import load_idf_stats, tokenize

logger = logging.getLogger(__name__)

REF_PATTERN = re.compile(r"^(\d+):(\d+)(?:-(\d+))?$")

# Words with IDF at or above this are "distinctive" enough to justify a direct
# literal-match (lexical) candidate fetch — see _distinctive_words().
DISTINCTIVE_IDF_MIN = 2.0
DISTINCTIVE_WORD_LIMIT = 3
LEXICAL_CANDIDATE_LIMIT = 50

# Question-forming/interrogative words are never "distinctive" regardless of their
# raw corpus IDF. "معنى" ("meaning") in particular has a deceptively high corpus
# IDF (~3.7 — it's simply not used that often in third-person classical prose) while
# being a generic "what does X mean" wrapper, not real content — verified
# empirically: it was inflating phrase-overlap scores for completely unrelated
# chunks whenever the query happened to start with "ما معنى".
QUESTION_STOPWORDS = {
    "ما", "ماذا", "من", "هل", "كيف", "لماذا", "متي", "اين", "اي", "كم",
    "هو", "هي", "هم", "انت", "انا", "نحن", "معني",
}


def parse_ref(ref: str) -> tuple[int, int, int]:
    match = REF_PATTERN.match(ref)
    if not match:
        raise ValueError(f"Unrecognized ref format: {ref!r}")
    surah, start, end = match.groups()
    start_ayah = int(start)
    end_ayah = int(end) if end else start_ayah
    return int(surah), start_ayah, end_ayah


def _lexical_overlap_score(query_words: set[str], chunk_words: set[str], idf: dict[str, float], max_idf: float) -> float:
    """IDF-weighted containment: how much of the query's *distinctive* vocabulary
    (rare words weighted more than common ones) is literally present in the chunk.
    Returns 0..1."""
    if not query_words:
        return 0.0
    query_idf_sum = sum(idf.get(w, max_idf) for w in query_words)
    if query_idf_sum == 0:
        return 0.0
    matched_idf_sum = sum(idf.get(w, max_idf) for w in (query_words & chunk_words))
    return matched_idf_sum / query_idf_sum


def _ngrams(tokens: list[str], n: int) -> list[str]:
    if len(tokens) < n:
        return []
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def _is_distinctive_ngram(ngram: str, idf: dict[str, float]) -> bool:
    """A phrase is only a meaningful signal if it contains at least one distinctive
    word. Otherwise generic connector phrases like "ما معنى" (which Ibn Kathir uses
    constantly when explaining *any* term) would count as a "phrase match" for
    almost every definitional query, regardless of what's actually being defined —
    verified empirically: "ما معنى" literally appears in a Surah Al-Baqarah chunk
    with nothing to do with "الصمد", inflating its score."""
    return any(w not in QUESTION_STOPWORDS and idf.get(w, 0.0) >= DISTINCTIVE_IDF_MIN for w in ngram.split())


def _phrase_overlap_score(query_tokens: list[str], chunk_normalized_text: str, idf: dict[str, float]) -> float:
    """Fraction of the query's *distinctive* multi-word phrases (bigrams/trigrams,
    in original order, containing at least one rare/informative word) that appear
    literally, adjacently, in the chunk."""
    bigrams = [g for g in _ngrams(query_tokens, 2) if _is_distinctive_ngram(g, idf)]
    trigrams = [g for g in _ngrams(query_tokens, 3) if _is_distinctive_ngram(g, idf)]

    bigram_ratio = sum(1 for g in bigrams if g in chunk_normalized_text) / len(bigrams) if bigrams else 0.0
    trigram_ratio = sum(1 for g in trigrams if g in chunk_normalized_text) / len(trigrams) if trigrams else 0.0

    if trigrams:
        return 0.4 * bigram_ratio + 0.6 * trigram_ratio
    return bigram_ratio


def _distinctive_words(query_words: set[str], idf: dict[str, float]) -> list[str]:
    """The query's rarest/most informative words — used to seed a literal-match
    lexical search so a chunk isn't missed just because the (noisy) dense embedding
    happened to rank it outside the initial vector-search pool."""
    candidates = [w for w in query_words if w not in QUESTION_STOPWORDS and idf.get(w, 0.0) >= DISTINCTIVE_IDF_MIN]
    candidates.sort(key=lambda w: idf.get(w, 0.0), reverse=True)
    return candidates[:DISTINCTIVE_WORD_LIMIT]


async def retrieve(
    session: AsyncSession,
    query: str,
    lang: str = "ar",
    top_k: int = 5,
) -> list[RetrievedChunk]:
    settings = get_settings()
    embedder = get_embedding_client()
    idf_stats = load_idf_stats()
    idf = idf_stats["idf"]
    max_idf = idf_stats["max_idf"]

    # Query expansion: widens recall for known vocabulary-mismatch cases (e.g. the
    # query "أركان الإسلام" vs. the hadith's own wording "بني الإسلام على خمس") —
    # see src/assistant/concept_expansion.py. Every variant is embedded, tokenized,
    # and used to build the candidate pool; final scoring below takes the *best*
    # match across all variants per chunk, so expansion only ever helps recall, it
    # never dilutes a chunk's score with an irrelevant variant.
    variants = expand_query(query)
    variant_tokens = [tokenize(v) for v in variants]
    variant_word_sets = [set(t) for t in variant_tokens]

    columns = (
        RagChunk.id,
        RagChunk.chunk_text,
        RagChunk.normalized_text,
        RagDocument.source_book,
        RagDocument.ref,
        RagDocument.lang,
    )
    pool_size = max(settings.rag_candidate_pool_size, top_k)

    branch_stmts = []
    all_zero_vector = True
    for variant, v_tokens, v_words in zip(variants, variant_tokens, variant_word_sets):
        v_embedding = await embedder.embed_text(variant)
        if any(v_embedding):
            all_zero_vector = False
        distance = RagChunk.embedding.cosine_distance(v_embedding)

        dense_stmt = (
            select(*columns, distance.label("distance"))
            .join(RagDocument, RagChunk.document_id == RagDocument.id)
            .where(RagDocument.lang == lang)
            .order_by(distance)
            .limit(pool_size)
        )
        branch_stmts.append(dense_stmt)

        distinctive_words = _distinctive_words(v_words, idf)
        distinctive_phrases = [
            g for g in (_ngrams(v_tokens, 3) + _ngrams(v_tokens, 2)) if _is_distinctive_ngram(g, idf)
        ]
        literal_terms = list(dict.fromkeys(distinctive_phrases + distinctive_words))
        if literal_terms:
            lexical_stmt = (
                select(*columns, distance.label("distance"))
                .join(RagDocument, RagChunk.document_id == RagDocument.id)
                .where(RagDocument.lang == lang, or_(*(RagChunk.normalized_text.contains(t) for t in literal_terms)))
                .limit(LEXICAL_CANDIDATE_LIMIT)
            )
            branch_stmts.append(lexical_stmt)

    logger.debug("retrieval query=%r variants=%s zero_vector=%s", query, variants, all_zero_vector)
    if all_zero_vector:
        logger.warning("retrieval query=%r produced an all-zero embedding vector for every variant", query)

    combined_stmt = union(*branch_stmts) if len(branch_stmts) > 1 else branch_stmts[0]
    rows = (await session.execute(combined_stmt)).all()

    # Group by chunk: keep the best (lowest) distance seen across any variant/branch,
    # and independently score lexical/phrase overlap against every variant, keeping
    # the best. A chunk only needs to match *one* variant well to rank well overall.
    best_by_chunk: dict[str, dict] = {}
    for chunk_id, chunk_text, chunk_normalized_text, source_book, ref, doc_lang, distance_value in rows:
        key = str(chunk_id)
        entry = best_by_chunk.get(key)
        if entry is None:
            entry = {
                "chunk_text": chunk_text,
                "normalized_text": chunk_normalized_text,
                "source_book": source_book,
                "ref": ref,
                "lang": doc_lang,
                "distance": distance_value,
            }
            best_by_chunk[key] = entry
        elif distance_value < entry["distance"]:
            entry["distance"] = distance_value

    candidates: list[RetrievedChunk] = []
    for chunk_id, entry in best_by_chunk.items():
        chunk_words = set(entry["normalized_text"].split())
        best_overlap = 0.0
        best_phrase_overlap = 0.0
        for v_tokens, v_words in zip(variant_tokens, variant_word_sets):
            overlap = _lexical_overlap_score(v_words, chunk_words, idf, max_idf)
            phrase_overlap = _phrase_overlap_score(v_tokens, entry["normalized_text"], idf)
            best_overlap = max(best_overlap, overlap)
            best_phrase_overlap = max(best_phrase_overlap, phrase_overlap)

        surah, start_ayah, end_ayah = parse_ref(entry["ref"])
        similarity = 1.0 - entry["distance"]
        score = (
            similarity
            + settings.rag_lexical_boost_weight * best_overlap
            + settings.rag_phrase_boost_weight * best_phrase_overlap
        )
        candidates.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                chunk_text=entry["chunk_text"],
                source_book=entry["source_book"],
                ref=entry["ref"],
                lang=entry["lang"],
                surah=surah,
                start_ayah=start_ayah,
                end_ayah=end_ayah,
                distance=entry["distance"],
                lexical_overlap=best_overlap,
                phrase_overlap=best_phrase_overlap,
                score=score,
            )
        )

    candidates.sort(key=lambda c: c.score, reverse=True)
    results = candidates[:top_k]

    logger.debug(
        "retrieval query=%r combined_pool=%d top_after_rerank=%s",
        query,
        len(candidates),
        [(r.ref, round(r.distance, 4), round(r.lexical_overlap, 4), round(r.phrase_overlap, 4), round(r.score, 4)) for r in results],
    )

    return results


def is_confident_match(
    results: list[RetrievedChunk],
    min_similarity: float | None = None,
    min_lexical_overlap: float | None = None,
) -> bool:
    """Gate against passing weakly-related chunks to the generator as if they were a
    real answer. Requires the top result to clear BOTH a minimum overall score AND a
    minimum lexical overlap — the overall score alone is unreliable here (an
    unrelated query can still score ~0.25-0.3 purely from noise in the hashing-trick
    dense embedding)."""
    if not results:
        return False
    settings = get_settings()
    score_threshold = min_similarity if min_similarity is not None else settings.rag_min_similarity_score
    overlap_threshold = min_lexical_overlap if min_lexical_overlap is not None else settings.rag_min_lexical_overlap
    top = results[0]
    return top.score >= score_threshold and top.lexical_overlap >= overlap_threshold


async def retrieve_by_verse(session: AsyncSession, surah: int, ayah: int, lang: str = "ar") -> list[RetrievedChunk]:
    """Metadata-constrained retrieval for an explicitly resolved verse (see
    src/assistant/verse_resolver.py) — returns ALL chunks belonging to documents
    whose ref covers (surah, ayah), instead of ranking by embedding similarity.
    A document's ref range ("112:1-4") can span multiple ayahs; "SURAH:" is always
    the exact prefix before ':', so a LIKE filter on it can't accidentally match a
    different surah (e.g. "1:%" cannot match "112:..." since position 2 differs).
    Deterministic metadata match, not a similarity ranking — score/distance are set
    to a fixed "perfect match" sentinel; downstream passage selection (see
    src/assistant/passage_selection.py) still finds the best explanatory sentence
    within whatever comes back."""
    stmt = (
        select(
            RagChunk.id,
            RagChunk.chunk_text,
            RagDocument.source_book,
            RagDocument.ref,
            RagDocument.lang,
        )
        .join(RagDocument, RagChunk.document_id == RagDocument.id)
        .where(RagDocument.lang == lang, RagDocument.ref.like(f"{surah}:%"))
    )
    rows = (await session.execute(stmt)).all()

    results: list[RetrievedChunk] = []
    for chunk_id, chunk_text, source_book, ref, doc_lang in rows:
        doc_surah, start_ayah, end_ayah = parse_ref(ref)
        if doc_surah == surah and start_ayah <= ayah <= end_ayah:
            results.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    chunk_text=chunk_text,
                    source_book=source_book,
                    ref=ref,
                    lang=doc_lang,
                    surah=doc_surah,
                    start_ayah=start_ayah,
                    end_ayah=end_ayah,
                    distance=0.0,
                    lexical_overlap=1.0,
                    phrase_overlap=1.0,
                    score=999.0,
                )
            )

    logger.debug("retrieve_by_verse surah=%d ayah=%d -> %d chunk(s)", surah, ayah, len(results))
    return results
