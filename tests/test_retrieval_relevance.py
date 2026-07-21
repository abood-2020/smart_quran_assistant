"""Retrieval relevance regression tests.

These pin down the exact bug found and fixed in this session: the tokenizer let
punctuation corrupt IDF weighting, and the initial dense-only candidate pool could
miss a literal keyword match entirely (a chunk defining "الفتيل" ranked >200th by
raw vector distance despite being the textbook-correct answer). Both are now fixed
in src/assistant/retriever.py — this file guards against regressing either one.

Queries are in Arabic since the ingested corpus (Tafsir Ibn Kathir) is Arabic-only;
English-language queries are rejected earlier by the input guardrail's language gate
(see tests/test_api.py::test_ask_rejects_unsupported_language) and never reach
retrieval, so they're out of scope here.
"""

import pytest

from src.assistant.retriever import is_confident_match, retrieve
from src.db.session import async_session_factory


async def _refs(query: str, top_k: int = 5) -> list[str]:
    async with async_session_factory() as session:
        results = await retrieve(session, query=query, lang="ar", top_k=top_k)
        return [r.ref for r in results]


async def _top_chunk_text(query: str) -> str:
    async with async_session_factory() as session:
        results = await retrieve(session, query=query, lang="ar", top_k=1)
        return results[0].chunk_text


@pytest.mark.asyncio
async def test_as_samad_returns_al_ikhlas_not_al_isra():
    refs = await _refs("ما معنى الصمد؟")
    assert refs[0] == "112:1-4", f"expected Al-Ikhlas (112:1-4) on top, got {refs}"
    assert "17:71-72" not in refs, f"unrelated Al-Isra chunk leaked into top results: {refs}"


@pytest.mark.asyncio
async def test_tafsir_allah_as_samad_returns_al_ikhlas():
    # 2:116-117 legitimately quotes the full Al-Ikhlas verse verbatim as a
    # cross-reference while discussing a different ayah — both it and 112:1-4 are
    # genuinely on-topic, so either may rank first; what matters is Al-Ikhlas's own
    # detailed tafsir is near the top, not buried by an unrelated hard negative.
    refs = await _refs("تفسير الله الصمد", top_k=2)
    assert "112:1-4" in refs


@pytest.mark.asyncio
async def test_verbatim_ayah_quote_returns_its_own_verse():
    refs = await _refs("ما معنى يوم ندعو كل أناس بإمامهم")
    assert refs[0] == "17:71-72"


@pytest.mark.asyncio
async def test_al_fatil_definition_is_found_via_lexical_fallback():
    """Regression test for the specific bug: without the hybrid lexical candidate
    fetch, a chunk defining "الفتيل" never even entered the candidate pool (ranked
    >200th by raw vector distance alone) and so no amount of reranking could
    surface it.

    Asserts on chunk *content* rather than a pinned ref/chunk-id on purpose: Ibn
    Kathir explains الفتيل at 4:49 (the fullest version, citing six scholars:
    Ibn Abbas, Mujahid, Ikrimah, Ata, Al-Hasan, Qatadah) and cross-references it
    briefly again at 17:71 and 4:124 ("قد تقدم..." / "has already been
    mentioned..."). Pinning to one specific ref/chunk-id ties this test to
    incidental chunk-boundary placement (verified to shift which of these three
    the additive scorer ranks first after a chunking-algorithm change); asserting
    the returned top chunk actually contains the defining phrase is the real
    invariant and survives future re-chunking."""
    top_text = await _top_chunk_text("ما معنى الفتيل")
    assert "الفتيل" in top_text
    assert "شق النواة" in top_text or "الخيط" in top_text


@pytest.mark.asyncio
async def test_unrelated_query_is_rejected_by_confidence_gate():
    async with async_session_factory() as session:
        results = await retrieve(session, query="ما هو الترانزستور في الإلكترونيات؟", lang="ar", top_k=5)
    assert is_confident_match(results) is False


@pytest.mark.asyncio
async def test_relevant_query_passes_confidence_gate():
    async with async_session_factory() as session:
        results = await retrieve(session, query="ما معنى الصمد؟", lang="ar", top_k=5)
    assert is_confident_match(results) is True


@pytest.mark.asyncio
async def test_pillars_of_islam_finds_the_hadith_via_concept_expansion():
    """The query "أركان الإسلام الخمسة" uses modern paraphrase vocabulary; the
    corpus only has the hadith's own wording ("بني الإسلام على خمس"). Pure
    lexical/phrase matching on the query's own words can't bridge that gap — this
    is what src/assistant/concept_expansion.py's alias dictionary is for. The
    complete enumeration exists in a single chunk (ref 2:3 / 21:30-33), so this
    should resolve as a confident, correct match, not "insufficient evidence"."""
    async with async_session_factory() as session:
        results = await retrieve(session, query="ما هي أركان الإسلام الخمسة؟", lang="ar", top_k=5)
    assert is_confident_match(results) is True
    assert {results[0].ref, results[1].ref} & {"2:3", "21:30-33", "2:190-193"}


@pytest.mark.asyncio
async def test_pillars_of_islam_short_and_long_query_equivalence():
    """Regression test: short/long/imperative phrasings of the same question must
    resolve to the same correct evidence, not fundamentally different results."""
    queries = ["أركان الإسلام", "ما هي أركان الإسلام؟", "ما هي أركان الإسلام الخمسة", "اذكر أركان الإسلام"]
    async with async_session_factory() as session:
        top_refs = []
        for q in queries:
            results = await retrieve(session, query=q, lang="ar", top_k=3)
            assert is_confident_match(results) is True, f"{q!r} should confidently resolve"
            top_refs.append(results[0].ref)
    assert len(set(top_refs)) == 1, f"expected the same top chunk across phrasings, got {top_refs}"


@pytest.mark.asyncio
async def test_five_mountains_hard_negative_still_rejected_after_expansion():
    """Query expansion must widen recall without resurrecting the original hard
    negative (a Musa passage mentioning "أولي العزم الخمسة") at the top."""
    async with async_session_factory() as session:
        results = await retrieve(session, query="ما هي أركان الإسلام الخمسة؟", lang="ar", top_k=5)
    assert "19:51-53" not in [r.ref for r in results[:2]]
