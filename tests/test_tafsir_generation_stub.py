import pytest

from src.tafsir_generation_stub import StubGenerationProvider
from src.tafsir_rag import GroundingSource, format_grounded_context


def _source(label: str, text: str, ref: str = "255") -> GroundingSource:
    return GroundingSource(
        label=label, chunk_id=f"c-{label}", book_id=49, book_name="تفسير ابن كثير", surah_number=2,
        surah_name="البقرة", ayah_from=int(ref), ayah_to=int(ref), text=text, similarity=0.9,
    )


@pytest.mark.asyncio
async def test_stub_picks_most_relevant_labeled_source():
    sources = [
        _source("S1", "آية الكرسي من أعظم آيات القرآن وفيها توحيد الله وأسماؤه."),
        _source("S2", "سورة الإخلاص تعدل ثلث القرآن كما ورد في الحديث الشريف."),
    ]
    context = format_grounded_context(sources)
    provider = StubGenerationProvider()

    result = await provider.generate_grounded_answer(
        question="ما فضل آية الكرسي؟", context=context, source_labels=["S1", "S2"], language="ar"
    )

    assert result.sufficient_evidence is True
    assert result.cited_source_labels == ("S1",)
    assert "[S1]" in result.final_answer
    assert "آية الكرسي" in result.final_answer


@pytest.mark.asyncio
async def test_stub_returns_structured_success_response():
    sources = [_source("S1", "نص عن الزكاة وأحكامها في الإسلام.")]
    context = format_grounded_context(sources)
    provider = StubGenerationProvider()

    result = await provider.generate_grounded_answer(
        question="ما حكم الزكاة؟", context=context, source_labels=["S1"], language="ar"
    )
    assert len(result.claims) == 1
    assert result.claims[0].source_labels == ("S1",)
    assert result.language == "ar"


@pytest.mark.asyncio
async def test_stub_refuses_with_no_source_labels():
    provider = StubGenerationProvider()
    result = await provider.generate_grounded_answer(question="سؤال", context="", source_labels=[], language="ar")
    assert result.sufficient_evidence is False
    assert result.refusal_reason == "no_relevant_sources"
    assert result.cited_source_labels == ()


@pytest.mark.asyncio
async def test_stub_refuses_when_no_source_matches_question():
    sources = [_source("S1", "نص عن موضوع مختلف تماما لا علاقة له بالسؤال إطلاقا هنا.")]
    context = format_grounded_context(sources)
    provider = StubGenerationProvider()

    result = await provider.generate_grounded_answer(
        question="ما هو الترانزستور في الإلكترونيات؟", context=context, source_labels=["S1"], language="ar"
    )
    assert result.sufficient_evidence is False
    assert result.refusal_reason == "insufficient_source_detail"


@pytest.mark.asyncio
async def test_stub_never_cites_a_label_outside_the_allowed_list():
    sources = [_source("S1", "نص عن الصلاة وفضلها في الإسلام.")]
    context = format_grounded_context(sources)
    provider = StubGenerationProvider()

    result = await provider.generate_grounded_answer(
        question="ما فضل الصلاة؟", context=context, source_labels=["S1"], language="ar"
    )
    assert set(result.cited_source_labels).issubset({"S1"})


@pytest.mark.asyncio
async def test_stub_provider_identity_is_clearly_marked():
    provider = StubGenerationProvider()
    assert provider.provider_name == "stub"
    assert provider.model_name == "stub"
