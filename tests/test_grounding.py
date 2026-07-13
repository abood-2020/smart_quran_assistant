from src.assistant.grounding import check_grounding
from src.assistant.schemas import RetrievedChunk


def make_chunk(text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="00000000-0000-0000-0000-000000000000",
        chunk_text=text,
        source_book="تفسير ابن كثير",
        ref="1:1",
        lang="ar",
        surah=1,
        start_ayah=1,
        end_ayah=1,
        distance=0.0,
        lexical_overlap=1.0,
        phrase_overlap=1.0,
        score=1.0,
    )


def test_grounded_when_answer_matches_context():
    chunks = [make_chunk("النص الأصلي من التفسير يشرح معنى الآية بالتفصيل الكامل")]
    answer = "النص الأصلي من التفسير يشرح معنى الآية بالتفصيل الكامل"
    assert check_grounding(answer, "ar", chunks) is True


def test_not_grounded_for_fabricated_answer():
    chunks = [make_chunk("النص الأصلي من التفسير يشرح معنى الآية بالتفصيل الكامل")]
    fake_answer = "هذا نص مختلق تماما لا علاقة له بالسياق المسترجع اطلاقا بكلمات غريبة عشوائية"
    assert check_grounding(fake_answer, "ar", chunks) is False


def test_refusal_message_is_trivially_grounded():
    refusal = "لم أجد في المصادر المتاحة ما يمكنني به الإجابة عن هذا السؤال."
    assert check_grounding(refusal, "ar", []) is True


def test_not_grounded_when_no_context_and_not_refusal():
    assert check_grounding("أي إجابة أخرى", "ar", []) is False
