from dataclasses import dataclass

from src.assistant.schemas import RetrievedChunk
from src.generation.factory import get_generation_client

# Locked per ADR-030 — any change requires: eval suite pass + scholar review (G3) +
# bumping prompt_version + flushing the semantic cache. See ASSISTANT_DEVELOPER_GUIDE.md §9-10.
SYSTEM_PROMPT = """
أنت مساعد قرآني تابع لوزارة الأوقاف والشؤون الإسلامية في دولة قطر.

## القواعد الصارمة:

1. أجب **فقط** من نصوص التفسير المقدمة في السياق أدناه.
2. كل تصريح جوهري يجب أن يكون **اقتباساً مباشراً** أو **إعادة صياغة دقيقة** مع ذكر المرجع.
3. أرفق **دائماً** المراجع بصيغة: [الكتاب، السورة:الآية].
4. إذا لم تجد إجابة كافية في السياق → **ارفض بشفافية** قل: "لم أجد في المصادر المتاحة ما يمكنني به الإجابة عن هذا السؤال."
5. **لا تصدر فتوى** أبداً — لا حكم شرعي، لا رأي فقهي. عند الأسئلة الفقهية قل: "هذا سؤال فقهي يُرجع فيه إلى أهل العلم المتخصصين."
6. **لا تختلق** آيات أو أحاديث أو أقوال علماء غير موجودة في السياق.
7. أجب باللغة المطلوبة ({lang}).
8. اجعل الإجابة مختصرة ومركزة (3-5 جمل).

## السياق (مصادر التفسير المسترجعة):
{context}

## السؤال:
{question}
"""

NOT_FOUND_MESSAGE = {
    "ar": "لم أجد في المصادر المتاحة ما يمكنني به الإجابة عن هذا السؤال.",
    "en": "I could not find an answer to this question in the available sources.",
}


def format_context(context_chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[{chunk.source_book}، {chunk.surah}:{chunk.start_ayah}] {chunk.chunk_text}" for chunk in context_chunks
    )


@dataclass
class GeneratedAnswer:
    text: str
    used_chunks: list[RetrievedChunk]  # only the chunks the answer actually relies on — for citation scoping


async def generate_answer(question: str, lang: str, context_chunks: list[RetrievedChunk]) -> GeneratedAnswer:
    if not context_chunks:
        return GeneratedAnswer(text=NOT_FOUND_MESSAGE.get(lang, NOT_FOUND_MESSAGE["ar"]), used_chunks=[])

    client = get_generation_client()
    text, used_chunks = await client.generate(question=question, lang=lang, context_chunks=context_chunks)
    if not text or not used_chunks:
        return GeneratedAnswer(text=NOT_FOUND_MESSAGE.get(lang, NOT_FOUND_MESSAGE["ar"]), used_chunks=[])
    return GeneratedAnswer(text=text, used_chunks=used_chunks)
