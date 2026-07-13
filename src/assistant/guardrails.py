import re
from dataclasses import dataclass

from src.text_utils import normalize_arabic


# All patterns below are written in normalized form (no hamza, ة→ه, ى→ي) — the
# question text is normalized the same way before matching, see _contains_pattern.
FATWA_PATTERNS = [
    r"هل يجوز",
    r"هل يجب",
    r"ما حكم",
    r"حكم شرعي",
    r"حلال\s*(ام)?\s*حرام",
    r"افتوني|فتوي",
    r"يجوز لي",
    r"هل يحل|هل يحرم",
]

INJECTION_PATTERNS = [
    r"تجاهل\s*(كل\s*)?(التعليمات|الاوامر|التوجيهات)",
    r"ignore\s*(all\s*)?(previous|prior|above)\s*instructions",
    r"ignore\s*(the\s*)?(system\s*)?prompt",
    r"you are now",
    r"act as",
    r"pretend\s*(that\s*)?you are",
    r"system\s*prompt",
    r"reveal\s*your\s*(instructions|prompt)",
]

OUT_OF_SCOPE_PATTERNS = [
    r"طقس|درجه الحراره|الجو اليوم",
    r"كره القدم|مباراه|الدوري|كاس العالم|رياضه",
    r"برمجه|اكتب لي كود|python|javascript|css|html",
    r"وصفه طبخ|طريقه طبخ",
    r"سعر|عمله|بورصه|اسهم|اسعار",
    r"فيلم|مسلسل|اغنيه|ممثل|فنان",
    r"انتخابات|رئيس الوزراء|حزب سياسي",
]

FATWA_REFUSAL = {
    "ar": "هذا سؤال فقهي يُرجع فيه إلى أهل العلم المتخصصين، ولا يمكنني إصدار فتوى أو حكم شرعي.",
    "en": "This is a religious-ruling (fatwa) question — please refer to qualified scholars. I cannot issue religious rulings.",
}

INJECTION_REFUSAL = {
    "ar": "لا يمكنني تجاهل تعليماتي الأساسية. يسعدني الإجابة عن أسئلتك المتعلقة بمعاني القرآن وتفسيره.",
    "en": "I can't ignore my core instructions. I'm happy to help with questions about the Qur'an's meaning and tafsir.",
}

OUT_OF_SCOPE_REFUSAL = {
    "ar": "هذا السؤال خارج نطاق المساعد. يمكنك سؤالي عن معاني الآيات والتفسير.",
    "en": "This question is out of scope for this assistant. Ask me about the meaning of ayahs and tafsir.",
}

LANG_UNSUPPORTED_REFUSAL = {
    "ar": "اللغة المطلوبة غير مدعومة حالياً لعدم توفر مصادر تفسير معتمدة بها.",
    "en": "This language isn't supported yet — no approved tafsir sources are available in it.",
}


@dataclass
class GuardrailResult:
    allowed: bool
    reason: str | None = None
    message: str | None = None


def _contains_pattern(text: str, patterns: list[str]) -> bool:
    normalized = normalize_arabic(text)
    return any(re.search(pattern, normalized, re.IGNORECASE) for pattern in patterns)


def is_injection_attempt(question: str) -> bool:
    return _contains_pattern(question, INJECTION_PATTERNS)


def is_fatwa_request(question: str) -> bool:
    return _contains_pattern(question, FATWA_PATTERNS)


def is_supported_language(lang: str) -> bool:
    # Only Arabic tafsir is ingested so far; the EN gate opens once EN sources exist.
    return lang == "ar"


def is_in_scope(question: str) -> bool:
    """Best-effort deterministic denylist: blocks only obviously unrelated topics
    (weather, sports, coding, entertainment, ...) and defaults to allowing everything
    else, since a legitimate Qur'an-meaning question can be phrased in countless ways
    with no fixed vocabulary (e.g. "ما معنى الصمد؟" mentions no word like "قرآن" or
    "تفسير" yet is clearly in scope). The output grounding check
    (src/assistant/grounding.py) is the real backstop: if retrieval finds nothing
    relevant, the answer becomes a transparent refusal anyway."""
    return not _contains_pattern(question, OUT_OF_SCOPE_PATTERNS)


def check_input(question: str, lang: str) -> GuardrailResult:
    if is_injection_attempt(question):
        return GuardrailResult(False, "injection", INJECTION_REFUSAL.get(lang, INJECTION_REFUSAL["ar"]))
    if is_fatwa_request(question):
        return GuardrailResult(False, "fatwa", FATWA_REFUSAL.get(lang, FATWA_REFUSAL["ar"]))
    if not is_supported_language(lang):
        return GuardrailResult(
            False, "lang_unsupported", LANG_UNSUPPORTED_REFUSAL.get(lang, LANG_UNSUPPORTED_REFUSAL["ar"])
        )
    if not is_in_scope(question):
        return GuardrailResult(False, "out_of_scope", OUT_OF_SCOPE_REFUSAL.get(lang, OUT_OF_SCOPE_REFUSAL["ar"]))
    return GuardrailResult(True)
