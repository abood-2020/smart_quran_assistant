import hashlib

from src.assistant.schemas import AskResponse
from src.assistant.version import ASSISTANT_VERSION
from src.text_utils import normalize_arabic
from src.middleware.rate_limiter import get_redis

CACHE_TTL_SECONDS = 60 * 60 * 24  # 1 day


def build_cache_key(question: str, lang: str) -> str:
    normalized_question = normalize_arabic(question.strip().lower())
    payload = "|".join(
        [
            normalized_question,
            lang,
            ASSISTANT_VERSION["model"],
            ASSISTANT_VERSION["embedding_model"],
            ASSISTANT_VERSION["prompt_version"],
            ASSISTANT_VERSION["corpus_version"],
        ]
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"assistant:cache:{digest}"


async def get_cached_answer(question: str, lang: str) -> AskResponse | None:
    redis = get_redis()
    raw = await redis.get(build_cache_key(question, lang))
    if raw is None:
        return None
    return AskResponse.model_validate_json(raw)


async def set_cached_answer(question: str, lang: str, response: AskResponse) -> None:
    redis = get_redis()
    await redis.set(build_cache_key(question, lang), response.model_dump_json(), ex=CACHE_TTL_SECONDS)
