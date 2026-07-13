import json
import math
from collections import Counter
from pathlib import Path

from src.text_utils import extract_words

IDF_STATS_PATH = Path(__file__).parent / "idf_stats.json"

_idf_cache: dict | None = None


def tokenize(text: str) -> list[str]:
    return extract_words(text)


def build_idf_stats(texts: list[str]) -> dict:
    document_frequency: Counter[str] = Counter()
    for text in texts:
        document_frequency.update(set(tokenize(text)))

    n_docs = len(texts)
    idf = {word: math.log(n_docs / count) for word, count in document_frequency.items()}
    max_idf = max(idf.values()) if idf else 1.0
    return {"n_docs": n_docs, "idf": idf, "max_idf": max_idf}


def save_idf_stats(stats: dict) -> None:
    IDF_STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")


def load_idf_stats() -> dict:
    global _idf_cache
    if _idf_cache is None:
        if not IDF_STATS_PATH.exists():
            raise FileNotFoundError(f"{IDF_STATS_PATH} not found — run `python -m ingestion.build_idf` first.")
        _idf_cache = json.loads(IDF_STATS_PATH.read_text(encoding="utf-8"))
    return _idf_cache
