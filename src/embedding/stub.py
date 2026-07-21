import hashlib
import math
from collections import Counter

from src.embedding.base import EmbeddingClient
from src.embedding.idf import load_idf_stats, tokenize


class StubEmbeddingClient(EmbeddingClient):
    """TF-IDF-weighted hashing-trick embedding for local development without GCP
    credentials. IDF statistics are precomputed from the ingested corpus (see
    ingestion/build_idf.py) and downweight words that are common across nearly every
    chunk (e.g. "عليه", "السلام", "من") while upweighting corpus-rare, distinctive
    words (e.g. "عيسى", "الصمد") — a real, if crude, bag-of-words retrieval signal.
    Still not true semantic understanding — swap for Vertex AI or a local
    sentence-transformers model for genuine semantic search.
    """

    provider_name = "stub"
    model_name = "stub"

    def __init__(self, dimension: int = 768):
        self.dimension = dimension
        stats = load_idf_stats()
        self._idf: dict[str, float] = stats["idf"]
        self._max_idf: float = stats["max_idf"]

    async def embed_texts(self, texts: list[str], *, task_type: str | None = None) -> list[list[float]]:
        # task_type is accepted for interface compatibility but ignored — the
        # hashing algorithm treats every text the same way regardless of intended use.
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        term_freqs = Counter(tokenize(text))

        vector = [0.0] * self.dimension
        for word, freq in term_freqs.items():
            # Words never seen in the corpus are treated as maximally distinctive.
            idf = self._idf.get(word, self._max_idf)
            weight = freq * idf

            digest = hashlib.sha256(word.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign * weight

        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]
