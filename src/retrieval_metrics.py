"""Pure, dependency-free retrieval-quality metrics (binary relevance): used by
ingestion/evaluate_retrieval.py to compare dense/lexical/hybrid/hybrid+reranked
retrieval, and unit-tested directly with fixed lists (no DB, no embeddings).
All functions take `retrieved_ids` as an already-ranked sequence (best first)
and `relevant_ids` as an unordered set of ground-truth-relevant IDs.
"""

import math
from collections.abc import Sequence, Set


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float | None:
    """Fraction of all relevant IDs that appear in the top k. None (not 0.0) if
    there are no relevant IDs at all -- that's an undefined query, not a
    zero-recall result, and callers must not silently average it in as 0."""
    if not relevant_ids:
        return None
    hits = len(set(retrieved_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = len(set(top_k) & relevant_ids)
    return hits / len(top_k)


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Set[str]) -> float:
    """1/rank of the first relevant ID found, 0.0 if none of retrieved_ids are
    relevant. Averaging this over queries gives MRR."""
    for rank, candidate_id in enumerate(retrieved_ids, start=1):
        if candidate_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """1.0 if at least one relevant ID is in the top k, else 0.0."""
    return 1.0 if set(retrieved_ids[:k]) & relevant_ids else 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Binary-relevance NDCG@k (gain=1 for a relevant ID, 0 otherwise)."""
    if not relevant_ids:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, candidate_id in enumerate(retrieved_ids[:k], start=1)
        if candidate_id in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def ndcg_at_k_graded(retrieved_ids: Sequence[str], relevance_by_id: dict[str, int], k: int) -> float:
    """Graded-relevance NDCG@k, standard formula: gain = 2**rel - 1, discount =
    log2(rank + 1). `relevance_by_id` should cover the full judgment pool the
    IDCG is computed over (e.g. all 12 labeled candidates for a question) --
    IDs missing from it are treated as relevance 0, never as "unjudged"."""
    if not relevance_by_id or not any(v > 0 for v in relevance_by_id.values()):
        return 0.0
    dcg = sum(
        (2 ** relevance_by_id.get(candidate_id, 0) - 1) / math.log2(rank + 1)
        for rank, candidate_id in enumerate(retrieved_ids[:k], start=1)
    )
    ideal_order = sorted(relevance_by_id.values(), reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(ideal_order, start=1))
    return dcg / idcg if idcg > 0 else 0.0
