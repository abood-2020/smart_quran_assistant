"""Pure, dependency-free comparison metrics for the minimum-Thinking quality
validation (scripts/benchmark_reranker_quality.py). No network, no DB, no
Gemini calls -- safe to import and unit-test directly.

Two metric families, kept explicitly distinct per the task's own instruction
not to conflate them:
  - PROXY/STABILITY metrics (jaccard_similarity, rank_biased_overlap,
    position_weighted_overlap, top_1_agreement, replaced_candidates,
    ordering_changes): compare two ranked lists to each other. These measure
    AGREEMENT, not correctness -- two modes can agree perfectly and both be
    wrong, or disagree and both be defensible.
  - GROUND-TRUTH metrics (precision_at_k_graded, mrr_first_relevant,
    ndcg_at_k_graded re-exported from src/retrieval_metrics): require actual
    human/LLM-assigned relevance labels (0-3) for the judged candidate pool.
    Only meaningful where labels exist -- callers must not compute these
    without a real relevance_by_id mapping.
"""

from collections.abc import Sequence

from src.retrieval_metrics import ndcg_at_k_graded, precision_at_k, reciprocal_rank

__all__ = [
    "jaccard_similarity",
    "rank_biased_overlap",
    "position_weighted_overlap",
    "top_1_agreement",
    "replaced_candidates",
    "ordering_changes",
    "precision_at_k_graded",
    "highly_relevant_precision_at_k",
    "mrr_first_relevant",
    "ndcg_at_k_graded",
]


# --- Proxy / stability metrics (agreement, NOT correctness) -----------------------------


def jaccard_similarity(list_a: Sequence[str], list_b: Sequence[str]) -> float:
    """|A ∩ B| / |A ∪ B|. Both empty is defined as 1.0 (trivially identical)."""
    set_a, set_b = set(list_a), set(list_b)
    union = set_a | set_b
    if not union:
        return 1.0
    return len(set_a & set_b) / len(union)


def rank_biased_overlap(list_a: Sequence[str], list_b: Sequence[str], p: float = 0.9) -> float:
    """Simplified, FINITE rank-biased overlap (Webber, Moffat & Zobel 2010),
    normalized over depth k = min(len(a), len(b)) rather than extrapolated to
    infinite depth -- both lists here are always exactly top-5, so
    extrapolation is unnecessary. RBO(p) = sum_{d=1}^{k} p^(d-1) * A_d,
    normalized by sum_{d=1}^{k} p^(d-1), where A_d = |top-d(a) ∩ top-d(b)| / d.
    Higher p weights deeper-rank agreement more; p=0.9 (the conventional
    default) means the top ~10 ranks dominate the score."""
    k = min(len(list_a), len(list_b))
    if k == 0:
        return 1.0
    seen_a: set[str] = set()
    seen_b: set[str] = set()
    weighted_sum = 0.0
    total_weight = 0.0
    for d in range(1, k + 1):
        seen_a.add(list_a[d - 1])
        seen_b.add(list_b[d - 1])
        agreement = len(seen_a & seen_b) / d
        weight = p ** (d - 1)
        weighted_sum += weight * agreement
        total_weight += weight
    return weighted_sum / total_weight if total_weight > 0 else 0.0


def position_weighted_overlap(list_a: Sequence[str], list_b: Sequence[str]) -> float:
    """Stricter than RBO: only counts a position as agreeing if the SAME item
    appears at the SAME rank in both lists (not just present-in-both-by-rank-d).
    Weighted by 1/rank, normalized by the maximum achievable score."""
    k = min(len(list_a), len(list_b))
    if k == 0:
        return 1.0
    score = sum(1.0 / d for d in range(1, k + 1) if list_a[d - 1] == list_b[d - 1])
    max_score = sum(1.0 / d for d in range(1, k + 1))
    return score / max_score if max_score > 0 else 0.0


def top_1_agreement(list_a: Sequence[str], list_b: Sequence[str]) -> bool:
    if not list_a or not list_b:
        return False
    return list_a[0] == list_b[0]


def replaced_candidates(list_a: Sequence[str], list_b: Sequence[str]) -> int:
    """Number of items in `list_a` not present in `list_b` (symmetric when
    both lists are the same length, as they always are here: exactly top_n)."""
    return len(set(list_a) - set(list_b))


def ordering_changes(list_a: Sequence[str], list_b: Sequence[str]) -> int:
    """Number of items common to both lists that appear at a different rank
    position in each."""
    common = set(list_a) & set(list_b)
    pos_a = {item: i for i, item in enumerate(list_a)}
    pos_b = {item: i for i, item in enumerate(list_b)}
    return sum(1 for item in common if pos_a[item] != pos_b[item])


# --- Ground-truth metrics (require real relevance labels) -------------------------------


def precision_at_k_graded(retrieved_ids: Sequence[str], relevance_by_id: dict[str, int], k: int, threshold: int) -> float:
    """Precision@k using a graded relevance labeling, thresholded at
    `threshold` (>= threshold counts as relevant). threshold=2 for
    "relevant-or-better" Precision@5; threshold=3 for
    highly-relevant-only Precision@5 (see highly_relevant_precision_at_k)."""
    relevant_ids = {cid for cid, rel in relevance_by_id.items() if rel >= threshold}
    return precision_at_k(retrieved_ids, relevant_ids, k)


def highly_relevant_precision_at_k(retrieved_ids: Sequence[str], relevance_by_id: dict[str, int], k: int) -> float:
    return precision_at_k_graded(retrieved_ids, relevance_by_id, k, threshold=3)


def mrr_first_relevant(retrieved_ids: Sequence[str], relevance_by_id: dict[str, int], threshold: int = 3) -> float:
    """Reciprocal rank of the first candidate with relevance >= threshold
    (default: highly relevant, i.e. score == 3, per the task's "MRR for the
    first highly relevant result")."""
    relevant_ids = {cid for cid, rel in relevance_by_id.items() if rel >= threshold}
    return reciprocal_rank(retrieved_ids, relevant_ids)
