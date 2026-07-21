"""Blind pairwise review + relevance-labeling infrastructure for the
minimum-Thinking quality validation (Sections 8 & 9 of the task spec). Pure,
dependency-free, no network -- safe to import and unit-test directly.

No independent human reviewer is available in this environment. The
"reviewer" role in this task is filled by the AI agent (Claude) itself,
which is explicitly and repeatedly disclosed in the final report -- this
module still enforces genuine blinding (the mapping is generated and held
separately from the scoring step) so the review process is procedurally
sound even though the reviewer is an LLM rather than a human.
"""

import random
from dataclasses import dataclass

VALID_RELEVANCE_SCORES = frozenset({0, 1, 2, 3})
VALID_PAIRWISE_VERDICTS = frozenset({"A_BETTER", "B_BETTER", "EQUIVALENT", "BOTH_INSUFFICIENT"})
VALID_CONFIDENCE_LEVELS = frozenset({"low", "medium", "high"})


class InvalidLabelError(ValueError):
    pass


def validate_relevance_score(score) -> int:
    if not isinstance(score, int) or isinstance(score, bool) or score not in VALID_RELEVANCE_SCORES:
        raise InvalidLabelError(f"relevance score must be one of {sorted(VALID_RELEVANCE_SCORES)}, got {score!r}")
    return score


def validate_pairwise_verdict(verdict: str) -> str:
    if verdict not in VALID_PAIRWISE_VERDICTS:
        raise InvalidLabelError(f"verdict must be one of {sorted(VALID_PAIRWISE_VERDICTS)}, got {verdict!r}")
    return verdict


def validate_confidence(level: str) -> str:
    if level not in VALID_CONFIDENCE_LEVELS:
        raise InvalidLabelError(f"confidence must be one of {sorted(VALID_CONFIDENCE_LEVELS)}, got {level!r}")
    return level


@dataclass(frozen=True)
class RelevanceLabel:
    position: int  # 1..12, within the frozen candidate list -- never a real chunk_id
    relevance: int  # 0-3, see VALID_RELEVANCE_SCORES
    authoritative: bool
    directly_citable: bool
    duplicate_or_redundant: bool
    adds_unique_evidence: bool
    potentially_misleading: bool
    correct_topic: bool
    notes: str = ""

    def __post_init__(self):
        validate_relevance_score(self.relevance)


@dataclass
class BlindPair:
    qid: str
    a_is_mode: str  # the REAL mode identity behind "System A" -- kept separate from the reviewer-facing sheet
    b_is_mode: str


def create_blind_pairs(qids: list[str], modes: tuple[str, str], seed: int) -> dict[str, BlindPair]:
    """For each qid, randomly assigns which of the two `modes` is "System A"
    vs "System B". Reversible: the returned mapping IS the decode key --
    callers must keep it separate from whatever sheet is shown to the
    reviewer during scoring, and only consult it after scoring is complete."""
    if len(modes) != 2:
        raise ValueError("create_blind_pairs requires exactly two modes to compare")
    rng = random.Random(seed)
    pairs = {}
    for qid in qids:
        ordered = list(modes)
        rng.shuffle(ordered)
        pairs[qid] = BlindPair(qid=qid, a_is_mode=ordered[0], b_is_mode=ordered[1])
    return pairs


@dataclass
class PairwiseReview:
    qid: str
    verdict: str  # one of VALID_PAIRWISE_VERDICTS
    confidence: str  # one of VALID_CONFIDENCE_LEVELS
    reason: str
    a_has_irrelevant_or_misleading: bool
    b_has_irrelevant_or_misleading: bool
    a_insufficient_evidence: bool
    b_insufficient_evidence: bool

    def __post_init__(self):
        validate_pairwise_verdict(self.verdict)
        validate_confidence(self.confidence)


def decode_pairwise_reviews(reviews: list[PairwiseReview], pairs: dict[str, BlindPair]) -> list[dict]:
    """Reveals the real mode identity behind each A/B verdict. Must only be
    called after all scoring is complete (Section 9: "Do not reveal the mode
    until scoring is completed")."""
    decoded = []
    for review in reviews:
        pair = pairs[review.qid]
        if review.verdict == "A_BETTER":
            winner = pair.a_is_mode
        elif review.verdict == "B_BETTER":
            winner = pair.b_is_mode
        else:
            winner = review.verdict  # EQUIVALENT or BOTH_INSUFFICIENT -- no winner
        decoded.append({
            "qid": review.qid, "a_is_mode": pair.a_is_mode, "b_is_mode": pair.b_is_mode,
            "verdict": review.verdict, "winner_mode": winner, "confidence": review.confidence,
            "reason": review.reason,
        })
    return decoded


def summarize_pairwise_reviews(decoded: list[dict], mode_a_name: str, mode_b_name: str) -> dict:
    counts = {mode_a_name: 0, mode_b_name: 0, "EQUIVALENT": 0, "BOTH_INSUFFICIENT": 0}
    for row in decoded:
        winner = row["winner_mode"]
        counts[winner] = counts.get(winner, 0) + 1
    total = len(decoded)
    return {
        "total": total,
        "counts": counts,
        "percentages": {k: (v / total * 100.0 if total else 0.0) for k, v in counts.items()},
    }
