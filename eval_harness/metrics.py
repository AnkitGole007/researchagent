"""
eval_harness/metrics.py
Pure functions -- no network, no I/O. Retrieval-quality metrics from
Phase 1's relevance judgments (docs/eval-harness-design.md 3.3), and a
ranking-agreement metric for Phase 2's Moneyball-vs-judge comparison (3.4).

No scipy dependency (not already in requirements.txt) -- Kendall's tau-a
over up to ~20 items is a handful of lines, not worth a new dependency
(ponytail: stdlib/already-installed before reaching for a new package).
"""
import math
from typing import Dict, List, Optional, Sequence

# Shared "judged relevant" bar -- both run_phase1_retrieval.py (reporting) and
# run_phase2_scoring.py (deciding which papers to score/order) need the same
# threshold; defined once here rather than one script importing it from the
# other's runnable-script module.
RELEVANCE_THRESHOLD = 6.0


def ndcg_at_k(ranked_paper_ids: Sequence[str], relevance_by_id: Dict[str, float], k: int = 10) -> float:
    """
    Graded-relevance NDCG@k. ranked_paper_ids is the pipeline's actual output
    order; relevance_by_id is the judge's 0-10 score per paper (a paper absent
    from relevance_by_id -- the judge never placed it -- counts as 0, since
    the ideal ordering below is built from the same dict and would rank it
    last anyway).
    """
    def _dcg(ids):
        return sum(
            relevance_by_id.get(pid, 0.0) / math.log2(i + 2)
            for i, pid in enumerate(ids[:k])
        )
    ideal_order = sorted(relevance_by_id, key=lambda pid: relevance_by_id[pid], reverse=True)
    ideal = _dcg(ideal_order)
    if ideal == 0:
        return 0.0
    return _dcg(list(ranked_paper_ids)) / ideal


def recall_at_k(
    ranked_paper_ids: Sequence[str], relevance_by_id: Dict[str, float],
    threshold: float = RELEVANCE_THRESHOLD, k: int = 150,
) -> Optional[float]:
    """Fraction of judge-relevant papers (score >= threshold) that appear
    anywhere in the pipeline's top-k. None (not 0.0) when the judge found
    nothing relevant in this cohort at all -- recall is undefined there,
    not zero."""
    relevant = {pid for pid, s in relevance_by_id.items() if s >= threshold}
    if not relevant:
        return None
    found = set(list(ranked_paper_ids)[:k]) & relevant
    return len(found) / len(relevant)


def kendalls_tau(order_a: Sequence[str], order_b: Sequence[str]) -> Optional[float]:
    """
    Kendall's tau-a between two rankings of the SAME item set (order matters,
    ties within one ranking are just not present since both inputs are
    already-sorted id lists). Used to compare Moneyball's actual score
    ordering against the judge's ideal ordering (3.4) -- 1.0 = identical
    order, -1.0 = exactly reversed, 0.0 = no relationship.

    None if the two orders don't cover the same item set, or fewer than 2
    shared items (a correlation needs at least 2 pairs to be meaningful).
    """
    shared = set(order_a) & set(order_b)
    if len(shared) < 2:
        return None
    rank_a = {pid: i for i, pid in enumerate(order_a) if pid in shared}
    rank_b = {pid: i for i, pid in enumerate(order_b) if pid in shared}
    items = list(shared)

    concordant = discordant = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            sign_a = rank_a[a] - rank_a[b]
            sign_b = rank_b[a] - rank_b[b]
            product = sign_a * sign_b
            if product > 0:
                concordant += 1
            elif product < 0:
                discordant += 1
            # product == 0 only if sign_a or sign_b is 0, impossible here
            # since rank_a/rank_b are unique per item -- no tie case to skip.

    total_pairs = concordant + discordant
    if total_pairs == 0:
        return None
    return (concordant - discordant) / total_pairs


def sweep_summary(per_query_tau: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """
    E7: report both mean and worst-case correlation across queries for one
    weight config, not mean alone -- a config that wins on average but fails
    badly on 1-2 queries is exactly the per-query fairness failure the
    cross-domain Moneyball redesign was built to avoid.
    """
    valid = [t for t in per_query_tau.values() if t is not None]
    if not valid:
        return {"mean": None, "min": None, "n_queries": 0}
    return {"mean": sum(valid) / len(valid), "min": min(valid), "n_queries": len(valid)}
