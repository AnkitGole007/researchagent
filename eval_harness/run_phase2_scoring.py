"""
eval_harness/run_phase2_scoring.py
Phase 2 (docs/eval-harness-design.md 3.4): reads Phase 1's cache, judges an
ideal impact-ordering once per query (cached, independent of weight config),
then sweeps Moneyball weight configs against it via Kendall's tau -- purely
in-process after the ordering judgment exists, no new retrieval or relevance
judging (E4's whole cost-efficiency point).

Usage:
    python eval_harness/run_phase2_scoring.py                        # baseline only
    python eval_harness/run_phase2_scoring.py --config-file X.json    # custom sweep

Config file format: a JSON list of {"label", "weight_fame", "weight_paper",
"weight_utility", "frac_zero_gate", "fame_decay_days"} objects (E6 -- these five
are the sweep's scope; cohort bucket boundaries are out of scope, see decision log).
"""
import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

_root = str(Path(__file__).resolve().parent.parent)
if _root not in sys.path:
    sys.path.insert(0, _root)

import backend.pipeline_core as pc
from eval_harness import metrics
from eval_harness.judge import judge_ordering, validate_judge_config
from eval_harness.report import persist_sweep_results, print_sweep_report

RELEVANCE_THRESHOLD = metrics.RELEVANCE_THRESHOLD

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_CACHE_RETRIEVAL_DIR = Path(__file__).resolve().parent / "cache" / "retrieval"
_CACHE_ORDERING_DIR = Path(__file__).resolve().parent / "cache" / "ordering"

DEFAULT_SWEEP_CONFIGS: List[Dict[str, Any]] = [
    {
        "label": "baseline (current production)",
        "weight_fame": pc.DEFAULT_MONEYBALL_WEIGHTS["weight_fame"],
        "weight_paper": pc.DEFAULT_MONEYBALL_WEIGHTS["weight_paper"],
        "weight_utility": pc.DEFAULT_MONEYBALL_WEIGHTS["weight_utility"],
        "frac_zero_gate": pc.PAPER_SIGNAL_FRAC_ZERO_GATE,
        "fame_decay_days": pc.FAME_DECAY_DAYS,
    },
]


def _load_phase1_cache() -> List[Dict[str, Any]]:
    if not _CACHE_RETRIEVAL_DIR.exists():
        return []
    entries = []
    for path in sorted(_CACHE_RETRIEVAL_DIR.glob("*.json")):
        with open(path, "r", encoding="utf-8") as fh:
            entries.append(json.load(fh))
    return entries


def _age_days(cached_paper: Dict[str, Any]) -> float:
    sd = cached_paper.get("submitted_date")
    if not sd:
        return 9999.0
    try:
        submitted = datetime.strptime(sd[:10], "%Y-%m-%d")
    except ValueError:
        return 9999.0
    return max((datetime.now() - submitted).days, 0)


def _reconstruct_minimal_paper(cached_paper: Dict[str, Any]) -> "pc.Paper":
    """Only the fields compute_impact() actually reads are real; everything
    else is a placeholder -- age is passed to compute_impact separately, not
    derived from Paper.submitted_date, so it doesn't need to round-trip here."""
    return pc.Paper(
        arxiv_id=cached_paper["paper_id"], title="", authors=[], email_domains=[],
        abstract="", submitted_date=None, pdf_url="", arxiv_url="",
        max_author_citations=cached_paper.get("max_author_citations", 0),
        citation_count=cached_paper.get("citation_count", 0),
        author_count=cached_paper.get("author_count", 1),
        fields_of_study=cached_paper.get("fields_of_study") or [],
        enriched_at=cached_paper.get("enriched_at", ""),
    )


def get_or_judge_ordering(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Caches by query_id, but validated against the actual relevant-paper-id
    set the ordering was judged over -- not just "a file with this name exists".
    Without this, re-running Phase 1 for a query (e.g. after a retrieval change)
    would silently compare the new candidates against a stale ordering judged
    on a different paper set; kendalls_tau only compares shared ids, so this
    would quietly shrink to a partial, misleading comparison instead of erroring."""
    query_id = entry["query_id"]
    cache_path = _CACHE_ORDERING_DIR / f"{query_id}.json"

    relevance = entry["relevance_judgments"]
    relevant_papers = [
        p for p in entry["candidates"]
        if relevance.get(p["paper_id"], {}).get("score", 0) >= RELEVANCE_THRESHOLD
    ]
    current_ids = sorted(p["paper_id"] for p in relevant_papers)

    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as fh:
            cached = json.load(fh)
        if cached.get("candidate_ids") == current_ids:
            return cached
        logger.info(
            "Phase 2: query %s's judged-relevant paper set changed since the cached "
            "ordering was judged -- re-judging instead of reusing a stale comparison.",
            query_id,
        )

    if len(relevant_papers) < 2:
        logger.warning("Phase 2: query %s has <2 judged-relevant papers, skipping ordering judgment", query_id)
        return None

    judge_input = [
        {
            "paper_id": p["paper_id"], "title": p["title"], "abstract": p["abstract"],
            "age_days": _age_days(p), "venue": p.get("venue"),
            "citation_count": p.get("citation_count", 0),
            "max_author_citations": p.get("max_author_citations", 0),
            "enriched_at": p.get("enriched_at", ""),
        }
        for p in relevant_papers
    ]
    result = judge_ordering(entry["brief"], judge_input)
    if result is not None:
        result["candidate_ids"] = current_ids
        _CACHE_ORDERING_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
    return result


def score_with_config(entry: Dict[str, Any], config: Dict[str, Any]) -> List[str]:
    """Moneyball's actual ordering of this query's judged-relevant papers under
    one weight config. E6: frac_zero_gate/fame_decay_days are module-level
    constants in pipeline_core.py (not compute_impact() parameters), so
    sweeping them means patching the module attribute for the duration of this
    call -- safe here since this script is single-threaded and sequential."""
    relevance = entry["relevance_judgments"]
    utility = entry["utility_judgments"]
    relevant_papers = [
        p for p in entry["candidates"]
        if relevance.get(p["paper_id"], {}).get("score", 0) >= RELEVANCE_THRESHOLD
    ]

    weights = {
        "weight_fame": config["weight_fame"],
        "weight_paper": config["weight_paper"],
        "weight_utility": config["weight_utility"],
    }
    original_gate = pc.PAPER_SIGNAL_FRAC_ZERO_GATE
    original_decay = pc.FAME_DECAY_DAYS
    pc.PAPER_SIGNAL_FRAC_ZERO_GATE = config.get("frac_zero_gate", original_gate)
    pc.FAME_DECAY_DAYS = config.get("fame_decay_days", original_decay)
    try:
        scored = []
        for p in relevant_papers:
            u = utility.get(p["paper_id"], {}).get("score")
            if u is None:
                continue  # no utility judgment obtained for this paper -- can't score it, don't fake one
            paper = _reconstruct_minimal_paper(p)
            score, _h_fame, _paper_used = pc.compute_impact(paper, _age_days(p), u, weights)
            if score is not None:
                scored.append((p["paper_id"], score))
    finally:
        pc.PAPER_SIGNAL_FRAC_ZERO_GATE = original_gate
        pc.FAME_DECAY_DAYS = original_decay

    scored.sort(key=lambda t: t[1], reverse=True)
    return [pid for pid, _ in scored]


def run_sweep(configs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    entries = _load_phase1_cache()
    if not entries:
        logger.error("Phase 2: no Phase 1 cache found -- run run_phase1_retrieval.py first.")
        return []

    orderings = {}
    for entry in entries:
        orderings[entry["query_id"]] = get_or_judge_ordering(entry)

    results = []
    for config in configs:
        per_query_tau: Dict[str, Optional[float]] = {}
        for entry in entries:
            ordering = orderings.get(entry["query_id"])
            if ordering is None:
                continue
            moneyball_order = score_with_config(entry, config)
            per_query_tau[entry["query_id"]] = metrics.kendalls_tau(moneyball_order, ordering["ranking"])
        results.append({
            "config_label": config["label"],
            "config": config,
            "summary": metrics.sweep_summary(per_query_tau),
            "per_query_tau": per_query_tau,
        })
    return results


def main(config_file: Optional[str] = None) -> None:
    validate_judge_config()  # fail fast, matching run_phase1_retrieval.py -- cheap even when every ordering is already cached
    if config_file:
        with open(config_file, "r", encoding="utf-8") as fh:
            configs = json.load(fh)
    else:
        configs = DEFAULT_SWEEP_CONFIGS

    results = run_sweep(configs)
    if not results:
        return
    print_sweep_report(results)
    path = persist_sweep_results(results)
    logger.info("Phase 2: sweep results persisted -> %s", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eval harness Phase 2: Moneyball weight/gate sweep")
    parser.add_argument("--config-file", default=None, help="JSON file with a list of weight configs to sweep (default: baseline only)")
    args = parser.parse_args()
    main(config_file=args.config_file)
