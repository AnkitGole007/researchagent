"""
eval_harness/report.py
Console formatting + results/ persistence (E10) for Phase 1/2 output.
No metric computation here (that's metrics.py) -- purely presentation and I/O.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_RESULTS_DIR = Path(__file__).resolve().parent / "results"


def print_phase1_report(per_query: Dict[str, Dict[str, Any]]) -> None:
    """per_query: {query_id: {"ndcg": float, "recall": Optional[float], "n_candidates": int, "n_judged_relevant": int}}"""
    print(f"\n{'query_id':<20} {'NDCG@10':>8} {'Recall':>8} {'candidates':>11} {'relevant':>9}")
    print("-" * 60)
    for qid, r in per_query.items():
        recall_str = f"{r['recall']:.3f}" if r.get("recall") is not None else "n/a"
        print(f"{qid:<20} {r['ndcg']:>8.3f} {recall_str:>8} {r['n_candidates']:>11} {r['n_judged_relevant']:>9}")
    valid_ndcg = [r["ndcg"] for r in per_query.values()]
    if valid_ndcg:
        print("-" * 60)
        print(f"{'mean':<20} {sum(valid_ndcg) / len(valid_ndcg):>8.3f}")


def print_sweep_report(sweep_results: List[Dict[str, Any]]) -> None:
    """sweep_results: [{"config_label": str, "config": dict, "summary": {"mean":, "min":, "n_queries":}}, ...]"""
    print(f"\n{'config':<24} {'mean tau':>9} {'min tau':>9} {'n_queries':>10}")
    print("-" * 56)
    for entry in sweep_results:
        s = entry["summary"]
        mean_str = f"{s['mean']:.3f}" if s["mean"] is not None else "n/a"
        min_str = f"{s['min']:.3f}" if s["min"] is not None else "n/a"
        print(f"{entry['config_label']:<24} {mean_str:>9} {min_str:>9} {s['n_queries']:>10}")

    # E7: rank by worst-case, not mean alone -- a config with a higher mean but a
    # catastrophic single-query failure should not read as the winner.
    ranked = sorted(
        (e for e in sweep_results if e["summary"]["min"] is not None),
        key=lambda e: (e["summary"]["min"], e["summary"]["mean"]),
        reverse=True,
    )
    if ranked:
        print(f"\nBest by worst-case-first ranking: {ranked[0]['config_label']}")


def persist_sweep_results(sweep_results: List[Dict[str, Any]], label: str = "sweep") -> Path:
    """E10: sweep output must survive past one console session for later runs to
    compare against -- an "ongoing regression check" with nothing to check
    against isn't one."""
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Microsecond precision, not just seconds -- two persist calls in the same
    # second (realistic for back-to-back sweep runs) must still sort correctly
    # by filename regardless of label content.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = _RESULTS_DIR / f"{timestamp}_{label}.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"timestamp": timestamp, "results": sweep_results}, fh, indent=2)
    return path


def load_past_results() -> List[Dict[str, Any]]:
    """All persisted sweep runs, oldest first -- for comparing a new run against history."""
    if not _RESULTS_DIR.exists():
        return []
    runs = []
    for path in sorted(_RESULTS_DIR.glob("*.json")):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                runs.append(json.load(fh))
        except (OSError, json.JSONDecodeError):
            continue
    return runs
