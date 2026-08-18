"""
eval_harness/run_phase1_retrieval.py
Phase 1 (docs/eval-harness-design.md 3.3): runs the real retrieval pipeline for
each query in queries.yaml, judges relevance AND utility (E11 -- both needed so
Phase 2's weight sweep has real per-paper variance to work with, not a
mathematically-inert constant), and caches everything for Phase 2 to reuse.

Usage:
    python eval_harness/run_phase1_retrieval.py                          # all queries
    python eval_harness/run_phase1_retrieval.py --smoke                  # first 2 queries only (H.8)
    python eval_harness/run_phase1_retrieval.py --query-ids exact-token-lora   # just this one, overwrites its cache

Needs the same heavy ML environment as the backend (SPECTER2/CrossEncoder) --
run via the same Python used for backend/main.py (D:\\Anaconda\\python.exe per
.claude/launch.json), not .venv.
"""
import argparse
import json
import logging
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List

import yaml

_root = str(Path(__file__).resolve().parent.parent)
if _root not in sys.path:
    sys.path.insert(0, _root)

from backend.pipeline_core import Paper, scibert_classify_papers, select_embedding_candidates
from eval_harness import metrics
from eval_harness.judge import judge_relevance, judge_utility, validate_judge_config
from eval_harness.report import print_phase1_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_QUERIES_PATH = Path(__file__).resolve().parent / "queries.yaml"
_CACHE_DIR = Path(__file__).resolve().parent / "cache" / "retrieval"
RELEVANCE_THRESHOLD = metrics.RELEVANCE_THRESHOLD  # re-exported for convenience; metrics.py is the source of truth

# Full 2-year window -- the eval should see the same corpus a real "Last 2 Years"
# search would, not an artificially narrow slice (D4's retention cutoff).
_START_DATE = date.today() - timedelta(days=730)
_END_DATE = date.today()


def _load_queries() -> List[Dict[str, Any]]:
    with open(_QUERIES_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)["queries"]


def _paper_to_cache_dict(p: Paper) -> Dict[str, Any]:
    return {
        "paper_id": p.arxiv_id,
        "title": p.title,
        "abstract": p.abstract,
        "venue": p.venue,
        "citation_count": p.citation_count,
        "max_author_citations": p.max_author_citations,
        "author_count": p.author_count,
        "fields_of_study": p.fields_of_study,
        "enriched_at": p.enriched_at,
        "submitted_date": p.submitted_date.isoformat() if p.submitted_date else None,
        "focus_label": p.focus_label,
    }


def run_query(q: Dict[str, Any]) -> Dict[str, Any]:
    logger.info("Phase 1: running query %s -- %r", q["id"], q["brief"])
    candidates = select_embedding_candidates(
        query_brief=q["brief"], start_date=_START_DATE, end_date=_END_DATE,
    )
    classified = scibert_classify_papers(candidates)
    # Real pipeline output order (primary then secondary, already rank-sorted by
    # select_embedding_candidates/scibert_classify_papers) -- this IS what a real
    # search would show, kept exactly as-is for the retrieval metrics below.
    relevant_pool = [p for p in classified if p.focus_label in ("primary", "secondary")]
    logger.info("Phase 1: query %s -- %d candidates classified relevant", q["id"], len(relevant_pool))

    judge_input = [{"paper_id": p.arxiv_id, "title": p.title, "abstract": p.abstract} for p in relevant_pool]
    relevance = judge_relevance(q["brief"], q.get("expected_intent", "general"), judge_input)
    utility = judge_utility(q["brief"], judge_input)  # E11

    return {
        "query_id": q["id"],
        "brief": q["brief"],
        "expected_intent": q.get("expected_intent", "general"),
        "candidates": [_paper_to_cache_dict(p) for p in relevant_pool],
        "relevance_judgments": relevance,
        "utility_judgments": utility,
        "pipeline_order": [p.arxiv_id for p in relevant_pool],
    }


def write_cache(entry: Dict[str, Any]) -> Path:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _CACHE_DIR / f"{entry['query_id']}.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(entry, fh, indent=2)
    return path


def main(smoke: bool = False, query_ids: str = None) -> None:
    validate_judge_config()  # fail fast, before paying for any expensive retrieval (see judge.py docstring)
    queries = _load_queries()
    if query_ids:
        wanted = set(query_ids.split(","))
        queries = [q for q in queries if q["id"] in wanted]
        missing = wanted - {q["id"] for q in queries}
        if missing:
            raise SystemExit(f"Unknown query id(s): {sorted(missing)}")
        logger.info("Targeted mode: running %d queries only", len(queries))
    elif smoke:
        queries = queries[:2]
        logger.info("Smoke mode: running %d queries only", len(queries))

    per_query_report = {}
    for q in queries:
        try:
            entry = run_query(q)
        except Exception as exc:
            logger.error("Phase 1: query %s failed entirely: %s", q["id"], exc)
            continue
        path = write_cache(entry)
        logger.info("Phase 1: query %s cached -> %s", q["id"], path)

        ranked_ids = entry["pipeline_order"]
        relevance_scores = {pid: r["score"] for pid, r in entry["relevance_judgments"].items()}
        per_query_report[q["id"]] = {
            "ndcg": metrics.ndcg_at_k(ranked_ids, relevance_scores),
            "recall": metrics.recall_at_k(ranked_ids, relevance_scores, threshold=RELEVANCE_THRESHOLD),
            "n_candidates": len(ranked_ids),
            "n_judged_relevant": sum(1 for s in relevance_scores.values() if s >= RELEVANCE_THRESHOLD),
        }

    print_phase1_report(per_query_report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eval harness Phase 1: retrieval + relevance/utility judging")
    parser.add_argument("--smoke", action="store_true", help="Run only the first 2 queries (H.8)")
    parser.add_argument("--query-ids", default=None, help="Comma-separated query ids to run (default: all)")
    args = parser.parse_args()
    main(smoke=args.smoke, query_ids=args.query_ids)
