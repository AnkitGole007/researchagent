"""
data_pipeline/compute_cohort_stats.py
Phase 4.0: precompute percentile cohorts for Moneyball's h_fame/h_paper terms
(moneyball-cross-domain-design.md 3.1). Scans the corpus once, buckets every
paper by (field_group, author_count_bucket) for fame and (field_group, age_bucket)
for the paper's own citation signal, and writes a value->count histogram per
cohort to the small `cohort_stats` LanceDB table. Bucket boundaries are shared
verbatim with backend/pipeline_core.py's read-time scoring code (imported, not
copied) -- they must never drift.

Meant to run periodically (daily/weekly, matching Phase 3's refresh cadence) --
cohort distributions shift slowly, so this doesn't need to run per-search.

Usage:
    python data_pipeline/compute_cohort_stats.py --local <path>
    python data_pipeline/compute_cohort_stats.py   # R2
    Reads the v2 tables and writes cohort_stats_v2. PAPERS_TABLE=papers does the old ones
"""
import argparse
import json
import logging
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

_root = str(Path(__file__).resolve().parent.parent)
if _root not in sys.path:
    sys.path.insert(0, _root)

from data_pipeline.schema import (
    V2_TABLE_NAME, connect_lancedb, get_or_create_papers_table, get_or_create_cohort_stats_table, query_table, use_v2,
)
from backend.pipeline_core import author_count_bucket, age_bucket_label, classify_field_group

logger = logging.getLogger(__name__)


def _sorted_histogram(counter: Counter) -> List[List[int]]:
    return [[int(v), int(c)] for v, c in sorted(counter.items())]


def load_v2_rows(db):
    """papers_v2 joined to paper_signals, under the column names compute_cohorts reads."""
    papers = query_table(db.open_table(V2_TABLE_NAME), columns=["work_id", "author_count", "pub_date"])
    signals = query_table(db.open_table("paper_signals"), columns=["work_id", "citation_count", "max_author_citations"])
    df = papers.merge(signals, on="work_id", how="left")
    df["submitted_date"] = df.pop("pub_date").astype(str)
    df[["citation_count", "max_author_citations"]] = df[["citation_count", "max_author_citations"]].fillna(0)
    df["fields_of_study"] = "[]"
    return df


def compute_cohorts(papers_table, df=None) -> Dict[str, dict]:
    if df is None:
        df = query_table(
            papers_table,
            columns=["author_count", "max_author_citations", "citation_count", "submitted_date", "fields_of_study"],
        )
    if df.empty:
        return {}

    now = datetime.now()
    fame_raw: Dict[Tuple[str, str], Counter] = {}
    paper_raw: Dict[Tuple[str, str], Counter] = {}
    fame_by_field: Dict[str, Counter] = {}
    paper_by_field: Dict[str, Counter] = {}
    fame_global = Counter()
    paper_global = Counter()

    for row in df.itertuples(index=False):
        fg = classify_field_group(row.fields_of_study)
        ac_bucket = author_count_bucket(int(row.author_count or 0))
        mac = int(row.max_author_citations or 0)
        fame_raw.setdefault((fg, ac_bucket), Counter())[mac] += 1
        fame_by_field.setdefault(fg, Counter())[mac] += 1
        fame_global[mac] += 1

        try:
            submitted = datetime.strptime((row.submitted_date or "")[:10], "%Y-%m-%d")
        except ValueError:
            continue  # unparseable date -- excluded from the age-bucketed cohort only, not fame
        age_days = max((now - submitted).days, 0)
        ab = age_bucket_label(age_days)
        cc = int(row.citation_count or 0)
        paper_raw.setdefault((fg, ab), Counter())[cc] += 1
        paper_by_field.setdefault(fg, Counter())[cc] += 1
        paper_global[cc] += 1

    cohorts: Dict[str, dict] = {}
    for (fg, bucket), counter in fame_raw.items():
        cohorts[f"fame:{fg}|{bucket}"] = {"n": sum(counter.values()), "histogram": _sorted_histogram(counter)}
    for fg, counter in fame_by_field.items():
        cohorts[f"fame:{fg}|any"] = {"n": sum(counter.values()), "histogram": _sorted_histogram(counter)}
    cohorts["fame:global|any"] = {"n": sum(fame_global.values()), "histogram": _sorted_histogram(fame_global)}

    for (fg, bucket), counter in paper_raw.items():
        cohorts[f"paper:{fg}|{bucket}"] = {"n": sum(counter.values()), "histogram": _sorted_histogram(counter)}
    for fg, counter in paper_by_field.items():
        cohorts[f"paper:{fg}|any"] = {"n": sum(counter.values()), "histogram": _sorted_histogram(counter)}
    cohorts["paper:global|any"] = {"n": sum(paper_global.values()), "histogram": _sorted_histogram(paper_global)}

    return cohorts


def write_cohort_stats(stats_table, cohorts: Dict[str, dict]) -> int:
    if not cohorts:
        return 0
    now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    rows = [
        {
            "cohort_key": key,
            "n": data["n"],
            "histogram_json": json.dumps(data["histogram"]),
            "computed_at": now_iso,
        }
        for key, data in cohorts.items()
    ]
    # Full overwrite each run -- cohort keys can appear/disappear as the corpus
    # changes (e.g. a bucket that had zero papers last run), so a stale key from
    # a prior run must not survive a merge_insert that only touches matched keys.
    stats_table.merge_insert("cohort_key") \
        .when_matched_update_all() \
        .when_not_matched_insert_all() \
        .when_not_matched_by_source_delete() \
        .execute(rows)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute Moneyball cohort percentile stats (Phase 4.0)")
    parser.add_argument("--local", default=None, metavar="PATH", help="Local LanceDB path (for testing)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    db = connect_lancedb(args.local)
    papers_table = db.open_table(V2_TABLE_NAME) if use_v2() else get_or_create_papers_table(db)
    stats_table = get_or_create_cohort_stats_table(db)

    logger.info("Computing cohort stats from %d papers...", papers_table.count_rows())
    cohorts = compute_cohorts(papers_table, load_v2_rows(db) if use_v2() else None)
    written = write_cohort_stats(stats_table, cohorts)
    logger.info("Cohort stats complete: %d cohorts written.", written)

    if written == 0:
        logger.error("Cohort stats: 0 cohorts computed -- treating as a failure.")
        sys.exit(1)
