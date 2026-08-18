"""
data_pipeline/refresh_openalex.py
Phase 3.2: OpenAlex refresh pass -- corpus-keyed (not date-keyed), age-tiered,
per-run capped. Backfills citation_count and venue (from primary_location, which
catches a preprint's acceptance to a conference/journal after the arXiv version
was ingested) via batched DOI lookups.

OpenAlex's from_updated_date filter requires a paid tier (confirmed Phase 0,
docs/PLAN.md 0.3: HTTP 429 "Plan upgrade required"). This polls our own corpus's
DOIs in batches instead -- the fallback the design named up front, now the only
path. Needs OPENALEX_API_KEY (required since Feb 2026, already in .env).

Usage:
    python data_pipeline/refresh_openalex.py --local <path>   # testing
    python data_pipeline/refresh_openalex.py --limit 5000     # R2, per-run cap
"""
import argparse
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

_root = str(Path(__file__).resolve().parent.parent)
if _root not in sys.path:
    sys.path.insert(0, _root)

from data_pipeline.schema import (
    connect_lancedb, get_or_create_papers_table, query_table, _escape_sql,
)

load_dotenv()
logger = logging.getLogger(__name__)

_OPENALEX_URL = "https://api.openalex.org/works"
_BATCH_SIZE = 50  # OpenAlex pipe-OR filter batch size
REFRESH_MAX_AGE_DAYS = 730  # 2-year retention window (D4) -- nothing beyond it is ever queried
DEFAULT_RUN_CAP = 5000  # per-run row cap (design doc 5D: "daily, per-run row cap")


@retry(stop=stop_after_attempt(4), wait=wait_exponential(min=2, max=30), reraise=True)
def _fetch_json(params: dict, timeout: int = 30) -> dict:
    r = requests.get(_OPENALEX_URL, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def select_refresh_candidates(table, limit: int = DEFAULT_RUN_CAP, max_age_days: int = REFRESH_MAX_AGE_DAYS) -> list:
    """Least-recently-refreshed rows with a resolvable DOI, within the retention window."""
    cutoff = (datetime.now() - timedelta(days=max_age_days)).strftime("%Y-%m-%d")
    df = query_table(
        table,
        filter=f"doi IS NOT NULL AND doi != '' AND submitted_date >= '{cutoff}'",
        columns=["arxiv_id", "doi", "openalex_refreshed_at"],
    )
    if df.empty:
        return []
    df = df.sort_values("openalex_refreshed_at").head(limit)  # "" (never refreshed) sorts first
    return list(zip(df["arxiv_id"].tolist(), df["doi"].tolist()))


def refresh_from_openalex(table, api_key: Optional[str] = None, limit: int = DEFAULT_RUN_CAP) -> int:
    """
    Batch-query OpenAlex by DOI for citation_count and primary_location (venue),
    merge into the corpus. Every row this pass touches gets openalex_refreshed_at
    stamped regardless of outcome, so a DOI OpenAlex has no record for stops being
    re-queried every run (same fix shape as enrich_author_citations's F3 fix).
    """
    resolved_key = api_key or os.getenv("OPENALEX_API_KEY")
    if not resolved_key:
        logger.error("OpenAlex refresh: OPENALEX_API_KEY not set -- required since Feb 2026. Skipping.")
        return 0

    candidates = select_refresh_candidates(table, limit=limit)
    if not candidates:
        logger.info("OpenAlex refresh: no papers due for refresh.")
        return 0

    logger.info("OpenAlex refresh: %d papers due for refresh (cap %d).", len(candidates), limit)

    today = datetime.now().strftime("%Y-%m-%d")
    updates_made = 0

    for i in range(0, len(candidates), _BATCH_SIZE):
        chunk = candidates[i : i + _BATCH_SIZE]
        doi_by_id = dict(chunk)
        filter_val = "|".join(f"https://doi.org/{doi}" for doi in doi_by_id.values())
        params = {
            "filter": f"doi:{filter_val}",
            "per-page": _BATCH_SIZE,
            "select": "doi,cited_by_count,primary_location",
            "api_key": resolved_key,
        }

        try:
            data = _fetch_json(params)
            by_doi = {}
            for work in data.get("results") or []:
                raw_doi = (work.get("doi") or "").replace("https://doi.org/", "").lower()
                if raw_doi:
                    by_doi[raw_doi] = work

            ids_in = ", ".join(f"'{_escape_sql(aid)}'" for aid in doi_by_id)
            existing_df = query_table(table, filter=f"arxiv_id IN ({ids_in})")
            rows_to_write = []
            for _, row in existing_df.iterrows():
                merged = row.to_dict()
                work = by_doi.get((merged.get("doi") or "").lower())
                if work:
                    cited = work.get("cited_by_count")
                    if cited is not None:
                        merged["citation_count"] = max(int(merged.get("citation_count") or 0), int(cited))
                    loc = work.get("primary_location") or {}
                    source = loc.get("source") or {}
                    venue_name = source.get("display_name")
                    # OpenAlex's primary_location can just be the arXiv repository itself
                    # when no published version exists yet -- don't treat that as a venue.
                    if venue_name and source.get("type") != "repository":
                        merged["venue"] = venue_name
                merged["openalex_refreshed_at"] = today
                rows_to_write.append(merged)

            if rows_to_write:
                table.merge_insert("arxiv_id").when_matched_update_all().execute(rows_to_write)
                updates_made += len(rows_to_write)

            logger.info(
                "OpenAlex batch processed %d/%d (refreshed %d total)",
                min(i + _BATCH_SIZE, len(candidates)), len(candidates), updates_made,
            )
            time.sleep(0.15)  # stay under OpenAlex's 10 req/s cap

        except Exception as exc:
            logger.error("OpenAlex refresh batch failed at chunk %d: %s", i, exc)

    logger.info("OpenAlex refresh complete: %d records refreshed.", updates_made)
    return updates_made


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OpenAlex corpus refresh pass (Phase 3.2)")
    parser.add_argument("--local", default=None, metavar="PATH", help="Local LanceDB path (for testing)")
    parser.add_argument("--limit", type=int, default=DEFAULT_RUN_CAP, help="Per-run row cap")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    db = connect_lancedb(args.local)
    table = get_or_create_papers_table(db)

    if not os.getenv("OPENALEX_API_KEY"):
        logger.error("OPENALEX_API_KEY not set -- required since Feb 2026.")
        sys.exit(1)

    # "Nothing due today" is normal steady state once the corpus catches up, not
    # a failure -- only exit non-zero if there was real work and none of it landed
    # (matches fetch_corpus.py's F13 fix: a no-op day must still look like success).
    candidates = select_refresh_candidates(table, limit=args.limit)
    if not candidates:
        logger.info("OpenAlex refresh: nothing due today.")
        sys.exit(0)

    refreshed = refresh_from_openalex(table, limit=args.limit)
    if refreshed == 0:
        logger.error("OpenAlex refresh: %d papers were due but 0 were refreshed -- treating as a failure.", len(candidates))
        sys.exit(1)
