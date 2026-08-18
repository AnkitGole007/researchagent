"""
data_pipeline/refresh_engagement.py
Phase 3.5: engagement pass (GitHub stars, HN points) for papers under 30 days.

D16: this app's whole thesis is scoring papers before real citations exist --
observed attention, not author prestige, is what comparable "trending papers"
products settled on for that gap. Scoped to the under-30-day slice only, so
volume stays small enough for GitHub's unauthenticated rate limit (60/hour).

Usage:
    python data_pipeline/refresh_engagement.py --local <path>
    python data_pipeline/refresh_engagement.py --limit 200
"""
import argparse
import logging
import os
import re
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

from data_pipeline.schema import connect_lancedb, get_or_create_papers_table, query_table, _escape_sql

load_dotenv()
logger = logging.getLogger(__name__)

ENGAGEMENT_WINDOW_DAYS = 30
_GITHUB_URL_RE = re.compile(r"github\.com/([\w.-]+)/([\w.-]+)", re.IGNORECASE)
_HN_SEARCH_URL = "https://hn.algolia.com/api/v1/search"
_GITHUB_API = "https://api.github.com/repos"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=20), reraise=True)
def _hn_points(arxiv_id: str) -> Optional[int]:
    """Max points among HN stories mentioning this arXiv id. HN's free API has generous limits -- safe to retry transient failures."""
    r = requests.get(_HN_SEARCH_URL, params={"query": arxiv_id, "tags": "story"}, timeout=15)
    r.raise_for_status()
    hits = r.json().get("hits") or []
    if not hits:
        return None
    return max((h.get("points") or 0) for h in hits)


def _github_stars(owner: str, repo: str, token: Optional[str] = None):
    """
    Returns (stars, rate_limited). No retry here: a 403 is GitHub's rate limit,
    not a transient failure -- retrying it would just burn the same budget faster.
    """
    headers = {"Authorization": f"token {token}"} if token else {}
    try:
        r = requests.get(f"{_GITHUB_API}/{owner}/{repo}", headers=headers, timeout=15)
    except requests.RequestException as exc:
        logger.warning("GitHub request failed for %s/%s: %s", owner, repo, exc)
        return None, False
    if r.status_code == 403:
        return None, True
    if r.status_code != 200:
        return None, False
    return r.json().get("stargazers_count"), False


def select_engagement_candidates(table, window_days: int = ENGAGEMENT_WINDOW_DAYS) -> list:
    cutoff = (datetime.now() - timedelta(days=window_days)).strftime("%Y-%m-%d")
    df = query_table(
        table, filter=f"submitted_date >= '{cutoff}'",
        columns=["arxiv_id", "abstract"],
    )
    return df.to_dict("records")


def refresh_engagement(
    table, github_token: Optional[str] = None, window_days: int = ENGAGEMENT_WINDOW_DAYS,
    limit: Optional[int] = None,
) -> int:
    """
    Per-paper GitHub-stars + HN-points lookup for papers under `window_days` old.
    No batch API exists for either signal (unlike citations), so this is inherently
    one HTTP round trip per candidate per source -- bounded by the narrow age window.
    Every row touched gets engagement_refreshed_at stamped, same freshness-tracking
    shape as enrich_author_citations and refresh_from_openalex.
    """
    resolved_token = github_token or os.getenv("GITHUB_TOKEN")
    candidates = select_engagement_candidates(table, window_days)
    if limit:
        candidates = candidates[:limit]
    if not candidates:
        logger.info("Engagement pass: no papers within the last %d days.", window_days)
        return 0

    logger.info("Engagement pass: checking %d papers under %d days old.", len(candidates), window_days)
    today = datetime.now().strftime("%Y-%m-%d")
    updated = 0
    github_rate_limited = False

    for row in candidates:
        arxiv_id = row["arxiv_id"]
        stars = 0
        match = _GITHUB_URL_RE.search(row.get("abstract") or "")
        if match and not github_rate_limited:
            owner, repo = match.group(1), match.group(2).rstrip(".,)")
            found, rate_limited = _github_stars(owner, repo, token=resolved_token)
            if rate_limited:
                github_rate_limited = True
                logger.warning("GitHub rate limit hit -- skipping GitHub lookups for the rest of this run.")
            elif found is not None:
                stars = found

        points = 0
        try:
            found = _hn_points(arxiv_id)
            if found is not None:
                points = found
        except Exception as exc:
            logger.warning("HN lookup failed for %s: %s", arxiv_id, exc)

        try:
            existing = query_table(table, filter=f"arxiv_id = '{_escape_sql(arxiv_id)}'")
            if existing.empty:
                continue
            merged = existing.iloc[0].to_dict()
            merged["github_stars"] = max(int(merged.get("github_stars") or 0), stars)
            merged["hn_points"] = max(int(merged.get("hn_points") or 0), points)
            merged["engagement_refreshed_at"] = today
            table.merge_insert("arxiv_id").when_matched_update_all().execute([merged])
            updated += 1
        except Exception as exc:
            logger.error("Engagement write failed for %s: %s", arxiv_id, exc)

        time.sleep(1.1)

    logger.info("Engagement pass complete: %d papers updated.", updated)
    return updated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Engagement signal pass (Phase 3.5)")
    parser.add_argument("--local", default=None, metavar="PATH", help="Local LanceDB path (for testing)")
    parser.add_argument("--limit", type=int, default=None, help="Cap on papers processed this run")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    db = connect_lancedb(args.local)
    table = get_or_create_papers_table(db)
    updated = refresh_engagement(table, limit=args.limit)

    if updated == 0:
        candidates = select_engagement_candidates(table)
        if candidates:
            logger.error("Engagement pass: %d papers were due but 0 were updated -- treating as a failure.", len(candidates))
            sys.exit(1)
        logger.info("Engagement pass: nothing due today.")
