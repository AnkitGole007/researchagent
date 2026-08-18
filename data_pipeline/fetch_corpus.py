"""
data_pipeline/fetch_corpus.py
S2 Bulk Search ingestion pipeline.

Usage:
    python data_pipeline/fetch_corpus.py          # incremental (default)
    python data_pipeline/fetch_corpus.py --full   # full refresh
"""
import json
import logging
import os
import sys
import time
import random
import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

import requests
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

_root = str(Path(__file__).resolve().parent.parent)
if _root not in sys.path:
    sys.path.insert(0, _root)

from data_pipeline.schema import (
    PaperRecord, connect_lancedb, get_or_create_papers_table, get_or_create_authors_table,
    upsert_papers_batch, _load_existing_ids, _escape_sql, query_table, _COALESCE_FIELDS,
)

# Load .env so S2_API_KEY is available even when run as a standalone script
load_dotenv()

logger = logging.getLogger(__name__)

# Semantic Scholar fields to request via bulk search.
# NOTE: authors.citationCount is NOT supported by the bulk endpoint (causes 400).
# Author-level citation counts can be fetched via the per-paper detail endpoint
# in a follow-up enrichment pass (P2 backlog, G-01).
_FIELDS = [
    "paperId",
    "title",
    "abstract",
    "authors",          # returns authorId + name by default
    "year",
    "publicationDate",
    "venue",
    "citationCount",
    "externalIds",
    "openAccessPdf",
    "s2FieldsOfStudy",
]


def parse_s2_paper(raw: dict) -> Optional[PaperRecord]:
    """
    Convert a raw S2 API dict to a PaperRecord.
    Now supports non-arXiv papers natively by synthesizing an S2 Primary Key.
    
    Note: max_author_citations is set to 0 because authors.citationCount is
    not available from the bulk search endpoint. It is enriched in Stage 3.
    """
    try:
        ids = raw.get("externalIds") or {}
        arxiv_id = ids.get("ArXiv", "")
        s2_id = raw.get("paperId", "")
        
        if not arxiv_id and not s2_id:
            return None # Un-indexable without any identifier
            
        is_arxiv = bool(arxiv_id)
        if not is_arxiv:
            arxiv_id = f"s2:{s2_id}" # Synthesize unique Primary Key

        authors = raw.get("authors") or []
        
        # Native URL resolution
        pdf_url = (raw.get("openAccessPdf") or {}).get("url", "")
        if not pdf_url and is_arxiv:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
            
        paper_url = raw.get("url")
        if not paper_url:
            paper_url = f"https://arxiv.org/abs/{arxiv_id}" if is_arxiv else f"https://www.semanticscholar.org/paper/{s2_id}"
            
        pub_date = (
            raw.get("publicationDate")
            or str(raw.get("year", "2024")) + "-01-01"
        )
        
        # S2 frequently returns 'ArXiv' as the native venue for preprints. Strip it out.
        s2_venue = raw.get("venue")
        if s2_venue and s2_venue.lower() in ("arxiv", "arxiv.org"):
            s2_venue = None

        doi = ids.get("DOI") or (f"10.48550/arXiv.{arxiv_id}" if is_arxiv else None)

        return PaperRecord(
            arxiv_id=arxiv_id,
            s2_id=s2_id,
            title=(raw.get("title") or "").replace("\n", " ").strip(),
            abstract=(raw.get("abstract") or "").replace("\n", " ").strip(),
            authors=[a.get("name", "") for a in authors],
            submitted_date=pub_date,
            venue=s2_venue,
            citation_count=raw.get("citationCount", 0) or 0,
            max_author_citations=0,  # Enriched natively in Stage 3
            pdf_url=pdf_url,
            arxiv_url=paper_url,
            fields_of_study=[
                f.get("category", "")
                for f in (raw.get("s2FieldsOfStudy") or [])
            ],
            doi=doi,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("parse error: %s", exc)
        return None


_S2_BULK_URL = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
MAX_PAPERS_TO_FETCH = 200_000

@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(min=2, max=30),
    reraise=True,
)
def _fetch_json(url: str, params: dict, headers: dict, payload: dict = None, timeout: int = 30):
    """GET (payload=None) or POST (payload=dict) with retry. Returns parsed JSON."""
    if payload is None:
        r = requests.get(url, params=params, headers=headers, timeout=timeout)
    else:
        r = requests.post(url, json=payload, params=params, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.json()


def fetch_papers_bulk(
    api_key: Optional[str] = None,
    max_papers: int = MAX_PAPERS_TO_FETCH,
    **_,
) -> List[PaperRecord]:
    """
    Pull papers from S2 via Bulk Search REST API.
    Returns deduplicated list of PaperRecord (arXiv papers only).
    """
    resolved_key = api_key or os.getenv("S2_API_KEY")
    headers = {"x-api-key": resolved_key} if resolved_key else {}
    # Define a 60-day rolling window for efficiency. (Adds 1-month buffer
    # for indexing delays, while still safely covering Streamlit's "Last Month" limit)
    start_date_str = (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")

    try:
        from backend.pipeline_core import ARXIV_CODE_TO_NAME, CONFERENCE_KEYWORDS, JOURNAL_KEYWORDS
        subcats = list(ARXIV_CODE_TO_NAME.values())
    except ImportError:
        subcats = [
            "Artificial Intelligence", "Machine Learning", "Human-Computer Interaction",
            "Computation and Language", "Computer Vision and Pattern Recognition",
            "Robotics", "Information Retrieval", "Neural and Evolutionary Computing",
            "Software Engineering", "Cryptography and Security",
            "Data Structures and Algorithms", "Databases",
            "Social and Information Networks", "Multimedia",
            "Information Theory", "Performance", "Multiagent Systems"
        ]

    # "None" designates the base Computer Science sweep, others are explicit keyword sub-categories
    queries = [None] + subcats

    seen: set = set()
    results: List[PaperRecord] = []
    
    for q in queries:
        if len(results) >= max_papers:
            break
            
        params: dict = {
            "publicationDateOrYear": f"{start_date_str}:",
            "fields": ",".join(_FIELDS),
            "limit": 1000,
        }
        
        if q is None:
            params["fieldsOfStudy"] = "Computer Science"
            logger.info("Fetching generic 'Computer Science' base loop...")
        else:
            params["query"] = q
            logger.info("Fetching sub-category explicitly: '%s'", q)
            
        while True:
            data = _fetch_json(_S2_BULK_URL, params, headers, timeout=30)
            batch = data.get("data") or []
            
            for raw in batch:
                paper = parse_s2_paper(raw)
                if paper and paper.arxiv_id not in seen:
                    seen.add(paper.arxiv_id)
                    results.append(paper)
                    if len(results) >= max_papers:
                        break
            
            token = data.get("token")
            logger.info("Batch parsed: %d raw | total arXiv so far: %d | Token: %s", len(batch), len(results), bool(token))
            
            if not token or len(results) >= max_papers:
                break
                
            params["token"] = token
            time.sleep(1.1)

    logger.info("Fetched %d arXiv papers across all sub-categories and base CS", len(results))
    return results


def fetch_fresh_arxiv_papers(days: int = 30) -> List[PaperRecord]:
    """
    Stage 1 'Scout': Pull recent preprints directly from ArXiv so they appear immediately.
    """
    import feedparser
    from urllib.parse import quote
    
    try:
        from backend.pipeline_core import ARXIV_CODE_TO_NAME, extract_venue
        cats = list(ARXIV_CODE_TO_NAME.keys())
        extract_venue_func = extract_venue
    except ImportError:
        cats = [
            "cs.AI", "cs.LG", "cs.HC", "cs.CL", "cs.CV", "cs.RO", "cs.IR", "cs.NE", "cs.SE",
            "cs.CR", "cs.DS", "cs.DB", "cs.SI", "cs.MM", "cs.IT", "cs.PF", "cs.MA"
        ]
        extract_venue_func = None
        ARXIV_CODE_TO_NAME = {}

    cutoff_date = (datetime.now() - timedelta(days=days))
    
    logger.info("Starting Stage 1 ArXiv Scout targeting last %d days across %d sub-categories...", days, len(cats))
    
    results = []
    seen = set()
    
    for cat in cats:
        query_str = f"cat:{cat}"
        logger.info("Scouting ArXiv sub-category: %s", cat)
        start = 0
        max_results = 1000
        backoff = 3
        
        while True:
            # Enforce ArXiv's absolute minimum 3-second delay
            time.sleep(3.1)
            
            url = f"http://export.arxiv.org/api/query?search_query=({quote(query_str)})&sortBy=submittedDate&sortOrder=descending&start={start}&max_results={max_results}"
            
            # Adaptive Stealth 3 & 4: User-Agent Identity & True Exponential Backoff
            try:
                headers = {"User-Agent": "ResearchAgent/2.0 (mailto:admin@example.com)"}
                r = requests.get(url, headers=headers, timeout=60)
                r.raise_for_status()
                feed_text = r.text
                backoff = 3 # Reset on success
            except Exception as http_err:
                logger.error("ArXiv API hit a limit or failed: %s. Backing off for %ds...", http_err, backoff)
                time.sleep(backoff)
                if backoff < 300:
                    backoff *= 2
                continue
                    
            feed = feedparser.parse(feed_text)
            
            # 1. Avoid error pages being treated as entries
            if feed.get("bozo_exception"):
                logger.error("ArXiv API returned malformed feed (possible error page). Backing off for %ds...", backoff)
                time.sleep(backoff)
                if backoff < 300:
                    backoff *= 2
                continue
                
            if not feed.get("entries"):
                break
                
            oldest_date_in_batch = None
            for entry in feed.get("entries", []):
                arxiv_or_full = entry.get("id", "")
                if not arxiv_or_full:
                    continue
                    
                if "/abs/" in arxiv_or_full:
                    arxiv_id = arxiv_or_full.split("/abs/")[-1].split("v")[0]
                else:
                    arxiv_id = arxiv_or_full
                    
                # Filter out error documents mimicking entries
                if len(arxiv_id) > 30 or " " in arxiv_id or "error" in arxiv_id.lower():
                    continue
                    
                if arxiv_id in seen:
                    continue
                seen.add(arxiv_id)
                
                # ArXiv feed uses 'published' or 'updated'. Use .get() defensively.
                pub_date_str = entry.get("published") or entry.get("updated")
                if not pub_date_str:
                    pub_date = datetime.now()
                else:
                    try:
                        # ArXiv standard format: 2026-03-21T21:30:11Z
                        pub_date = datetime.strptime(pub_date_str, "%Y-%m-%dT%H:%M:%SZ")
                    except Exception:
                        pub_date = datetime.now()
                    
                # Track the oldest to know when to terminate pagination
                if oldest_date_in_batch is None or pub_date < oldest_date_in_batch:
                    oldest_date_in_batch = pub_date
                    
                # If older than cutoff, don't append, but we might keep searching the page
                if pub_date < cutoff_date:
                    continue
                    
                authors = [a.get("name", "") for a in entry.get("authors", []) if a.get("name")]
                
                # 3. Extract correct arXiv tags (cs.AI, cs.RO, etc.) directly into fields_of_study,
                # plus their human-readable names -- S2-sourced rows carry names only (S2's field
                # taxonomy has no arXiv-code equivalent to add back), so a name-based category
                # filter only ever matched S2 rows until arXiv rows also carried a name (F7).
                extracted_tags = []
                extracted_names = []
                for t in entry.get("tags", []):
                    term = t.get("term")
                    if term and not term.startswith("http"):
                        extracted_tags.append(term)
                        name = ARXIV_CODE_TO_NAME.get(term)
                        if name:
                            extracted_names.append(name)
                        
                # 4. Extract venue natively from arXiv comments if present
                comment = entry.get("arxiv_comment", "")
                journal_ref = entry.get("arxiv_journal_ref", "")
                final_venue = None
                if extract_venue_func:
                    val = extract_venue_func(comment) or extract_venue_func(journal_ref)
                    if val:
                        final_venue = val
                
                results.append(PaperRecord(
                    arxiv_id=arxiv_id,
                    s2_id="", # Null until S2 Stage 2 populates it
                    title=entry.get("title", "No Title").replace('\n', ' ').strip(),
                    abstract=entry.get("summary", "No Abstract").replace('\n', ' ').strip(),
                    authors=authors,
                    # 2. Maintain strict YYYY-MM-DD format dynamically
                    submitted_date=pub_date.strftime("%Y-%m-%d"),
                    venue=final_venue,
                    citation_count=0,
                    max_author_citations=0,
                    pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
                    arxiv_url=f"https://arxiv.org/abs/{arxiv_id}",
                    fields_of_study=["Computer Science"] + extracted_tags + extracted_names,
                    source="arXiv.org",
                    # arXiv auto-assigns this DOI to every submission -- lets the OpenAlex
                    # refresh pass (3.2) query a paper before S2 has indexed it at all.
                    doi=f"10.48550/arXiv.{arxiv_id}",
                ))
                
            # If we broke the threshold, stop fetching entirely
            if not oldest_date_in_batch or oldest_date_in_batch < cutoff_date:
                break
                
            start += max_results
            
            # Hard fail-safe: ArXiv API crashes (500 Server Error) when start + max_results > 10000 
            # Since we iterate per category, 10k per category is plenty (~170k total).
            if start >= 10000:
                logger.info("Reached ArXiv's safe limit (10k preprints) for subcategory %s. Moving to next.", cat)
                break
                
            time.sleep(3) # Comply with arXiv 3-second delay policy

    logger.info("Stage 1 ArXiv Scout finished: %d recent papers fetched.", len(results))
    return results

ENRICH_MAX_AGE_DAYS = 30  # re-check author fame this often; S2 citation counts only grow, no need for daily churn
RETENTION_MAX_AGE_DAYS = 730  # 2 years -- matches the UI's longest date-range option (D4)
# Per-run cap for both passes below -- matches OpenAlex refresh's "daily, per-run capped"
# principle (design doc 5D). Without one, a real backlog (44k blank-s2_id rows measured
# live 2026-08-14) would blow past the workflow's 30-minute CI timeout on the first run;
# capped, later runs just keep picking up where the last one left off.
DEFAULT_RUN_CAP = 5000


def resolve_arxiv_s2_ids(table, api_key: Optional[str] = None, limit: Optional[int] = DEFAULT_RUN_CAP) -> int:
    """
    Resolve s2_id for arXiv-scouted rows (s2_id="") via S2's /paper/batch using the
    ARXIV:<id> external-id form. Completes F3: enrich_author_citations's s2_id-gated
    filter otherwise skips the freshest, arXiv-only rows forever, since arXiv-sourced
    rows are written with s2_id="" until something else backfills it.

    Also backfills doi and citation_count from the same call (found live 2026-08-16:
    24,282 rows from a historical Stage-1-only backfill window had no s2_id AND no doi,
    making them invisible to refresh_openalex.py too, which is DOI-gated). doi falls
    back to the synthetic arXiv DOI when S2 has none -- every row here is a real arXiv
    paper by construction (s2:-prefixed rows are filtered out below), so that fallback
    always applies. citation_count is max-merged, matching refresh_openalex.py's own
    "never regresses" convention, since this may be the only chance ever to set it --
    nothing else refreshes a paper's own citation_count once s2_id exists but the row
    was never seen by fetch_papers_bulk's ingest-time parse.
    """
    resolved_key = api_key or os.getenv("S2_API_KEY")
    headers = {"x-api-key": resolved_key} if resolved_key else {}

    df = query_table(table, filter="s2_id = ''", columns=["arxiv_id"])
    arxiv_ids = [aid for aid in df["arxiv_id"].tolist() if not aid.startswith("s2:")]
    if limit:
        arxiv_ids = arxiv_ids[:limit]
    if not arxiv_ids:
        logger.info("s2_id resolution: no arXiv-only rows need resolving.")
        return 0

    logger.info("s2_id resolution: %d arXiv-only rows missing s2_id.", len(arxiv_ids))
    batch_size = 500
    url = "https://api.semanticscholar.org/graph/v1/paper/batch"
    resolved = 0

    for i in range(0, len(arxiv_ids), batch_size):
        chunk = arxiv_ids[i : i + batch_size]
        try:
            # S2's /paper/batch preserves input order, with null for unresolved ids --
            # that's what lets zip() below map each result back to its arxiv_id.
            data = _fetch_json(
                url=url,
                payload={"ids": [f"ARXIV:{aid}" for aid in chunk]},
                params={"fields": "paperId,externalIds,citationCount"},
                headers=headers,
                timeout=45,
            )
            data_by_arxiv = {
                aid: paper_data
                for aid, paper_data in zip(chunk, data)
                if paper_data and paper_data.get("paperId")
            }
            if data_by_arxiv:
                ids_in = ", ".join(f"'{_escape_sql(aid)}'" for aid in data_by_arxiv)
                existing_df = query_table(table, filter=f"arxiv_id IN ({ids_in})")
                rows_to_write = []
                for _, row in existing_df.iterrows():
                    paper_data = data_by_arxiv.get(row["arxiv_id"])
                    if not paper_data:
                        continue
                    merged = row.to_dict()
                    merged["s2_id"] = paper_data["paperId"]
                    doi = (paper_data.get("externalIds") or {}).get("DOI")
                    merged["doi"] = doi or merged.get("doi") or f"10.48550/arXiv.{row['arxiv_id']}"
                    cited = paper_data.get("citationCount")
                    if cited is not None:
                        merged["citation_count"] = max(int(merged.get("citation_count") or 0), int(cited))
                    rows_to_write.append(merged)
                if rows_to_write:
                    table.merge_insert("arxiv_id").when_matched_update_all().execute(rows_to_write)
                    resolved += len(rows_to_write)

            logger.info(
                "s2_id resolution batch %d/%d (resolved %d total)",
                min(i + batch_size, len(arxiv_ids)), len(arxiv_ids), resolved,
            )
            time.sleep(1.1)
        except Exception as exc:
            logger.error("s2_id resolution failed at chunk %d: %s", i, exc)

    logger.info("s2_id resolution complete: %d rows resolved.", resolved)
    return resolved


def merge_s2_duplicates(table, api_key: Optional[str] = None, dry_run: bool = True) -> int:
    """
    F5: an S2 record for an already-arXiv-scouted paper sometimes lacks
    externalIds.ArXiv at scout time (S2 indexing lag), so it gets ingested as a
    second row keyed 's2:<paperId>' instead of matching the existing arxiv_id row.
    Re-checks s2:-keyed rows' externalIds; when ArXiv now appears AND a matching
    arxiv_id row already exists, merges the s2:-row's data into it (blank-protected,
    citation counts kept as max) and deletes the duplicate. A lone s2:-row that gains
    an ArXiv id with no pre-existing arxiv_id row isn't a duplicate -- left alone.

    Destructive (deletes rows): defaults to dry_run=True, which still does the real S2
    lookups (so the count is accurate) but skips the merge/delete write. Pass
    dry_run=False to actually merge and delete. NOT called from run_ingestion --
    unlike the other Stage 3 passes, this one needs a separate, deliberate invocation.
    """
    resolved_key = api_key or os.getenv("S2_API_KEY")
    headers = {"x-api-key": resolved_key} if resolved_key else {}

    df = query_table(table, filter="arxiv_id LIKE 's2:%'", columns=["arxiv_id", "s2_id"])
    if df.empty:
        logger.info("Duplicate merge: no s2:-keyed rows to check.")
        return 0
    rows = list(zip(df["arxiv_id"].tolist(), df["s2_id"].tolist()))

    logger.info("Duplicate merge: checking %d s2:-keyed rows for a newly-linked arXiv id.", len(rows))
    batch_size = 500
    url = "https://api.semanticscholar.org/graph/v1/paper/batch"
    merged_count = 0

    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        s2_ids = [r[1] for r in chunk]
        try:
            data = _fetch_json(
                url=url, payload={"ids": s2_ids}, params={"fields": "paperId,externalIds"},
                headers=headers, timeout=45,
            )
            arxiv_by_s2 = {}
            for paper_data in data:
                if not paper_data:
                    continue
                ext_arxiv = (paper_data.get("externalIds") or {}).get("ArXiv")
                if ext_arxiv:
                    arxiv_by_s2[str(paper_data.get("paperId"))] = ext_arxiv

            if not arxiv_by_s2:
                time.sleep(1.1)
                continue

            candidate_arxiv_ids = list(set(arxiv_by_s2.values()))
            ids_in = ", ".join(f"'{_escape_sql(a)}'" for a in candidate_arxiv_ids)
            existing_arxiv_df = query_table(table, filter=f"arxiv_id IN ({ids_in})")
            existing_arxiv_map = {row["arxiv_id"]: row.to_dict() for _, row in existing_arxiv_df.iterrows()}

            # Only real duplicates: a matching arxiv_id row must already exist.
            dup_keys = [f"s2:{s2id}" for s2id, aid in arxiv_by_s2.items() if aid in existing_arxiv_map]
            if not dup_keys:
                time.sleep(1.1)
                continue
            dup_keys_in = ", ".join(f"'{_escape_sql(k)}'" for k in dup_keys)
            dup_map = {row["arxiv_id"]: row.to_dict() for _, row in query_table(table, filter=f"arxiv_id IN ({dup_keys_in})").iterrows()}

            rows_to_merge = []
            s2_keys_to_delete = []
            for s2_id, real_arxiv_id in arxiv_by_s2.items():
                canonical = existing_arxiv_map.get(real_arxiv_id)
                if canonical is None:
                    continue
                s2_key = f"s2:{s2_id}"
                dup = dup_map.get(s2_key)
                if dup is None:
                    continue
                merged = dict(canonical)
                for key in _COALESCE_FIELDS:
                    merged[key] = canonical.get(key) if canonical.get(key) not in (None, "", "[]") else dup.get(key)
                # Unlike upsert_papers_batch's "newest wins" coalesce, neither side here is
                # known to be more recent than the other -- max() is the safe, order-independent choice.
                merged["citation_count"] = max(int(canonical.get("citation_count") or 0), int(dup.get("citation_count") or 0))
                merged["max_author_citations"] = max(int(canonical.get("max_author_citations") or 0), int(dup.get("max_author_citations") or 0))
                rows_to_merge.append(merged)
                s2_keys_to_delete.append(s2_key)

            if dry_run:
                merged_count += len(s2_keys_to_delete)
            else:
                if rows_to_merge:
                    table.merge_insert("arxiv_id").when_matched_update_all().execute(rows_to_merge)
                if s2_keys_to_delete:
                    delete_in = ", ".join(f"'{_escape_sql(k)}'" for k in s2_keys_to_delete)
                    table.delete(f"arxiv_id IN ({delete_in})")
                    merged_count += len(s2_keys_to_delete)

            logger.info(
                "Duplicate merge batch %d/%d (%s %d total)",
                min(i + batch_size, len(rows)), len(rows),
                "would merge" if dry_run else "merged", merged_count,
            )
            time.sleep(1.1)
        except Exception as exc:
            logger.error("Duplicate merge failed at chunk %d: %s", i, exc)

    if dry_run:
        logger.info(
            "Duplicate merge (DRY RUN): %d rows would be merged and removed. "
            "Re-run with dry_run=False / --confirm-delete to actually delete.",
            merged_count,
        )
    else:
        logger.info("Duplicate merge complete: %d rows merged and removed.", merged_count)
    return merged_count


def _upsert_author_cache(authors_table, author_rows: dict, today: str) -> None:
    """
    author_rows: {author_id: (name, citation_count)}. Upsert-or-insert keyed on S2's
    disambiguated authorId (never on name -- avoids the same-name mixups plain name
    matching risks), citation_count kept as a high-water mark like max_author_citations.
    """
    if not author_rows:
        return
    ids_in = ", ".join(f"'{_escape_sql(aid)}'" for aid in author_rows)
    existing_df = query_table(authors_table, filter=f"author_id IN ({ids_in})")
    existing_by_id = {row["author_id"]: row.to_dict() for _, row in existing_df.iterrows()}

    rows_to_write = []
    for author_id, (name, cites) in author_rows.items():
        old = existing_by_id.get(author_id)
        rows_to_write.append({
            "author_id": author_id,
            "name": name or (old.get("name") if old else "") or "",
            "citation_count": max(cites, int(old.get("citation_count") or 0)) if old else cites,
            "refreshed_at": today,
        })
    authors_table.merge_insert("author_id").when_matched_update_all().when_not_matched_insert_all().execute(rows_to_write)


def enrich_author_citations(table, authors_table=None, api_key: Optional[str] = None, limit: Optional[int] = DEFAULT_RUN_CAP) -> int:
    """
    Stage 3 'Fame Enricher': finds papers with stale/missing max_author_citations and
    backfills via S2 batch API. Accepts a LanceDB table instead of a SQLite connection.

    F3 fix: age-gated on `enriched_at` instead of `max_author_citations = 0` -- the old
    filter meant a row that ever got a nonzero result was never re-checked again (counts
    only grow, so every enriched row drifted permanently low), and a row S2 genuinely
    has no author-citation data for was re-queried every single run forever. Every row
    this pass touches gets `enriched_at` stamped regardless of outcome, so both holes
    close at once. Still skips rows with no `s2_id` (arXiv-scouted, not yet matched to
    an S2 paper) -- resolve_arxiv_s2_ids() above closes that half of F3.

    When authors_table is passed, also upserts each seen author's (authorId,
    citationCount) into the fame cache (3.3) -- dedups repeat lookups of the same
    prolific co-author across their many papers. Not yet read by scoring (Phase 4).
    """
    resolved_key = api_key or os.getenv("S2_API_KEY")
    headers = {"x-api-key": resolved_key} if resolved_key else {}
    cutoff = (datetime.now() - timedelta(days=ENRICH_MAX_AGE_DAYS)).strftime("%Y-%m-%d")

    try:
        df = query_table(
            table,
            filter=(
                "s2_id IS NOT NULL AND s2_id != '' "
                f"AND (enriched_at IS NULL OR enriched_at = '' OR enriched_at < '{cutoff}')"
            ),
            columns=["arxiv_id", "s2_id"],
        )
        rows = list(zip(df["arxiv_id"].tolist(), df["s2_id"].tolist()))
        if limit:
            rows = rows[:limit]
    except Exception as exc:
        logger.error("Stage 3: failed to query LanceDB: %s", exc)
        return 0

    if not rows:
        logger.info("Stage 3 Fame Enricher: No papers due for author citation refresh.")
        return 0

    logger.info("Stage 3 Fame Enricher: %d papers due for author citation refresh.", len(rows))

    batch_size = 300
    updates_made = 0
    today = datetime.now().strftime("%Y-%m-%d")
    url = "https://api.semanticscholar.org/graph/v1/paper/batch"

    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        s2_ids = [r[1] for r in chunk]

        try:
            data = _fetch_json(
                url=url,
                payload={"ids": s2_ids},
                params={"fields": "paperId,authors.authorId,authors.name,authors.citationCount"},
                headers=headers,
                timeout=45,
            )

            cites_by_id = {}
            author_rows = {}  # author_id -> (name, citation_count), deduped within this batch
            for paper_data in data:
                if not paper_data:
                    continue
                paper_id = paper_data.get("paperId")
                authors = paper_data.get("authors") or []
                max_cites = max((a.get("citationCount") or 0 for a in authors), default=0)
                if paper_id:
                    cites_by_id[str(paper_id)] = max_cites
                for a in authors:
                    author_id = a.get("authorId")
                    if not author_id:
                        continue
                    author_cites = a.get("citationCount") or 0
                    prev = author_rows.get(author_id)
                    if prev is None or author_cites > prev[1]:
                        author_rows[author_id] = (a.get("name") or "", author_cites)

            if authors_table is not None:
                _upsert_author_cache(authors_table, author_rows, today)

            # lance's update() doesn't support simple-CASE SQL ("CASE col WHEN val THEN ...").
            # Use the same fetch-mutate-merge_insert pattern as write_vectors_to_lancedb instead.
            # Stamp every row in the chunk, including ones S2 returned nothing for --
            # that's what stops a genuinely-zero-citation paper from being re-queried forever.
            ids_in = ", ".join(f"'{_escape_sql(sid)}'" for sid in s2_ids)
            existing_df = query_table(table, filter=f"s2_id IN ({ids_in})")
            rows_to_write = []
            for _, row in existing_df.iterrows():
                merged = row.to_dict()
                cites = cites_by_id.get(row["s2_id"])
                if cites is not None:
                    merged["max_author_citations"] = max(int(merged.get("max_author_citations") or 0), cites)
                merged["enriched_at"] = today
                rows_to_write.append(merged)
            if rows_to_write:
                table.merge_insert("arxiv_id").when_matched_update_all().execute(rows_to_write)
                updates_made += len(rows_to_write)

            logger.info(
                "Batch processed %d/%d (refreshed %d total)",
                min(i + batch_size, len(rows)), len(rows), updates_made,
            )
            time.sleep(1.5)

        except Exception as exc:
            logger.error("Batch update failed at chunk %d: %s", i, exc)

    logger.info("Stage 3 Fame Enricher complete: %d records refreshed.", updates_made)
    return updates_made


def backfill_author_count(table, batch_size: int = 2000) -> int:
    """
    One-time backfill for pre-existing rows written before author_count existed.
    Purely local (author_count = len(authors), already stored on every row) -- no
    external API call, safe to run unconditionally. New rows get it at ingest via
    paper_to_row/upsert_papers_batch; this only needs to run once against a corpus
    that predates the column.
    """
    df = query_table(table, filter="author_count = 0", columns=["arxiv_id", "authors"])
    if df.empty:
        logger.info("author_count backfill: nothing to do.")
        return 0

    logger.info("author_count backfill: %d candidate rows (author_count=0 -- some may genuinely be 0).", len(df))
    updated = 0
    rows = df.to_dict("records")
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        rows_to_write = []
        for row in chunk:
            try:
                authors = json.loads(row.get("authors") or "[]")
            except json.JSONDecodeError:
                authors = []
            count = len(authors) if isinstance(authors, list) else 0
            if count > 0:
                rows_to_write.append({"arxiv_id": row["arxiv_id"], "author_count": count})
        if rows_to_write:
            table.merge_insert("arxiv_id").when_matched_update_all().execute(rows_to_write)
            updated += len(rows_to_write)
        logger.info("author_count backfill batch %d/%d (updated %d total)", min(start + batch_size, len(rows)), len(rows), updated)

    logger.info("author_count backfill complete: %d rows updated.", updated)
    return updated


def prune_stale_papers(table, max_age_days: int = RETENTION_MAX_AGE_DAYS, dry_run: bool = True) -> int:
    """
    Delete papers older than max_age_days (default 2 years -- D4's retention cutoff,
    matching the UI's longest date-range option, so nothing pruned was ever reachable
    by search anyway). Destructive: defaults to dry_run=True, which only counts and
    logs. Pass dry_run=False to actually delete.
    """
    cutoff = (datetime.now() - timedelta(days=max_age_days)).strftime("%Y-%m-%d")
    where = f"submitted_date < '{cutoff}' AND submitted_date != ''"
    try:
        count = table.count_rows(filter=where)
    except Exception as exc:
        logger.error("Retention prune: failed to count stale rows: %s", exc)
        return 0

    if count == 0:
        logger.info("Retention prune: no papers older than %d days (cutoff %s).", max_age_days, cutoff)
        return 0

    if dry_run:
        logger.info(
            "Retention prune (DRY RUN): %d papers older than %d days (cutoff %s) would be deleted. "
            "Re-run with dry_run=False / --confirm-delete to actually delete.",
            count, max_age_days, cutoff,
        )
        return count

    table.delete(where)
    logger.info("Retention prune: deleted %d papers older than %d days (cutoff %s).", count, max_age_days, cutoff)
    return count

_UPSERT_BATCH = 500  # papers per LanceDB upsert flush


def run_ingestion(
    lancedb_local_path: Optional[str] = None,
    max_papers: int = MAX_PAPERS_TO_FETCH,
    incremental: bool = True,
    arxiv_only: bool = False,
    s2_only: bool = False,
    days: int = 15,
) -> int:
    """
    End-to-end ingestion: fetch papers from arXiv (Scout) and/or S2 (Analyzer), upsert into LanceDB.
    Returns total papers processed.

    Args:
        lancedb_local_path: path to local LanceDB dir (for testing). None = use R2.
    """
    db = connect_lancedb(lancedb_local_path)
    table = get_or_create_papers_table(db)
    # Cache existing IDs once to avoid repeated full-table scans per batch
    existing_ids = _load_existing_ids(table)
    logger.info("LanceDB connected. Existing papers: %d", len(existing_ids))

    total = 0
    run_all = not (arxiv_only or s2_only)

    # -------------------------------------------------------
    # Stage 1: The 'Scout' (Instant arXiv fetching)
    # -------------------------------------------------------
    if arxiv_only or run_all:
        try:
            scout_days = days if incremental else 365
            arxiv_papers = fetch_fresh_arxiv_papers(days=scout_days)
            inserted = updated = 0
            for start in range(0, len(arxiv_papers), _UPSERT_BATCH):
                batch = arxiv_papers[start : start + _UPSERT_BATCH]
                try:
                    ins, upd = upsert_papers_batch(table, batch, existing_ids)
                    inserted += ins
                    updated += upd
                except Exception as exc:
                    # A single chunk failure (e.g. a transient R2 write error) must not
                    # discard every later chunk in an already-fetched, expensive-to-redo
                    # batch -- log and move on, matching resolve_arxiv_s2_ids's shape.
                    logger.error("Stage 1 upsert failed for rows %d-%d: %s", start, start + len(batch), exc)
            logger.info(
                "Stage 1 Complete: %d arXiv papers fetched — %d new, %d updated.",
                len(arxiv_papers), inserted, updated,
            )
            # Written count, not fetched count -- a run where every chunk's write
            # failed must not look like real progress to the F13 exit-code check.
            total += inserted + updated
        except Exception as exc:
            logger.error("Stage 1 ArXiv fetching failed: %s", exc)

    # -------------------------------------------------------
    # Stage 2: The 'Analyzer' (S2 semantic enrichment)
    # -------------------------------------------------------
    if s2_only or run_all:
        try:
            papers = fetch_papers_bulk(max_papers=max_papers)
            inserted = updated = 0
            for start in range(0, len(papers), _UPSERT_BATCH):
                batch = papers[start : start + _UPSERT_BATCH]
                try:
                    ins, upd = upsert_papers_batch(table, batch, existing_ids)
                    inserted += ins
                    updated += upd
                except Exception as exc:
                    logger.error("Stage 2 upsert failed for rows %d-%d: %s", start, start + len(batch), exc)
            logger.info(
                "Stage 2 Complete: %d S2 papers fetched — %d new, %d updated.",
                len(papers), inserted, updated,
            )
            total += inserted + updated
        except Exception as exc:
            logger.error("Stage 2 S2 fetching failed: %s", exc)

    # -------------------------------------------------------
    # Stage 3: The 'Fame Enricher' (S2 /batch Author Citations)
    # -------------------------------------------------------
    if s2_only or run_all:
        try:
            resolved_count = resolve_arxiv_s2_ids(table)
            total += resolved_count
        except Exception as exc:
            logger.error("s2_id resolution failed: %s", exc)
        try:
            authors_table = get_or_create_authors_table(db)
            enriched_count = enrich_author_citations(table, authors_table=authors_table)
            total += enriched_count
        except Exception as exc:
            logger.error("Stage 3 Fame Enricher failed: %s", exc)
        # merge_s2_duplicates (F5) deletes rows -- deliberately NOT run automatically here.
        # Same explicit-invocation treatment as prune_stale_papers: run it via
        # `fetch_corpus.py --merge-duplicates` (dry-run) / `--confirm-delete` when ready.

    logger.info("Ingestion session complete. LanceDB updated.")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ResearchAgent Data Ingestion")
    parser.add_argument("--full", action="store_true", help="Full refresh (longer window)")
    parser.add_argument("--arxiv", action="store_true", help="Only fetch from arXiv API (Scout)")
    parser.add_argument("--s2", action="store_true", help="Only fetch from Semantic Scholar (Analyzer)")
    parser.add_argument("--days", type=int, default=15, help="Days to look back for arXiv Scout (default: 15)")
    parser.add_argument("--local", default=None, metavar="PATH", help="Local LanceDB path (for testing)")
    parser.add_argument("--prune", action="store_true", help="Retention prune: report papers older than 2 years (dry-run unless --confirm-delete)")
    parser.add_argument("--merge-duplicates", action="store_true", help="F5 dedup: report s2:-keyed duplicate rows (dry-run unless --confirm-delete)")
    parser.add_argument("--confirm-delete", action="store_true", help="With --prune or --merge-duplicates, actually delete instead of reporting")
    parser.add_argument("--backfill-author-count", action="store_true", help="One-time backfill of author_count for rows written before it existed (non-destructive)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    if args.backfill_author_count:
        db = connect_lancedb(args.local)
        table = get_or_create_papers_table(db)
        backfill_author_count(table)
        sys.exit(0)

    if args.prune:
        db = connect_lancedb(args.local)
        table = get_or_create_papers_table(db)
        prune_stale_papers(table, dry_run=not args.confirm_delete)
        sys.exit(0)

    if args.merge_duplicates:
        db = connect_lancedb(args.local)
        table = get_or_create_papers_table(db)
        merge_s2_duplicates(table, dry_run=not args.confirm_delete)
        sys.exit(0)

    total = run_ingestion(
        lancedb_local_path=args.local,
        incremental=not args.full,
        arxiv_only=args.arxiv,
        s2_only=args.s2,
        days=args.days,
    )

    # F13: every stage above swallows its own exceptions (one provider hiccup
    # shouldn't kill a mixed run) and this script always exited 0 regardless,
    # so a total outage looked identical to a successful no-op run -- and
    # build_index.py --update-arxiv/--update-s2 would still stamp the
    # timestamp, silently suppressing the next scheduled retry. A run that
    # fetched nothing exits non-zero instead; scheduler.py's run_command()
    # already aborts before running the paired build_index.py step on a
    # non-zero exit, so a failed fetch now correctly never gets a timestamp.
    if total == 0:
        logger.error("Ingestion fetched/enriched 0 records this run -- treating as a failure.")
        sys.exit(1)
