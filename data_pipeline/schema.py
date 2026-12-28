"""
data_pipeline/schema.py
Shared schema: PaperRecord dataclass + LanceDB schema and connection helpers.
SQLite removed — LanceDB on R2 is the sole store.
"""
import json
import os
from dataclasses import dataclass
from typing import List, Optional

import pyarrow as pa

VECTOR_DIM = 768
TABLE_NAME = "papers"
AUTHORS_TABLE_NAME = "authors"
COHORT_STATS_TABLE_NAME = "cohort_stats"
V2_TABLE_NAME = "papers_v2"


def use_v2() -> bool:
    """The app reads the v2 corpus unless PAPERS_TABLE=papers asks for the old one (data-layer-v2-design.md, section 10)."""
    return (os.getenv("PAPERS_TABLE") or V2_TABLE_NAME) == V2_TABLE_NAME

# Phase 4: precomputed percentile cohorts for Moneyball's h_fame/h_paper terms.
# One row per cohort (e.g. "fame:cs|4-6", "paper:cs|13-26", plus the "|any" and
# "global|any" backoff targets) -- a tiny table (a few dozen rows), read whole
# into memory once per backend process. histogram_json is a JSON-encoded sorted
# [[value, count], ...] list, not a raw per-row array -- citation counts repeat
# heavily (especially zero), so a value->count histogram is both exact (unlike
# sampled percentile breakpoints) and far smaller than one entry per corpus row.
COHORT_STATS_SCHEMA = pa.schema([
    pa.field("cohort_key",      pa.string()),
    pa.field("n",               pa.int32()),
    pa.field("histogram_json",  pa.string()),
    pa.field("computed_at",     pa.string()),
])

# Author-fame cache (3.3): keyed on S2's disambiguated authorId, not name -- avoids
# the same-name-different-person mixups that plain author-name matching risks.
# citation_count is a high-water mark (S2 counts only grow); refreshed_at drives
# its own re-resolution cadence, independent of the papers table's enriched_at.
AUTHORS_SCHEMA = pa.schema([
    pa.field("author_id",      pa.string()),
    pa.field("name",           pa.string()),
    pa.field("citation_count", pa.int32()),
    pa.field("refreshed_at",   pa.string()),
])


@dataclass
class PaperRecord:
    arxiv_id: str
    s2_id: str
    title: str
    abstract: str
    authors: List[str]
    submitted_date: str
    venue: Optional[str]
    citation_count: int
    max_author_citations: int
    pdf_url: str
    arxiv_url: str
    fields_of_study: List[str]
    source: str = "Semantic Scholar"
    source_id: str = ""
    doi: Optional[str] = None


# Canonical LanceDB schema for the papers table.
# vector column is nullable — papers without embeddings have vector=None, has_embedding=False.
LANCEDB_SCHEMA = pa.schema([
    pa.field("arxiv_id",             pa.string()),
    pa.field("s2_id",                pa.string()),
    pa.field("title",                pa.string()),
    pa.field("abstract",             pa.string()),
    pa.field("authors",              pa.string()),        # JSON-encoded list
    pa.field("year",                 pa.int32()),
    pa.field("submitted_date",       pa.string()),
    pa.field("venue",                pa.string()),
    pa.field("citation_count",       pa.int32()),
    pa.field("max_author_citations", pa.int32()),
    pa.field("fields_of_study",      pa.string()),        # JSON-encoded list
    pa.field("pdf_url",              pa.string()),
    pa.field("arxiv_url",            pa.string()),
    pa.field("source",               pa.string()),
    pa.field("doi",                  pa.string()),
    pa.field("enriched_at",          pa.string()),        # ISO date; "" = never Stage-3-enriched
    pa.field("openalex_refreshed_at", pa.string()),       # ISO date; "" = never OpenAlex-refreshed
    pa.field("github_stars",         pa.int32()),         # engagement signal (3.5), under-30-day papers only
    pa.field("hn_points",            pa.int32()),         # engagement signal (3.5), under-30-day papers only
    pa.field("engagement_refreshed_at", pa.string()),     # ISO date; "" = never engagement-checked
    pa.field("author_count",         pa.int32()),         # len(authors) at ingest -- cohort key for Phase 4 percentile scoring
    pa.field("has_embedding",        pa.bool_()),
    pa.field("vector",               pa.list_(pa.float32(), VECTOR_DIM)),
])


def _extract_year(submitted_date: str) -> int:
    try:
        return int((submitted_date or "")[:4])
    except ValueError:
        return 0


def _r2_env(key: str) -> str:
    return os.getenv(key, "").strip().strip("'\"")


def r2_configured() -> bool:
    return all(_r2_env(k) for k in ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"))


def r2_client():
    """boto3 client for the R2 bucket (build_meta.json; LanceDB has its own connection)."""
    import boto3
    from botocore.config import Config
    return boto3.client(
        "s3",
        endpoint_url=_r2_env("R2_ENDPOINT"),
        aws_access_key_id=_r2_env("R2_ACCESS_KEY_ID"),
        aws_secret_access_key=_r2_env("R2_SECRET_ACCESS_KEY"),
        region_name="auto",
        config=Config(signature_version="s3v4"),
    )


def connect_lancedb(local_path: Optional[str] = None):
    """
    Connect to LanceDB. Uses local_path for testing; otherwise R2 via env vars.
    Returns a LanceDBConnection.
    """
    import lancedb

    if local_path:
        return lancedb.connect(local_path)

    endpoint  = os.getenv("R2_ENDPOINT")
    access_key = os.getenv("R2_ACCESS_KEY_ID")
    secret_key = os.getenv("R2_SECRET_ACCESS_KEY")
    bucket    = os.getenv("R2_BUCKET")

    missing = [k for k, v in {
        "R2_ENDPOINT": endpoint,
        "R2_ACCESS_KEY_ID": access_key,
        "R2_SECRET_ACCESS_KEY": secret_key,
        "R2_BUCKET": bucket,
    }.items() if not v]
    if missing:
        raise EnvironmentError(
            f"Missing R2 env vars: {missing}. Set them or pass local_path= for local mode."
        )

    uri = f"s3://{bucket}/lancedb"
    return lancedb.connect(
        uri,
        storage_options={
            "endpoint_url": endpoint,
            "aws_access_key_id": access_key,
            "aws_secret_access_key": secret_key,
            # R2 has no real AWS region; without this the underlying object_store
            # crate falls back to a hardcoded "us-west-2" default (no IMDS/env
            # available on Cloud Run), which R2 rejects with InvalidRegionName.
            # "auto" is one of R2's accepted pseudo-regions.
            # https://github.com/lancedb/lancedb/issues/1898
            "aws_region": "auto",
        },
    )


def _ensure_new_columns(table):
    """
    Add any LANCEDB_SCHEMA columns an already-existing table is missing.
    db.open_table() returns the table's own persisted schema, not LANCEDB_SCHEMA --
    a table created before a field existed (e.g. the live R2 corpus predates
    enriched_at/openalex_refreshed_at) never gets it just by changing this file.
    Idempotent (checked every open, cheap no-op once caught up); string-typed only,
    since every field added post-launch so far has been one.
    """
    existing_names = set(table.schema.names)
    missing = [f for f in LANCEDB_SCHEMA if f.name not in existing_names]
    if not missing:
        return
    transforms = {}
    for f in missing:
        if pa.types.is_string(f.type):
            transforms[f.name] = "''"
        elif pa.types.is_integer(f.type):
            transforms[f.name] = "0"
    if transforms:
        table.add_columns(transforms)


def get_or_create_papers_table(db):
    """
    Open the 'papers' table if it exists, otherwise create it with LANCEDB_SCHEMA.
    Returns a LanceTable.
    """
    existing = db.list_tables().tables
    if TABLE_NAME in existing:
        table = db.open_table(TABLE_NAME)
        _ensure_new_columns(table)
        return table
    return db.create_table(TABLE_NAME, schema=LANCEDB_SCHEMA, mode="create")


def get_or_create_authors_table(db):
    """Open the 'authors' fame-cache table if it exists, otherwise create it."""
    existing = db.list_tables().tables
    if AUTHORS_TABLE_NAME in existing:
        return db.open_table(AUTHORS_TABLE_NAME)
    return db.create_table(AUTHORS_TABLE_NAME, schema=AUTHORS_SCHEMA, mode="create")


def get_or_create_cohort_stats_table(db):
    """Open the 'cohort_stats' table if it exists, otherwise create it. v2 keeps its own
    ('cohort_stats_v2'), so both corpora can sit in one database during the switch."""
    name = COHORT_STATS_TABLE_NAME + ("_v2" if use_v2() else "")
    existing = db.list_tables().tables
    if name in existing:
        return db.open_table(name)
    return db.create_table(name, schema=COHORT_STATS_SCHEMA, mode="create")


def query_table(table, filter: Optional[str] = None, columns: Optional[List[str]] = None):
    """Read rows from a LanceDB table's underlying lance dataset. Returns a pandas DataFrame."""
    ds = table.to_lance()
    return ds.to_table(filter=filter, columns=columns).to_pandas()


def paper_to_row(p: PaperRecord, vector=None, has_embedding: bool = False) -> dict:
    """Convert PaperRecord to a LanceDB row dict."""
    return {
        "arxiv_id":             p.arxiv_id,
        "s2_id":                p.s2_id or "",
        "title":                p.title or "",
        "abstract":             p.abstract or "",
        "authors":              json.dumps(p.authors) if isinstance(p.authors, list) else (p.authors or "[]"),
        "year":                 _extract_year(p.submitted_date),
        "submitted_date":       p.submitted_date or "",
        "venue":                p.venue or "",
        "citation_count":       int(p.citation_count or 0),
        "max_author_citations": int(p.max_author_citations or 0),
        "fields_of_study":      json.dumps(p.fields_of_study) if isinstance(p.fields_of_study, list) else (p.fields_of_study or "[]"),
        "pdf_url":              p.pdf_url or "",
        "arxiv_url":            p.arxiv_url or "",
        "source":               p.source or "Semantic Scholar",
        "doi":                  p.doi or "",
        "enriched_at":          "",
        "openalex_refreshed_at": "",
        "github_stars":         0,
        "hn_points":            0,
        "engagement_refreshed_at": "",
        "author_count":         len(p.authors) if isinstance(p.authors, list) else 0,
        "has_embedding":        has_embedding,
        "vector":               (vector.tolist() if hasattr(vector, "tolist") else vector) if vector is not None else [0.0] * VECTOR_DIM,
    }


def _load_existing_ids(table) -> set:
    """Return set of all arxiv_ids currently in the table. Used by upsert to detect new vs existing."""
    return set(query_table(table, columns=["arxiv_id"])["arxiv_id"].tolist())


def _escape_sql(s: str) -> str:
    return s.replace("'", "''")


# Fields where a blank/None re-fetch should never clobber a good existing value
# (e.g. arXiv-only re-scan overwriting an S2-enriched venue/title with "").
_COALESCE_FIELDS = (
    "title", "abstract", "authors", "submitted_date", "venue",
    "fields_of_study", "pdf_url", "arxiv_url", "source", "doi", "s2_id",
)
UPDATE_BATCH = 500  # rows per merge_insert flush, matches build_index.py's WRITE_BATCH


def upsert_papers_batch(table, papers: List[PaperRecord], existing_ids: Optional[set] = None) -> tuple:
    """
    Batch upsert papers into LanceDB.

    New papers (arxiv_id not in table): inserted with vector=[0]*768, has_embedding=False.
    Existing papers: metadata merged (new value wins unless blank, citation counts take the
    max, existing vector/has_embedding preserved unless title or abstract actually changed).

    Args:
        table: LanceTable (papers table)
        papers: list of PaperRecord to upsert
        existing_ids: pre-fetched set of arxiv_ids (pass to avoid repeated DB calls in tight loops)

    Returns:
        (inserted_count, updated_count)
    """
    if not papers:
        return 0, 0

    if existing_ids is None:
        existing_ids = _load_existing_ids(table)

    new_rows = []
    existing_papers = []

    for p in papers:
        if p.arxiv_id not in existing_ids:
            new_rows.append(paper_to_row(p, vector=None, has_embedding=False))
            existing_ids.add(p.arxiv_id)
        else:
            existing_papers.append(p)

    inserted = 0
    updated = 0

    if new_rows:
        table.add(new_rows)
        inserted = len(new_rows)

    if existing_papers:
        id_list = ", ".join(f"'{_escape_sql(p.arxiv_id)}'" for p in existing_papers)
        existing_df = query_table(table, filter=f"arxiv_id IN ({id_list})")
        existing_map = {row["arxiv_id"]: row.to_dict() for _, row in existing_df.iterrows()}

        rows_to_write = []
        for p in existing_papers:
            old = existing_map.get(p.arxiv_id)
            if old is None:
                continue
            new = paper_to_row(p, vector=None, has_embedding=False)
            merged = dict(old)
            for key in _COALESCE_FIELDS:
                merged[key] = new[key] if new[key] not in (None, "", "[]") else old.get(key)
            # citation_count is a point-in-time fact (S2 does revise it downward), so
            # newest wins -- except a new value of 0 means "this fetch pass doesn't
            # report citations at all" (e.g. the arXiv scout, which has no citation
            # data and always sends 0), not "citations dropped to zero". Treat 0 the
            # same way _COALESCE_FIELDS treats blank strings: never let it overwrite
            # real data. max_author_citations stays a genuine high-water mark -- it's
            # backfilled once by Stage 3 from a real 0, so max() is correct there.
            merged["citation_count"] = new["citation_count"] or int(old.get("citation_count") or 0)
            merged["max_author_citations"] = max(int(old.get("max_author_citations") or 0), new["max_author_citations"])
            merged["year"] = _extract_year(merged["submitted_date"])
            # Derived from the coalesce-resolved authors field (not new["author_count"]
            # directly), same reasoning as year/submitted_date above -- a re-fetch with a
            # blank authors list is already protected by _COALESCE_FIELDS's "[]" check,
            # so this must follow whatever authors value actually won that resolution.
            merged["author_count"] = len(json.loads(merged["authors"])) if merged.get("authors") else 0
            content_changed = merged["title"] != old.get("title") or merged["abstract"] != old.get("abstract")
            if content_changed:
                merged["has_embedding"] = False
                merged["vector"] = [0.0] * VECTOR_DIM
            rows_to_write.append(merged)

        for start in range(0, len(rows_to_write), UPDATE_BATCH):
            batch = rows_to_write[start : start + UPDATE_BATCH]
            table.merge_insert("arxiv_id").when_matched_update_all().execute(batch)
        updated = len(existing_papers)

    return inserted, updated
