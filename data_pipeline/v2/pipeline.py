"""The v2 data pipeline (docs/data-layer-v2-design.md). One command line for every step.
Writes only to the folders given, never to R2.

    python -m data_pipeline.v2.pipeline build --month 2026-03 --out "D:/B2 Foundation/v2_pilot"
    python -m data_pipeline.v2.pipeline build --from 2024-12 --to 2026-12 --out "D:/B2 Foundation/v2_backfill"
    python -m data_pipeline.v2.pipeline vectors --db "D:/B2 Foundation/v2_pilot/lancedb" --check 300 --fill

build    harvest arXiv cs (records whose v1 date is in the month), fetch OpenAlex CS works
         with an abstract published in the month, resolve identities, look up S2 for
         vectors, citations and more ids, write the three tables, time the indexes, and
         write metrics.json. Raw responses are kept, and a rerun re-parses them.
vectors  embed locally the papers S2 has no vector for, or check local against S2.
"""
import argparse
import calendar
import hashlib
import json
import logging
import os
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import List

import lancedb
import numpy as np
import pyarrow as pa
from dotenv import load_dotenv
from lancedb.index import IvfPq

from . import sources
from .records import (PAPER_SIGNALS_SCHEMA, PAPERS_V2_SCHEMA, TOP_VENUES, WORK_IDS_SCHEMA, Candidate, Resolver,
                      canonical, is_blocked, norm_text, venue_rule, venue_tier)

log = logging.getLogger("v2")
# English only (user, 2026-12-16): the app supports English briefs, and non-English
# works were 10% of the March OpenAlex gate. OpenAlex types conference papers as
# conference-paper, which article|preprint dropped: 15,056 March works (design doc 17.1).
OA_TYPES = ("article", "preprint", "conference-paper")
OA_FILTER = ("primary_topic.field.id:17,has_abstract:true,type:" + "|".join(OA_TYPES) + ",language:en,"
             "from_publication_date:{a},to_publication_date:{b}")
METRIC_COLS = ("title_norm", "doi", "arxiv_id", "s2_paper_id", "dblp_key", "has_vector", "abstract_source", "work_type",
               "venue_tier", "venue_tier_source", "pub_date")


def _cached(raw_dir: Path, fetch, parse_raw):
    """Fetch once, then re-parse the raw pages on later runs (a DONE file marks a full fetch)."""
    if (raw_dir / "DONE").exists():
        log.info("re-parsing %s", raw_dir)
        yield from parse_raw(raw_dir)
        return
    yield from fetch()
    (raw_dir / "DONE").write_text(datetime.now(timezone.utc).isoformat())


def _months(start: str, end: str) -> List[str]:
    y, m = map(int, start.split("-"))
    out = []
    while f"{y:04d}-{m:02d}" <= end:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def build(args) -> None:
    """Harvest (or re-parse) a window of whole months, resolve identities across the whole
    window with one resolver, look up S2, write the three tables once, build the indexes and
    write metrics.json. One month (--month) or a backfill window (--from/--to)."""
    load_dotenv(args.env)
    out = Path(args.out)
    raw = Path(args.raw) if args.raw else out / "raw"
    months = _months(args.from_month, args.to_month)
    key = months[0] if len(months) == 1 else f"{months[0]}_{months[-1]}"  # one month keeps its old raw folders
    y, m = map(int, months[-1].split("-"))
    first, last = date.fromisoformat(months[0] + "-01"), date(y, m, calendar.monthrange(y, m)[1])
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metrics: dict = {"window": key, "run_at": now}
    t0 = time.time()

    # 1. arXiv, harvested once for the whole window: the OAI datestamp is the last change, so
    # harvest from the window start to today and keep records whose v1 date is in the window.
    arxiv_dir = raw / "arxiv" / key
    all_arxiv = arxiv_n = 0
    res = Resolver()
    id_source: dict = {}

    def add(c: Candidate) -> None:
        res.resolve(c)
        for k in c.ids.items():
            id_source.setdefault(k, c.source)
        c.pack()

    for c in _cached(arxiv_dir, lambda: sources.arxiv_oai(first.isoformat(), date.today().isoformat(), arxiv_dir), sources.arxiv_raw):
        all_arxiv += 1
        if args.fetch_only:
            continue
        if first.isoformat() <= c.pub_date <= last.isoformat():
            add(c)
            arxiv_n += 1
    metrics["arxiv_records_harvested"] = all_arxiv
    metrics["arxiv_in_window"] = arxiv_n
    metrics["arxiv_pages"] = len(list(arxiv_dir.glob("page-*")))
    log.info("arxiv: %d in window of %d harvested (%.0f s)", arxiv_n, all_arxiv, time.time() - t0)

    # 2. OpenAlex, month by month, so a crash resumes from the last finished month.
    # Raw pages are keyed by the filter, so changing the gate refetches instead of re-parsing old pages.
    oa_key = os.environ["OPENALEX_API_KEY"]
    blocked: Counter = Counter()
    oa_n, metrics["openalex_count_reported"], metrics["openalex_pages"] = 0, 0, 0
    for mo in months:
        my, mm = map(int, mo.split("-"))
        oa_filter = OA_FILTER.format(a=f"{mo}-01", b=f"{mo}-{calendar.monthrange(my, mm)[1]:02d}")
        oa_dir = raw / "openalex" / f"{mo}-{hashlib.sha256(oa_filter.encode()).hexdigest()[:8]}"
        if not (oa_dir / "DONE").exists():
            metrics["openalex_count_reported"] += sources.openalex_count(oa_filter, oa_key)
        works = _cached(oa_dir, lambda: sources.openalex_works(oa_filter, oa_key, oa_dir), sources.openalex_raw)
        if args.fetch_only:
            log.info("openalex %s: %d works saved", mo, sum(1 for _ in works))
            continue
        # Identity (step 3) runs as records stream in. arXiv went first, so arXiv papers mint the older work_ids.
        for c in works:
            oa_n += 1
            if is_blocked(c.venue_id):
                blocked[c.venue_id] += 1
            else:
                add(c)
        metrics["openalex_pages"] += len(list(oa_dir.glob("page-*")))
    if args.fetch_only:
        log.info("fetch only: %d arXiv records harvested, stopping before the build (%.0f s)", all_arxiv, time.time() - t0)
        return
    metrics["openalex_filter"] = OA_FILTER
    metrics["openalex_fetched"] = oa_n
    metrics["openalex_blocked"] = {"total": sum(blocked.values()), **blocked}
    log.info("openalex: %d after the block list (%.0f s)", oa_n - sum(blocked.values()), time.time() - t0)
    metrics["identity_before_s2"] = dict(res.stats)

    # 3b. Venue rule (user, 2026-12-17): arXiv, DBLP-listed or OpenAlex core get in. The rest stays
    # in the raw pages, so a later rule change needs no refetch. Before S2, to skip lookups for cut works.
    dblp = sources.dblp_index(Path(args.dblp), min_year=first.year - 1)
    why = venue_rule(res.works, dblp)
    cut = {w for w, r in why.items() if r == "cut"}
    metrics["admitted_by"] = dict(Counter(why.values()))
    metrics["cut_by_work_type"] = dict(Counter(next((c.work_type for c in res.works[w] if c.source == "openalex"), "")
                                               for w in cut))
    metrics["cut_top_venues"] = Counter(next((c.venue for c in res.works[w] if c.venue), "") for w in cut).most_common(20)
    log.info("venue rule: %s", metrics["admitted_by"])

    # 3c. Track facts for the top-venue tier (design doc 17.16): AAAI side tracks from its OAI sets,
    # and CVPR/ICCV main-conference papers from CVF's one-page-per-conference listings.
    aaai_dir = raw / "aaai_side" / key
    aaai_side = {r["doi"] for r in _cached(aaai_dir, lambda: sources.aaai_side_tracks(aaai_dir), sources.aaai_raw)}
    years = range(first.year - 1, last.year + 1)
    cvf = [p for conf in [f"CVPR{x}" for x in years] + [f"ICCV{x}" for x in years if x % 2]
           for p in sources.cvf_papers(conf, raw / "cvf")]
    extra = {"aaai_side": aaai_side, "cvf_arxiv": {p["arxiv"]: p["venue"] for p in cvf if p["arxiv"]},
             "cvf_title": {p["title_norm"]: p["venue"] for p in cvf if p["title_norm"]}}
    metrics["aaai_side_track_dois"] = len(aaai_side)
    metrics["cvf_papers"] = dict(Counter(p["venue"] for p in cvf))

    # 4. S2 lookup per work: arXiv id first, else a publisher DOI.
    s2_key = os.environ["S2_API_KEY"]
    s2_dir = raw / "s2" / key
    s2_dir.mkdir(parents=True, exist_ok=True)
    query = []
    for wid, cands in res.works.items():
        if wid in cut:
            continue
        ids = {s: v for c in cands for s, v in c.ids.items()}
        if ids.get("arxiv"):
            query.append((wid, f"ARXIV:{ids['arxiv']}"))
        elif ids.get("doi"):
            query.append((wid, f"DOI:{ids['doi']}"))
    metrics["s2_queryable_works"] = len(query)
    metrics["s2_unqueryable_works"] = len(res.works) - len(cut) - len(query)
    vectors: dict = {}  # work_id -> its place in `query`, which finds the vector on disk
    s2_cites: dict = {}
    s2_calls = 0
    for i in range(0, len(query), 500):
        chunk = query[i:i + 500]
        papers = sources.s2_batch([q for _, q in chunk], s2_key, s2_dir, f"batch-{i // 500:04d}")
        s2_calls += 1
        for j, ((wid, q), p) in enumerate(zip(chunk, papers)):
            if not p:
                continue
            ext = {k.lower(): v for k, v in (p.get("externalIds") or {}).items()}
            ids = {"s2": p.get("paperId"), "arxiv": ext.get("arxiv"), "doi": ext.get("doi"), "dblp": ext.get("dblp")}
            scheme, value = q.split(":", 1)
            ids[scheme.lower()] = value  # the id we asked by, so the lookup always lands on its work
            cand = Candidate(source="s2", ids=ids, title="")
            wid2 = res.resolve(cand)  # may merge two works that S2 says are one paper
            for k in cand.ids.items():
                id_source.setdefault(k, "s2")
            if p["has_vector"]:
                vectors[wid2] = i + j
            if p.get("citationCount") is not None:
                s2_cites[wid2] = int(p["citationCount"])
        if (i // 500) % 10 == 0:
            log.info("s2: %d of %d looked up", i + len(chunk), len(query))
    metrics["s2_calls"] = s2_calls
    metrics["identity_after_s2"] = dict(res.stats)
    metrics["review_pairs"] = len(res.review)
    # A later merge can fold a work away after its vector was stored: re-key to the final work.
    vectors = {res.final(w): v for w, v in vectors.items()}
    s2_cites = {res.final(w): c for w, c in s2_cites.items()}
    # An S2 merge can fold works together. The merged work keeps the reason of any admitted part.
    reason = {}
    for w, r in why.items():
        if r != "cut":
            reason[res.final(w)] = r

    # 5. Canonical rows, written in batches. Each work is dropped from memory once written.
    @lru_cache(maxsize=4)
    def s2_vectors(batch: int):
        return np.load(s2_dir / f"batch-{batch:04d}.npy")

    db = lancedb.connect(str(out / "lancedb"))
    papers = db.create_table("papers_v2", schema=PAPERS_V2_SCHEMA, mode="overwrite")
    signals_table = db.create_table("paper_signals", schema=PAPER_SIGNALS_SCHEMA, mode="overwrite")
    write_s = 0.0

    def flush() -> None:
        nonlocal write_s
        t = time.time()
        if full:
            # Works S2 has no vector for keep a null vector (has_vector=False) until the local-embed step.
            papers.add(pa.Table.from_pylist(full, schema=PAPERS_V2_SCHEMA), on_bad_vectors="null")
            signals_table.add(pa.Table.from_pylist(signals, schema=PAPER_SIGNALS_SCHEMA))
        full.clear()
        signals.clear()
        write_s += time.time() - t

    rows, full, signals = [], [], []  # rows keeps only the short fields the metrics below need
    sources_per_work: Counter = Counter()
    vector_missing: Counter = Counter()
    cross_month = 0
    for wid in list(res.works):
        cands = res.works.pop(wid)
        if wid not in reason:
            continue
        for c in cands:
            c.unpack()
        kinds = {c.source for c in cands}
        sources_per_work["+".join(sorted(kinds))] += 1
        # Works whose arXiv v1 and OpenAlex publication fall in different months: one row each here,
        # where stacked monthly builds would have held two.
        a, o = (next((c.pub_date[:7] for c in cands if c.source == src), "") for src in ("arxiv", "openalex"))
        cross_month += bool(a and o and a != o)
        row = canonical(wid, cands, now)
        row["admitted_by"] = reason[wid]
        tier, tier_src, dkey, dvenue = venue_tier(cands, dblp, extra)
        row.update(venue_tier=tier, venue_tier_source=tier_src)
        if dkey:
            row["dblp_key"] = dkey  # the dump's own key, in DBLP's case
        if dvenue and not row["venue"]:
            row["venue"], row["venue_source"] = dvenue, "dblp"
        at = vectors.get(wid)
        vec = s2_vectors(at // 500)[at % 500].tolist() if at is not None else None
        if not vec:
            vector_missing["+".join(sorted(kinds - {"s2"}))] += 1
        row.update(vector=vec, vector_source="s2" if vec else "", vector_text_hash=row["text_hash"] if vec else "",
                   has_vector=bool(vec), fame_tier=0, citation_tier=0)
        row["pub_date"] = date.fromisoformat(row["pub_date"]) if row["pub_date"] else None
        full.append(row)
        rows.append({**{k: row[k] for k in METRIC_COLS}, "abstract": bool(row["abstract"])})
        oa_cite = next((c.citation_count for c in cands if c.source == "openalex" and c.citation_count is not None), None)
        cite = max(x for x in (oa_cite, s2_cites.get(wid), 0) if x is not None)
        signals.append({"work_id": wid, "citation_count": cite,
                        "citation_source": "s2" if s2_cites.get(wid, -1) == cite and cite else ("openalex" if cite else ""),
                        "max_author_citations": 0, "fame_source": "", "github_stars": 0, "hn_points": 0,
                        "signals_updated_at": now})
        if len(full) >= 10_000:
            flush()
    flush()
    log.info("papers_v2: %d rows written (%.0f s)", len(rows), time.time() - t0)

    # 6. Write the id table and time the indexes
    timings = {}
    t = time.time()
    id_table = db.create_table("work_ids", schema=WORK_IDS_SCHEMA, mode="overwrite")
    id_rows = ({"scheme": s, "value": v, "work_id": w, "first_seen": now, "source": id_source.get((s, v), "")}
               for (s, v), w in res.by_id.items() if w in reason)
    while batch := list(islice(id_rows, 200_000)):
        id_table.add(pa.Table.from_pylist(batch, schema=WORK_IDS_SCHEMA))
    timings["write_s"] = round(write_s + time.time() - t, 1)
    t = time.time()
    papers.create_index("vector", config=IvfPq(distance_type="cosine", num_sub_vectors=96))
    timings["ivf_pq_s"] = round(time.time() - t, 1)
    for col in ("title", "abstract"):
        t = time.time()
        papers.create_fts_index(col, use_tantivy=False, replace=True)
        timings[f"fts_{col}_s"] = round(time.time() - t, 1)
    t = time.time()
    for col in ("work_id", "pub_date", "year"):
        papers.create_scalar_index(col, index_type="BTREE")
    for col in ("has_vector", "work_type", "date_precision", "is_landmark", "admitted_by", "venue_tier"):
        papers.create_scalar_index(col, index_type="BITMAP")
    timings["scalar_s"] = round(time.time() - t, 1)
    metrics["index_timings"] = timings
    metrics["rows"] = {"papers_v2": len(rows), "work_ids": id_table.count_rows(),
                       "paper_signals": signals_table.count_rows()}
    metrics["disk_mb"] = round(sum(f.stat().st_size for f in (out / "lancedb").rglob("*") if f.is_file()) / 1e6, 1)

    # 7. Quality measures
    by_title = Counter(r["title_norm"] for r in rows if r["title_norm"])
    by_doi = Counter(r["doi"] for r in rows if r["doi"])
    metrics["works_by_sources"] = dict(sources_per_work)
    metrics["duplicate_title_groups"] = sum(1 for n in by_title.values() if n > 1)
    metrics["duplicate_doi_groups"] = sum(1 for n in by_doi.values() if n > 1)
    metrics["empty_abstract_rows"] = sum(1 for r in rows if not r["abstract"])
    metrics["with_vector"] = sum(1 for r in rows if r["has_vector"])
    metrics["vector_missing_by_source"] = dict(vector_missing)
    metrics["abstract_source"] = dict(Counter(r["abstract_source"] for r in rows))
    metrics["work_type"] = dict(Counter(r["work_type"] for r in rows))
    metrics["venue_tier"] = dict(Counter(f'{r["venue_tier"]}:{r["venue_tier_source"]}' for r in rows))
    metrics["tier1_venues"] = Counter(TOP_VENUES.get("/".join(r["dblp_key"].split("/")[:2]), "(arXiv comment)") if r["venue_tier_source"] == "dblp" else f'({r["venue_tier_source"]})'
                                      for r in rows if r["venue_tier"] == 1).most_common(40)
    metrics["duplicate_arxiv_groups"] = sum(1 for n in Counter(r["arxiv_id"] for r in rows if r["arxiv_id"]).values() if n > 1)
    metrics["cross_month_works"] = cross_month
    metrics["rows_by_month"] = dict(sorted(Counter(str(r["pub_date"])[:7] for r in rows).items()))
    if len(months) == 1:
        metrics.update(_old_table_coverage(args.old_db, months[0], rows))
    metrics["total_s"] = round(time.time() - t0, 1)

    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    with open(out / "review.jsonl", "w", encoding="utf-8") as f:
        for r in res.review:
            f.write(json.dumps(r) + "\n")
    log.info("done: %s", json.dumps(metrics, indent=1))


def _old_table_coverage(old_db: str, month: str, rows: list) -> dict:
    """How many of the old table's S2-only rows for this month come back in v2, and with an abstract."""
    old = lancedb.connect(old_db).open_table("papers")
    df = (old.search().where(f"submitted_date LIKE '{month}%'")
          .select(["arxiv_id", "s2_id", "title", "abstract"]).limit(1_000_000).to_pandas())
    v2_s2 = {r["s2_paper_id"] for r in rows if r["s2_paper_id"]}
    v2_arxiv = {r["arxiv_id"] for r in rows if r["arxiv_id"]}
    v2_title = {r["title_norm"]: bool(r["abstract"]) for r in rows}
    out: dict = defaultdict(int)
    for r in df.itertuples():
        s2_only = str(r.arxiv_id).startswith("s2:")
        kind = "old_s2_only" if s2_only else "old_arxiv"
        empty = not (r.abstract or "").strip()
        out[f"{kind}_rows"] += 1
        out[f"{kind}_empty_abstract"] += empty
        hit = (r.s2_id in v2_s2) if s2_only else (str(r.arxiv_id).lower() in v2_arxiv)
        hit = hit or norm_text(r.title) in v2_title
        out[f"{kind}_found_in_v2"] += hit
        if empty and hit:
            out[f"{kind}_empty_abstract_found_in_v2"] += 1
    return {"old_table_coverage": dict(out)}


# ---- Vectors ----
COLS = ["work_id", "title", "abstract", "text_hash"]


def _embed(rows, bundle):
    t = time.time()
    from data_pipeline.build_index import embed_papers_with_model
    vecs = embed_papers_with_model(rows, *bundle)
    return vecs, time.time() - t


def check_against_s2(table, bundle, n: int) -> dict:
    df = table.search().where("has_vector = true").select(COLS + ["vector"]).limit(n).to_pandas()
    vecs, secs = _embed(df[COLS].to_dict("records"), bundle)
    s2 = np.stack(df["vector"].to_numpy()).astype("float32")
    s2 /= np.linalg.norm(s2, axis=1, keepdims=True) + 1e-8
    cos = (vecs * s2).sum(axis=1)
    return {"papers": len(df), "seconds": round(secs, 1), "cosine_min": round(float(cos.min()), 4),
            "cosine_median": round(float(np.median(cos)), 4), "cosine_p05": round(float(np.percentile(cos, 5)), 4),
            "below_0_95": int((cos < 0.95).sum())}


def fill_missing(table, bundle, chunk: int = 5000) -> dict:
    """Full rows go back through merge_insert. Writing only the vector columns made
    LanceDB 0.37.1 drop the IVF_PQ index on papers_v2 (pilot, 2026-12-16), while
    full rows keep it, with the new vectors indexed by optimize()."""
    done, embed_s, write_s, t0 = 0, 0.0, 0.0, time.time()
    # In chunks, each saved before the next: a stopped run picks up at the rows still without a vector.
    while (rows := table.search().where("has_vector = false").limit(chunk).to_arrow()).num_rows:
        secs, wrote = _fill_chunk(table, bundle, rows)
        done, embed_s, write_s = done + rows.num_rows, embed_s + secs, write_s + wrote
        log.info("vectors: %d filled (%.0f s)", done, time.time() - t0)
    if not done:
        return {"papers": 0}
    if "vector_idx" not in [i.name for i in table.list_indices()]:
        raise RuntimeError("vector index lost after merge_insert")
    t = time.time()
    table.optimize()  # new vectors join the IVF_PQ index
    return {"papers": done, "embed_seconds": round(embed_s, 1), "papers_per_second": round(done / embed_s, 2),
            "write_seconds": round(write_s, 1), "optimize_seconds": round(time.time() - t, 1),
            "unindexed_after": table.index_stats("vector_idx").num_unindexed_rows}


def _fill_chunk(table, bundle, rows):
    vecs, secs = _embed(rows.select(COLS).to_pylist(), bundle)
    n = rows.num_rows
    updates = {
        "vector": pa.FixedSizeListArray.from_arrays(pa.array(vecs.reshape(-1)), vecs.shape[1]),
        "has_vector": pa.array([True] * n),
        "vector_source": pa.array(["local"] * n),
        "vector_text_hash": rows.column("text_hash"),
    }
    for name, arr in updates.items():
        rows = rows.set_column(rows.schema.get_field_index(name), rows.schema.field(name), arr.cast(rows.schema.field(name).type))
    t = time.time()
    table.merge_insert("work_id").when_matched_update_all().execute(rows.select(table.schema.names))
    return secs, time.time() - t


def vectors(args) -> None:
    """Embed locally the rows S2 has no vector for (D2-05), with the same SPECTER2 base
    and proximity adapter build_index.py uses, so local and S2 vectors share one space.
    --check N compares N local vectors with S2's. --fill embeds every has_vector=false row."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # models are cached, skip the slow HF metadata calls
    from data_pipeline.build_index import load_embedding_model  # loads torch: only for this step
    table = lancedb.connect(args.db).open_table("papers_v2")
    t = time.time()
    bundle = load_embedding_model("allenai/specter2_base")
    out = {"model_load_seconds": round(time.time() - t, 1)}
    if args.check:
        out["check_vs_s2"] = check_against_s2(table, bundle, args.check)
        log.info("check: %s", out["check_vs_s2"])
    if args.fill:
        out["fill"] = fill_missing(table, bundle)
        out["rows_without_vector_after"] = table.count_rows("has_vector = false")
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m data_pipeline.v2.pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the three tables for one month")
    b.add_argument("--month", help="one month, YYYY-MM")
    b.add_argument("--from", dest="from_month", help="backfill window start, YYYY-MM")
    b.add_argument("--to", dest="to_month", help="backfill window end, YYYY-MM")
    b.add_argument("--out", required=True)
    b.add_argument("--fetch-only", action="store_true", help="save the arXiv and OpenAlex raw pages, then stop")
    b.add_argument("--raw", default="", help="raw page folder, default <out>/raw (share one across builds)")
    b.add_argument("--dblp", default=os.environ.get("RA_DBLP_DUMP", "D:/B2 Foundation/v2_pilot/dblp/dblp.xml.gz"),
                   help="DBLP dump for the venue rule, at most 45 days old")
    b.add_argument("--env", default=os.environ.get("RA_ENV_FILE", "D:/B2 Foundation/researchagent/.env"))
    b.add_argument("--old-db", default=os.environ.get("RA_OLD_DB", "D:/B2 Foundation/researchagent/data_pipeline/lancedb"),
                   help="old papers table, for the coverage comparison only")
    sub.add_parser("openreview-token", help="YOU run this in your own terminal: log in once, save a 1-week read token")
    sub.add_parser("openreview-check", help="one read-only call that proves the token passes OpenReview's bot check")
    v = sub.add_parser("vectors", help="check or fill local vectors in papers_v2")
    v.add_argument("--db", required=True)
    v.add_argument("--check", type=int, default=0)
    v.add_argument("--fill", action="store_true")
    args = ap.parse_args()
    if args.cmd == "build":
        if args.month:
            args.from_month = args.to_month = args.month
        if not (args.from_month and args.to_month):
            ap.error("build needs --month, or --from and --to")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.cmd == "openreview-token":
        sources.openreview_mint_token()
    elif args.cmd == "openreview-check":
        sources.openreview_check()
    else:
        build(args) if args.cmd == "build" else vectors(args)


if __name__ == "__main__":
    main()
