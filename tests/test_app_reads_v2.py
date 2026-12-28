"""The app reading papers_v2 (PAPERS_TABLE=papers_v2), on a small real LanceDB database."""
import json
from datetime import date, datetime, timezone

import numpy as np
import pytest

from backend import pipeline_core as pc
from data_pipeline import compute_cohort_stats as ccs
from data_pipeline import schema
from data_pipeline.v2.records import PAPERS_V2_SCHEMA, PAPER_SIGNALS_SCHEMA as SIGNALS_SCHEMA


def _row(wid, title, day, **ids):
    v = np.random.default_rng(int(wid[-1])).normal(size=768).astype("float32")
    row = {f.name: None for f in PAPERS_V2_SCHEMA}
    row.update(work_id=wid, arxiv_id="", doi="", openalex_id="", title=title, abstract=f"{title} abstract",
               abstract_source="openalex", authors=json.dumps([{"name": "Ada Lovelace", "openalex_author_id": ""}]),
               author_count=1, venue="", pub_date=date.fromisoformat(day), year=int(day[:4]), arxiv_categories=[],
               vector=(v / np.linalg.norm(v)).tolist(), has_vector=True)
    return {**row, **ids}


@pytest.fixture
def v2(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPERS_TABLE", "papers_v2")
    monkeypatch.setenv("CORPUS_DATA_DIR", str(tmp_path))
    caches = (pc._get_lancedb_table_cached, pc._signals_table, pc._cohort_stats_table, pc.load_cohort_stats,
              pc._cached_classic_date_cutoff)
    for c in caches:
        c.cache_clear()
    db = schema.connect_lancedb(str(tmp_path))
    t = db.create_table("papers_v2", schema=PAPERS_V2_SCHEMA)
    t.add([_row("w-1", "graph networks", "2026-12-01", arxiv_id="2612.00001", doi="10.1/x", abstract_source="arxiv"),
           _row("w-2", "graph learning", "2026-06-01", doi="10.1/y"),
           _row("w-3", "graph theory", "2025-01-01", openalex_id="w99")])
    t.create_fts_index("title", use_tantivy=False)
    s = db.create_table("paper_signals", schema=SIGNALS_SCHEMA)
    s.add([{**{f.name: None for f in SIGNALS_SCHEMA}, "work_id": w, "citation_count": n, "max_author_citations": 0}
           for w, n in (("w-1", 0), ("w-2", 7))])  # w-3 has no signals row
    yield db
    for c in caches:
        c.cache_clear()


def test_hydrate_keys_links_authors_and_citations(v2):
    a, b, c = (pc.get_paper(w) for w in ("w-1", "w-2", "w-3"))
    assert (a.arxiv_id, a.arxiv_url, a.pdf_url) == ("w-1", "https://arxiv.org/abs/2612.00001", "https://arxiv.org/pdf/2612.00001")
    assert (b.arxiv_url, b.pdf_url, b.citation_count) == ("https://doi.org/10.1/y", "", 7)
    assert (c.arxiv_url, c.citation_count) == ("https://openalex.org/w99", 0)
    assert a.authors == ["Ada Lovelace"] and (a.source, b.source) == ("arXiv", "OpenAlex")
    assert a.submitted_date.date() == date(2026, 12, 1)
    assert pc.get_paper("missing' OR 1=1 --") is None


def test_health_describes_papers_v2_not_the_old_build_meta(v2, tmp_path):
    (tmp_path / "build_meta.json").write_text('{"built_at": "2026-07-07T00:00:00+00:00", "corpus_size": 385655}')
    meta = pc.read_build_meta()
    age = datetime.now(timezone.utc) - datetime.fromisoformat(meta["built_at"])
    assert meta["corpus_size"] == 3 and abs(age.total_seconds()) < 3600


def test_date_window_and_both_search_arms(v2):
    start, end = date(2026, 6, 1), date(2026, 12, 1)
    assert pc.count_papers_in_range(start, end) == 2  # both ends inclusive
    table = pc.get_lancedb_table()
    q = np.array(table.search().where("work_id = 'w-2'").to_list()[0]["vector"])
    fts, vec, dist = pc._lancedb_hybrid_stage1(table, "graph", q, extra_where=pc._date_where(str(start), str(end)))
    assert set(fts) == set(vec) == {"w-1", "w-2"}
    assert vec["w-2"] == 1 and dist["w-2"] == pytest.approx(0, abs=1e-5)


def test_every_quality_filter_runs_on_v2(v2):
    table = pc.get_lancedb_table()
    for q in ("any", "recent", "emerging", "influential", "classic"):
        where = pc.resolve_quality_lancedb_filter(q)
        assert where is None or table.count_rows(where) > 0, q


def test_empty_fame_never_claims_traction(v2):
    stats = schema.get_or_create_cohort_stats_table(v2)
    assert stats.name == "cohort_stats_v2"
    assert ccs.write_cohort_stats(stats, ccs.compute_cohorts(None, ccs.load_v2_rows(v2))) > 0
    p = pc.get_paper("w-2")
    _score, h_fame, paper_used = pc.compute_impact(p, 10, 50, pc.resolve_moneyball_weights())
    assert h_fame is None and paper_used
    assert "not yet available" in pc._fame_bullet(h_fame, p.max_author_citations, p.enriched_at)


def test_v2_is_the_default_and_the_old_table_needs_asking(monkeypatch):
    monkeypatch.delenv("PAPERS_TABLE", raising=False)
    assert schema.use_v2()  # a deploy that forgets the setting must not read the old table
    monkeypatch.setenv("PAPERS_TABLE", "papers")
    assert not schema.use_v2()
    assert pc._date_where("2026-01-01", "2026-02-01") == "submitted_date >= '2026-01-01' AND submitted_date <= '2026-02-01T23:59:59'"
