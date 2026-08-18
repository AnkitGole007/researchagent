from datetime import datetime, timedelta

from data_pipeline.fetch_corpus import (
    parse_s2_paper, enrich_author_citations, prune_stale_papers, ENRICH_MAX_AGE_DAYS,
    resolve_arxiv_s2_ids, merge_s2_duplicates, run_ingestion, backfill_author_count,
)
from data_pipeline.schema import (
    connect_lancedb, get_or_create_papers_table, get_or_create_authors_table,
    upsert_papers_batch, query_table, PaperRecord,
)


def test_parse_extracts_arxiv_id():
    raw = {
        "paperId": "s2abc",
        "title": "Test",
        "abstract": "Abstract",
        # authors returns only authorId + name from bulk endpoint (no citationCount)
        "authors": [{"authorId": "1", "name": "Alice"}],
        "year": 2024,
        "publicationDate": "2024-01-15",
        "venue": "NeurIPS",
        "citationCount": 10,
        "externalIds": {"ArXiv": "2401.00001"},
        "openAccessPdf": {"url": "https://arxiv.org/pdf/2401.00001"},
        "s2FieldsOfStudy": [{"category": "Computer Science"}],
    }
    paper = parse_s2_paper(raw)
    assert paper.arxiv_id == "2401.00001"
    # max_author_citations is always 0 from bulk endpoint (no authors.citationCount)
    assert paper.max_author_citations == 0


def test_parse_handles_non_arxiv():
    raw = {
        "paperId": "s2_only_id",
        "title": "T",
        "abstract": "A",
        "authors": [],
        "externalIds": {},
        "citationCount": 0,
    }
    paper = parse_s2_paper(raw)
    assert paper is not None
    assert paper.arxiv_id == "s2:s2_only_id"
    assert paper.s2_id == "s2_only_id"


def test_parse_extracts_real_doi_when_present():
    raw = {
        "paperId": "s2abc", "title": "T", "abstract": "A", "authors": [],
        "externalIds": {"ArXiv": "2401.00001", "DOI": "10.1234/real.doi"},
        "citationCount": 0,
    }
    assert parse_s2_paper(raw).doi == "10.1234/real.doi"


def test_parse_synthesizes_arxiv_doi_when_s2_has_none():
    raw = {
        "paperId": "s2abc", "title": "T", "abstract": "A", "authors": [],
        "externalIds": {"ArXiv": "2401.00001"},
        "citationCount": 0,
    }
    assert parse_s2_paper(raw).doi == "10.48550/arXiv.2401.00001"


def _make_paper(arxiv_id, s2_id, submitted_date="2024-01-01"):
    return PaperRecord(
        arxiv_id=arxiv_id, s2_id=s2_id, title="T", abstract="A",
        authors=["Alice"], submitted_date=submitted_date, venue="NeurIPS",
        citation_count=1, max_author_citations=0,
        pdf_url="u", arxiv_url="u", fields_of_study=["Computer Science"],
    )


def test_enrich_skips_recently_enriched_row(tmp_path, monkeypatch):
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    upsert_papers_batch(table, [_make_paper("2301.1", "s2a"), _make_paper("2301.2", "s2b")])

    fresh = datetime.now().strftime("%Y-%m-%d")
    stale = (datetime.now() - timedelta(days=ENRICH_MAX_AGE_DAYS + 5)).strftime("%Y-%m-%d")
    rows = query_table(table).to_dict("records")
    for row in rows:
        row["enriched_at"] = fresh if row["arxiv_id"] == "2301.1" else stale
    table.merge_insert("arxiv_id").when_matched_update_all().execute(rows)

    seen_ids = []

    def fake_fetch_json(url, payload=None, params=None, headers=None, timeout=30):
        seen_ids.extend(payload["ids"])
        return [{"paperId": sid, "authors": [{"citationCount": 500}]} for sid in payload["ids"]]

    monkeypatch.setattr("data_pipeline.fetch_corpus._fetch_json", fake_fetch_json)

    updated = enrich_author_citations(table)

    assert seen_ids == ["s2b"]  # the fresh row was never re-queried
    assert updated == 1
    result = query_table(table, filter="arxiv_id = '2301.2'").iloc[0]
    assert result["max_author_citations"] == 500
    assert result["enriched_at"] == datetime.now().strftime("%Y-%m-%d")


def test_enrich_stamps_zero_result_so_it_stops_being_requeried(tmp_path, monkeypatch):
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    upsert_papers_batch(table, [_make_paper("2301.3", "s2c")])

    monkeypatch.setattr(
        "data_pipeline.fetch_corpus._fetch_json",
        lambda url, payload=None, params=None, headers=None, timeout=30: [
            {"paperId": "s2c", "authors": []}  # S2 has no author-citation data for this one
        ],
    )
    updated = enrich_author_citations(table)
    assert updated == 1  # row was processed even though max_author_citations stayed 0
    row = query_table(table, filter="arxiv_id = '2301.3'").iloc[0]
    assert row["max_author_citations"] == 0
    assert row["enriched_at"] != ""

    calls = []
    monkeypatch.setattr(
        "data_pipeline.fetch_corpus._fetch_json",
        lambda *a, **k: calls.append(1),
    )
    updated2 = enrich_author_citations(table)
    assert updated2 == 0
    assert calls == []  # already-fresh row must not trigger another S2 call


def test_resolve_arxiv_s2_ids_backfills_blank_s2_id(tmp_path, monkeypatch):
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    upsert_papers_batch(table, [
        _make_paper("2401.10", ""),   # arXiv-scouted, no s2_id yet
        _make_paper("s2:xyz", "xyz"),  # already has one, should be skipped entirely
    ])

    seen_ids = []

    def fake_fetch_json(url, payload=None, params=None, headers=None, timeout=30):
        seen_ids.extend(payload["ids"])
        return [{"paperId": "resolved-s2-id", "externalIds": {"DOI": "10.1/real"}, "citationCount": 5}]

    monkeypatch.setattr("data_pipeline.fetch_corpus._fetch_json", fake_fetch_json)

    resolved = resolve_arxiv_s2_ids(table)
    assert seen_ids == ["ARXIV:2401.10"]
    assert resolved == 1
    row = query_table(table, filter="arxiv_id = '2401.10'").iloc[0]
    assert row["s2_id"] == "resolved-s2-id"
    assert row["doi"] == "10.1/real"
    assert row["citation_count"] == 5  # was 1 (_make_paper's default), S2's 5 is higher


def test_resolve_arxiv_s2_ids_falls_back_to_synthetic_doi(tmp_path, monkeypatch):
    """When S2 has no DOI on record, every row here is a real arXiv paper by
    construction (s2:-prefixed rows are filtered out), so the arXiv auto-DOI always
    applies -- this is what makes these rows visible to refresh_openalex.py afterward."""
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    upsert_papers_batch(table, [_make_paper("2401.20", "")])

    monkeypatch.setattr(
        "data_pipeline.fetch_corpus._fetch_json",
        lambda url, payload=None, params=None, headers=None, timeout=30: [{"paperId": "s2id", "citationCount": None}],
    )

    resolve_arxiv_s2_ids(table)
    row = query_table(table, filter="arxiv_id = '2401.20'").iloc[0]
    assert row["doi"] == "10.48550/arXiv.2401.20"
    assert row["citation_count"] == 1  # citationCount was None -- kept the existing value, not overwritten to 0


def test_resolve_arxiv_s2_ids_never_regresses_citation_count(tmp_path, monkeypatch):
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    upsert_papers_batch(table, [_make_paper("2401.30", "")])  # citation_count=1 via _make_paper default

    monkeypatch.setattr(
        "data_pipeline.fetch_corpus._fetch_json",
        lambda url, payload=None, params=None, headers=None, timeout=30: [{"paperId": "s2id", "citationCount": 0}],
    )

    resolve_arxiv_s2_ids(table)
    row = query_table(table, filter="arxiv_id = '2401.30'").iloc[0]
    assert row["citation_count"] == 1  # max(1, 0) -- S2's lower count never overwrites a higher existing one


def test_enrich_populates_author_fame_cache(tmp_path, monkeypatch):
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    authors_table = get_or_create_authors_table(db)
    upsert_papers_batch(table, [_make_paper("2401.20", "s2z")])

    def fake_fetch_json(url, payload=None, params=None, headers=None, timeout=30):
        return [{
            "paperId": "s2z",
            "authors": [
                {"authorId": "A1", "name": "Alice", "citationCount": 9000},
                {"authorId": "A2", "name": "Bob", "citationCount": 50},
            ],
        }]

    monkeypatch.setattr("data_pipeline.fetch_corpus._fetch_json", fake_fetch_json)

    enrich_author_citations(table, authors_table=authors_table)

    cached = query_table(authors_table).set_index("author_id")
    assert cached.loc["A1", "citation_count"] == 9000
    assert cached.loc["A1", "name"] == "Alice"
    assert cached.loc["A2", "citation_count"] == 50

    paper = query_table(table, filter="arxiv_id = '2401.20'").iloc[0]
    assert paper["max_author_citations"] == 9000  # unchanged: still max across this paper's own authors


def test_merge_s2_duplicates_folds_dup_into_canonical_and_deletes_it(tmp_path, monkeypatch):
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    canonical = PaperRecord(
        arxiv_id="2401.30", s2_id="", title="Real Title", abstract="A",
        authors=["Alice"], submitted_date="2024-01-01", venue=None,
        citation_count=1, max_author_citations=0,
        pdf_url="u", arxiv_url="u", fields_of_study=["Computer Science"],
    )
    dup = PaperRecord(
        arxiv_id="s2:dup123", s2_id="dup123", title="Real Title", abstract="A",
        authors=["Alice"], submitted_date="2024-01-01", venue="NeurIPS",
        citation_count=50, max_author_citations=9000,
        pdf_url="u", arxiv_url="u", fields_of_study=["Computer Science"],
    )
    upsert_papers_batch(table, [canonical, dup])

    def fake_fetch_json(url, payload=None, params=None, headers=None, timeout=30):
        return [{"paperId": "dup123", "externalIds": {"ArXiv": "2401.30"}}]

    monkeypatch.setattr("data_pipeline.fetch_corpus._fetch_json", fake_fetch_json)

    # Default dry_run=True: real S2 lookup happens (accurate count), no write.
    dry_count = merge_s2_duplicates(table)
    assert dry_count == 1
    assert table.count_rows() == 2  # nothing actually deleted yet

    merged = merge_s2_duplicates(table, dry_run=False)
    assert merged == 1

    remaining = query_table(table)
    assert list(remaining["arxiv_id"]) == ["2401.30"]  # duplicate row gone
    row = remaining.iloc[0]
    assert row["venue"] == "NeurIPS"  # filled in from the dup (canonical's was blank)
    assert row["citation_count"] == 50
    assert row["max_author_citations"] == 9000


def test_backfill_author_count_fixes_legacy_zero_rows(tmp_path):
    import json as _json
    from data_pipeline.schema import get_or_create_authors_table  # noqa: F401 (keeps table module warm)

    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    upsert_papers_batch(table, [_make_paper("2401.5", "s2q")])  # real row, author_count already correct (1)

    # Simulate a legacy row written before author_count existed: force it back to 0
    # even though authors is real -- exactly what a pre-Phase-4 row looks like.
    row = query_table(table, filter="arxiv_id = '2401.5'").iloc[0].to_dict()
    row["authors"] = _json.dumps(["Alice", "Bob"])
    row["author_count"] = 0
    table.merge_insert("arxiv_id").when_matched_update_all().execute([row])

    updated = backfill_author_count(table)
    assert updated == 1
    fixed = query_table(table, filter="arxiv_id = '2401.5'").iloc[0]
    assert fixed["author_count"] == 2

    # Second run: nothing left to backfill.
    assert backfill_author_count(table) == 0


def test_prune_dry_run_does_not_delete(tmp_path):
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    old_date = (datetime.now() - timedelta(days=800)).strftime("%Y-%m-%d")
    recent_date = datetime.now().strftime("%Y-%m-%d")
    upsert_papers_batch(table, [
        _make_paper("2301.old", "s2old", submitted_date=old_date),
        _make_paper("2301.new", "s2new", submitted_date=recent_date),
    ])

    count = prune_stale_papers(table, dry_run=True)
    assert count == 1
    assert table.count_rows() == 2  # dry run: nothing actually deleted

    count = prune_stale_papers(table, dry_run=False)
    assert count == 1
    assert table.count_rows() == 1
    assert query_table(table).iloc[0]["arxiv_id"] == "2301.new"


def test_stage1_upsert_chunk_failure_does_not_discard_later_chunks(tmp_path, monkeypatch):
    """
    A single bad chunk (e.g. a transient R2 write error) must not abort the whole
    stage -- the rest of an already-fetched batch (expensive to re-fetch) still lands.
    """
    lancedb_path = str(tmp_path / "db")
    papers = [_make_paper(f"2401.{i}", f"s2-{i}") for i in range(1200)]  # 3 chunks of 500

    monkeypatch.setattr("data_pipeline.fetch_corpus.fetch_fresh_arxiv_papers", lambda days: papers)

    from data_pipeline import schema as sch
    real_upsert = sch.upsert_papers_batch
    call_count = {"n": 0}

    def flaky_upsert(table, batch, existing_ids=None):
        call_count["n"] += 1
        if call_count["n"] == 2:  # fail exactly the second chunk
            raise RuntimeError("simulated transient R2 write error")
        return real_upsert(table, batch, existing_ids)

    monkeypatch.setattr("data_pipeline.fetch_corpus.upsert_papers_batch", flaky_upsert)

    total = run_ingestion(lancedb_local_path=lancedb_path, arxiv_only=True)

    assert call_count["n"] == 3  # all 3 chunks were attempted despite chunk 2 failing
    db = connect_lancedb(lancedb_path)
    table = get_or_create_papers_table(db)
    assert table.count_rows() == 700  # chunks 1 (500) and 3 (200) landed, chunk 2 (500) didn't
    assert total == 700  # F13: total reflects what was actually written, not fetched
