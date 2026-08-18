from datetime import datetime, timedelta

from data_pipeline.refresh_openalex import (
    select_refresh_candidates, refresh_from_openalex, REFRESH_MAX_AGE_DAYS,
)
from data_pipeline.schema import (
    connect_lancedb, get_or_create_papers_table, upsert_papers_batch,
    query_table, PaperRecord,
)


def _make_paper(arxiv_id, doi, submitted_date="2026-01-01"):
    return PaperRecord(
        arxiv_id=arxiv_id, s2_id="s2x", title="T", abstract="A",
        authors=["Alice"], submitted_date=submitted_date, venue=None,
        citation_count=1, max_author_citations=0,
        pdf_url="u", arxiv_url="u", fields_of_study=["Computer Science"],
        doi=doi,
    )


def test_select_refresh_candidates_excludes_blank_doi_and_out_of_window(tmp_path):
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    old_date = (datetime.now() - timedelta(days=REFRESH_MAX_AGE_DAYS + 30)).strftime("%Y-%m-%d")
    upsert_papers_batch(table, [
        _make_paper("has.doi", "10.1/a"),
        _make_paper("no.doi", None),
        _make_paper("too.old", "10.1/c", submitted_date=old_date),
    ])
    candidates = select_refresh_candidates(table)
    ids = {aid for aid, _ in candidates}
    assert ids == {"has.doi"}


def test_refresh_updates_citations_and_venue_but_skips_repository_type(tmp_path, monkeypatch):
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    upsert_papers_batch(table, [
        _make_paper("2401.1", "10.1234/real"),
        _make_paper("2401.2", "10.48550/arXiv.2401.2"),
    ])

    def fake_fetch_json(params, timeout=30):
        return {
            "results": [
                {
                    "doi": "https://doi.org/10.1234/real",
                    "cited_by_count": 42,
                    "primary_location": {"source": {"display_name": "NeurIPS 2026", "type": "conference"}},
                },
                {
                    "doi": "https://doi.org/10.48550/arxiv.2401.2",
                    "cited_by_count": 3,
                    "primary_location": {"source": {"display_name": "arXiv.org", "type": "repository"}},
                },
            ]
        }

    monkeypatch.setattr("data_pipeline.refresh_openalex._fetch_json", fake_fetch_json)
    monkeypatch.setenv("OPENALEX_API_KEY", "test-key")

    updated = refresh_from_openalex(table)
    assert updated == 2

    real = query_table(table, filter="arxiv_id = '2401.1'").iloc[0]
    assert real["citation_count"] == 42
    assert real["venue"] == "NeurIPS 2026"
    assert real["openalex_refreshed_at"] == datetime.now().strftime("%Y-%m-%d")

    preprint = query_table(table, filter="arxiv_id = '2401.2'").iloc[0]
    assert preprint["citation_count"] == 3
    assert preprint["venue"] in (None, "")  # repository-type location never becomes a venue
    assert preprint["openalex_refreshed_at"] == datetime.now().strftime("%Y-%m-%d")


def test_refresh_without_api_key_is_a_noop(tmp_path, monkeypatch):
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    upsert_papers_batch(table, [_make_paper("2401.3", "10.1/x")])
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)

    calls = []
    monkeypatch.setattr("data_pipeline.refresh_openalex._fetch_json", lambda *a, **k: calls.append(1))

    assert refresh_from_openalex(table, api_key=None) == 0
    assert calls == []
