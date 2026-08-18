from datetime import datetime, timedelta

from data_pipeline.refresh_engagement import (
    select_engagement_candidates, refresh_engagement, ENGAGEMENT_WINDOW_DAYS,
)
from data_pipeline.schema import (
    connect_lancedb, get_or_create_papers_table, upsert_papers_batch,
    query_table, PaperRecord,
)


def _make_paper(arxiv_id, abstract="A", submitted_date=None):
    if submitted_date is None:
        submitted_date = datetime.now().strftime("%Y-%m-%d")
    return PaperRecord(
        arxiv_id=arxiv_id, s2_id="s2x", title="T", abstract=abstract,
        authors=["Alice"], submitted_date=submitted_date, venue=None,
        citation_count=0, max_author_citations=0,
        pdf_url="u", arxiv_url="u", fields_of_study=["Computer Science"],
    )


class _FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception(f"HTTP {self.status_code}")


def test_select_engagement_candidates_excludes_old_papers(tmp_path):
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    old_date = (datetime.now() - timedelta(days=ENGAGEMENT_WINDOW_DAYS + 5)).strftime("%Y-%m-%d")
    recent_date = datetime.now().strftime("%Y-%m-%d")
    upsert_papers_batch(table, [
        _make_paper("2401.old", submitted_date=old_date),
        _make_paper("2401.new", submitted_date=recent_date),
    ])
    candidates = select_engagement_candidates(table)
    ids = {c["arxiv_id"] for c in candidates}
    assert ids == {"2401.new"}


def test_refresh_extracts_github_stars_and_hn_points(tmp_path, monkeypatch):
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    upsert_papers_batch(table, [
        _make_paper("2401.1", abstract="Code at https://github.com/acme/coolrepo for details."),
    ])

    def fake_get(url, params=None, headers=None, timeout=15):
        if url.startswith("https://api.github.com/repos"):
            assert url == "https://api.github.com/repos/acme/coolrepo"
            return _FakeResponse(200, {"stargazers_count": 321})
        if url == "https://hn.algolia.com/api/v1/search":
            assert params["query"] == "2401.1"
            return _FakeResponse(200, {"hits": [{"points": 45}, {"points": 12}]})
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr("data_pipeline.refresh_engagement.requests.get", fake_get)

    updated = refresh_engagement(table)
    assert updated == 1
    row = query_table(table, filter="arxiv_id = '2401.1'").iloc[0]
    assert row["github_stars"] == 321
    assert row["hn_points"] == 45
    assert row["engagement_refreshed_at"] == datetime.now().strftime("%Y-%m-%d")


def test_refresh_skips_github_when_no_link_but_still_checks_hn(tmp_path, monkeypatch):
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    upsert_papers_batch(table, [_make_paper("2401.2", abstract="No code link here.")])

    calls = []

    def fake_get(url, params=None, headers=None, timeout=15):
        calls.append(url)
        return _FakeResponse(200, {"hits": []})

    monkeypatch.setattr("data_pipeline.refresh_engagement.requests.get", fake_get)

    updated = refresh_engagement(table)
    assert updated == 1
    assert all("github.com" not in c for c in calls)
    row = query_table(table, filter="arxiv_id = '2401.2'").iloc[0]
    assert row["github_stars"] == 0
    assert row["hn_points"] == 0


def test_github_rate_limit_stops_further_github_lookups_but_not_hn(tmp_path, monkeypatch):
    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    upsert_papers_batch(table, [
        _make_paper("2401.3", abstract="https://github.com/a/one"),
        _make_paper("2401.4", abstract="https://github.com/b/two"),
    ])

    github_calls = []

    def fake_get(url, params=None, headers=None, timeout=15):
        if url.startswith("https://api.github.com/repos"):
            github_calls.append(url)
            return _FakeResponse(403, {})
        return _FakeResponse(200, {"hits": []})

    monkeypatch.setattr("data_pipeline.refresh_engagement.requests.get", fake_get)

    updated = refresh_engagement(table)
    assert updated == 2  # both rows still get their HN check + stamp
    assert len(github_calls) == 1  # second paper's GitHub link never queried after the 403
