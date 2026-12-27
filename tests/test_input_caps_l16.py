"""L16 input length caps on SearchRequest (backend/models.py).

Same setup as tests/test_limits_l12.py: in-memory store, fake pipeline, no real search.
"""
import pytest
from fastapi.testclient import TestClient

from backend import main, store

DONE = {"type": "done", "papers": [], "primary_count": 0, "secondary_count": 0,
        "total_seconds": 0.0, "provider": "basic", "tier": "free", "ranked_by": "rules",
        "query_understanding": None}


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(store, "_store", store.MemoryStore())
    monkeypatch.delenv("TURNSTILE_SECRET_KEY", raising=False)
    runs = []

    def fake_pipeline(req):
        runs.append(req.query)
        yield dict(DONE)

    monkeypatch.setattr(main, "pipeline_events", fake_pipeline)
    client = TestClient(main.app)
    client.runs = runs
    return client


def _search(client, **body):
    return client.post("/api/search", json={"query": "graph neural networks", "date_range": "Last 2 Years", **body},
                       headers={"x-forwarded-for": "1.2.3.4"})


def test_query_over_2000_chars_is_refused(api):
    assert _search(api, query="q" * 2001).status_code == 422
    assert api.runs == []


def test_query_of_2000_chars_is_accepted(api):
    assert _search(api, query="q" * 2000).status_code == 200


def test_exclude_over_300_chars_is_refused(api):
    assert _search(api, exclude="e" * 301).status_code == 422
    assert api.runs == []


def test_exclude_of_300_chars_is_accepted(api):
    assert _search(api, exclude="e" * 300).status_code == 200
