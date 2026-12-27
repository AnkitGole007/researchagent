"""L5 search deadline (docs/launch-plan-2026-12.md, row L5).

Cloud Run cuts a request at 300 s, so the stream must end with an error event
before that. The pipeline is faked.
"""
import json
import threading

import pytest
from fastapi.testclient import TestClient

from backend import limits, main, store

QUERY = {"query": "graph neural networks for molecules", "date_range": "Last 2 Years"}
STAGE = {"type": "stage", "index": 0, "status": "done", "name": "x", "detail": ""}
DONE = {"type": "done", "papers": []}


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(store, "_store", store.MemoryStore())
    monkeypatch.delenv("TURNSTILE_SECRET_KEY", raising=False)
    monkeypatch.setattr(main, "RESULT_CACHE_ENABLED", True)
    return TestClient(main.app)  # no `with`: startup hooks (corpus download) stay off


def _events(client, monkeypatch, pipeline):
    monkeypatch.setattr(main, "pipeline_events", pipeline)
    resp = client.post("/api/search", json=QUERY)
    return [json.loads(line[5:]) for line in resp.text.splitlines() if line.startswith("data:")]


def test_stuck_step_ends_with_one_error_and_caches_nothing(api, monkeypatch):
    release = threading.Event()

    def stuck(req):
        yield STAGE
        release.wait(2)  # bounded: TestClient waits for the worker thread before returning
        yield DONE

    monkeypatch.setattr(main, "SEARCH_DEADLINE_S", 0.3)
    try:
        events = _events(api, monkeypatch, stuck)
    finally:
        release.set()
    assert [e["type"] for e in events] == ["stage", "error"]
    assert "took too long" in events[1]["message"]
    assert main._cached_result(limits.result_key(main.SearchRequest(**QUERY))) is None


def test_fast_search_delivers_done_and_no_error(api, monkeypatch):
    def fast(req):
        yield STAGE
        yield DONE

    assert [e["type"] for e in _events(api, monkeypatch, fast)] == ["stage", "done"]


def test_timeout_inside_pipeline_is_not_reported_as_the_deadline(api, monkeypatch):
    def failing(req):
        yield STAGE
        raise TimeoutError("inner")

    last = _events(api, monkeypatch, failing)[-1]
    assert last["type"] == "error" and "too long" not in last["message"]
    assert "inner" not in last["message"]  # exception text stays in the log
