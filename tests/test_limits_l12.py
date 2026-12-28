"""L12 shared limits, budgets, result cache and Turnstile pass
(docs/launch-plan-2026-12.md, row L12 and the Guards table).

Runs on the in-memory store. The Firestore store has the same interface and
is checked live once Firestore is enabled in the project.
"""
import json
import os
import pathlib
import subprocess
import sys
import time

import pytest
from fastapi.testclient import TestClient

import query_intelligence as qi
from backend import limits, main, store, summaries
from backend import pipeline_core as pc

QUERY = {"query": "graph neural networks for molecules", "date_range": "Last 2 Years"}
DONE = {"type": "done", "papers": [{"arxiv_id": "2601.00001", "title": "GNN paper", "abstract": "We study GNNs."}],
        "primary_count": 1, "secondary_count": 0, "total_seconds": 1.0, "provider": "basic",
        "tier": "free", "ranked_by": "rules", "query_understanding": None}


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(store, "_store", store.MemoryStore())
    monkeypatch.delenv("TURNSTILE_SECRET_KEY", raising=False)
    runs = []

    def fake_pipeline(req):
        runs.append(req.query)
        yield {"type": "stage", "index": 0, "status": "done", "name": "x", "detail": ""}
        yield dict(DONE)

    monkeypatch.setattr(main, "pipeline_events", fake_pipeline)
    monkeypatch.setattr(main, "key_problem", lambda *a: None)  # no call to a real provider
    client = TestClient(main.app)
    client.runs = runs
    return client


def _search(client, ip="1.2.3.4", headers=None, **body):
    return client.post("/api/search", json={**QUERY, **body},
                       headers={"x-forwarded-for": ip, **(headers or {})})


def _done(resp):
    return [json.loads(l[5:]) for l in resp.text.splitlines() if l.startswith("data:")][-1]


def test_11th_search_from_one_ip_in_an_hour_gets_429(api):
    for n in range(10):
        assert _search(api, query=f"query {n}").status_code == 200
    r = _search(api, query="query 11")
    assert r.status_code == 429 and "10 searches this hour" in r.json()["detail"]
    assert _search(api, ip="5.6.7.8", query="other").status_code == 200


def test_same_query_twice_second_is_served_from_cache(api):
    first = _done(_search(api))
    second = _done(_search(api, query="  Graph Neural   Networks for molecules "))  # same after normalising
    assert len(api.runs) == 1 and second["from_cache"] is True and first["papers"] == second["papers"]


def test_byok_search_is_not_cached(api):
    byok = dict(provider="openrouter", api_key="k", model="m")
    _search(api, **byok)
    _search(api, **byok)
    assert len(api.runs) == 2


def test_past_the_global_cap_new_searches_refused_but_cache_served(api, monkeypatch):
    monkeypatch.setattr(limits, "SEARCHES_PER_DAY", 2)
    _search(api, query="a")
    _search(api, query="b", ip="2.2.2.2")
    r = _search(api, query="c", ip="3.3.3.3")
    assert r.status_code == 429 and "come back tomorrow" in r.json()["detail"]
    assert _done(_search(api, query="a", ip="4.4.4.4"))["from_cache"] is True
    assert api.runs == ["a", "b"]


def test_search_stores_result_papers_for_the_light_service(api, monkeypatch):
    _search(api)
    monkeypatch.setenv("SERVICE_ROLE", "light")
    monkeypatch.setattr(pc, "get_paper", lambda pid: pytest.fail("light service must not read the corpus"))
    paper = summaries.find_paper("2601.00001")
    assert paper.title == "GNN paper" and paper.abstract == "We study GNNs."
    assert summaries.find_paper("2699.99999") is None


def test_ipv6_keyed_by_64_and_ipv4_by_address():
    assert limits.client_key("2001:db8:1:2::1") == limits.client_key("2001:db8:1:2:ffff::9")
    assert limits.client_key("2001:db8:1:2::1") != limits.client_key("2001:db8:1:3::1")
    assert limits.client_key("1.2.3.4") != limits.client_key("1.2.3.5")


def test_overflow_budget_stops_paid_summaries(api, monkeypatch):
    monkeypatch.setitem(limits.BUDGETS_USD, "overflow", 0.0002)  # room for one summary
    monkeypatch.setenv("OPENROUTER_API_KEY", "server-key")
    calls = []
    monkeypatch.setattr(pc, "call_llm", lambda prompt, cfg, label="", **kw: calls.append(1) or "- ok")
    p = lambda pid: pc.Paper(arxiv_id=pid, title="t", authors=[], abstract="a",
                             submitted_date=None, pdf_url="", arxiv_url="")
    assert summaries.summarize(p("1"))[0] == "- ok"
    assert summaries.summarize(p("2")) == (None, None, False)
    assert len(calls) == 1


def test_overflow_budget_gates_the_deepseek_query_understanding_tier(monkeypatch):
    called = []
    monkeypatch.setattr(qi, "_call_openrouter_llm", lambda *a, **k: called.append(1) or (None, "x"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    sq = qi.analyse_query("graph neural networks", openrouter_api_key="o", paid_call_allowed=lambda: False)
    assert sq.source == "rules" and called == []


def test_store_outage_allows_search_but_refuses_paid_calls(api, monkeypatch):
    class Down(store.MemoryStore):
        def take(self, *a, **k):
            raise RuntimeError("firestore unavailable")
    monkeypatch.setattr(store, "_store", Down())
    assert limits.search_refusal("1.2.3.4") is None
    assert limits.spend("overflow", 0.0001) is False


def test_memory_store_counter_expires():
    s = store.MemoryStore()
    assert s.take("k", 1, 1, ttl_s=3600) and not s.take("k", 1, 1, ttl_s=3600)
    s._docs[("counters", "k")]["expire_at"] = time.time() - 1
    assert s.take("k", 1, 1, ttl_s=3600)


# ---- Turnstile pass ----

class _Verify:
    def __init__(self, success):
        self.success, self.calls = success, []

    def __call__(self, url, timeout, data):
        self.calls.append(data)
        return type("R", (), {"json": lambda _s: {"success": self.success}})()


def test_turnstile_on_requires_a_pass(api, monkeypatch):
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "1x0000000000000000000000000000000AA")  # Cloudflare's test secret
    verify = _Verify(True)
    monkeypatch.setattr(limits.requests, "post", verify)

    assert _search(api).status_code == 403
    assert api.post("/api/summary", json={"arxiv_id": "2601.00001"}).status_code == 403

    pass_value = api.post("/api/pass", json={"token": "tok"}, headers={"x-forwarded-for": "1.2.3.4"}).json()["pass"]
    assert verify.calls[0]["response"] == "tok" and verify.calls[0]["remoteip"] == "1.2.3.4"
    assert _search(api, headers={"x-human-pass": pass_value}).status_code == 200
    assert _search(api, ip="9.9.9.9", headers={"x-human-pass": pass_value}).status_code == 403  # pass is per address
    forged = pass_value.rsplit(".", 1)[0] + ".0000"
    assert _search(api, headers={"x-human-pass": forged}).status_code == 403


def test_failed_turnstile_check_gets_no_pass(api, monkeypatch):
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "2x0000000000000000000000000000000AA")
    monkeypatch.setattr(limits.requests, "post", _Verify(False))
    assert api.post("/api/pass", json={"token": "tok"}).status_code == 403


def test_expired_pass_is_refused(monkeypatch):
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "secret")
    payload = f"{int(time.time()) - 1}.{limits.client_key('1.2.3.4')}"
    assert not limits.pass_ok(f"{payload}.{limits._pass_sig(payload)}", "1.2.3.4")


def test_config_hides_site_key_when_turnstile_is_off(api, monkeypatch):
    monkeypatch.setenv("TURNSTILE_SITE_KEY", "1x00000000000000000000AA")
    assert api.get("/api/config").json()["turnstile_site_key"] == ""
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "s")
    assert api.get("/api/config").json()["turnstile_site_key"] == "1x00000000000000000000AA"


def _in_fresh_python(code, **env):
    clean = {k: v for k, v in os.environ.items() if k not in ("SEARCHES_PER_DAY", "OVERFLOW_BUDGET_USD", "STORE_BACKEND", "MAX_INSTANCES")}
    root = pathlib.Path(__file__).resolve().parent.parent
    return subprocess.run([sys.executable, "-c", code], cwd=root, env={**clean, **env}, capture_output=True, text=True, check=True).stdout.strip()


def test_app_wide_limits_are_shared_out_when_instances_count_alone():
    code = "from backend import limits as l; print(l.SEARCHES_PER_DAY, round(l.BUDGETS_USD['overflow'], 2))"
    assert _in_fresh_python(code) == "33 0.12"  # 3 instances, so 99 searches in total
    assert _in_fresh_python(code, STORE_BACKEND="firestore") == "100 0.35"  # one shared count


def test_the_server_starts_without_the_model_libraries():
    """They took 34 of 38 s to import on Cloud Run, before the page could open."""
    code = "import sys, backend.main; print([m for m in ('torch', 'sentence_transformers', 'transformers') if m in sys.modules])"
    assert _in_fresh_python(code) == "[]"


def test_warm_waits_for_the_models(monkeypatch):
    calls = []
    monkeypatch.setattr(pc, "warm_models", lambda: calls.append(1) or True)
    assert TestClient(main.app).get("/api/warm").json() == {"ready": True}
    assert calls == [1]


def test_pass_with_a_non_ascii_signature_is_refused_not_an_error(monkeypatch):
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "s")
    assert limits.pass_ok(f"{int(time.time()) + 99}.{limits.client_key('1.2.3.4')}.\u00e9", "1.2.3.4") is False


def test_config_fails_when_the_secret_is_set_without_a_site_key(api, monkeypatch):
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "s")
    monkeypatch.delenv("TURNSTILE_SITE_KEY", raising=False)
    assert api.get("/api/config").status_code == 503
