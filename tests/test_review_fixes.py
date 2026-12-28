"""Fixes from the 27 December review: user keys, exclusions, quality filter, failed loads, health."""
import hashlib
import logging
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import keys, limits, main, runner, store
from backend import pipeline_core as pc
from backend.models import SearchRequest
from query_intelligence import StructuredQuery
from tests.test_app_reads_v2 import _row, v2  # noqa: F401 - v2 is a fixture

KEY = "sk-proj-abcdefghijklmnop1234"


def _answer(monkeypatch, status, text=""):
    calls = []

    def fake(method, url, headers=None, timeout=None):
        calls.append((method, url, headers))
        if isinstance(status, Exception):
            raise status
        return SimpleNamespace(status_code=status, text=text)
    monkeypatch.setattr(keys.requests, "request", fake)
    return calls


@pytest.mark.parametrize("status,text,refused", [
    (200, "", False), (401, "bad key", True), (400, "API key not valid. Please pass a valid API key.", True),
    (403, "", False), (429, "", False), (500, "", False), (401, "Missing scopes: model.read", False),
    (keys.requests.ConnectionError(KEY), "", False),
])
def test_only_a_clear_refusal_stops_the_search(monkeypatch, status, text, refused):
    _answer(monkeypatch, status, text)
    assert bool(keys.key_problem("openai", KEY)) is refused


def test_a_key_goes_only_to_the_chosen_provider(monkeypatch):
    for provider, (_, _, url) in keys._CHECKS.items():
        calls = _answer(monkeypatch, 200)
        assert keys.key_problem(provider, KEY) is None
        assert [c[1] for c in calls] == [url] and KEY not in url
    calls = _answer(monkeypatch, 200)
    assert keys.key_problem("openai", "") and keys.key_problem("openai", "sk-a\nb") and not calls


def test_bad_key_stops_before_any_work_and_never_shows(monkeypatch, caplog):
    _answer(monkeypatch, 401, f"Incorrect API key provided: {KEY}")
    monkeypatch.setattr(main, "pipeline_events", lambda req: 1 / 0)
    shared = store.MemoryStore()
    monkeypatch.setattr(store, "_store", shared)
    monkeypatch.delenv("TURNSTILE_SECRET_KEY", raising=False)

    def ask():
        return TestClient(main.app).post("/api/search", json={"query": "x", "provider": "openai", "api_key": f" {KEY}\n", "model": "m"})
    answers = [ask() for _ in range(limits.SEARCHES_PER_IP_HOUR + 1)]
    assert "OpenAI did not accept" in answers[0].json()["detail"]
    assert "searches this hour" in answers[-1].json()["detail"]  # nobody can try out many keys
    assert not [k for k in shared._docs if "day_searches" in str(k)]  # and none of the shared searches is gone
    assert KEY not in "".join(a.text for a in answers) + caplog.text


def test_no_key_in_any_log(caplog):
    log = logging.getLogger("some.library")
    try:
        raise ValueError(f"Illegal header value b'Bearer {KEY}'")
    except ValueError as e:
        log.warning("failed %d: %s", 401, e)
        log.exception("boom")
    log.warning("url https://x.org/?api_key=abc123&page=2")
    assert KEY not in caplog.text and "abc123" not in caplog.text and "&page=2" in caplog.text
    assert "failed 401" in caplog.text and "Traceback" in caplog.text
    assert keys.scrub("odd-key-9 refused", "odd-key-9") == "[key] refused"


def test_exclusions_match_whole_words_in_any_case(v2):  # noqa: F811
    t = v2.open_table("papers_v2")
    t.add([_row("e1", "TRANSFORMER models", "2026-12-01"), _row("e2", "Reagent chemistry", "2026-12-01"),
           _row("e3", "A Survey of agents", "2026-12-01"), _row("e4", "Few-Shot learning", "2026-12-01"),
           _row("e5", "New methods in C++", "2026-12-01"), _row("e6", "O'Brien codes", "2026-12-01")])

    def left(*terms):
        rows = t.search().where(pc._not_terms_where(pc.parse_not_terms(",".join(terms)))).to_list()
        return {r["work_id"] for r in rows if r["work_id"].startswith("e")}
    everything = {"e1", "e2", "e3", "e4", "e5", "e6"}
    assert left("transformers") == everything - {"e1"}
    assert left("agent") == everything - {"e3"}  # not "reagent"
    assert left("surveys") == everything - {"e3"}
    assert left("few shot") == everything - {"e4"}
    assert left("news") == everything  # not "new"
    assert left("c++", "o'brien") == everything - {"e5", "e6"}
    assert left('"surveys"') == left("\u201csurvey\u201d") == left("'survey'") == everything - {"e3"}  # quotes
    assert pc._not_terms_where(["-", " "]) is None and pc.parse_not_terms('"", \'\'') == []
    assert "(^|[^a-z0-9])llm(e?s)?" in pc._not_terms_where(pc.parse_not_terms("LLMs"))


def test_exclusions_look_further_only_when_too_few_are_left(monkeypatch):
    import data_pipeline.schema as schema
    asked = []

    def query(table, filter, columns):
        ids = [i for i in range(1000) if f"'{i}'" in filter]
        asked.append(len(ids))
        return {columns[0]: [str(i) for i in ids if i >= bad]}
    monkeypatch.setattr(schema, "query_table", query)
    ranks = {str(i): i + 1 for i in range(1000)}
    near = {str(i): i / 1000 for i in range(1000)}
    bad = 50
    assert "49" not in pc._allowed_ids(None, "X", {}, ranks, near) and asked == [3 * pc.STAGE2_N]
    asked.clear()
    bad = 290
    assert len(pc._allowed_ids(None, "X", {}, ranks, near)) == 710 and asked == [3 * pc.STAGE2_N, 1000]


def test_classic_on_recent_dates_still_finds_papers_and_says_so(monkeypatch):
    sq = StructuredQuery(intent="general", semantic_query="q", bm25_keywords=["q"], raw_brief="q", quality_modifier="classic")
    wheres, said = [], []

    def stage1(table, q, vec, extra_where=None, **k):
        wheres.append(extra_where)
        return ({}, {}, {}) if "OLD" in extra_where else ({str(i): i + 1 for i in range(60)}, {}, {})
    monkeypatch.setattr(pc, "analyse_query", lambda **k: sq)
    monkeypatch.setattr(pc, "resolve_quality_lancedb_filter", lambda q: "OLD")
    monkeypatch.setattr(pc, "get_lancedb_table", lambda: object())
    monkeypatch.setattr(pc, "get_specter2_model", lambda: (None, None))
    monkeypatch.setattr(pc, "_lancedb_hybrid_stage1", stage1)
    monkeypatch.setattr(pc, "hydrate_papers", lambda hits: [])
    monkeypatch.setattr(pc, "_allowed_ids", lambda *a: {"1"})
    pc.select_embedding_candidates("q", *pc.get_date_range("Last Month"), not_text="survey", emit=lambda m, level="": said.append((level, m)))
    assert len(wheres) == 2
    assert any(level == "warning" and '"classic"' in m for level, m in said)


def test_failed_load_is_tried_again(monkeypatch):
    now, results = [100.0], [None, "table"]
    monkeypatch.setattr(pc.time, "monotonic", lambda: now[0])
    load = pc._load_once(lambda: results.pop(0))
    assert load() is None and load() is None and len(results) == 1  # not once per paper
    now[0] += pc.LOAD_RETRY_S
    assert load() == "table" and load() == "table"


def test_missing_database_is_not_reported_as_no_papers(monkeypatch):
    monkeypatch.setattr(pc, "get_lancedb_table", lambda: None)
    assert "database is not available" in list(runner.pipeline_events(SearchRequest(query="x")))[-1]["message"]
    monkeypatch.setitem(main._health, "until", 0.0)
    r = TestClient(main.app).get("/api/health")
    assert r.status_code == 503 and r.json()["corpus_ready"] is False


def test_health_reads_storage_once_a_minute(monkeypatch):
    reads = []
    monkeypatch.setattr(main, "_health", {"until": 0.0, "body": None})
    monkeypatch.setattr(pc, "get_lancedb_table", lambda: object())
    monkeypatch.setattr(pc, "read_build_meta", lambda: reads.append(1) or {"corpus_size": 3})
    client = TestClient(main.app)
    assert [client.get("/api/health").json()["corpus_size"] for _ in range(3)] == [3, 3, 3] and len(reads) == 1


def test_fallback_answers_are_not_kept(monkeypatch):
    kept = []
    monkeypatch.setattr(main, "get_store", lambda: SimpleNamespace(put=lambda *a: kept.append(a[3])))
    monkeypatch.setattr(main.summaries, "remember_papers", lambda p: None)
    for done in ({"ranked_by": "rules"}, {"ranked_by": "m", "degraded": True}, {"ranked_by": "m", "degraded": False}):
        main._store_result("k", done)
    assert kept == [600, 600, limits.RESULT_CACHE_TTL_S]

    key = hashlib.md5(pc.build_query_brief("x", "").strip().lower().encode()).hexdigest()
    seen, source = [], ["rules"]

    def select(*a, qil_cache, **k):
        seen.append(key in qil_cache)
        qil_cache.setdefault(key, StructuredQuery(intent="general", semantic_query="x", bm25_keywords=[], raw_brief="x", source=source[0]))
        return []
    monkeypatch.setattr(runner, "_QIL_CACHE", {"old": (0.0, None)})
    monkeypatch.setattr(pc, "count_papers_in_range", lambda *a: 3)
    monkeypatch.setattr(pc, "select_embedding_candidates", select)
    list(runner.pipeline_events(SearchRequest(query="x")))
    assert runner._QIL_CACHE == {}  # read by rules, and the old one is past its time
    source[0] = "llm_groq"
    list(runner.pipeline_events(SearchRequest(query="x", provider="openai", api_key=KEY, model="m")))
    assert runner._QIL_CACHE == {}  # a search with the user's own key leaves nothing
    for _ in range(2):
        list(runner.pipeline_events(SearchRequest(query="x")))
    assert list(runner._QIL_CACHE) == [key] and seen == [False, False, False, True]


def test_expired_results_leave_the_memory():
    s = store.MemoryStore()
    s.put("results", "k", {"papers": []}, 0.01)
    s.put("papers", "p", {"title": "stays"})
    time.sleep(0.05)
    s.take("other", 1, 5, 60)
    assert set(s._docs) == {("papers", "p"), ("counters", "other")}


def _broken(*a, **k):
    raise RuntimeError("storage is gone")


def test_a_read_error_is_never_shown_as_no_papers(monkeypatch):
    table = SimpleNamespace(count_rows=_broken, search=_broken)
    monkeypatch.setattr(pc, "get_lancedb_table", lambda: table)
    end = list(runner.pipeline_events(SearchRequest(query="x")))[-1]
    assert end["type"] == "error" and "database is not available" in end["message"]
    with pytest.raises(pc.CorpusUnavailable):
        pc._lancedb_hybrid_stage1(table, "q", None)
    with pytest.raises(pc.CorpusUnavailable):
        pc._lancedb_hybrid_stage1(table, "q", np.zeros(3))
    with pytest.raises(pc.CorpusUnavailable):
        pc.hydrate_papers([SimpleNamespace(arxiv_id="1")])
    monkeypatch.setattr(main, "_health", {"until": 0.0, "body": None})
    monkeypatch.setattr("data_pipeline.schema.use_v2", lambda: True)
    monkeypatch.setattr(pc, "read_build_meta", dict)
    assert TestClient(main.app).get("/api/health").status_code == 503


def test_one_failed_search_arm_gives_a_notice():
    def search(query, query_type=None):
        if query_type == "vector":
            _broken()
        q = SimpleNamespace(to_list=lambda: [{"arxiv_id": "A", "work_id": "A"}])
        q.select = q.limit = q.where = lambda *a, **k: q
        return q
    said = []
    fts, vec, _ = pc._lancedb_hybrid_stage1(SimpleNamespace(search=search), "q", np.zeros(3), emit=lambda m, level="": said.append((level, m)))
    assert fts == {"A": 1} and vec == {} and said == [("degraded", pc.KEYWORDS_ONLY)]


def test_address_hash_does_not_use_a_public_salt(monkeypatch):
    monkeypatch.delenv("IP_HASH_SALT", raising=False)
    monkeypatch.delenv("TURNSTILE_SECRET_KEY", raising=False)
    assert limits.client_key("1.2.3.4") != hashlib.sha256(b"researchagent|1.2.3.4").hexdigest()[:24]
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "s")  # every server gets the same answer
    assert limits.client_key("1.2.3.4") == hashlib.sha256(b"s|1.2.3.4").hexdigest()[:24]
