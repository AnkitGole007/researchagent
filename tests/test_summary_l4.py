"""L4 on-demand summaries (docs/launch-plan-2026-12.md, row L4).

POST /api/summary takes a paper id, reads the shared cache first, pays for
DeepSeek only on a miss, and allows 30 requests per address an hour. The
corpus lookup and the LLM call are faked.
"""
from datetime import datetime
from types import SimpleNamespace

import openai
import pytest
from fastapi.testclient import TestClient

from backend import main
from backend import pipeline_core as pc
from backend import store, summaries

PAPERS = {
    "2601.11580": "Speculative decoding speeds up LLM inference with a draft model.",
    "s2:23175c2b3f228676384ddf5b0a7beef3bfc10aa0": "A second abstract.",
    "2603.00001": "",  # empty abstract in the corpus
}


def _paper(pid):
    return pc.Paper(arxiv_id=pid, title=f"Title {pid}", authors=[],
                    abstract=PAPERS[pid], submitted_date=datetime(2026, 1, 1), pdf_url="", arxiv_url="")


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(store, "_store", store.MemoryStore())
    monkeypatch.delenv("TURNSTILE_SECRET_KEY", raising=False)
    calls = []

    def fake_call_llm(prompt, cfg, label="", max_output_tokens=None, temperature=0.2, chat_max_tokens=None, whole_text=False):
        calls.append((cfg.model, cfg.provider, prompt))
        if cfg.model == "broken":
            raise RuntimeError("provider down")
        return f"- **Main idea:** summary by {cfg.model}"

    monkeypatch.setattr(pc, "call_llm", fake_call_llm)
    monkeypatch.setattr(pc, "get_paper", lambda pid: _paper(pid) if pid in PAPERS else None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "server-key")
    client = TestClient(main.app)  # no `with`: startup hooks (corpus download) stay off
    client.calls = calls
    return client


def _post(client, pid="2601.11580", ip="1.2.3.4", **extra):
    return client.post("/api/summary", json={"arxiv_id": pid, **extra}, headers={"x-forwarded-for": ip})


def test_cached_paper_makes_no_provider_call(api):
    first = _post(api).json()
    assert first["model"] == summaries.SUMMARY_MODEL and first["cached"] is False
    assert first["summary"] == "- Main idea: summary by " + summaries.SUMMARY_MODEL  # ** stripped
    second = _post(api, ip="5.6.7.8").json()  # another user
    assert second["cached"] is True and second["summary"] == first["summary"]
    assert len(api.calls) == 1


def test_free_path_uses_tightened_prompt_on_openrouter(api):
    _post(api)
    model, provider, prompt = api.calls[0]
    assert provider == "openrouter"
    assert prompt.startswith("Using only information stated in the title and abstract")
    assert PAPERS["2601.11580"] in prompt


def test_31st_request_in_an_hour_gets_429(api):
    for _ in range(30):
        assert _post(api).status_code == 200
    assert _post(api).status_code == 429
    assert _post(api, ip="9.9.9.9").status_code == 200  # other addresses unaffected


def test_forged_leftmost_forwarded_entry_keeps_the_same_count(api):
    for n in range(30):
        assert _post(api, ip=f"10.0.0.{n}, 1.2.3.4").status_code == 200
    assert _post(api, ip="10.9.9.9, 1.2.3.4").status_code == 429


def test_unknown_id_404_and_malformed_id_422(api):
    assert _post(api, pid="2699.99999").status_code == 404
    assert _post(api, pid="x' OR '1'='1").status_code == 422
    assert _post(api, pid="a" * 65).status_code == 422
    assert api.calls == []


def test_empty_abstract_makes_no_call(api):
    body = _post(api, pid="2603.00001").json()
    assert body["summary"] is None and api.calls == []


def test_byok_output_is_not_cached_for_others(api):
    byok = dict(provider="openrouter", api_key="user-key", model="user/model")
    assert _post(api, **byok).json()["model"] == "user/model"
    assert _post(api).json()["model"] == summaries.SUMMARY_MODEL  # free user: server model, not the BYOK text
    assert [c[0] for c in api.calls] == ["user/model", summaries.SUMMARY_MODEL]


def test_byok_reads_the_shared_cache_first(api):
    _post(api)
    body = _post(api, provider="openrouter", api_key="user-key", model="user/model").json()
    assert body["cached"] is True and len(api.calls) == 1


def test_byok_failure_falls_back_to_the_free_model(api):
    body = _post(api, provider="openrouter", api_key="user-key", model="broken").json()
    assert body["model"] == summaries.SUMMARY_MODEL


def test_no_server_key_and_no_byok_returns_no_summary(api, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    body = _post(api).json()
    assert body["summary"] is None and api.calls == []


@pytest.fixture
def sdk(monkeypatch):
    """Outgoing chat-completions kwargs from the real call_llm."""
    sent = []

    def _create(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")])

    class _Fake:
        def __init__(self, **kw):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))

    monkeypatch.setattr(openai, "OpenAI", _Fake)
    return sent


def _cfg(model="some/model"):
    return pc.LLMConfig(api_key="k", model=model, api_base="", provider="openrouter")


def test_summary_request_is_capped_deterministic_and_guarded(sdk):
    pc.summarize_paper_plain_english(_paper("2601.11580"), _cfg())
    (kw,) = sdk
    assert kw["temperature"] == 0 and kw["max_tokens"] == pc.SUMMARY_MAX_TOKENS
    prompt = kw["messages"][-1]["content"]
    assert 0 <= prompt.find("untrusted data") < prompt.find(PAPERS["2601.11580"])
    assert kw["extra_body"] == {"provider": {"data_collection": "deny"}}


def test_deepseek_summary_does_not_think_first(sdk):
    pc.summarize_paper_plain_english(_paper("2601.11580"), _cfg("deepseek/deepseek-v4.1-flash"))
    pc.call_llm("p", _cfg("deepseek/deepseek-v4.1-flash"))  # other callers keep the model's default
    assert sdk[0]["extra_body"]["reasoning"] == {"enabled": False}
    assert "reasoning" not in sdk[1]["extra_body"]


def test_cut_off_summary_is_not_shown_or_saved(monkeypatch):
    monkeypatch.setattr(store, "_store", store.MemoryStore())
    monkeypatch.setenv("OPENROUTER_API_KEY", "server-key")
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="- Half a sen"), finish_reason="length")])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: reply)))
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: client)
    assert summaries.summarize(_paper("2601.11580")) == (None, None, False)
    assert store.get_store().get("summaries", "2601.11580") is None


def test_other_callers_send_the_same_request_as_before(sdk):
    pc.call_llm("p", _cfg())
    pc.call_llm("p", _cfg(), max_output_tokens=4000)
    assert [kw["temperature"] for kw in sdk] == [0.2, 0.2]
    assert not any("max_tokens" in kw for kw in sdk)


@pytest.mark.parametrize("model", ["gpt-5-mini", "o1-mini"])
def test_reasoning_models_get_neither_temperature_nor_max_tokens(sdk, model):
    pc.call_llm("p", _cfg(model), temperature=0, chat_max_tokens=100)
    assert "temperature" not in sdk[0] and "max_tokens" not in sdk[0]
