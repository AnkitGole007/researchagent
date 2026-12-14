"""L1 query-understanding chain (docs/launch-plan-2026-12.md, row L1).

Order: Groq qwen (one short retry-after wait) -> Groq gpt-oss-120b -> OpenRouter
DeepSeek (data_collection deny) -> rules. Any failure moves to the next tier.
The SDK client classes are faked, so these tests check the real request
kwargs each tier sends.
"""
import json
from types import SimpleNamespace

import groq
import httpx
import openai
import pytest

import query_intelligence as qi

QWEN, OSS, DS = qi.QIL_GROQ_MODEL, qi.QIL_GROQ_FALLBACK_MODEL, qi.QIL_OPENROUTER_MODEL
GOOD = json.dumps({
    "intent": "general",
    "semantic_query": "retrieval augmented generation for open-domain question answering",
    "bm25_keywords": ["retrieval", "augmented", "generation", "question", "answering"],
    "is_research_query": True,
})
_REQ = httpx.Request("POST", "https://example.invalid/v1/chat/completions")


def _groq_429(retry_after):
    resp = httpx.Response(429, headers={"retry-after": str(retry_after)}, request=_REQ)
    return groq.RateLimitError("rate limited", response=resp, body=None)


@pytest.fixture
def llm(monkeypatch):
    """Scripted fake SDKs. script[model] is a list of outcomes, one per call:
    an exception to raise or a string to return as message content."""
    state = SimpleNamespace(script={}, calls=[], clients=[], sleeps=[])

    def _create(**kw):
        state.calls.append(kw)
        outcome = state.script[kw["model"]].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        msg = SimpleNamespace(content=outcome)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    class _Fake:
        def __init__(self, **kw):
            state.clients.append(kw)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))

    monkeypatch.setattr(groq, "Groq", _Fake)
    monkeypatch.setattr(openai, "OpenAI", _Fake)
    monkeypatch.setattr(qi.time, "sleep", state.sleeps.append)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    return state


def _run(brief="retrieval augmented generation for open-domain question answering systems"):
    return qi.analyse_query(brief, groq_api_key="g", openrouter_api_key="o")


def _models(state):
    return [c["model"] for c in state.calls]


def test_short_429_waits_once_then_qwen_answers(llm):
    llm.script = {QWEN: [_groq_429(2), GOOD]}
    sq = _run()
    assert sq.source == "llm_groq"
    assert _models(llm) == [QWEN, QWEN]
    assert llm.sleeps == [2.0]


def test_qwen_429_twice_goes_to_gpt_oss_with_tested_settings(llm):
    llm.script = {QWEN: [_groq_429(2), _groq_429(2)], OSS: [GOOD]}
    sq = _run()
    assert sq.source == "llm_groq"
    assert _models(llm) == [QWEN, QWEN, OSS]
    assert llm.sleeps == [2.0]  # one wait in total
    qwen_kw, oss_kw = llm.calls[0], llm.calls[2]
    assert qwen_kw["reasoning_effort"] == "none" and qwen_kw["max_tokens"] == 600
    assert oss_kw["reasoning_effort"] == "low" and oss_kw["max_tokens"] == 900
    assert oss_kw["extra_body"] == {"include_reasoning": False}
    assert oss_kw["response_format"] == {"type": "json_object"}
    # The SDK must not retry 429s on its own behind the chain's back.
    assert all(c["max_retries"] == 0 for c in llm.clients)


def test_per_day_429_skips_the_wait(llm):
    llm.script = {QWEN: [_groq_429(3600)], OSS: [GOOD]}
    sq = _run()
    assert sq.source == "llm_groq"
    assert _models(llm) == [QWEN, OSS]
    assert llm.sleeps == []


def test_gpt_oss_429_never_waits(llm):
    llm.script = {QWEN: [_groq_429(2), _groq_429(2)], OSS: [_groq_429(2)], DS: [GOOD]}
    sq = _run()
    assert sq.source == "llm_openrouter"
    assert _models(llm) == [QWEN, QWEN, OSS, DS]
    assert llm.sleeps == [2.0]


def test_bad_json_goes_to_next_tier_and_deepseek_sends_privacy_flag(llm):
    # Before L1 a Groq parse error went straight to rules.
    llm.script = {QWEN: ["not json"], OSS: ["[1, 2]"], DS: [GOOD]}
    sq = _run()
    assert sq.source == "llm_openrouter"
    assert _models(llm) == [QWEN, OSS, DS]
    ds_kw = llm.calls[2]
    assert ds_kw["extra_body"]["provider"] == {"data_collection": "deny"}
    assert ds_kw["extra_body"]["reasoning"] == {"enabled": False}


def test_timeouts_everywhere_fall_to_rules(llm):
    llm.script = {
        QWEN: [groq.APITimeoutError(request=_REQ)] * 2,
        OSS: [groq.APITimeoutError(request=_REQ)] * 2,
        DS: [openai.APITimeoutError(request=_REQ)] * 2,
    }
    sq = _run()
    assert sq.source == "rules"
    assert _models(llm) == [QWEN, QWEN, OSS, OSS, DS, DS]


def test_no_openrouter_key_means_no_deepseek_call(llm):
    llm.script = {QWEN: ["bad"], OSS: ["bad"]}
    sq = qi.analyse_query("retrieval augmented generation", groq_api_key="g", openrouter_api_key=None)
    assert sq.source == "rules"
    assert _models(llm) == [QWEN, OSS]

