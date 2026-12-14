"""
tests/test_launch_l11.py

Launch task L11 (docs/launch-plan-2026-12.md): provider "free" renamed to
"basic", and the fields later guards need -- `llm_utility` (raw ranking-LLM
score, for the weak-match notice) and `is_research_query` (research gate).
"""
from datetime import datetime

import pytest
from pydantic import ValidationError

import query_intelligence as qi
from backend import pipeline_core as pc
from backend.models import SearchRequest
from backend.runner import _to_paper_out, _to_query_understanding


def _paper(i: int) -> pc.Paper:
    return pc.Paper(
        arxiv_id=f"2000.{i:05d}", title=f"Paper {i}", authors=[], email_domains=[],
        abstract=f"Abstract {i}.", submitted_date=datetime(2020, 1, 1), pdf_url="", arxiv_url="",
    )


def test_provider_basic_is_default_and_free_is_gone():
    assert SearchRequest(query="x").provider == "basic"
    with pytest.raises(ValidationError):
        SearchRequest(query="x", provider="free")


def test_llm_utility_set_only_when_llm_really_scored(monkeypatch):
    replies = {
        "Paper 0": '{"score": 7, "bullets": ["a", "b"]}',
        "Paper 1": '{"score": null, "bullets": ["a", "b"]}',  # defaulted to 5.0 for the blend
        "Paper 2": "",  # provider failed or no LLM
    }

    def fake_call_llm(prompt, llm_config, label=""):
        return next(v for k, v in replies.items() if k in prompt)

    monkeypatch.setattr(pc, "call_llm", fake_call_llm)
    cfg = pc.LLMConfig(api_key="k", model="m", api_base=None, provider="openai")
    out = {p.arxiv_id: p for p in pc.predict_citations_direct([_paper(i) for i in range(3)], cfg, quality_modifier="any")}

    assert out["2000.00000"].llm_utility == 7.0
    assert out["2000.00001"].llm_utility is None
    assert out["2000.00002"].llm_utility is None
    assert _to_paper_out(out["2000.00000"], rank=1, summary=None).llm_utility == 7.0


@pytest.mark.parametrize("flag,expected", [(False, False), (True, True), (None, True)])
def test_is_research_query_flows_from_llm_json_to_api(monkeypatch, flag, expected):
    raw = {"intent": "general", "semantic_query": "q", "bm25_keywords": ["graph"],
           "hard_filters": {}, "quality_modifier": "any"}
    if flag is not None:
        raw["is_research_query"] = flag
    monkeypatch.setattr(qi, "_call_groq_llm", lambda brief, key, model, **_: (dict(raw), None))

    sq = qi.analyse_query("write me a poem about autumn", groq_api_key="k")

    assert sq.source == "llm_groq"
    assert sq.is_research_query is expected
    assert _to_query_understanding(sq).is_research_query is expected
