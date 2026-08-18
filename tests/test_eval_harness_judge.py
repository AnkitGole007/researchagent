"""
tests/test_eval_harness_judge.py
Fixture-based, no network -- call_llm and _judge_llm_config are always
monkeypatched. See docs/eval-harness-design.md 3.6.
"""
import json

import pytest

from eval_harness import judge


def _fake_vertex_config(stage):
    return judge.LLMConfig(api_key="fake", model="placeholder", api_base=None, provider="vertex_gemini")


@pytest.fixture(autouse=True)
def no_real_vertex(monkeypatch):
    # Patches one layer below _judge_llm_config (its dependency), not
    # _judge_llm_config itself -- so _judge_llm_config's own logic (including
    # its "raise if ADC unavailable" branch) stays real and testable, instead
    # of being replaced wholesale by every test in this file.
    monkeypatch.setattr(judge, "get_vertex_llm_config", _fake_vertex_config)


# ---- judge_relevance ----

def test_extended_timeout_patches_and_always_restores():
    original = judge.pc.LLM_CALL_TIMEOUT_S
    with judge._extended_timeout(180):
        assert judge.pc.LLM_CALL_TIMEOUT_S == 180
    assert judge.pc.LLM_CALL_TIMEOUT_S == original


def test_extended_timeout_restores_even_on_exception():
    original = judge.pc.LLM_CALL_TIMEOUT_S
    try:
        with judge._extended_timeout(180):
            raise RuntimeError("simulated failure mid-call")
    except RuntimeError:
        pass
    assert judge.pc.LLM_CALL_TIMEOUT_S == original


def test_judge_relevance_uses_extended_timeout(monkeypatch):
    seen_timeout = {}

    def fake_call_llm(prompt, cfg, label="", **kwargs):
        seen_timeout["value"] = judge.pc.LLM_CALL_TIMEOUT_S
        return '[{"paper_id": "a", "score": 5, "reason": "x"}]'

    monkeypatch.setattr(judge, "call_llm", fake_call_llm)
    original = judge.pc.LLM_CALL_TIMEOUT_S

    judge.judge_relevance("brief", "general", [{"paper_id": "a", "title": "T", "abstract": "A"}], repeats=1)

    assert seen_timeout["value"] == judge.JUDGE_TIMEOUT_S
    assert judge.pc.LLM_CALL_TIMEOUT_S == original  # restored after the call


def test_judge_relevance_passes_max_output_tokens(monkeypatch):
    # Wiring check only -- can't verify the API actually accepts this value
    # without a live call (that's what caught the 65536-is-invalid bug: a
    # mocked test can confirm the constant is *sent*, never whether the real
    # API *likes* it).
    seen = {}
    monkeypatch.setattr(judge, "call_llm", lambda p, c, label="", **kw: seen.update(kw) or '[{"paper_id": "a", "score": 5, "reason": "x"}]')

    judge.judge_relevance("brief", "general", [{"paper_id": "a", "title": "T", "abstract": "A"}], repeats=1)

    assert seen["max_output_tokens"] == judge.JUDGE_MAX_OUTPUT_TOKENS


def test_normalize_paper_id_strips_stray_brackets():
    assert judge._normalize_paper_id("[2602.11171]") == "2602.11171"
    assert judge._normalize_paper_id(" 2602.11171 ") == "2602.11171"
    assert judge._normalize_paper_id("2602.11171") == "2602.11171"
    assert judge._normalize_paper_id(None) == ""


def test_judge_relevance_recovers_bracket_wrapped_ids(monkeypatch):
    # Observed live (2026-08-15 smoke test): judge echoes the prompt's "[id] title"
    # bracket formatting into the paper_id field itself.
    monkeypatch.setattr(judge, "call_llm", lambda p, c, label="", **kw: '[{"paper_id": "[a]", "score": 7, "reason": "x"}]')
    papers = [{"paper_id": "a", "title": "T", "abstract": "A"}]

    result = judge.judge_relevance("brief", "general", papers, repeats=1)

    assert result["a"]["score"] == 7.0


def test_judge_relevance_still_drops_genuinely_hallucinated_ids(monkeypatch):
    monkeypatch.setattr(judge, "call_llm", lambda p, c, label="", **kw: '[{"paper_id": "[totally-invented]", "score": 9, "reason": "x"}]')
    papers = [{"paper_id": "a", "title": "T", "abstract": "A"}]

    result = judge.judge_relevance("brief", "general", papers, repeats=1)

    assert "a" not in result
    assert "totally-invented" not in result


def test_validate_judge_config_raises_on_missing_adc(monkeypatch):
    monkeypatch.setattr(judge, "get_vertex_llm_config", lambda stage: None)
    with pytest.raises(RuntimeError):
        judge.validate_judge_config()


def test_judge_relevance_takes_median_across_rounds(monkeypatch):
    responses = [
        '[{"paper_id": "a", "score": 8, "reason": "r1"}, {"paper_id": "b", "score": 2, "reason": "r1"}]',
        '[{"paper_id": "a", "score": 6, "reason": "r2"}, {"paper_id": "b", "score": 3, "reason": "r2"}]',
        '[{"paper_id": "a", "score": 9, "reason": "r3"}, {"paper_id": "b", "score": 1, "reason": "r3"}]',
    ]
    calls = {"n": 0}

    def fake_call_llm(prompt, cfg, label="", **kwargs):
        r = responses[calls["n"]]
        calls["n"] += 1
        return r

    monkeypatch.setattr(judge, "call_llm", fake_call_llm)
    papers = [{"paper_id": "a", "title": "T-a", "abstract": "A-a"}, {"paper_id": "b", "title": "T-b", "abstract": "A-b"}]

    result = judge.judge_relevance("some brief", "specific", papers)

    assert result["a"]["score"] == 8.0  # median of 8,6,9
    assert result["b"]["score"] == 2.0  # median of 2,3,1
    assert result["a"]["reasons"] == ["r1", "r2", "r3"]


def test_judge_relevance_ignores_hallucinated_ids_and_missing_papers(monkeypatch):
    # judge only returns "a", invents "z"; "b" never appears in any round
    monkeypatch.setattr(judge, "call_llm", lambda p, c, label="", **kw: '[{"paper_id": "a", "score": 5, "reason": "x"}, {"paper_id": "z", "score": 9, "reason": "hallucinated"}]')
    papers = [{"paper_id": "a", "title": "T-a", "abstract": "A"}, {"paper_id": "b", "title": "T-b", "abstract": "B"}]

    result = judge.judge_relevance("brief", "general", papers, repeats=1)

    assert "a" in result
    assert "z" not in result  # hallucinated id never in the input, must be dropped
    assert "b" not in result  # never judged -- absent, not scored 0


def test_judge_relevance_survives_unparseable_round(monkeypatch):
    responses = iter(["not json at all", '[{"paper_id": "a", "score": 7, "reason": "ok"}]'])
    monkeypatch.setattr(judge, "call_llm", lambda p, c, label="", **kw: next(responses))
    papers = [{"paper_id": "a", "title": "T", "abstract": "A"}]

    result = judge.judge_relevance("brief", "general", papers, repeats=2)

    assert result["a"]["score"] == 7.0


def test_judge_relevance_survives_call_llm_exception(monkeypatch):
    def flaky(prompt, cfg, label="", **kwargs):
        if "r0" in label:
            raise RuntimeError("simulated provider failure")
        return '[{"paper_id": "a", "score": 4, "reason": "ok"}]'

    monkeypatch.setattr(judge, "call_llm", flaky)
    papers = [{"paper_id": "a", "title": "T", "abstract": "A"}]

    result = judge.judge_relevance("brief", "general", papers, repeats=2)

    assert result["a"]["score"] == 4.0


# ---- judge_utility ----

def test_judge_utility_takes_median_and_is_independent_of_relevance(monkeypatch):
    monkeypatch.setattr(judge, "call_llm", lambda p, c, label="", **kw: '[{"paper_id": "a", "score": 3, "reason": "vague"}]')
    papers = [{"paper_id": "a", "title": "T", "abstract": "A"}]

    result = judge.judge_utility("brief", papers, repeats=1)

    assert result["a"]["score"] == 3.0
    assert result["a"]["reasons"] == ["vague"]


# ---- judge_ordering ----

def test_judge_ordering_borda_averages_ranks(monkeypatch):
    responses = [
        '{"ranking": ["a", "b", "c"], "reasoning": "r1"}',
        '{"ranking": ["b", "a", "c"], "reasoning": "r2"}',
        '{"ranking": ["a", "c", "b"], "reasoning": "r3"}',
    ]
    calls = {"n": 0}

    def fake_call_llm(prompt, cfg, label="", **kwargs):
        r = responses[calls["n"]]
        calls["n"] += 1
        return r

    monkeypatch.setattr(judge, "call_llm", fake_call_llm)
    papers = [
        {"paper_id": "a", "title": "A", "abstract": "..", "age_days": 10, "citation_count": 2, "max_author_citations": 500, "enriched_at": "2026-08-01"},
        {"paper_id": "b", "title": "B", "abstract": "..", "age_days": 20, "citation_count": 0, "max_author_citations": 0, "enriched_at": ""},
        {"paper_id": "c", "title": "C", "abstract": "..", "age_days": 30, "citation_count": 1, "max_author_citations": 50, "enriched_at": "2026-08-01"},
    ]

    result = judge.judge_ordering("brief", papers)

    # a: ranks 0,1,0 -> avg 1/3; b: ranks 1,0,2 -> avg 1.0; c: ranks 2,2,1 -> avg 5/3
    assert result["ranking"] == ["a", "b", "c"]
    assert result["reasoning_samples"] == ["r1", "r2", "r3"]


def test_judge_ordering_falls_back_to_second_model_when_primary_fails(monkeypatch):
    def fake_call_llm(prompt, cfg, label="", **kwargs):
        if cfg.model == judge.ORDERING_JUDGE_MODEL:
            raise RuntimeError("primary model unavailable")
        return '{"ranking": ["a", "b"], "reasoning": "fallback worked"}'

    monkeypatch.setattr(judge, "call_llm", fake_call_llm)
    papers = [{"paper_id": "a", "title": "A", "abstract": ".."}, {"paper_id": "b", "title": "B", "abstract": ".."}]

    result = judge.judge_ordering("brief", papers, repeats=1)

    assert result["ranking"] == ["a", "b"]
    assert result["reasoning_samples"] == ["fallback worked"]


def test_judge_ordering_returns_none_when_both_models_fail(monkeypatch):
    monkeypatch.setattr(judge, "call_llm", lambda p, c, label="", **kw: (_ for _ in ()).throw(RuntimeError("down")))
    papers = [{"paper_id": "a", "title": "A", "abstract": ".."}, {"paper_id": "b", "title": "B", "abstract": ".."}]

    assert judge.judge_ordering("brief", papers, repeats=1) is None


def test_judge_ordering_requires_at_least_two_papers():
    assert judge.judge_ordering("brief", [{"paper_id": "a", "title": "A", "abstract": ".."}]) is None
    assert judge.judge_ordering("brief", []) is None


# ---- _strip_fence_and_parse_object ----

def test_strip_fence_and_parse_object_handles_fenced_and_bare_json():
    assert judge._strip_fence_and_parse_object('```json\n{"ranking": ["a"]}\n```') == {"ranking": ["a"]}
    assert judge._strip_fence_and_parse_object('{"ranking": ["a"]}') == {"ranking": ["a"]}
    assert judge._strip_fence_and_parse_object("not json") is None
    assert judge._strip_fence_and_parse_object("") is None
    assert judge._strip_fence_and_parse_object("[1, 2, 3]") is None  # array, not object -- wrong shape for this parser
