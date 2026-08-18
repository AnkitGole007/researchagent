import json
from datetime import datetime, timedelta

import backend.pipeline_core as pc
from eval_harness import run_phase2_scoring as p2


def test_age_days_computed_from_submitted_date():
    submitted = (datetime.now() - timedelta(days=45)).strftime("%Y-%m-%d")
    assert p2._age_days({"submitted_date": submitted}) == 45


def test_age_days_missing_or_malformed_returns_sentinel():
    assert p2._age_days({}) == 9999.0
    assert p2._age_days({"submitted_date": ""}) == 9999.0
    assert p2._age_days({"submitted_date": "not-a-date"}) == 9999.0


def test_reconstruct_minimal_paper_carries_only_compute_impact_fields():
    cached = {
        "paper_id": "2401.1", "max_author_citations": 500, "citation_count": 3,
        "author_count": 4, "fields_of_study": ["Computer Science"], "enriched_at": "2026-08-01",
    }
    paper = p2._reconstruct_minimal_paper(cached)
    assert paper.arxiv_id == "2401.1"
    assert paper.max_author_citations == 500
    assert paper.citation_count == 3
    assert paper.author_count == 4
    assert paper.fields_of_study == ["Computer Science"]
    assert paper.enriched_at == "2026-08-01"


def _entry_with_two_papers():
    submitted = (datetime.now() - timedelta(days=10)).strftime("%Y-%m-%d")
    return {
        "query_id": "q1", "brief": "brief",
        "candidates": [
            {"paper_id": "a", "title": "A", "abstract": "..", "submitted_date": submitted,
             "max_author_citations": 100, "citation_count": 1, "author_count": 2, "enriched_at": "2026-08-01"},
            {"paper_id": "b", "title": "B", "abstract": "..", "submitted_date": submitted,
             "max_author_citations": 200, "citation_count": 2, "author_count": 3, "enriched_at": "2026-08-01"},
        ],
        "relevance_judgments": {"a": {"score": 8}, "b": {"score": 7}},
        "utility_judgments": {"a": {"score": 60}, "b": {"score": 40}},
    }


def test_score_with_config_sorts_by_moneyball_score_descending(monkeypatch):
    # b scores higher than a under this fake compute_impact -- ordering must follow it.
    fake_scores = {"a": 30.0, "b": 90.0}
    monkeypatch.setattr(pc, "compute_impact", lambda paper, age, u, w: (fake_scores[paper.arxiv_id], None, False))

    result = p2.score_with_config(_entry_with_two_papers(), {"weight_fame": 0.3, "weight_paper": 0.45, "weight_utility": 0.25})

    assert result == ["b", "a"]


def test_score_with_config_skips_papers_with_no_utility_judgment(monkeypatch):
    monkeypatch.setattr(pc, "compute_impact", lambda paper, age, u, w: (50.0, None, False))
    entry = _entry_with_two_papers()
    entry["utility_judgments"] = {"a": {"score": 60}}  # "b" never got a utility judgment

    result = p2.score_with_config(entry, {"weight_fame": 0.3, "weight_paper": 0.45, "weight_utility": 0.25})

    assert result == ["a"]


def test_score_with_config_patches_and_always_restores_module_globals(monkeypatch):
    original_gate = pc.PAPER_SIGNAL_FRAC_ZERO_GATE
    original_decay = pc.FAME_DECAY_DAYS
    seen_gate = {}

    def fake_compute_impact(paper, age, u, w):
        seen_gate["value"] = pc.PAPER_SIGNAL_FRAC_ZERO_GATE
        return 10.0, None, False

    monkeypatch.setattr(pc, "compute_impact", fake_compute_impact)
    config = {"weight_fame": 0.3, "weight_paper": 0.45, "weight_utility": 0.25, "frac_zero_gate": 0.5, "fame_decay_days": 30}

    p2.score_with_config(_entry_with_two_papers(), config)

    assert seen_gate["value"] == 0.5  # patched value was actually in effect during the call
    assert pc.PAPER_SIGNAL_FRAC_ZERO_GATE == original_gate  # restored afterward
    assert pc.FAME_DECAY_DAYS == original_decay


def test_score_with_config_restores_globals_even_if_compute_impact_raises(monkeypatch):
    original_gate = pc.PAPER_SIGNAL_FRAC_ZERO_GATE

    def raising(paper, age, u, w):
        raise RuntimeError("simulated failure mid-sweep")

    monkeypatch.setattr(pc, "compute_impact", raising)
    config = {"weight_fame": 0.3, "weight_paper": 0.45, "weight_utility": 0.25, "frac_zero_gate": 0.1, "fame_decay_days": 10}

    try:
        p2.score_with_config(_entry_with_two_papers(), config)
    except RuntimeError:
        pass

    assert pc.PAPER_SIGNAL_FRAC_ZERO_GATE == original_gate


def test_get_or_judge_ordering_uses_cache_when_present(tmp_path, monkeypatch):
    monkeypatch.setattr(p2, "_CACHE_ORDERING_DIR", tmp_path)
    # candidate_ids must match this entry's actual judged-relevant paper set --
    # that's what the cache-validity check compares against.
    cached = {"ranking": ["a", "b"], "avg_rank": {}, "reasoning_samples": [], "candidate_ids": ["a", "b"]}
    (tmp_path / "q1.json").write_text(json.dumps(cached))

    def fail_if_called(*a, **k):
        raise AssertionError("judge_ordering should not be called on a cache hit")

    monkeypatch.setattr(p2, "judge_ordering", fail_if_called)

    result = p2.get_or_judge_ordering(_entry_with_two_papers())
    assert result == cached


def test_get_or_judge_ordering_rejudges_when_relevant_set_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(p2, "_CACHE_ORDERING_DIR", tmp_path)
    # Cache was written for a DIFFERENT relevant-paper set (e.g. a prior Phase 1 run).
    stale = {"ranking": ["x", "y"], "avg_rank": {}, "reasoning_samples": [], "candidate_ids": ["x", "y"]}
    (tmp_path / "q1.json").write_text(json.dumps(stale))

    calls = {"n": 0}

    def fake_judge_ordering(brief, papers):
        calls["n"] += 1
        return {"ranking": ["a", "b"], "avg_rank": {}, "reasoning_samples": []}

    monkeypatch.setattr(p2, "judge_ordering", fake_judge_ordering)

    entry = _entry_with_two_papers()
    entry["query_id"] = "q1"
    result = p2.get_or_judge_ordering(entry)

    assert calls["n"] == 1  # stale cache was NOT reused -- a real re-judge happened
    assert result["ranking"] == ["a", "b"]
    assert result["candidate_ids"] == ["a", "b"]

    # Re-running with the SAME (now-current) relevant set must hit the fresh cache.
    calls["n"] = 0
    result2 = p2.get_or_judge_ordering(entry)
    assert calls["n"] == 0
    assert result2["ranking"] == ["a", "b"]


def test_get_or_judge_ordering_skips_when_fewer_than_two_relevant(tmp_path, monkeypatch):
    monkeypatch.setattr(p2, "_CACHE_ORDERING_DIR", tmp_path)

    def fail_if_called(*a, **k):
        raise AssertionError("judge_ordering should not be called with <2 relevant papers")

    monkeypatch.setattr(p2, "judge_ordering", fail_if_called)

    entry = {
        "query_id": "q2", "brief": "brief",
        "candidates": [{"paper_id": "a", "title": "A", "abstract": "..", "submitted_date": ""}],
        "relevance_judgments": {"a": {"score": 9}},
    }
    assert p2.get_or_judge_ordering(entry) is None
