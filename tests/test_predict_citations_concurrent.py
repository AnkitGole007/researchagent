"""
tests/test_predict_citations_concurrent.py

predict_citations_direct runs LLM narrative calls concurrently across one
bounded pool (Phase 4, 4.1: the old S2 pool is gone -- fame/citations are
corpus-sourced now, not fetched live). Checks the properties that matter
under concurrency and wouldn't be caught by a serial-only test: each paper's
LLM result lands back on the correct paper regardless of completion order,
on_progress still reports a sane final count, and one paper's LLM call
raising doesn't take down the whole batch.
"""
import random
import re
import time
from datetime import datetime

from backend import pipeline_core as pc


def _make_paper(i: int) -> pc.Paper:
    return pc.Paper(
        arxiv_id=f"2000.{i:05d}",
        title=f"Paper {i}",
        authors=[],
        email_domains=[],
        abstract=f"Abstract for paper {i}.",
        submitted_date=datetime(2020, 1, 1),
        pdf_url="",
        arxiv_url="",
    )


def test_llm_results_align_with_correct_paper_under_concurrency(monkeypatch):
    papers = [_make_paper(i) for i in range(12)]

    def fake_call_llm(prompt, llm_config, label=""):
        time.sleep(random.uniform(0, 0.02))  # scramble completion order
        m = re.search(r"Paper (\d+)", prompt)
        idx = int(m.group(1))
        return f'{{"score": {idx % 10}, "bullets": ["mine is paper {idx}", "second"]}}'

    monkeypatch.setattr(pc, "call_llm", fake_call_llm)

    llm_config = pc.LLMConfig(api_key="fake-key", model="gpt-test", api_base=None, provider="openai")
    result = pc.predict_citations_direct(papers, llm_config, quality_modifier="any")

    for i, p in enumerate(result):
        assert p.arxiv_id == f"2000.{i:05d}"
        # A scrambled result[i] <-> wrong-paper's-LLM-response mixup would put
        # the wrong index in this bullet -- this is the alignment check.
        assert any(f"mine is paper {i}" in b for b in p.prediction_explanations)


def test_progress_reaches_total_and_one_bad_llm_call_does_not_crash_batch(monkeypatch):
    papers = [_make_paper(i) for i in range(6)]

    def flaky_call_llm(prompt, llm_config, label=""):
        if "Paper 3" in prompt:
            raise RuntimeError("simulated provider failure")
        return ""  # falls through to heuristic content_bullets, same as no LLM configured

    monkeypatch.setattr(pc, "call_llm", flaky_call_llm)

    progress_calls = []
    llm_config = pc.LLMConfig(api_key="fake-key", model="gpt-test", api_base=None, provider="openai")

    result = pc.predict_citations_direct(
        papers, llm_config, quality_modifier="any",
        on_progress=lambda done, total: progress_calls.append((done, total)),
    )

    assert len(result) == 6
    assert progress_calls
    assert progress_calls[-1] == (6, 6)
