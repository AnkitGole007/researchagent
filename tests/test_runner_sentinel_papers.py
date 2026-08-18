from datetime import datetime

from backend import pipeline_core as pc
from backend.runner import _sort_group, _to_paper_out


def _paper(arxiv_id, predicted_citations, relevance=0.5):
    return pc.Paper(
        arxiv_id=arxiv_id, title="T", authors=["A"], email_domains=[], abstract="a",
        submitted_date=datetime(2020, 1, 1), pdf_url="u", arxiv_url="u",
        predicted_citations=predicted_citations, llm_relevance_score=relevance,
        focus_label="primary",
    )


def test_sort_group_keeps_gated_papers_not_just_too_new():
    """Real bug caught before shipping: an earlier version of _sort_group only
    checked `== -1.0` for the "unscored" bucket -- a -2.0 (gated) paper matched
    neither `scored` (>= 0) nor the old `unscored` (== -1.0) filter and was
    silently dropped from the output entirely."""
    scored_paper = _paper("real", 42.0)
    too_new_paper = _paper("new", -1.0, relevance=0.9)
    gated_paper = _paper("gated", -2.0, relevance=0.8)

    result = _sort_group([scored_paper, too_new_paper, gated_paper])

    assert {p.arxiv_id for p in result} == {"real", "new", "gated"}
    assert result[0].arxiv_id == "real"  # real score sorts first
    # among the two negative-sentinel papers, higher relevance sorts first
    assert result[1].arxiv_id == "new"
    assert result[2].arxiv_id == "gated"


def test_to_paper_out_marks_gated_distinctly_from_too_new():
    gated = _to_paper_out(_paper("gated", -2.0), rank=1, summary=None)
    assert gated.gated is True
    assert gated.too_new is False
    assert gated.score == -1.0  # never a raw negative sentinel leaked to the client

    too_new = _to_paper_out(_paper("new", -1.0), rank=1, summary=None)
    assert too_new.too_new is True
    assert too_new.gated is False
    assert too_new.score == -1.0

    real = _to_paper_out(_paper("real", 42.0), rank=1, summary=None)
    assert real.too_new is False
    assert real.gated is False
    assert real.score == 42.0
