from datetime import datetime

from backend import pipeline_core as pc
from backend.runner import _sort_group, _to_paper_out


def _paper(arxiv_id, predicted_citations, relevance=0.5):
    return pc.Paper(
        arxiv_id=arxiv_id, title="T", authors=["A"], abstract="a",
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
    gated = _to_paper_out(_paper("gated", -2.0), rank=1)
    assert gated.gated is True
    assert gated.too_new is False
    assert gated.score == -1.0  # never a raw negative sentinel leaked to the client

    too_new = _to_paper_out(_paper("new", -1.0), rank=1)
    assert too_new.too_new is True
    assert too_new.gated is False
    assert too_new.score == -1.0

    real = _to_paper_out(_paper("real", 42.0), rank=1)
    assert real.too_new is False
    assert real.gated is False
    assert real.score == 42.0


def test_search_extracts_highlights_only_for_the_papers_it_can_show(monkeypatch):
    """Highlights run after the cut to 20, best papers first, and before the
    scoring step, whose bullets quote them."""
    from backend import runner
    from backend.models import SearchRequest

    found = [_paper(f"p{i}", None) for i in range(60)]
    for i, p in enumerate(found):
        p.cross_encoder_score = 0.70 + i / 1000
    asked = []

    def highlight(papers, query):
        asked.append(([p.arxiv_id for p in papers], query))
        for p in papers:
            p.matched_sentences, p.semantic_reason = [f"sentence {p.arxiv_id}"], "Matched"
        return papers

    def rank(papers, *_):
        assert all(p.semantic_reason == "Matched" for p in papers)
        return None, "rules"

    monkeypatch.setattr(pc, "count_papers_in_range", lambda *a: 60)
    monkeypatch.setattr(pc, "select_embedding_candidates", lambda *a, **k: found)
    monkeypatch.setattr(pc, "extract_abstract_highlights", highlight)
    monkeypatch.setattr(pc, "rank_free", rank)
    done = list(runner.pipeline_events(SearchRequest(query="graph learning")))[-1]

    assert done["type"] == "done" and len(done["papers"]) == 20
    (ids, query), = asked
    assert ids == [f"p{i}" for i in range(59, 39, -1)]
    assert "graph learning" in query
    assert all(p["evidence"] == [f"sentence {p['arxiv_id']}"] for p in done["papers"])


def _run(monkeypatch, utilities, research=True, **req):
    """One search with everything slow faked. Returns the last event."""
    import hashlib

    from backend import runner
    from backend.models import SearchRequest
    from query_intelligence import StructuredQuery

    query = "graph learning"
    sq = StructuredQuery(intent="general", semantic_query=query, bm25_keywords=[], raw_brief=query, is_research_query=research)
    monkeypatch.setattr(runner, "_QIL_CACHE", {hashlib.md5(pc.build_query_brief(query, "").lower().encode()).hexdigest(): (float("inf"), sq)})
    found = [_paper(f"p{i}", None) for i in range(3)]
    for p in found:
        p.cross_encoder_score = 0.75
    monkeypatch.setattr(pc, "count_papers_in_range", lambda *a: 3)
    monkeypatch.setattr(pc, "_get_lancedb_table_cached", lambda: None)
    if research or req.get("search_anyway"):
        monkeypatch.setattr(pc, "select_embedding_candidates", lambda *a, **k: found)
    monkeypatch.setattr(pc, "extract_abstract_highlights", lambda papers, q: papers)
    monkeypatch.setattr(pc, "rank_free", lambda *a: (utilities and [(u, None) for u in utilities], "m" if utilities else "rules"))
    return list(runner.pipeline_events(SearchRequest(query=query, **req)))[-1]


def test_a_query_that_is_not_research_stops_before_the_search(monkeypatch):
    monkeypatch.setattr(pc, "get_specter2_model", lambda: 1 / 0)  # Stage 1 must never start
    end = _run(monkeypatch, None, research=False)
    assert end["type"] == "error" and end["search_anyway"] is True
    assert _run(monkeypatch, None, research=False, search_anyway=True)["type"] == "done"


def test_weak_match_needs_an_llm_that_found_nothing_good(monkeypatch):
    from backend.runner import WEAK_MATCH_MAX_UTILITY as low

    assert _run(monkeypatch, [low, 0, 0])["weak_match"] is True
    assert _run(monkeypatch, [0, 0, low + 1], max_results=1)["weak_match"] is False
    assert _run(monkeypatch, None)["weak_match"] is False  # ranked by rules: nothing is known
