"""
tests/test_pipeline_core_port.py

F-02: proves backend/pipeline_core.py is a working Streamlit-free port of
app.py's pipeline — importable with zero `streamlit` reference, and its pure
logic (no network/models) matches app.py's behavior. Fast/offline, mirrors
tests/test_select_embedding_candidates.py's no-network style.
"""
from backend import pipeline_core as pc


def test_no_streamlit_imported():
    """pipeline_core must not bind `streamlit`/`st` at module level (no `import streamlit as st`).

    Checked via pc.__dict__ rather than sys.modules: other test modules in the
    same pytest run import app.py (which does import streamlit), so sys.modules
    would contain "streamlit" regardless of what pipeline_core itself does.
    """
    assert "st" not in pc.__dict__
    assert "streamlit" not in pc.__dict__


def test_get_secret_env_only(monkeypatch):
    monkeypatch.setenv("PIPELINE_CORE_TEST_KEY", "  'value'  ")
    assert pc._get_secret("PIPELINE_CORE_TEST_KEY") == "value"
    assert pc._get_secret("PIPELINE_CORE_TEST_KEY_UNSET", "fallback") == "fallback"


def test_safe_parse_json_array_ignores_trailing_prose_with_brackets():
    # Observed live (2026-08-16, eval harness): judge models occasionally add
    # a closing note referencing bracket notation (e.g. "[CLS]"), which broke
    # the old first-"["-to-last-"]" slice by pulling in the trailing text.
    raw = '[{"paper_id": "a", "score": 7, "reason": "ok"}]\n\nNote: several relate to the [CLS] token.'
    assert pc.safe_parse_json_array(raw) == [{"paper_id": "a", "score": 7, "reason": "ok"}]


def test_safe_parse_json_array_ignores_leading_prose_with_brackets():
    raw = 'Summary [see analysis]:\n\n[{"paper_id": "a", "score": 7, "reason": "ok"}]'
    assert pc.safe_parse_json_array(raw) == [{"paper_id": "a", "score": 7, "reason": "ok"}]


def test_safe_parse_json_array_handles_fenced_and_garbage():
    assert pc.safe_parse_json_array('```json\n[{"paper_id": "a", "score": 1}]\n```') == [{"paper_id": "a", "score": 1}]
    assert pc.safe_parse_json_array("not json at all") is None
    assert pc.safe_parse_json_array("") is None


def test_parse_not_terms():
    assert pc.parse_not_terms("video generation, Surveys;\nrobotics") == [
        "video generation", "surveys", "robotics",
    ]
    assert pc.parse_not_terms("") == []


def test_not_terms_where_builds_a_lancedb_clause():
    """2.5: exclusion moved from a post-hoc Python filter over hydrated text
    (the old filter_papers_by_not_terms) into a Stage 1 WHERE clause -- that
    text doesn't exist until hydration now, and excluded rows shouldn't cost
    a search_k slot or a hydration fetch in the first place."""
    where = pc._not_terms_where(["video generation", "surveys"])
    assert "title NOT LIKE '%video generation%'" in where
    assert "abstract NOT LIKE '%video generation%'" in where
    assert "title NOT LIKE '%surveys%'" in where
    assert pc._not_terms_where([]) is None


def test_not_terms_where_escapes_quotes():
    """A brief-extracted or UI-typed term containing a quote must not break
    the generated SQL -- _escape_sql doubles it, same as every other
    LanceDB filter builder in this file."""
    where = pc._not_terms_where(["o'brien"])
    assert "o''brien" in where
    assert where.count("'") % 2 == 0


def test_resolve_moneyball_weights_quality_override():
    assert pc.resolve_moneyball_weights("influential") == pc.QUALITY_MONEYBALL_WEIGHTS["influential"]
    assert pc.resolve_moneyball_weights("any") == pc.DEFAULT_MONEYBALL_WEIGHTS


def test_resolve_moneyball_weights_ignores_stale_file_format(tmp_path, monkeypatch):
    """train_and_deploy.py (dormant, pre-Phase-4) still emits weight_hype/weight_sniper --
    a leftover file in that shape must not crash compute_impact() on a missing weight_paper."""
    import json as _json
    stale = tmp_path / "moneyball_weights.json"
    stale.write_text(_json.dumps({"weight_fame": 0.84, "weight_hype": 0.0, "weight_sniper": 0.0, "weight_utility": 0.16}))
    monkeypatch.chdir(tmp_path)
    assert pc.resolve_moneyball_weights("any") == pc.DEFAULT_MONEYBALL_WEIGHTS


def test_resolve_moneyball_weights_accepts_current_format_file(tmp_path, monkeypatch):
    import json as _json
    fresh = tmp_path / "moneyball_weights.json"
    trained = {"weight_fame": 0.25, "weight_paper": 0.50, "weight_utility": 0.25}
    fresh.write_text(_json.dumps(trained))
    monkeypatch.chdir(tmp_path)
    assert pc.resolve_moneyball_weights("any") == trained


def test_cache_resource_replaced_by_lru_cache():
    """Model/connection loaders must expose cache_clear() (functools.lru_cache), not @st.cache_resource.

    get_lancedb_table() itself is a plain wrapper (F11) -- it has to run
    _check_corpus_freshness() *before* the cache lookup, which a cache hit
    would skip entirely if the lru_cache sat directly on the public name. The
    actual cached callable is _get_lancedb_table_cached().
    """
    for loader in (pc.get_local_embed_model, pc._get_lancedb_table_cached, pc.get_specter2_model, pc.get_cross_encoder_model):
        assert hasattr(loader, "cache_clear")


def test_select_embedding_candidates_signature_matches_app():
    """Same emit/qil_cache seam as app.py's decoupled version (2026-07-16 architecture deepening)."""
    import inspect
    params = list(inspect.signature(pc.select_embedding_candidates).parameters)
    assert "emit" in params
    assert "qil_cache" in params


def test_join_where_composes_and_short_circuits():
    assert pc._join_where(None, None) is None
    assert pc._join_where("year >= 2020") == "(year >= 2020)"
    assert pc._join_where("a", None, "b") == "(a) AND (b)"


# ─── R6/R7: brief-sourced filters must be visible, not just applied ───────────

def test_query_understanding_surfaces_brief_filters():
    """A filter narrowing the search that the user can't see is one they can't correct."""
    from backend.runner import _to_query_understanding, _date_window_label
    from query_intelligence import HardFilters, StructuredQuery

    sq = StructuredQuery(
        intent="specific",
        bm25_keywords=["diffusion"],
        quality_modifier="influential",
        source="rules",
        hard_filters=HardFilters(
            not_terms=["surveys"], authors=["Hinton"], venues=["NeurIPS"],
            year_from=2022, year_to=2024,
        ),
    )
    qu = _to_query_understanding(sq)
    assert qu.date_window == "2022–2024"
    assert qu.authors == ["Hinton"]
    assert qu.venues == ["NeurIPS"]
    assert qu.excluded_terms == ["surveys"]

    assert _date_window_label(HardFilters(year_from=2020)) == "from 2020"
    assert _date_window_label(HardFilters(year_to=2020)) == "up to 2020"
    assert _date_window_label(HardFilters()) is None


def test_query_understanding_surfaces_criteria():
    """QIL v3 Stage 2: criteria are display-only, projected straight through."""
    from backend.runner import _to_query_understanding
    from query_intelligence import Criterion, StructuredQuery

    sq = StructuredQuery(
        intent="specific",
        bm25_keywords=["sparse attention"],
        source="llm_groq",
        criteria=[
            Criterion(name="Mechanism", definition="Proposes a new sparse attention mechanism.", strength="must"),
            Criterion(name="Benchmark", definition="Includes long-context benchmarks.", strength="should"),
        ],
    )
    qu = _to_query_understanding(sq)
    assert len(qu.criteria) == 2
    assert qu.criteria[0].name == "Mechanism"
    assert qu.criteria[0].strength == "must"
    assert qu.criteria[1].strength == "should"


def test_query_understanding_criteria_empty_by_default():
    from backend.runner import _to_query_understanding
    from query_intelligence import StructuredQuery

    qu = _to_query_understanding(StructuredQuery(source="rules"))
    assert qu.criteria == []
