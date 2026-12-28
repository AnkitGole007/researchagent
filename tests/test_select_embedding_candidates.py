"""
tests/test_select_embedding_candidates.py

Proves the deepening: select_embedding_candidates takes an injectable `emit`
callback and a plain `qil_cache` dict instead of calling st.write/st.info/
st.warning and st.session_state directly. Stub every collaborator (LanceDB,
SPECTER2, CrossEncoder, QIL) so this runs fast, with no Streamlit runtime,
no network, no models — exactly what the coupling used to block.

Rewritten for Phase 2 (F1/2.2-2.7, docs/data-pipeline-redesign.md): the pool
pre-scan is gone, so select_embedding_candidates takes a date range instead
of a pre-fetched `papers` list, and _lancedb_hybrid_stage1 returns id-only
rank/distance dicts rather than hydrated Paper objects -- hydration now
happens after the Stage 2 cut, on ~200 ids, not up front on the whole pool.

Imports from backend.pipeline_core (F-02's port), not app.py — app.py was
retired in F-06 once the FastAPI/React stack replaced the Streamlit UI.
"""
import pytest
from datetime import date, datetime
from unittest.mock import patch

from backend import pipeline_core as pc
from query_intelligence import HardFilters

@pytest.fixture(autouse=True)
def _old_table(monkeypatch):
    """These tests use the old papers table's columns."""
    monkeypatch.setenv("PAPERS_TABLE", "papers")


_START = date(2026, 1, 1)
_END = date(2026, 6, 30)


def make_paper(arxiv_id: str) -> pc.Paper:
    return pc.Paper(
        arxiv_id=arxiv_id,
        title=f"Paper {arxiv_id}",
        authors=["Author"],
        abstract="Abstract text.",
        submitted_date=datetime(2025, 1, 1),
        pdf_url="",
        arxiv_url="",
    )


def test_runs_without_streamlit_session_state():
    """LanceDB unavailable -> no candidates and a warning message. There's no
    pool to fall back to post-redesign (2.10), so the honest result is []."""
    messages = []

    def collect(msg, level="write"):
        messages.append((level, msg))

    with patch.object(pc, "analyse_query", None), \
         patch.object(pc, "get_lancedb_table", return_value=None), \
         patch.object(pc, "get_specter2_model", return_value=(None, None)), \
         patch.object(pc, "cross_encoder_rerank", side_effect=lambda ps, q, n3: ps), \
         patch.object(pc, "extract_abstract_highlights", side_effect=lambda ps, q: ps):
        result = pc.select_embedding_candidates(
            "test query", _START, _END, emit=collect, qil_cache={},
        )

    assert result == []
    assert any("LanceDB unavailable" in msg for _, msg in messages)
    assert any(level == "warning" for level, _ in messages)


def test_qil_cache_persists_across_calls():
    """Passing the same dict across two calls reuses the cached QIL result."""
    cache: dict = {}
    call_count = {"n": 0}

    class _FakeSQ:
        is_research_query = True
        source = "rules"
        intent = "novelty"
        quality_modifier = "recent"
        bm25_keywords = ["test"]
        bm25_query_string = "test"
        semantic_query = "test query"
        hard_filters = HardFilters()
        rrf_weight_bm25 = 1.0
        rrf_weight_faiss = 1.0

    def fake_analyse_query(**kwargs):
        call_count["n"] += 1
        return _FakeSQ()

    with patch.object(pc, "analyse_query", fake_analyse_query), \
         patch.object(pc, "get_lancedb_table", return_value=None), \
         patch.object(pc, "get_specter2_model", return_value=(None, None)), \
         patch.object(pc, "cross_encoder_rerank", side_effect=lambda ps, q, n3: ps), \
         patch.object(pc, "extract_abstract_highlights", side_effect=lambda ps, q: ps):
        pc.select_embedding_candidates("same query", _START, _END, emit=lambda *a: None, qil_cache=cache)
        pc.select_embedding_candidates("same query", _START, _END, emit=lambda *a: None, qil_cache=cache)

    assert call_count["n"] == 1, "second call should hit qil_cache, not re-run analyse_query"


# ─── D9/D10: dense score (1 - _distance) + RRF-quota cut ──────────────────────

def test_vector_arm_distance_becomes_semantic_relevance():
    """A vector-arm hit's semantic_relevance is 1 - _distance, computed once by
    LanceDB's ANN search -- no live re-encode (the old specter2_vector_rerank,
    deleted: its whole job is this one line now)."""
    hits = pc._stage2_select_and_cut(
        fts_ranks={}, vec_ranks={"A": 1}, vec_distances={"A": 0.3},
    )
    assert len(hits) == 1
    assert hits[0].arxiv_id == "A"
    assert hits[0].semantic_relevance == 0.7


def test_fts_only_hit_has_no_dense_score():
    """D10: an FTS-only row gets no dense score at all -- not 0, not a
    placeholder -- so it can't be silently sunk by a falsy-coalesce downstream."""
    hits = pc._stage2_select_and_cut(
        fts_ranks={"A": 1}, vec_ranks={}, vec_distances={},
    )
    assert hits[0].semantic_relevance is None
    assert hits[0].retrieval_source == "bm25_only"


def test_dense_candidates_rank_above_fts_only_quota_seats():
    """The two-part cut: dense-scored rows fill (n2 - quota) seats first, by
    score; FTS-only rows fill the rest by RRF rank."""
    fts_ranks = {"FTS1": 1, "FTS2": 2}
    vec_ranks = {"VEC1": 1, "VEC2": 2}
    vec_distances = {"VEC1": 0.1, "VEC2": 0.4}  # VEC1 more similar than VEC2
    hits = pc._stage2_select_and_cut(
        fts_ranks, vec_ranks, vec_distances, n2=3, quota=1,
    )
    ids = [h.arxiv_id for h in hits]
    # 2 dense seats (n2-quota=2) go to VEC1, VEC2 (both dense-scored, best first),
    # 1 quota seat goes to the better-ranked FTS-only row.
    assert ids == ["VEC1", "VEC2", "FTS1"]


def test_quota_backfills_from_fts_only_when_dense_supply_is_short():
    """If dense supply doesn't fill its (n2 - quota) share, the extra room
    goes to more FTS-only rows rather than returning fewer than n2 when the
    corpus has enough candidates to fill it -- no artificial truncation."""
    fts_ranks = {"FTS1": 1, "FTS2": 2, "FTS3": 3}
    vec_ranks = {"VEC1": 1}
    vec_distances = {"VEC1": 0.2}
    hits = pc._stage2_select_and_cut(
        fts_ranks, vec_ranks, vec_distances, n2=3, quota=1,
    )
    assert len(hits) == 3
    assert hits[0].arxiv_id == "VEC1"  # dense still leads
    assert {h.arxiv_id for h in hits[1:]} == {"FTS1", "FTS2"}  # backfilled two extra quota seats


def test_short_fts_only_supply_is_not_backfilled_from_dense():
    """The reverse direction isn't special-cased (deliberately, see
    _stage2_select_and_cut's docstring) -- a shorter-than-n2 result when
    fts_only itself is thin is fine, same as any other 'fewer than N
    candidates' case downstream."""
    fts_ranks = {"FTS1": 1}
    vec_ranks = {"VEC1": 1, "VEC2": 2, "VEC3": 3}
    vec_distances = {"VEC1": 0.1, "VEC2": 0.2, "VEC3": 0.3}
    hits = pc._stage2_select_and_cut(
        fts_ranks, vec_ranks, vec_distances, n2=3, quota=1,
    )
    assert len(hits) == 3  # 2 dense (n2-quota) + 1 fts_only, not backfilled to 3+1


# ─── RRF weight math (Gap 9/R4) — narrowed scope post-redesign ────────────────

def test_rrf_score_symmetric_at_default_weights():
    """1.0/1.0 must reproduce plain (unweighted) RRF."""
    fts_ranks, vec_ranks = {"A": 1}, {"B": 1}
    a = pc._rrf_score("A", fts_ranks, vec_ranks)
    b = pc._rrf_score("B", fts_ranks, vec_ranks)
    assert a == b  # mirror-image ranks under equal weights


def test_rrf_score_scales_with_weight():
    fts_ranks = {"A": 1}
    base = pc._rrf_score("A", fts_ranks, {}, w_fts=1.0, w_vec=1.0)
    boosted = pc._rrf_score("A", fts_ranks, {}, w_fts=2.0, w_vec=1.0)
    assert boosted > base


def test_dense_always_outranks_fts_only_quota_regardless_of_weight():
    """Dense-scored rows sort by semantic_relevance, FTS-only rows by RRF
    rank -- two different, unrelated keys, so a weight can't flip a
    head-to-head contest between one dense and one FTS-only candidate the way
    plain weighted RRF fusion did pre-redesign. Intent-derived weighting still
    reaches the final ranking (see test_intent_scaled_quota_* below) -- via
    quota size, not via reordering a single head-to-head pair like this one."""
    fts_ranks, vec_ranks = {"A": 1}, {"B": 1}
    vec_distances = {"B": 0.5}
    for w_fts, w_vec in [(1.4, 0.8), (0.8, 1.4), (1.0, 1.0)]:
        hits = pc._stage2_select_and_cut(fts_ranks, vec_ranks, vec_distances, w_fts=w_fts, w_vec=w_vec)
        assert hits[0].arxiv_id == "B", f"dense candidate should always lead at w_fts={w_fts}"


def test_rrf_weight_preserves_order_within_fts_only_bucket():
    """Within the FTS-only bucket every candidate shares the same (missing)
    vector-arm contribution, so any positive w_fts scales all of them by the
    same factor -- it can't reorder them, only degenerate (zero/negative)
    weights could, which QIL never produces. Weight still controls how many
    of them get admitted at all (the quota) -- just not their relative order
    once admitted."""
    fts_ranks = {"A": 1, "B": 5}
    for w_fts, w_vec in [(1.4, 0.8), (0.8, 1.4), (1.0, 1.0)]:
        hits = pc._stage2_select_and_cut(fts_ranks, {}, {}, w_fts=w_fts, w_vec=w_vec)
        assert [h.arxiv_id for h in hits] == ["A", "B"], f"failed at w_fts={w_fts}, w_vec={w_vec}"


# ─── Intent-scaled quota (user decision, 2026-08-15) ──────────────────────────
# QIL's rrf_weight_bm25/rrf_weight_faiss can't reorder within a bucket (proven
# above), so they now decide *how many* seats the FTS-only bucket gets instead.

def test_intent_scaled_quota_reproduces_base_at_neutral_weights():
    """1.0/1.0 (or any equal pair, e.g. 'survey' intent's 1.2/1.2) must
    reproduce base_quota exactly -- the default pipeline behavior is
    unchanged for 'general'/'survey' intent."""
    assert pc._intent_scaled_quota(50, 1.0, 1.0) == 50
    assert pc._intent_scaled_quota(50, 1.2, 1.2) == 50


def test_intent_scaled_quota_matches_real_qil_intent_weights():
    """The actual weight pairs query_intelligence.py assigns per intent
    (StructuredQuery.rrf_weight_bm25/.rrf_weight_faiss) -- if that table
    changes, this test should be revisited alongside it."""
    cases = {
        "foundational": (1.4, 0.8, 64),
        "specific":     (1.3, 1.0, 57),
        "survey":       (1.2, 1.2, 50),
        "general":      (1.0, 1.0, 50),
        "diversity":    (1.0, 1.2, 45),
        "novelty":      (0.8, 1.4, 36),
    }
    for intent, (w_fts, w_vec, expected) in cases.items():
        got = pc._intent_scaled_quota(50, w_fts, w_vec)
        assert got == expected, f"{intent}: expected {expected}, got {got}"
    # foundational (precise term matches) gets more room than novelty (topical breadth).
    assert cases["foundational"][2] > cases["novelty"][2]


def test_intent_scaled_quota_clamp_is_relative_to_base_quota():
    """The clamp is a *ratio* of base_quota, not an absolute row count --
    otherwise a caller-supplied small base_quota (as used throughout this
    file for readable test fixtures) would be silently overridden by an
    absolute floor sized for the production default."""
    assert pc._intent_scaled_quota(1, 1.0, 1.0) == 1
    assert pc._intent_scaled_quota(1, 1.4, 0.8) == 1  # round(2*1*0.636) = 1, still in [0.4, 2.0]
    # An extreme, currently-unreachable weight pair still respects the ratio bounds.
    # share < 1 strictly, so 2*base*share approaches but never reaches 2*base --
    # w_fts must be extreme (not just large) for rounding to actually hit the clamp.
    assert pc._intent_scaled_quota(50, 100.0, 1.0) == 99     # close to, but under, max_ratio * 50
    assert pc._intent_scaled_quota(50, 100_000.0, 1.0) == 100  # rounds up to the clamp
    assert pc._intent_scaled_quota(50, 1.0, 100.0) == 20      # clamped to min_ratio * 50


def test_quota_scaling_changes_the_final_cut_when_supply_is_tight():
    """End-to-end proof that intent now reaches the final ranking: same
    candidate pool, only w_fts/w_vec differ, and the set of FTS-only rows
    admitted changes because the quota did -- this is the mechanism that
    replaces the reordering plain RRF fusion used to do pre-redesign."""
    # 1 dense row, 5 FTS-only rows ranked 1..5, n2 tight enough that quota size
    # actually decides how many FTS-only rows fit.
    # 5 dense + 5 FTS-only candidates -- dense supply must exceed what either
    # scenario's quota-derived dense target needs, or dense scarcity (not the
    # quota) ends up deciding the split and the two scenarios look identical.
    fts_ranks = {f"FTS{i}": i for i in range(1, 6)}
    vec_ranks = {f"VEC{i}": i for i in range(1, 6)}
    vec_distances = {f"VEC{i}": 0.1 * i for i in range(1, 6)}

    def _fts_only_count(w_fts: float, w_vec: float) -> int:
        hits = pc._stage2_select_and_cut(
            fts_ranks, vec_ranks, vec_distances, n2=4, quota=2, w_fts=w_fts, w_vec=w_vec,
        )
        return sum(1 for h in hits if h.retrieval_source == "bm25_only")

    foundational_count = _fts_only_count(w_fts=1.4, w_vec=0.8)  # scaled quota = 3
    novelty_count = _fts_only_count(w_fts=0.8, w_vec=1.4)       # scaled quota = 1
    assert foundational_count == 3
    assert novelty_count == 1
    assert foundational_count > novelty_count, (
        "foundational (precise term matches) should reserve more FTS-only seats "
        "than novelty (topical breadth) at the same base quota"
    )


# ─── R6/R7: brief-sourced filters and the relax ladder ────────────────────────

class _FakeQuery:
    """Every builder method returns self; to_list() yields the canned rows.

    Records the WHERE clause on the owning table and returns nothing when that
    clause contains the table's `block_if` marker — how the relax ladder is tested.
    """

    def __init__(self, table, rows):
        self._table, self._rows = table, rows
        self._where = None

    def select(self, *a, **k):
        return self

    def limit(self, *a, **k):
        return self

    def where(self, clause=None, **k):
        self._where = clause
        return self

    def to_list(self):
        self._table.wheres.append(self._where)
        if self._table.block_if and self._where and self._table.block_if in self._where:
            return []
        return self._rows


class _FakeTable:
    def __init__(self, fts_rows, vec_rows, block_if=None):
        self._fts_rows, self._vec_rows = fts_rows, vec_rows
        self.block_if = block_if
        self.wheres = []

    def search(self, query, query_type=None, **k):
        return _FakeQuery(self, self._fts_rows if query_type == "fts" else self._vec_rows)


def test_lancedb_hybrid_stage1_is_id_only():
    """2.2/2.4: no Paper objects, no pool intersection -- just rank/distance
    dicts. vector column is never requested (2.6); _distance is read off each
    vector-arm row directly (Phase 0 confirmed LanceDB returns it even when
    not selected, on this version)."""
    import numpy as np
    table = _FakeTable(
        fts_rows=[{"arxiv_id": "A"}],
        vec_rows=[{"arxiv_id": "B", "_distance": 0.25}],
    )
    fts_ranks, vec_ranks, vec_distances = pc._lancedb_hybrid_stage1(
        table, "query", np.zeros(768), search_k=10,
    )
    assert fts_ranks == {"A": 1}
    assert vec_ranks == {"B": 1}
    assert vec_distances == {"B": 0.25}


def test_brief_filters_reach_stage1_then_relax_when_candidates_starve():
    """Entity filter is tried first, then dropped so the search still returns."""

    table = _FakeTable(
        fts_rows=[{"arxiv_id": str(i)} for i in range(60)],
        vec_rows=[],
        block_if="authors LIKE",  # the author filter matches nothing in this corpus
    )

    class _SQ:
        is_research_query = True
        source = "rules"
        intent = "specific"
        quality_modifier = "any"
        bm25_keywords = ["test"]
        bm25_query_string = "test"
        semantic_query = "test query"
        rrf_weight_bm25 = 1.0
        rrf_weight_faiss = 1.0
        hard_filters = HardFilters(authors=["Hinton"], year_from=2020)

    with patch.object(pc, "analyse_query", lambda **kw: _SQ()), \
         patch.object(pc, "get_lancedb_table", return_value=table), \
         patch.object(pc, "get_specter2_model", return_value=(None, None)), \
         patch.object(pc, "cross_encoder_rerank", side_effect=lambda ps, q, n3: ps), \
         patch.object(pc, "extract_abstract_highlights", side_effect=lambda ps, q: ps), \
         patch.object(pc, "hydrate_papers", side_effect=lambda hits: [make_paper(h.arxiv_id) for h in hits]):
        result = pc.select_embedding_candidates("brief", _START, _END, emit=lambda *a: None)

    tried = [w for w in table.wheres if w]
    assert any("authors LIKE '%Hinton%'" in w for w in tried), "author filter never applied"
    assert any("year >= 2020" in w for w in tried), "brief date window never applied"
    # ...and the ladder relaxed the entity filter while keeping the year bound.
    assert any("authors LIKE" not in w and "year >= 2020" in w for w in tried), \
        "entity filter was never relaxed"
    # every attempt keeps the UI date window -- never dropped.
    assert all(_START.isoformat() in w for w in tried), "UI date window was dropped"
    assert len(result) > 0, "relax ladder should have recovered a non-empty result"


def test_not_terms_are_never_relaxed():
    """QIL's brief-extracted exclusions and the UI's exclude box both apply to
    the hits, also after the relax ladder has dropped other filters (2.5) --
    an explicit exclusion is a hard user request, not a starvation-relaxable filter."""

    seen = []
    table = _FakeTable(
        fts_rows=[{"arxiv_id": str(i)} for i in range(60)],
        vec_rows=[],
        block_if="authors LIKE",
    )

    class _SQ:
        is_research_query = True
        source = "rules"
        intent = "specific"
        quality_modifier = "any"
        bm25_keywords = ["test"]
        bm25_query_string = "test"
        semantic_query = "test query"
        rrf_weight_bm25 = 1.0
        rrf_weight_faiss = 1.0
        hard_filters = HardFilters(authors=["Hinton"], not_terms=["survey"])

    with patch.object(pc, "analyse_query", lambda **kw: _SQ()), \
         patch.object(pc, "get_lancedb_table", return_value=table), \
         patch.object(pc, "get_specter2_model", return_value=(None, None)), \
         patch.object(pc, "cross_encoder_rerank", side_effect=lambda ps, q, n3: ps), \
         patch.object(pc, "extract_abstract_highlights", side_effect=lambda ps, q: ps), \
         patch.object(pc, "_allowed_ids", side_effect=lambda t, where, *a: seen.append(where) or {"3", "7"}), \
         patch.object(pc, "hydrate_papers", side_effect=lambda hits: [make_paper(h.arxiv_id) for h in hits]):
        result = pc.select_embedding_candidates("brief", _START, _END, not_text="also-excluded", emit=lambda *a: None)

    assert any("authors LIKE" not in w for w in table.wheres if w), "the ladder never relaxed"
    (where,) = seen
    assert "survey" in where, "QIL not_terms dropped"
    assert "also[ -]+excluded" in where, "UI exclude box dropped"
    assert {p.arxiv_id for p in result} == {"3", "7"}
