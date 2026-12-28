import pytest
import re
from datetime import datetime, timedelta

from backend import pipeline_core as pc


@pytest.fixture(autouse=True)
def _old_table(monkeypatch):
    """These tests use the old papers table's columns."""
    monkeypatch.setenv("PAPERS_TABLE", "papers")


def test_author_count_bucket_boundaries():
    assert pc.author_count_bucket(0) == "1"   # defensive fallback, shouldn't happen for a real paper
    assert pc.author_count_bucket(1) == "1"
    assert pc.author_count_bucket(2) == "2-3"
    assert pc.author_count_bucket(3) == "2-3"
    assert pc.author_count_bucket(4) == "4-6"
    assert pc.author_count_bucket(6) == "4-6"
    assert pc.author_count_bucket(7) == "7-15"
    assert pc.author_count_bucket(15) == "7-15"
    assert pc.author_count_bucket(16) == "16-50"
    assert pc.author_count_bucket(50) == "16-50"
    assert pc.author_count_bucket(51) == "50+"
    assert pc.author_count_bucket(3000) == "50+"


def test_age_bucket_label_boundaries():
    assert pc.age_bucket_label(0) == "0-2"
    assert pc.age_bucket_label(13) == "0-2"     # 1.86 weeks
    assert pc.age_bucket_label(14) == "2-4"     # exactly 2 weeks
    assert pc.age_bucket_label(27) == "2-4"
    assert pc.age_bucket_label(28) == "4-8"
    assert pc.age_bucket_label(91) == "13-26"   # 13 weeks
    assert pc.age_bucket_label(728) == "78-104"  # 104 weeks exactly (2 years, retention cutoff)
    assert pc.age_bucket_label(10000) == "78-104"  # beyond the ceiling -- clamps, doesn't crash or overflow


def test_classify_field_group_is_cs_today():
    assert pc.classify_field_group('["Computer Science", "cs.LG"]') == "cs"
    assert pc.classify_field_group(None) == "cs"


def test_midrank_percentile_matches_design_doc_example():
    # design doc 2.8: an uncited paper in an 85%-zero cohort lands at midrank ~42.5.
    n = 1000
    histogram = [[0, 850], [1, 100], [2, 50]]
    assert pc._midrank_percentile(0, histogram, n) == 42.5

    # A tied non-zero value also gets midrank, not end-of-block rank.
    # count_less(1) = 850, count_equal(1) = 100 -> (850 + 50) / 1000 * 100 = 90.0
    assert pc._midrank_percentile(1, histogram, n) == 90.0


def test_midrank_percentile_empty_cohort_returns_neutral():
    assert pc._midrank_percentile(5, [], 0) == 50.0


def test_cohort_frac_zero():
    assert pc._cohort_frac_zero([[0, 850], [1, 150]], 1000) == 0.85
    assert pc._cohort_frac_zero([[1, 100]], 100) == 0.0  # no zero entry at all
    assert pc._cohort_frac_zero([], 0) == 1.0


def test_lookup_cohort_backoff_to_field_then_global(monkeypatch):
    stats = {
        "fame:cs|50+": {"n": 5, "histogram": [[100, 5]]},          # too small, must back off
        "fame:cs|any": {"n": 50, "histogram": [[100, 50]]},        # still under MIN_COHORT_SIZE=300
        "fame:global|any": {"n": 400, "histogram": [[100, 400]]},  # first cohort that clears the floor
    }
    monkeypatch.setattr(pc, "load_cohort_stats", lambda: stats)

    cohort = pc._lookup_cohort("fame", "cs", "50+")
    assert cohort is stats["fame:global|any"]


def test_lookup_cohort_uses_specific_bucket_when_large_enough(monkeypatch):
    stats = {
        "fame:cs|4-6": {"n": 500, "histogram": [[1, 500]]},
        "fame:cs|any": {"n": 5000, "histogram": [[1, 5000]]},
        "fame:global|any": {"n": 5000, "histogram": [[1, 5000]]},
    }
    monkeypatch.setattr(pc, "load_cohort_stats", lambda: stats)

    cohort = pc._lookup_cohort("fame", "cs", "4-6")
    assert cohort is stats["fame:cs|4-6"]


def test_lookup_cohort_falls_back_to_biggest_when_nothing_clears_floor(monkeypatch):
    stats = {
        "fame:cs|1": {"n": 2, "histogram": [[1, 2]]},
        "fame:cs|any": {"n": 10, "histogram": [[1, 10]]},
        "fame:global|any": {"n": 20, "histogram": [[1, 20]]},
    }
    monkeypatch.setattr(pc, "load_cohort_stats", lambda: stats)

    cohort = pc._lookup_cohort("fame", "cs", "1")
    assert cohort is stats["fame:global|any"]  # biggest available, even though under MIN_COHORT_SIZE


def test_lookup_cohort_returns_none_when_no_stats_at_all(monkeypatch):
    monkeypatch.setattr(pc, "load_cohort_stats", lambda: {})
    assert pc._lookup_cohort("fame", "cs", "4-6") is None


def _paper(max_author_citations=0, citation_count=0, author_count=3, fields_of_study=None):
    return pc.Paper(
        arxiv_id="x", title="T", authors=["A"], abstract="a",
        submitted_date=None, pdf_url="u", arxiv_url="u",
        max_author_citations=max_author_citations, citation_count=citation_count,
        author_count=author_count, fields_of_study=fields_of_study or ["Computer Science"],
    )


_DEFAULT_WEIGHTS = {"weight_fame": 0.30, "weight_paper": 0.45, "weight_utility": 0.25}


def _stats_with(fame_hist=None, fame_n=1000, paper_hist=None, paper_n=1000):
    return {
        "fame:cs|2-3": {"n": fame_n, "histogram": fame_hist or [[100, fame_n]]},
        "fame:cs|any": {"n": fame_n, "histogram": fame_hist or [[100, fame_n]]},
        "fame:global|any": {"n": fame_n, "histogram": fame_hist or [[100, fame_n]]},
        "paper:cs|0-2": {"n": paper_n, "histogram": paper_hist or [[0, paper_n]]},
        "paper:cs|any": {"n": paper_n, "histogram": paper_hist or [[0, paper_n]]},
        "paper:global|any": {"n": paper_n, "histogram": paper_hist or [[0, paper_n]]},
    }


def test_compute_impact_young_paper_with_signal_blends_all_three(monkeypatch):
    stats = _stats_with(
        fame_hist=[[0, 500], [500, 500]],   # 50% zero, 50% at 500
        paper_hist=[[0, 500], [5, 500]],    # 50% zero -- under the 0.97 gate, paper signal present
    )
    monkeypatch.setattr(pc, "load_cohort_stats", lambda: stats)

    p = _paper(max_author_citations=500, citation_count=5, author_count=3)
    score, h_fame, paper_used = pc.compute_impact(p, age_days=0, h_utility=80.0, weights=_DEFAULT_WEIGHTS)

    assert paper_used is True
    assert h_fame is not None
    assert score is not None
    # midrank(500 in [[0,500],[500,500]], n=1000) = (500 + 250)/1000*100 = 75.0
    assert h_fame == 75.0


def test_compute_impact_gated_paper_signal_falls_back_to_fame_and_utility(monkeypatch):
    stats = _stats_with(
        fame_hist=[[0, 500], [500, 500]],
        paper_hist=[[0, 980], [5, 20]],  # 98% zero -- clears the 0.97 gate, paper signal excluded
    )
    monkeypatch.setattr(pc, "load_cohort_stats", lambda: stats)

    p = _paper(max_author_citations=500, citation_count=0, author_count=3)
    score, h_fame, paper_used = pc.compute_impact(p, age_days=0, h_utility=80.0, weights=_DEFAULT_WEIGHTS)

    assert paper_used is False
    assert h_fame == 75.0
    assert score is not None
    # Only fame (0.30, 75.0) and utility (0.25, 80.0) present, renormalized.
    expected = (0.30 * 75.0 + 0.25 * 80.0) / (0.30 + 0.25)
    assert abs(score - expected) < 1e-9


def test_compute_impact_old_paper_with_gated_cohort_returns_none(monkeypatch):
    stats = _stats_with(paper_hist=[[0, 980], [5, 20]])  # gated
    monkeypatch.setattr(pc, "load_cohort_stats", lambda: stats)

    p = _paper(max_author_citations=500, citation_count=0, author_count=3)
    # age_days >= FAME_DECAY_DAYS (60) -- fame weight fully decayed to 0
    score, h_fame, paper_used = pc.compute_impact(p, age_days=90, h_utility=80.0, weights=_DEFAULT_WEIGHTS)

    assert score is None
    assert h_fame is None
    assert paper_used is False


def test_compute_impact_no_cohort_stats_at_all_returns_none(monkeypatch):
    monkeypatch.setattr(pc, "load_cohort_stats", lambda: {})
    p = _paper(max_author_citations=500, citation_count=5, author_count=3)
    score, h_fame, paper_used = pc.compute_impact(p, age_days=0, h_utility=80.0, weights=_DEFAULT_WEIGHTS)
    assert score is None
    assert h_fame is None
    assert paper_used is False


def test_fame_bullet_distinguishes_unavailable_from_genuinely_uncited():
    assert "not yet available" in pc._fame_bullet(None, 0, "")
    assert "not yet available" not in pc._fame_bullet(None, 0, "2026-08-01")
    assert "Top-decile" in pc._fame_bullet(95.0, 500, "2026-08-01")
    assert "Established" in pc._fame_bullet(75.0, 500, "2026-08-01")
    assert "Momentum" in pc._fame_bullet(50.0, 500, "2026-08-01")
    assert "Emerging" in pc._fame_bullet(10.0, 500, "2026-08-01")


# ---- _percentile_value ----

def test_percentile_value_basic():
    # 1000 total: 500 at 0, 300 at 1, 200 at 2 -- p50 lands in the 0-block,
    # p90 needs the 2-block (500+300=800 < 900).
    hist = [[0, 500], [1, 300], [2, 200]]
    assert pc._percentile_value(hist, 1000, 50.0) == 0
    assert pc._percentile_value(hist, 1000, 80.0) == 1
    assert pc._percentile_value(hist, 1000, 90.0) == 2


def test_percentile_value_meaningful_on_zero_skewed_data():
    # Mirrors the real live measurement (2026-08-16): heavily zero-skewed but
    # with a real long tail -- p90 must land meaningfully above p50, which
    # must land meaningfully above 0. This is the property that matters (a
    # non-degenerate threshold), not the exact bucket for a fabricated fixture.
    hist = [[0, 70665], [1, 7227], [2, 4889], [94, 150000], [2143, 150000], [16361, 6984]]
    n = sum(c for _, c in hist)
    p50 = pc._percentile_value(hist, n, 50.0)
    p90 = pc._percentile_value(hist, n, 90.0)
    assert p50 > 0
    assert p90 > p50


def test_percentile_value_empty_or_zero_n_returns_zero():
    assert pc._percentile_value([], 0, 90.0) == 0
    assert pc._percentile_value([[5, 10]], 0, 90.0) == 0


def test_percentile_value_target_beyond_last_bucket_clamps():
    hist = [[0, 10], [1, 5]]
    assert pc._percentile_value(hist, 15, 100.0) == 1


# ---- resolve_quality_lancedb_filter ----

def test_resolve_quality_filter_recent_and_emerging_are_static():
    assert pc.resolve_quality_lancedb_filter("recent") == "year >= 2023"
    assert pc.resolve_quality_lancedb_filter("emerging") == "year >= 2023 AND citation_count < 20"


def test_resolve_quality_filter_unknown_modifier_returns_none():
    assert pc.resolve_quality_lancedb_filter("any") is None
    assert pc.resolve_quality_lancedb_filter("nonsense") is None


def test_resolve_quality_filter_influential_uses_fame_percentile(monkeypatch):
    stats = {"fame:global|any": {"n": 1000, "histogram": [[0, 500], [94, 400], [2143, 100]]}}
    monkeypatch.setattr(pc, "load_cohort_stats", lambda: stats)

    result = pc.resolve_quality_lancedb_filter("influential")

    # p90 target: 900th rank -> 500+400=900 lands exactly on the 94-bucket
    assert result == "max_author_citations >= 94"


def test_resolve_quality_filter_influential_degrades_to_none_without_cohort_stats(monkeypatch):
    monkeypatch.setattr(pc, "load_cohort_stats", lambda: {})
    assert pc.resolve_quality_lancedb_filter("influential") is None


# ---- _classic_date_cutoff (binary search over the corpus's real age distribution) ----

class _FakeDateTable:
    """Simulates count_rows(filter="submitted_date <= 'YYYY-MM-DD' AND ...")
    against a known, fixed list of dates -- real behavior (a monotonic count
    curve), not a real LanceDB connection."""
    def __init__(self, dates):
        self._dates = sorted(dates)

    def count_rows(self, filter=None):
        if filter is None:
            return len(self._dates)
        m = re.search(r"submitted_date <= '([\d-]+)'", filter)
        cutoff = m.group(1)
        return sum(1 for d in self._dates if d <= cutoff)


def test_classic_date_cutoff_finds_the_real_oldest_decile(monkeypatch):
    # Corpus's real content only spans the last 400 days (mirrors the live
    # finding: nowhere near the nominal 2-year window) -- 1000 rows, one every
    # ~0.4 days, so the oldest 10% (100 rows) ends right around day 360-back.
    today = datetime.now()
    dates = [(today - timedelta(days=400 - i * 0.4)).strftime("%Y-%m-%d") for i in range(1000)]
    fake_table = _FakeDateTable(dates)
    monkeypatch.setattr(pc, "get_lancedb_table", lambda: fake_table)

    cutoff = pc._classic_date_cutoff(target_percentile=10.0)

    assert cutoff is not None
    count_at_cutoff = fake_table.count_rows(filter=f"submitted_date <= '{cutoff}' AND submitted_date != ''")
    # Binary search must land close to the true 10th-percentile rank (100/1000),
    # not drift off to the nominal-window-based answer the earlier fix gave.
    assert 90 <= count_at_cutoff <= 110


def test_classic_date_cutoff_none_when_table_or_corpus_empty(monkeypatch):
    monkeypatch.setattr(pc, "get_lancedb_table", lambda: None)
    assert pc._classic_date_cutoff() is None

    monkeypatch.setattr(pc, "get_lancedb_table", lambda: _FakeDateTable([]))
    assert pc._classic_date_cutoff() is None


def test_resolve_quality_filter_classic_uses_real_corpus_percentile(monkeypatch):
    pc._cached_classic_date_cutoff.cache_clear()  # lru_cache persists across tests -- must not leak a prior test's fake
    monkeypatch.setattr(pc, "_classic_date_cutoff", lambda target_percentile=pc.CLASSIC_AGE_PERCENTILE: "2025-06-24")

    result = pc.resolve_quality_lancedb_filter("classic")

    assert result == "submitted_date <= '2025-06-24'"
    pc._cached_classic_date_cutoff.cache_clear()  # don't leak this test's fake into whatever runs next
