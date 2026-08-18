import pytest

from eval_harness import metrics


# ---- ndcg_at_k ----

def test_ndcg_perfect_order_is_one():
    relevance = {"a": 10, "b": 8, "c": 2}
    assert metrics.ndcg_at_k(["a", "b", "c"], relevance) == 1.0


def test_ndcg_reversed_order_is_less_than_one():
    relevance = {"a": 10, "b": 8, "c": 2}
    score = metrics.ndcg_at_k(["c", "b", "a"], relevance)
    assert 0.0 < score < 1.0


def test_ndcg_empty_relevance_is_zero():
    assert metrics.ndcg_at_k(["a", "b"], {}) == 0.0
    assert metrics.ndcg_at_k(["a", "b"], {"a": 0, "b": 0}) == 0.0


def test_ndcg_absent_paper_counts_as_zero_relevance():
    # "z" appears in the ranking but was never judged -- must not crash, treated as 0
    relevance = {"a": 10}
    score = metrics.ndcg_at_k(["z", "a"], relevance)
    assert 0.0 < score < 1.0


# ---- recall_at_k ----

def test_recall_at_k_basic():
    relevance = {"a": 8, "b": 7, "c": 2}
    # threshold 6 -> relevant = {a, b}; ranked has both in top 3
    assert metrics.recall_at_k(["a", "x", "b"], relevance, threshold=6.0, k=150) == 1.0


def test_recall_at_k_partial():
    relevance = {"a": 8, "b": 7}
    assert metrics.recall_at_k(["x", "y", "a"], relevance, threshold=6.0, k=150) == 0.5


def test_recall_at_k_none_when_nothing_relevant():
    relevance = {"a": 2, "b": 1}
    assert metrics.recall_at_k(["a", "b"], relevance, threshold=6.0) is None


def test_recall_at_k_respects_k_cutoff():
    relevance = {"a": 8}
    assert metrics.recall_at_k(["x", "y", "a"], relevance, threshold=6.0, k=2) == 0.0


# ---- kendalls_tau ----

def test_kendalls_tau_identical_order_is_one():
    assert metrics.kendalls_tau(["a", "b", "c"], ["a", "b", "c"]) == 1.0


def test_kendalls_tau_reversed_order_is_minus_one():
    assert metrics.kendalls_tau(["a", "b", "c"], ["c", "b", "a"]) == -1.0


def test_kendalls_tau_partial_agreement():
    # a,b,c,d vs a,c,b,d: only the b/c pair is swapped -> 5 concordant, 1 discordant
    tau = metrics.kendalls_tau(["a", "b", "c", "d"], ["a", "c", "b", "d"])
    assert tau == (5 - 1) / 6


def test_kendalls_tau_uses_only_shared_items():
    # "z" only in order_a, "y" only in order_b -- must be ignored, not crash
    tau = metrics.kendalls_tau(["a", "b", "z"], ["a", "b", "y"])
    assert tau == 1.0


def test_kendalls_tau_none_with_fewer_than_two_shared_items():
    assert metrics.kendalls_tau(["a"], ["a"]) is None
    assert metrics.kendalls_tau(["a", "x"], ["a", "y"]) is None
    assert metrics.kendalls_tau([], []) is None


# ---- sweep_summary ----

def test_sweep_summary_mean_and_min():
    result = metrics.sweep_summary({"q1": 0.8, "q2": 0.2, "q3": 0.6})
    assert result["mean"] == pytest.approx((0.8 + 0.2 + 0.6) / 3)
    assert result["min"] == 0.2
    assert result["n_queries"] == 3


def test_sweep_summary_ignores_none_values():
    result = metrics.sweep_summary({"q1": 0.9, "q2": None})
    assert result["n_queries"] == 1
    assert result["mean"] == 0.9


def test_sweep_summary_all_none_returns_none_mean():
    result = metrics.sweep_summary({"q1": None, "q2": None})
    assert result == {"mean": None, "min": None, "n_queries": 0}
