from eval_harness import report


def test_persist_and_load_sweep_results_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "_RESULTS_DIR", tmp_path / "results")

    sweep = [{"config_label": "default", "config": {"weight_fame": 0.3}, "summary": {"mean": 0.6, "min": 0.2, "n_queries": 5}}]
    path = report.persist_sweep_results(sweep, label="sweep")

    assert path.exists()
    loaded = report.load_past_results()
    assert len(loaded) == 1
    assert loaded[0]["results"] == sweep


def test_load_past_results_empty_when_no_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "_RESULTS_DIR", tmp_path / "nonexistent")
    assert report.load_past_results() == []


def test_load_past_results_orders_oldest_first(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "_RESULTS_DIR", tmp_path / "results")
    report.persist_sweep_results([{"config_label": "a", "config": {}, "summary": {"mean": 0.1, "min": 0.1, "n_queries": 1}}], label="first")
    report.persist_sweep_results([{"config_label": "b", "config": {}, "summary": {"mean": 0.2, "min": 0.2, "n_queries": 1}}], label="second")

    loaded = report.load_past_results()
    assert len(loaded) == 2
    assert loaded[0]["results"][0]["config_label"] == "a"
    assert loaded[1]["results"][0]["config_label"] == "b"
