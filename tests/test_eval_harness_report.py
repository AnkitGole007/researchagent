import json

from eval_harness import report


def test_persist_sweep_results(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "_RESULTS_DIR", tmp_path / "results")

    sweep = [{"config_label": "default", "config": {"weight_fame": 0.3}, "summary": {"mean": 0.6, "min": 0.2, "n_queries": 5}}]
    path = report.persist_sweep_results(sweep, label="sweep")

    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8"))["results"] == sweep
