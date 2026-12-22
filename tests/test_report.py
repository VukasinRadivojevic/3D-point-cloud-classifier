import json

import pytest

from pcc.report import markdown_table, split_run_name, summarize


def test_run_names():
    assert split_run_name("local_net_k8_modelnet10_seed2") == ("local_net_k8", "modelnet10")
    assert split_run_name("forest_modelnet40") == ("forest", "modelnet40")
    with pytest.raises(ValueError):
        split_run_name("nepoznato")


def test_summary_aggregates_seeds(tmp_path):
    for seed, accuracy in enumerate((0.9, 0.92)):
        content = {"accuracy": accuracy, "mean_class_accuracy": 0.8, "macro_f1": 0.7, "parameters": 1234567}
        (tmp_path / f"local_net_modelnet10_seed{seed}.json").write_text(json.dumps(content))
    (tmp_path / "local_net_modelnet40_seed0.json").write_text("{}")
    rows = summarize(tmp_path, "modelnet10")
    assert len(rows) == 1 and rows[0]["seeds"] == 2
    assert rows[0]["accuracy_mean"] == pytest.approx(0.91)
    assert "| Sopstvena mreža | 2 | 1.234.567 | 91,0 ± 1,4 | 80,0 ± 0,0 |" in markdown_table(rows)
