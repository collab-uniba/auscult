"""The command line of M8 (`main`), which the launch never used: it ran M8 through `evaluate_run`
(orchestration/run_mechanisms.py, `_run_m8`). In version 1.1.0 `main` named its local dict like the function that
builds it, so it stopped with UnboundLocalError before reading any run."""

import json

from ros2_anomaly.detectors.name_free.mechanisms import M8_guaranteed_ensemble as M8


def _dataset(root):
    ds = root / "dataset"
    (ds / "P0" / "run_a").mkdir(parents=True)
    (ds / "P0" / "run_a" / "meta.json").write_text("{}")
    (ds / "P0" / "run_b").mkdir(parents=True)
    (ds / "P0" / "run_b" / "meta.json").write_text("{}")
    (ds / "manifest.json").write_text(json.dumps({"runs": {"run_a": {"target_name": "/node_a"},
                                                           "run_b": {"target_name": "/node_b"}}}))
    return ds


def test_main_passes_the_target_of_every_run(tmp_path, monkeypatch):
    seen = {}

    def fake_evaluate_run(dataset, protocol, run_id, *, target_name, **kw):
        seen[run_id] = target_name
        return {"run_id": run_id, "outcome": "FAILED_ARITHMETIC", "c1_passes": 0}

    monkeypatch.setattr(M8, "evaluate_run", fake_evaluate_run)
    out = tmp_path / "out.csv"
    rc = M8.main(["--dataset", str(_dataset(tmp_path)), "--with-sealed", "--output", str(out)])
    assert rc == 0
    assert seen == {"run_a": "/node_a", "run_b": "/node_b"}
    assert out.read_text().splitlines()[0].startswith("run_id")


def test_main_only_target_filters_on_the_manifest(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(M8, "evaluate_run",
                        lambda dataset, protocol, run_id, *, target_name, **kw:
                        seen.append((run_id, target_name)) or {"run_id": run_id, "outcome": "FAILED_ARITHMETIC",
                                                               "c1_passes": 0})
    rc = M8.main(["--dataset", str(_dataset(tmp_path)), "--with-sealed", "--only-target", "/node_b"])
    assert rc == 0
    assert seen == [("run_b", "/node_b")]
