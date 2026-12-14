"""One Step cell of the launch runs to the end on a small synthetic dataset, with the arguments that the worker passes
(judged folds, training folds, judged runs, the meter placeholder): run_step reads the folds, the manifest, the meta and
the sessions, and writes its outcome, its tables and the meter scores."""
import json

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.evaluation import attribution  # noqa: F401  (reads the configured perimeter at import, before the test one)
from ros2_anomaly.orchestration import run_step
from ros2_anomaly.orchestration.launch import perimeter as P

NODES = ("/node_a", "/node_b", "/node_c")
METRICS = ("cpu_pct_mean", "rss_mb_mean", "cb_count")


def _session(folder, n, seed, step_at=None):
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(n):
        for k, node in enumerate(NODES):
            row = {"window_id": w, "node_name": node}
            for j, m in enumerate(METRICS):
                v = 10.0 + 3 * k + j + rng.normal(0, 0.2)
                if step_at is not None and w >= step_at and node == "/node_a" and m == "cpu_pct_mean":
                    v += 40.0
                row[m] = v
            rows.append(row)
    pd.DataFrame(rows).to_csv(folder / "aggregated_000.csv", index=False)


def _dataset(root, blocks=(901, 904)):
    runs, folds, sessions = {}, {}, {}
    for b in blocks:
        rid = f"2026-01-01_block{b}__01_cpu_step_stack_node"
        runs[rid] = {"anomaly_type": "cpu_step", "target_name": "/node_a", "first_window_id": 0,
                     "n_pre_windows": 40, "machine": P.LAUNCH_DATASETS[0], "test_session": f"{rid}__test",
                     "pre_session": f"{rid}__pre"}
        sessions[f"{rid}__pre"] = {"windows": 40, "machine": P.LAUNCH_DATASETS[0]}
        sessions[f"{rid}__test"] = {"windows": 60, "machine": P.LAUNCH_DATASETS[0]}
        folds.setdefault(f"boot_{b}", []).append(rid)
        _session(root / "sessions" / f"{rid}__pre", 40, seed=b)
        _session(root / "sessions" / f"{rid}__test", 60, seed=b + 1, step_at=30)
        (root / "P0" / rid).mkdir(parents=True)
        (root / "P0" / rid / "meta.json").write_text(json.dumps({
            "baseline_session": f"sessions/{rid}__pre", "input_session": f"sessions/{rid}__test",
            "node_name": "/node_a", "anomaly": {"time_range_seconds": "300-600"}}))
    fold_of_run = {rid: boot for boot, rids in folds.items() for rid in rids}
    (root / "manifest.json").write_text(json.dumps({"runs": runs, "sessions": sessions, "fold_of_run": fold_of_run,
                                                    "boot_instants": {r: 1.8e9 + 1e5 * int(r[16:19]) for r in runs}}))
    (root / "folds.json").write_text(json.dumps(folds))
    return root


def _perimeter() -> dict:
    dev = [{"block": b, "boot": f"boot_{b}", "stratum": "step"} for b in (901, 904)]
    empty = {"sealed": [{"group": "test_mode", "state": "fixed", "blocks": [{"block": 990, "boot": "boot_990"}]}],
             "division_test": [], "reserved": [], "pilot": [], "outside_launch": [], "never_in_paper": []}
    return {"schema": P.SCHEMA, "machines": {P.LAUNCH_DATASETS[0]: dict(empty, development=dev)}, "removed_runs": {}}


@pytest.fixture
def world(tmp_path, monkeypatch):
    per = tmp_path / "perimeter.json"
    per.write_text(json.dumps(_perimeter()))
    monkeypatch.setenv(P.ENV_TEST_MODE, "1")
    monkeypatch.setenv(P.ENV_PERIMETER, str(per))
    monkeypatch.setenv(P.ENV_REGISTRY, str(tmp_path / "registry.json"))
    P._CACHE.clear()
    P._PROCESS_FINGERPRINT.clear()
    root = tmp_path / "launch_root"
    for name in P.LAUNCH_DATASETS:
        _dataset(root / name)
    P.create_registry(root=root)
    yield root
    P._CACHE.clear()
    P._PROCESS_FINGERPRINT.clear()


@pytest.mark.parametrize("hyper", ([], ['__meter="v2"']))
def test_a_step_cell_runs_to_the_end(world, tmp_path, hyper):
    ds = world / P.LAUNCH_DATASETS[0]
    out = tmp_path / "out"
    argv = ["--dataset", str(ds), "--protocol", "P0", "--model", "median_mad_band", "--out", str(out),
            "--judged-folds", "boot_904", "--training-folds", "boot_901", "--judged-runs", "1"]
    rc = run_step.main(argv + (["--hyper", *hyper] if hyper else []))
    outcome = json.loads(next(out.glob("*outcome*.json")).read_text())
    assert rc in (0, None), outcome
    assert outcome["state"] == "ok", outcome
    assert len(pd.read_csv(out / "step_per_run.csv")) == 1
    if hyper:
        assert list(out.glob("meter_scores*.npz")), sorted(p.name for p in out.iterdir())
