"""
End-to-end synthetic test (L2 test_harness style): a baseline with TWO
regimes (idle / nav), a test session with a LEGITIMATE regime change that
must NOT alert (the L3 value case: idle->nav is not an anomaly) and a real
anomaly inside the nav regime that must alert.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.detectors.slow_drift.adaptation.cli import evaluate_all, evaluate_run, main

NODES = ("/nodeA", "/nodeB", "/nodeC")
ANOMALY_WINDOWS = set(range(45, 51))  # 450-509 s at 10 s windows
IDLE, NAV = 0, 1

# Deterministic kwargs shared by every evaluate call of this module.
# n_components fixed at 2: with 40 windows x 15 features per regime the
# default variance-target PCA overfits the training noise and inflates
# every test SPE; a small fixed subspace keeps the residual space stable.
EVAL_KW = dict(
    model_name="pca_whole_window",
    model_kwargs={"n_components": 2},
    k=2,
    threshold_mode="pot",
    nll_slack=2.0,
    pool_min_windows=20,
)


def _write_session(session_dir, regime_of_window, anomaly_windows=(), seed=0):
    """Collector-wide CSV: idle/nav differ on cpu, pub and ctx-switch load;
    the anomaly hits /nodeB's cb_mean_us, which is NOT a regime feature."""
    rng = np.random.default_rng(seed)
    rows = []
    for w, reg in enumerate(regime_of_window):
        for i, node in enumerate(NODES):
            cpu = (5.0 if reg == IDLE else 30.0) + i + rng.normal(0.0, 0.5)
            rss = 100.0 + 10.0 * i + rng.normal(0.0, 1.0)
            pub = (10.0 if reg == IDLE else 100.0) + rng.normal(0.0, 1.0)
            vol = (5.0 if reg == IDLE else 50.0) + rng.normal(0.0, 0.5)
            cb = 50.0 + rng.normal(0.0, 2.0)
            if node == "/nodeB" and w in anomaly_windows:
                cb = 5000.0  # callback latency explosion
            rows.append({
                "window_start": f"t{w}", "window_end": f"t{w + 1}",
                "window_id": w, "node_name": node, "pid": 1000 + i,
                "cpu_pct_mean": cpu, "rss_mb_mean": rss, "pub_count": pub,
                "vol_ctx_per_s": vol, "cb_mean_us": cb,
                "global_cpu_pct": 6.5,  # filtered out by the allowlist
            })
    session_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(session_dir / "aggregated_000.csv", index=False)


@pytest.fixture
def fake_repo(tmp_path):
    # Baseline: 40 idle + 40 nav windows. Test: 30 idle then 30 nav
    # (legitimate change at window 30) with the anomaly inside nav.
    _write_session(tmp_path / "traces" / "base", [IDLE] * 40 + [NAV] * 40, seed=0)
    _write_session(
        tmp_path / "traces" / "test", [IDLE] * 30 + [NAV] * 30,
        anomaly_windows=ANOMALY_WINDOWS, seed=1,
    )
    run_dir = tmp_path / "runs" / "l3_run1"
    run_dir.mkdir(parents=True)
    (run_dir / "meta.json").write_text(json.dumps({
        "id": "l3_run1",
        "input_session": "traces/test",
        "baseline_session": "traces/base",
        "window_size_s": 10.0,
        "anomaly": {"time_range_seconds": "450-509"},
    }))
    # L1 gating for the test session: everything clean.
    pd.DataFrame({
        "window_id": [0, 1],
        "series_key": ["/nodeA::cpu_pct_mean"] * 2,
        "node_name": ["/nodeA"] * 2,
        "metric": ["cpu_pct_mean"] * 2,
        "value": [5.0, 5.1],
        "is_clean": [1, 1],
        "violations_count": [0, 0],
    }).to_csv(run_dir / "gating.csv", index=False)
    return tmp_path


def test_regime_change_is_not_an_anomaly_but_the_anomaly_is(fake_repo):
    result = evaluate_run(
        fake_repo / "runs" / "l3_run1", repo_root=fake_repo, **EVAL_KW
    )
    # Two regimes found and two pool members fitted.
    assert result["k"] == 2
    assert result["n_pool_members"] == 2
    assert result["n_merged_regimes"] == 0

    # The legitimate idle->nav change produced exactly one REGIME_CHANGE
    # decision (inside the hysteresis window after 30) and ZERO false alerts.
    decisions = result["decisions"]
    changes = decisions[decisions["decision"] == "REGIME_CHANGE"]
    assert len(changes) == 1
    assert 30 <= int(changes["window_id"].iloc[0]) <= 35
    assert result["fpr"] == 0.0

    # The real anomaly is detected: perfect PA-F1, alerts only inside GT.
    assert result["pa_f1"] == 1.0
    assert result["n_detected_segments"] == 1
    alert_windows = set(result["window_ids"][result["y_pred"] == 1])
    assert alert_windows and alert_windows <= ANOMALY_WINDOWS
    anomaly_decisions = decisions[decisions["decision"] == "ANOMALY"]
    assert set(anomaly_decisions["window_id"]) == alert_windows

    # No unknown-regime episode in a fully in-distribution session.
    assert result["n_unknown_regime"] == 0

    # policy.json contract parses and is consistent.
    state = json.loads(result["policy_json"])
    assert state["schema"] == "l3-policy-state-v1"
    assert state["decision_counts"]["ANOMALY"] == len(anomaly_decisions)
    assert state["pool"]["model_name"] == "pca_whole_window"


def test_evaluate_all_writes_outputs(fake_repo, tmp_path):
    out_dir = tmp_path / "out"
    df = evaluate_all(
        fake_repo / "runs", out_dir=out_dir, repo_root=fake_repo, **EVAL_KW
    )
    assert len(df) == 1
    assert df.loc[0, "run_id"] == "l3_run1"
    assert df.loc[0, "error"] == ""
    assert df.loc[0, "pa_f1"] == 1.0
    assert (out_dir / "l3_eval_pca_whole_window.csv").is_file()
    assert (out_dir / "l3_run1" / "l3_decisions.csv").is_file()
    policy_state = json.loads((out_dir / "l3_run1" / "policy.json").read_text())
    assert policy_state["schema"] == "l3-policy-state-v1"


def test_cli_main_smoke(fake_repo, tmp_path, capsys):
    rc = main([
        "eval",
        "--runs-dir", str(fake_repo / "runs"),
        "--l2-model", "pca_whole_window",
        "--model-kwargs", '{"n_components": 2}',
        "--k", "2",
        "--threshold", "pot",
        "--nll-slack", "2.0",
        "--pool-min-windows", "20",
        "--only", "l3_run1",
        "--out", str(tmp_path / "cli_out"),
        "--repo-root", str(fake_repo),
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert "l3_run1" in captured.out
    assert (tmp_path / "cli_out" / "l3_eval_pca_whole_window.csv").is_file()
