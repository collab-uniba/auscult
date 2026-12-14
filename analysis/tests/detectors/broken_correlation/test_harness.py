"""
End-to-end tests for the eval harness on a synthetic mini-dataset.

A fake repo is built in tmp_path with the phase5 run-dir convention:
baseline session + input session (aggregated_000.csv, wide collector format),
a run dir with meta.json (+ gating.csv), and an anomaly on /nodeB's
cpu_pct_mean in windows 30..35.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.detectors.broken_correlation import eval_harness
from ros2_anomaly.detectors.broken_correlation.data import load_gating
from ros2_anomaly.detectors.broken_correlation.eval_harness import evaluate_all, evaluate_run
from ros2_anomaly.detectors.broken_correlation.models import registry
from ros2_anomaly.detectors.broken_correlation.models.registry import register

NODES = ("/nodeA", "/nodeB", "/nodeC")


@pytest.fixture(autouse=True)
def _models_of_the_registry(monkeypatch):
    """The harness builds its models with the registry. Importing pipeline.remeasure_broken_correlation (as the
    position checker does, through evaluation.positional_oracle) replaces the get_model of the harness with one that
    turns handles_unseen off, as the launch did; these tests measure the harness itself, whatever was imported before."""
    monkeypatch.setattr(eval_harness, "get_model", registry.get_model)
ANOMALY_WINDOWS = set(range(30, 36))  # time range 300-359s at 10s windows


@register("fake_spike")
class FakeSpikeModel:
    """Scores 1.0 when any |z| exceeds a threshold, else 0.0. Test-only."""

    name = "fake_spike"

    def __init__(self, z_threshold: float = 50.0) -> None:
        self.z_threshold = z_threshold

    def fit(self, X, series_meta):
        pass

    def score(self, X):
        z = np.abs(np.nan_to_num(np.asarray(X, dtype=float)))
        return (z > self.z_threshold).any(axis=1).astype(float)

    def contributions(self, X):
        return np.abs(np.nan_to_num(np.asarray(X, dtype=float)))

    def save(self, path):
        pass

    def load(self, path):
        pass


@register("fake_graded")
class FakeGradedModel:
    """Continuous score: max |z| per window. Test-only (weighted vote)."""

    name = "fake_graded"

    def fit(self, X, series_meta):
        pass

    def score(self, X):
        return np.abs(np.nan_to_num(np.asarray(X, dtype=float))).max(axis=1)

    def contributions(self, X):
        return np.abs(np.nan_to_num(np.asarray(X, dtype=float)))

    def save(self, path):
        pass

    def load(self, path):
        pass


def _write_session(session_dir, n_windows, nodes, anomaly=False):
    """Write one aggregated_000.csv in the collector wide format."""
    rows = []
    for w in range(n_windows):
        for i, node in enumerate(nodes):
            cpu = 10.0 + (w % 5) * 0.1 + i
            if anomaly and node == "/nodeB" and w in ANOMALY_WINDOWS:
                cpu = 500.0
            rows.append({
                "window_start": f"t{w}", "window_end": f"t{w + 1}",
                "window_id": w, "node_name": node, "pid": 1000 + i,
                "cpu_pct_mean": cpu,
                "rss_mb_mean": 100.0 + i,
                "cb_mean_us": 50.0 + (w % 3),
                "global_cpu_pct": 6.5,  # filtered out by the allowlist
            })
    session_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(session_dir / "aggregated_000.csv", index=False)


@pytest.fixture
def fake_repo(tmp_path):
    """Fake repo root with baseline + input sessions and one run dir."""
    _write_session(tmp_path / "traces" / "session_base", 30, NODES)
    # Input session has an extra node (the "new node" / unseen-series case).
    _write_session(
        tmp_path / "traces" / "session_test", 40, NODES + ("/nodeD",), anomaly=True
    )

    run_dir = tmp_path / "runs" / "fake_run1"
    run_dir.mkdir(parents=True)
    (run_dir / "meta.json").write_text(json.dumps({
        "id": "fake_run1",
        "input_session": "traces/session_test",
        "baseline_session": "traces/session_base",
        "window_size_s": 10.0,
        "anomaly": {"time_range_seconds": "300-359"},
    }))
    # Long-format gating.csv alongside meta.json, as in real phase5 runs.
    gating = pd.DataFrame({
        "window_id": [0, 0],
        "series_key": ["/nodeA::cpu_pct_mean", "/nodeB::cpu_pct_mean"],
        "node_name": ["/nodeA", "/nodeB"],
        "metric": ["cpu_pct_mean", "cpu_pct_mean"],
        "value": [10.0, 11.0],
        "is_clean": [1, 1],
        "violations_count": [0, 0],
    })
    gating.to_csv(run_dir / "gating.csv", index=False)
    return tmp_path


def test_run_dir_gating_is_loadable(fake_repo):
    df = load_gating(fake_repo / "runs" / "fake_run1" / "gating.csv")
    assert len(df) == 2


def test_zero_model_scores_nothing(fake_repo):
    result = evaluate_run(
        fake_repo / "runs" / "fake_run1",
        model_name="zero",
        threshold="pot",
        repo_root=fake_repo,
    )
    assert result["pa_f1"] == 0.0
    assert result["n_predicted_anomaly_windows"] == 0
    assert result["fpr"] == 0.0
    assert result["n_anomaly_windows"] == len(ANOMALY_WINDOWS)
    assert result["localization"] == []
    assert result["top_node_overall"] is None
    assert json.loads(result["top_nodes"]) == []
    # /nodeD exists only in the input session -> unseen series, not a crash.
    assert result["unseen_series"] == [
        "/nodeD::cb_mean_us", "/nodeD::cpu_pct_mean", "/nodeD::rss_mb_mean",
    ]


def test_fake_model_detects_and_localizes(fake_repo):
    result = evaluate_run(
        fake_repo / "runs" / "fake_run1",
        model_name="fake_spike",
        threshold="quantile",
        repo_root=fake_repo,
    )
    assert result["pa_f1"] == 1.0
    assert result["range_f1"] == 1.0
    assert result["fpr"] == 0.0
    assert result["n_detected_segments"] == 1
    assert result["latency_mean_s"] == 0.0

    flagged = set(result["window_ids"][result["y_pred"] == 1])
    assert flagged == ANOMALY_WINDOWS
    # Localization: every flagged window is attributed to /nodeB and (all
    # flagged windows overlap the ground truth) every window votes.
    assert result["top_node_overall"] == "/nodeB"
    assert {e["top_node"] for e in result["localization"]} == {"/nodeB"}
    assert {e["window_id"] for e in result["localization"]} == ANOMALY_WINDOWS
    assert all(e["in_vote"] for e in result["localization"])
    # fake_spike scores flagged windows 1.0 -> weight = 6 windows * 1.0.
    assert json.loads(result["top_nodes"]) == [["/nodeB", 6.0]]


def test_evaluate_all_writes_csv(fake_repo, tmp_path):
    out_csv = tmp_path / "out" / "l2_eval.csv"
    df = evaluate_all(
        fake_repo / "runs",
        model_name="fake_spike",
        threshold="quantile",
        repo_root=fake_repo,
        out_csv=out_csv,
    )
    assert len(df) == 1
    assert df.loc[0, "run_id"] == "fake_run1"
    assert df.loc[0, "pa_f1"] == 1.0
    assert df.loc[0, "top_node_overall"] == "/nodeB"
    assert df.loc[0, "error"] == ""
    assert out_csv.is_file()
    reloaded = pd.read_csv(out_csv)
    assert reloaded.loc[0, "pa_f1"] == 1.0
    assert "vus_pr" in reloaded.columns
    # top_nodes is a machine-parseable JSON cell: top-3 [node, weight].
    assert "top_nodes" in reloaded.columns
    assert json.loads(reloaded.loc[0, "top_nodes"])[0][0] == "/nodeB"


def test_vus_pr_in_result(fake_repo):
    # FIX 3: vus_pr must be computed on the continuous scores and reported.
    result = evaluate_run(
        fake_repo / "runs" / "fake_run1",
        model_name="fake_spike",
        threshold="quantile",
        repo_root=fake_repo,
    )
    assert "vus_pr" in result
    assert 0.0 < result["vus_pr"] <= 1.0
    # The zero model has a flat score: every dilated PR curve is the
    # prevalence-level baseline, strictly worse than the spike model's.
    zero = evaluate_run(
        fake_repo / "runs" / "fake_run1",
        model_name="zero",
        threshold="quantile",
        repo_root=fake_repo,
    )
    assert zero["vus_pr"] < result["vus_pr"]


# --- unseen-node capability (FIX 1) and pooled_pot (FIX 2) -------------------

UNSEEN_ANOMALY_WINDOWS = set(range(30, 36))  # 300-359s at 10s windows


def _write_unseen_session(session_dir, n_windows, with_new_node):
    """Collector-format session; /nodeD (same nominal pattern as /nodeB)
    exists only when `with_new_node` and misbehaves in the anomaly windows."""
    specs = [("/nodeA", 0), ("/nodeB", 1), ("/nodeC", 2)]
    if with_new_node:
        specs = specs + [("/nodeD", 1)]
    rows = []
    for w in range(n_windows):
        for node, i in specs:
            cpu = 10.0 + (w % 5) * 0.1 + i
            rss = 100.0 + i
            cb = 50.0 + (w % 3)
            if node == "/nodeD" and w in UNSEEN_ANOMALY_WINDOWS:
                cpu, rss, cb = 500.0, 4000.0, 90000.0
            rows.append({
                "window_start": f"t{w}", "window_end": f"t{w + 1}",
                "window_id": w, "node_name": node, "pid": 1000 + i,
                "cpu_pct_mean": cpu, "rss_mb_mean": rss, "cb_mean_us": cb,
            })
    session_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(session_dir / "aggregated_000.csv", index=False)


@pytest.fixture
def unseen_repo(tmp_path):
    """Fake repo where the anomalous node exists ONLY in the test session
    (the phase5 empirical fact), with two runs for pooled_pot."""
    _write_unseen_session(tmp_path / "traces" / "session_base", 30, False)
    _write_unseen_session(tmp_path / "traces" / "session_test", 40, True)
    for rid in ("run_a", "run_b"):
        run_dir = tmp_path / "runs" / rid
        run_dir.mkdir(parents=True)
        (run_dir / "meta.json").write_text(json.dumps({
            "id": rid,
            "input_session": "traces/session_test",
            "baseline_session": "traces/session_base",
            "window_size_s": 10.0,
            "anomaly": {"time_range_seconds": "300-359"},
        }))
    return tmp_path


def test_unseen_node_detected_and_localized(unseen_repo):
    # FIX 1 end-to-end: the anomalous node is born in the test session, so
    # its series are unseen; a handles_unseen model must reach it through
    # the union matrix, detect the anomaly perfectly and localize the node.
    result = evaluate_run(
        unseen_repo / "runs" / "run_a",
        model_name="mahalanobis_node_ledoit_wolf",
        threshold="pot",
        repo_root=unseen_repo,
    )
    assert result["n_unseen_series"] == 3
    assert result["unseen_scored"] is True
    assert result["pa_f1"] == 1.0
    assert result["fpr"] == 0.0
    assert result["top_node_overall"] == "/nodeD"
    flagged = set(result["window_ids"][result["y_pred"] == 1])
    assert flagged and flagged <= UNSEEN_ANOMALY_WINDOWS


@pytest.mark.parametrize("model_name", ["pca_node_two_stage", "kitnet_node"])
def test_unseen_node_reaches_aggregate_models(unseen_repo, model_name):
    # The aggregate-fusion models also declare handles_unseen: on this
    # zero-noise fixture their stage-2 statistics are degenerate (any shift
    # of the max/mean aggregate explodes), so we assert the CAPABILITY , 
    # the anomaly segment is caught and the flagged anomaly windows are
    # attributed to the injected node: not a perfect PA-F1.
    result = evaluate_run(
        unseen_repo / "runs" / "run_a",
        model_name=model_name,
        threshold="pot",
        repo_root=unseen_repo,
    )
    assert result["unseen_scored"] is True
    assert result["n_detected_segments"] == 1
    anomaly_hits = [
        e for e in result["localization"]
        if e["window_id"] in UNSEEN_ANOMALY_WINDOWS
    ]
    assert anomaly_hits
    assert {e["top_node"] for e in anomaly_hits} == {"/nodeD"}


def test_unseen_node_invisible_without_capability(unseen_repo):
    # Control: a model without handles_unseen keeps the default behaviour: the
    # unseen columns are dropped and the injected node cannot be seen.
    result = evaluate_run(
        unseen_repo / "runs" / "run_a",
        model_name="fake_spike",
        threshold="quantile",
        repo_root=unseen_repo,
    )
    assert result["n_unseen_series"] == 3
    assert result["unseen_scored"] is False
    assert result["pa_f1"] == 0.0


def test_pooled_pot(unseen_repo, tmp_path):
    # FIX 2: one POT threshold fitted on the pooled per-run standardized
    # ((score - median) / robust_std) training scores, mapped back to each
    # run's original units (median + thr_std * scale). The centering math
    # itself is unit-tested in test_thresholds.test_pooled_pot_centers_*.
    out_csv = tmp_path / "out" / "pooled.csv"
    df = evaluate_all(
        unseen_repo / "runs",
        model_name="mahalanobis_node_ledoit_wolf",
        threshold="pooled_pot",
        repo_root=unseen_repo,
        out_csv=out_csv,
    )
    assert list(df["run_id"]) == ["run_a", "run_b"]
    assert (df["error"] == "").all()
    assert (df["threshold_mode"] == "pooled_pot").all()
    assert np.isfinite(df["threshold_value"]).all()
    # Identical runs -> identical robust scales -> identical thresholds.
    assert df.loc[0, "threshold_value"] == pytest.approx(df.loc[1, "threshold_value"])
    assert (df["pa_f1"] == 1.0).all()
    assert (df["top_node_overall"] == "/nodeD").all()
    assert (df["vus_pr"] > 0.5).all()
    assert out_csv.is_file()


def test_evaluate_run_rejects_pooled_pot(unseen_repo):
    with pytest.raises(ValueError, match="pooled_pot"):
        evaluate_run(
            unseen_repo / "runs" / "run_a",
            model_name="zero",
            threshold="pooled_pot",
            repo_root=unseen_repo,
        )


# --- restricted, score-weighted localization vote (FIX B) --------------------
#
# Nominal values are CONSTANT per series (constant series -> z_train = 0 ->
# quantile threshold 0.0 with strict >), so exactly the spiked windows are
# flagged and both the vote restriction and the score weighting can be
# asserted deterministically.

def _write_loc_session(session_dir, n_windows, spikes=None):
    """Constant-value session; `spikes` maps node -> (window_set, cpu_value)."""
    spikes = spikes or {}
    rows = []
    for w in range(n_windows):
        for i, node in enumerate(NODES):
            cpu = 10.0 + i
            if node in spikes and w in spikes[node][0]:
                cpu = spikes[node][1]
            rows.append({
                "window_start": f"t{w}", "window_end": f"t{w + 1}",
                "window_id": w, "node_name": node, "pid": 1000 + i,
                "cpu_pct_mean": cpu,
                "rss_mb_mean": 100.0 + i,
                "cb_mean_us": 50.0 + i,
            })
    session_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(session_dir / "aggregated_000.csv", index=False)


def _write_loc_meta(run_dir, input_session, with_gt):
    run_dir.mkdir(parents=True)
    meta = {
        "id": run_dir.name,
        "input_session": input_session,
        "baseline_session": "traces/base",
        "window_size_s": 10.0,
    }
    if with_gt:
        meta["anomaly"] = {"time_range_seconds": "300-359"}
    (run_dir / "meta.json").write_text(json.dumps(meta))


@pytest.fixture
def loc_repo(tmp_path):
    """
    Fake repo for the localization vote. Ground truth (when present) is
    windows 30..35.

    - test_far:   /nodeC spikes cpu=300 in windows 5..15 (11 nominal FPs,
                  the old majority winner), /nodeB spikes cpu=1000 in the
                  ground-truth windows 30..35.
    - test_mixed: ONE flagged segment 30..35 overlapping the ground truth:
                  /nodeB cpu=1000 in 30..31 (2 windows, huge score),
                  /nodeC cpu=300 in 32..35 (4 windows, moderate score) , 
                  the unweighted majority would pick /nodeC.
    """
    _write_loc_session(tmp_path / "traces" / "base", 30)
    _write_loc_session(tmp_path / "traces" / "test_far", 40, spikes={
        "/nodeC": (set(range(5, 16)), 300.0),
        "/nodeB": (set(range(30, 36)), 1000.0),
    })
    _write_loc_session(tmp_path / "traces" / "test_mixed", 40, spikes={
        "/nodeB": ({30, 31}, 1000.0),
        "/nodeC": ({32, 33, 34, 35}, 300.0),
    })
    _write_loc_meta(tmp_path / "runs" / "run_far", "traces/test_far", True)
    _write_loc_meta(tmp_path / "runs" / "run_mixed", "traces/test_mixed", True)
    _write_loc_meta(tmp_path / "runs" / "run_nogt", "traces/test_far", False)
    return tmp_path


def test_vote_restricted_to_gt_overlapping_segments(loc_repo):
    # 11 false-positive windows on /nodeC vs 6 true-positive windows on
    # /nodeB: the old all-flagged majority answered /nodeC; the vote is now
    # restricted to the flagged segments overlapping the ground truth.
    result = evaluate_run(
        loc_repo / "runs" / "run_far",
        model_name="fake_graded",
        threshold="quantile",
        repo_root=loc_repo,
    )
    flagged = set(result["window_ids"][result["y_pred"] == 1])
    assert flagged == set(range(5, 16)) | set(range(30, 36))
    assert result["top_node_overall"] == "/nodeB"
    top_nodes = json.loads(result["top_nodes"])
    assert [n for n, _ in top_nodes] == ["/nodeB"]
    # weight = sum of window scores: 6 windows * z(1000) = 6 * 989.
    assert top_nodes[0][1] == pytest.approx(6 * 989.0)
    # Per-window detail keeps ALL flagged windows, marking the voters.
    votes = {e["window_id"] for e in result["localization"] if e["in_vote"]}
    assert votes == set(range(30, 36))
    fps = [e for e in result["localization"] if not e["in_vote"]]
    assert {e["top_node"] for e in fps} == {"/nodeC"}


def test_vote_weighted_by_window_score(loc_repo):
    # One GT-overlapping segment, mixed attribution: /nodeC has MORE voting
    # windows (4 vs 2) but /nodeB has the higher total score weight
    # (2 * 989 > 4 * 288) and must win the weighted vote.
    result = evaluate_run(
        loc_repo / "runs" / "run_mixed",
        model_name="fake_graded",
        threshold="quantile",
        repo_root=loc_repo,
    )
    assert result["top_node_overall"] == "/nodeB"
    top_nodes = json.loads(result["top_nodes"])
    assert top_nodes[0][0] == "/nodeB"
    assert top_nodes[0][1] == pytest.approx(2 * 989.0)
    assert top_nodes[1][0] == "/nodeC"
    assert top_nodes[1][1] == pytest.approx(4 * 288.0)


def test_vote_without_gt_uses_longest_flagged_segment(loc_repo):
    # No ground truth in meta.json: the vote falls back to the longest
    # flagged segment (5..15, /nodeC), ignoring the shorter one.
    result = evaluate_run(
        loc_repo / "runs" / "run_nogt",
        model_name="fake_graded",
        threshold="quantile",
        repo_root=loc_repo,
    )
    assert result["n_anomaly_windows"] == 0
    assert result["top_node_overall"] == "/nodeC"
    top_nodes = json.loads(result["top_nodes"])
    assert [n for n, _ in top_nodes] == ["/nodeC"]
    assert top_nodes[0][1] == pytest.approx(11 * 288.0)
    votes = {e["window_id"] for e in result["localization"] if e["in_vote"]}
    assert votes == set(range(5, 16))
