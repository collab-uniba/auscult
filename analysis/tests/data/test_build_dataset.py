"""Tests of the dataset builder on small synthetic deposits: cleaning, attribution of the process columns, side files,
stitches, minimum support, the end-to-end build with the reference protocols, and the names it reads and writes."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ros2_anomaly.data import build_dataset as bd
from ros2_anomaly.data import build_launch_dataset as bl
from ros2_anomaly.data import deposit
from ros2_anomaly.data import identity_lane as ci
from ros2_anomaly.data import names

# The columns of the deposit used by the fixtures: a subset of the 43, with columns the cleaning drops (io_read_kbs,
# cpu_freq_ghz) and the two passthrough columns of the attribution.
COLUMNS = ("window_start,window_end,window_id,node_name,pid,cb_count,cb_mean_us,cb_p95_us,pub_count,cpu_pct_mean,"
           "rss_mb_mean,num_threads_mean,vol_ctx_per_s,invol_ctx_per_s,io_read_kbs,cpu_freq_ghz,attribution_source,"
           "generation")
EXCLUSIVE = "cb=lttng_ust|sys=psutil_exclusive"
SHARED = "cb=lttng_ust|sys=psutil_shared"
T0 = "2026-08-20T10:00:00+00:00"
N_WINDOWS = 60
INJECTION_W = 40  # the fault starts at window 40, 400 s after T0


@pytest.fixture(autouse=True)
def public_names_only(monkeypatch):
    monkeypatch.delenv(names.LEGACY_ENV, raising=False)
    names.clear_cache()
    yield
    names.clear_cache()


def _iso(i: int) -> str:
    """Start of window i, in 10 s steps from T0."""
    return f"2026-08-20T10:{i // 6:02d}:{(i % 6) * 10:02d}+00:00"


def row(w: int, node: str, pid: int, cb="5", pub="10", cpu="1.0", rss="100.0", attr=EXCLUSIVE, gen="0") -> str:
    return (f"{_iso(w)},{_iso(w + 1)},{w},{node},{pid},{cb},12.5,60.0,{pub},{cpu},{rss},13.0,400.0,150.0,0.0,3.9,"
            f"{attr},{gen}")


def write_csv(path: Path, lines: list[str], header: str = COLUMNS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([header] + lines) + "\n")
    return path


# --- 1. cleaning and attribution --------------------------------------------------------------------------------
def test_na_callbacks_stay_na(tmp_path):
    lines = []
    for w in range(3):
        lines.append(row(w, "/node_cpp", 100))
        lines.append(row(w, "/node_rclpy", 200, cb=""))
    p = write_csv(tmp_path / "aggregated_000.csv", lines)
    df = bd.load_clean([p], "fixture_na")
    rclpy = df[df["node_name"] == "/node_rclpy"]
    assert len(rclpy) == 3
    assert rclpy["cb_count"].isna().all(), "NA callbacks must stay NA"
    info = bd.write_session(df, tmp_path / "out")
    reread = pd.read_csv(tmp_path / "out" / "aggregated_000.csv")
    assert reread.loc[reread["node_name"] == "/node_rclpy", "cb_count"].isna().all()
    assert info["rows"] == len(df)


def test_no_callbacks_keeps_rows_with_publications(tmp_path):
    p = write_csv(tmp_path / "a.csv", [row(w, "/node_rclpy", 200, cb="") for w in range(3)])
    df = bd.load_clean([p], "fixture", derived=False)
    assert not bd.no_callbacks(df)


def test_passthrough_columns_kept(tmp_path):
    p = write_csv(tmp_path / "a.csv", [row(0, "/node_cpp", 100, gen="0"),
                                       row(1, "/node_cpp", 100, attr=EXCLUSIVE + "_substring", gen="1")])
    df = bd.load_clean([p], "fixture")
    assert list(df.sort_values("window_id")["attribution_source"]) == [EXCLUSIVE, EXCLUSIVE + "_substring"]
    assert list(df.sort_values("window_id")["generation"]) == [0, 1]
    bd.write_session(df, tmp_path / "out")
    reread = pd.read_csv(tmp_path / "out" / "aggregated_000.csv")
    assert {"attribution_source", "generation"} <= set(reread.columns)
    assert "io_read_kbs" not in reread.columns and "cpu_freq_ghz" not in reread.columns


def test_shared_psutil_without_owner_derived(tmp_path):
    # the collector declares sys=psutil_shared but does not elect the owner: the dataset elects the smallest name per
    # window and pid
    lines = []
    for w in range(3):
        lines.append(row(w, "/beta", 300, rss="250.0", attr=SHARED))
        lines.append(row(w, "/alpha", 300, rss="250.0", attr=SHARED))
        lines.append(row(w, "/alone", 400, rss="250.0"))
    df = bd.load_clean([write_csv(tmp_path / "a.csv", lines)], "fixture")
    alpha, beta, alone = (df[df["node_name"] == n] for n in ("/alpha", "/beta", "/alone"))
    assert (alpha["rss_mb_mean"] == 250.0).all(), "the elected owner keeps the measurement"
    for c in ("rss_mb_mean", "cpu_pct_mean", "num_threads_mean", "vol_ctx_per_s", "invol_ctx_per_s"):
        assert beta[c].isna().all(), f"{c} photocopied onto the node that is not the owner"
    assert (alone["rss_mb_mean"] == 250.0).all(), "an exclusive row is not touched"
    assert (beta["cb_count"] == 5).all(), "the callback columns stay with their node"


def test_with_the_creation_session_the_sampled_row_is_the_owner(tmp_path):
    # /move_group is sampled (psutil_exclusive); two names copied from it in the creation session share its pid
    lines = []
    for w in range(3):
        lines.append(row(w, "/move_group", 500, rss="900.0"))
        lines.append(row(w, "/a_copy", 500, rss="900.0", attr=SHARED + "_creation_session"))
        lines.append(row(w, "/b_copy", 500, rss="900.0", attr=SHARED + "_creation_session"))
    df = bd.load_clean([write_csv(tmp_path / "a.csv", lines)], "fixture")
    assert (df.loc[df["node_name"] == "/move_group", "rss_mb_mean"] == 900.0).all()
    for n in ("/a_copy", "/b_copy"):
        assert df.loc[df["node_name"] == n, "rss_mb_mean"].isna().all(), n


def test_counts_per_attribution_source(tmp_path):
    st: dict = {}
    lines = [row(0, "/a", 1), row(0, "/b", 2, attr=SHARED), row(0, "/c", 2, attr=SHARED),
             row(0, "/d", 3, attr="cb=absent|sys=absent")]
    bd.load_clean([write_csv(tmp_path / "a.csv", lines)], "fixture", stats=st)
    assert st["rows_per_sys_source"] == {"absent": 1, "psutil_exclusive": 1, "psutil_shared": 2}


def test_own_nodes_and_misplaced_dummy_nodes_are_dropped_and_counted(tmp_path):
    lines = [row(w, n, 10 + i) for w in range(3) for i, n in enumerate(
        ("/amcl", "/collector_motion_witness_node", "/orchestrator_v2", "/corr_link", "unknown_99"))]
    st: dict = {}
    df = bd.load_clean([write_csv(tmp_path / "a.csv", lines)], "run", stats=st, target=("/other",))
    assert set(df["node_name"]) == {"/amcl"}
    assert st["own_nodes_dropped"] == {"/collector_motion_witness_node": 3}
    assert st["misplaced_dummy_nodes_dropped"] == {"/corr_link": 3}
    assert st["rule_dropped_rows"] == {"/orchestrator_v2": 3, "unknown_99": 3}


# --- 2. names that are not public stop the reading -----------------------------------------------------------------
def test_an_unknown_column_stops_the_reading(tmp_path):
    p = write_csv(tmp_path / "a.csv", [row(0, "/a", 1) + ",1.0"], header=COLUMNS + ",majflt_per_second")
    with pytest.raises(names.UnknownName):
        bd.load_clean([p], "fixture")


def test_an_unknown_attribution_token_stops_the_reading(tmp_path):
    p = write_csv(tmp_path / "a.csv", [row(0, "/a", 1, attr="cb=lttng_ust|sys=psutil_other")])
    with pytest.raises(names.UnknownName):
        bd.load_clean([p], "fixture")


def test_an_unknown_key_of_the_injection_log_stops_the_reading(tmp_path):
    run = tmp_path / "01_node_cpu_runaway"
    run.mkdir()
    (run / "anomaly_log.json").write_text(json.dumps({"anomalies": [{"start_ns": 1, "end_ns": 2, "made_up": 0}]}))
    with pytest.raises(names.UnknownName):
        bd.run_target(run)


def test_an_unknown_phase_name_stops_the_reading(tmp_path):
    run = tmp_path / "00_baseline"
    run.mkdir()
    (run / "activity.json").write_text(json.dumps({"phases": [{"name": "pause_1", "start_ns": 0, "end_ns": 1}]}))
    df = pd.DataFrame({"window_id": [0], "node_name": ["/a"], "window_start": [T0], "window_end": [_iso(1)]})
    with pytest.raises(names.UnknownName):
        bd.drop_rest_windows(df, run)


# --- 3. side files ------------------------------------------------------------------------------------------------
def test_copy_sidecar(tmp_path):
    run = tmp_path / "run"
    tr = run / "traces" / "s0"
    tr.mkdir(parents=True)
    (tr / "graph.json").write_text('{"topics": []}')
    (tr / "node_pid_map.json").write_text('{"/a": 100}')
    (tr / "tombstones.json").write_text('[{"node": "/b"}]')
    out = tmp_path / "out"
    assert bd.copy_sidecar([tr, run], out) == ["graph.json", "node_pid_map.json", "tombstones.json"]
    assert json.loads((out / "node_pid_map.json").read_text()) == {"/a": 100}


def test_copy_sidecar_same_name(tmp_path):
    a, b = tmp_path / "traces" / "pre", tmp_path / "traces" / "post"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    (a / "graph.json").write_text('{"phase": "pre"}')
    (b / "graph.json").write_text('{"phase": "post"}')
    out = tmp_path / "out"
    assert bd.copy_sidecar([a, b], out) == ["graph.json", "post__graph.json"]
    assert json.loads((out / "post__graph.json").read_text())["phase"] == "post"


def test_copy_sidecar_without_side_files_does_nothing(tmp_path):
    (tmp_path / "run").mkdir()
    assert bd.copy_sidecar([tmp_path / "run"], tmp_path / "out") == []
    assert not (tmp_path / "out").exists()


# --- 4. stitches ----------------------------------------------------------------------------------------------------
def _stitching_fixture(tmp_path):
    lines = [row(w, "/amcl", 777) for w in range(3)]
    for w in range(3, 6):
        lines += [row(w, "unknown_777", 777), row(w, "unknown_999", 999)]
    return write_csv(tmp_path / "a.csv", lines)


def test_stitching_map():
    df = pd.DataFrame({"node_name": ["/amcl", "unknown_777", "unknown_999"], "pid": [777, 777, 999]})
    assert ci.stitching_map(df) == {"unknown_777": "/amcl"}


def test_stitches_off_is_the_default(tmp_path):
    p = _stitching_fixture(tmp_path)
    p_without = write_csv(tmp_path / "without.csv", [row(w, "/amcl", 777) for w in range(3)])
    df_default = bd.load_clean([p], "fixture").reset_index(drop=True)
    pd.testing.assert_frame_equal(df_default, bd.load_clean([p], "fixture", stitches=False).reset_index(drop=True))
    pd.testing.assert_frame_equal(df_default, bd.load_clean([p_without], "fixture").reset_index(drop=True))


def test_stitches_on(tmp_path):
    st: dict = {}
    df = bd.load_clean([_stitching_fixture(tmp_path)], "fixture", stitches=True, stats=st)
    assert sorted(df.loc[df["node_name"] == "/amcl", "window_id"]) == [0, 1, 2, 3, 4, 5]
    assert not df["node_name"].str.startswith("unknown_").any()
    assert st["stitched_rows"] == 3 and st["stitches"] == {"unknown_777": "/amcl"}


# --- 5. minimum support and meta.json --------------------------------------------------------------------------------
def test_under_supported_columns():
    frame = [{"window_id": w, "node_name": "/rich", "cb_count": 5, "rss_mb_mean": 100.0} for w in range(50)]
    frame += [{"window_id": w, "node_name": "/rare", "cb_count": 5, "rss_mb_mean": 100.0} for w in range(3)]
    frame += [{"window_id": w, "node_name": "/limit", "cb_count": 5, "rss_mb_mean": 100.0} for w in range(45)]
    outside = bd.under_supported_columns(pd.DataFrame(frame), 45)
    assert "/rare::cb_count" in outside and "/rare::rss_mb_mean" in outside
    assert "/rich::cb_count" not in outside
    assert "/limit::cb_count" not in outside, "45 observations are enough"


def test_support_counts_only_values_that_are_not_na():
    df = pd.DataFrame({"window_id": range(50), "node_name": ["/holed"] * 50,
                       "rss_mb_mean": [1.0] * 10 + [float("nan")] * 40})
    assert bd.under_supported_columns(df, 45) == ["/holed::rss_mb_mean"]


def test_write_meta(tmp_path):
    bd._write_meta(tmp_path / "a", "ref", "test", "10-20")
    meta = json.loads((tmp_path / "a" / "meta.json").read_text())
    assert set(meta) == {"baseline_session", "input_session", "window_size_s", "anomaly"}
    bd._write_meta(tmp_path / "b", "ref", "test", "10-20", unjudgeable=["/rare::cb_count"], threshold=45)
    ms = json.loads((tmp_path / "b" / "meta.json").read_text())["minimum_support"]
    assert ms == {"observation_threshold": 45, "reference": "ref", "n_not_judgeable": 1,
                  "not_judgeable_columns": ["/rare::cb_count"]}


def test_drop_rest_windows(tmp_path):
    t0 = 1_700_000_000_000_000_000
    rows = [{"window_id": w, "node_name": n,
             "window_start": pd.Timestamp(t0 + w * 10_000_000_000, unit="ns", tz="UTC").isoformat(),
             "window_end": pd.Timestamp(t0 + (w + 1) * 10_000_000_000, unit="ns", tz="UTC").isoformat()}
            for w in range(6) for n in ("/a", "/b")]
    df = pd.DataFrame(rows)
    run = tmp_path / "00_baseline"
    (run / "traces" / "session_x").mkdir(parents=True)
    st: dict = {}
    assert len(bd.drop_rest_windows(df, run, "b", st)) == 12 and "rest_phases" not in st
    # rest from 25 to 41 s: it touches windows 2, 3 and 4 (20-30, 30-40, 40-50)
    (run / "activity.json").write_text(json.dumps({"phases": [
        {"name": "background_head_gripper_1", "start_ns": t0, "end_ns": t0 + 25_000_000_000},
        {"name": "rest_1", "start_ns": t0 + 25_000_000_000, "end_ns": t0 + 41_000_000_000},
        {"name": "background_head_gripper_2", "start_ns": t0 + 41_000_000_000, "end_ns": t0 + 60_000_000_000}]}))
    st = {}
    out = bd.drop_rest_windows(df, run, "b", st)
    assert sorted(out["window_id"].unique()) == [0, 1, 5]
    assert st == {"rest_phases": 1, "rest_windows_dropped": 3}


# --- 6. the whole build on a synthetic deposit -------------------------------------------------------------------------
def _anomaly(kind: str, with_protocol: bool = False) -> dict:
    start = bd.ns_of(T0) + int(INJECTION_W * 10 * 1e9)
    a = {"anomaly_type": kind, "return_code": 0, "duration_seconds": 120, "start_ns": start,
         "end_ns": start + int(120 * 1e9), "target": {"process_name": "amcl"}}
    if with_protocol:
        a["protocol"] = {"lead_s": 240.0, "baseline_jitter_s": 64.8}
    return a


def _provenance(run: Path, boot_epoch: float) -> None:
    captured = "2026-08-20T12:00:00+00:00"
    (run / "provenance_pre.json").write_text(json.dumps(
        {"host": {"captured_at": captured, "uptime_s": bd.ns_of(captured) / 1e9 - boot_epoch}}))


def _deposit(tmp_path: Path, with_simulation: bool = False) -> Path:
    """A tiny deposit: a long session of the TIAGo Pro, one block with a baseline and a fault run with side files;
    optionally the simulation: a D session, two blocks in the evaluation catalogue (one with the anti-oracle
    protocol) and one outside it."""
    root = tmp_path / "deposit"
    pro = root / "tiago_pro"
    lines = [row(w, n, p) for w in range(N_WINDOWS) for n, p in (("/amcl", 777), ("/orchestrator_v2", 50))]
    lines += [row(w, "/rare", 888) for w in range(3)] + [row(10, "unknown_12345", 12345)]
    write_csv(pro / "long_sessions" / "2026-07-29_A_a-idle-130min" / "aggregated.csv", lines)
    block = pro / "2026-08-20_block0"
    write_csv(block / "00_baseline" / "traces" / "s0" / "aggregated_000.csv",
              [row(w, n, p, cb=("" if n == "/node_rclpy" else "5")) for w in range(N_WINDOWS)
               for n, p in (("/amcl", 777), ("/node_rclpy", 200))])
    run = block / "01_node_cpu_runaway"
    tr = run / "traces" / "s1"
    lines = []
    for w in range(N_WINDOWS):
        lines += [row(w, "/amcl", 777), row(w, "/node_rclpy", 200, cb=""),
                  row(w, "/owner", 300, rss="250.0", attr=SHARED), row(w, "/tenant", 300, rss="250.0", attr=SHARED)]
    lines += [row(w, "unknown_777", 777) for w in range(20, 26)]
    write_csv(tr / "aggregated_000.csv", lines)
    (tr / "graph.json").write_text('{"topics": ["/scan"]}')
    (tr / "node_pid_map.json").write_text('{"/amcl": 777}')
    (run / "anomaly_log.json").write_text(json.dumps({"anomalies": [_anomaly("node_cpu_runaway")]}))
    _provenance(run, bd.ns_of("2026-08-20T07:00:00+00:00") / 1e9)
    if with_simulation:
        sim = root / "simulation"
        sixty = [row(w, n, p) for w in range(N_WINDOWS) for n, p in (("/amcl", 777), ("/node_cpp", 100))]
        write_csv(sim / "long_sessions" / "2026-08-20_D_d-idle-control-45min" / "aggregated.csv", sixty)
        same_boot = bd.ns_of("2026-08-20T08:00:00+00:00") / 1e9
        for name, kind, prot in (("2026-08-21_block90", "cpu_creep", True),
                                 ("2026-08-22_block91", "corr_publish_ratio", False),
                                 ("2026-08-23_block89", "saturate_cpu", False)):
            b = sim / name
            write_csv(b / "00_baseline" / "traces" / "s0" / "aggregated_000.csv", sixty)
            r = b / f"01_{kind}"
            write_csv(r / "traces" / "s1" / "aggregated_000.csv", sixty)
            (r / "anomaly_log.json").write_text(json.dumps({"anomalies": [_anomaly(kind, prot)]}))
            _provenance(r, same_boot)
    return root


def _build(tmp_path, root, *flags, machines="tiago_pro"):
    out = tmp_path / ("ds_" + "_".join(f.strip("-") for f in flags) if flags else "ds_base")
    assert bd.main(["--data", str(root), "--machines", machines, "--out", str(out), *flags]) == 0
    return out


def test_build_with_flags_off(tmp_path):
    out = _build(tmp_path, _deposit(tmp_path), "--no-pooled")
    key = "2026-08-20_block0__01_node_cpu_runaway"
    df = pd.read_csv(out / "sessions" / f"{key}__test" / "aggregated_000.csv")
    assert not df["node_name"].str.startswith("unknown_").any()
    assert df.loc[df["node_name"] == "/tenant", "rss_mb_mean"].isna().all()
    assert df.loc[df["node_name"] == "/owner", "rss_mb_mean"].eq(250.0).all()
    for name in ("graph.json", "node_pid_map.json"):
        assert (out / "sessions" / f"{key}__test" / name).exists(), name
    assert "minimum_support" not in json.loads((out / "P0" / key / "meta.json").read_text())
    man = json.loads((out / "manifest.json").read_text())
    assert man["machines"] == [{"name": "tiago_pro", "class": "robot", "blocks_folder": "."}]
    assert man["runs"][key]["protocols"] == ["P0", "P1", "P2"]
    assert man["runs"][key]["p2_reference"] == "tiago_pro_A"
    assert man["rules"]["minimum_column_support"] is None and man["rules"]["stitches"] is False
    # every key the builder writes is a public dataset key (the containers whose keys are names are skipped)
    dynamic = {("sessions",), ("runs",), ("discarded",), ("fold_of_run",), ("boot_instants",),
               ("own_nodes_dropped", "per_node"), ("own_nodes_dropped", "misplaced_dummy_nodes"),
               ("rule_dropped_rows", "per_node")} | {("sessions", "*", k) for k in (
                   "own_nodes_dropped", "rule_dropped_rows", "misplaced_dummy_nodes_dropped", "rows_per_sys_source")}
    keys = set()

    def walk(o, path=()):
        if isinstance(o, dict):
            is_dyn = any(len(d) == len(path) and all(a in ("*", b) for a, b in zip(d, path)) for d in dynamic)
            for k, v in o.items():
                if not is_dyn:
                    keys.add(k)
                walk(v, path + ("*" if is_dyn else k,))
        elif isinstance(o, list):
            for v in o:
                walk(v, path)
    walk(man)
    assert keys <= names.public_names("dataset_key"), sorted(keys - names.public_names("dataset_key"))


def test_build_with_stitches_and_minimum_support(tmp_path):
    out = _build(tmp_path, _deposit(tmp_path), "--no-pooled", "--with-stitches", "--with-minimum-support")
    key = "2026-08-20_block0__01_node_cpu_runaway"
    df = pd.read_csv(out / "sessions" / f"{key}__test" / "aggregated_000.csv")
    assert len(df[df["node_name"] == "/amcl"]) == N_WINDOWS + 6
    man = json.loads((out / "manifest.json").read_text())
    assert man["sessions"][f"{key}__test"]["stitched_rows"] == 6
    meta2 = json.loads((out / "P2" / key / "meta.json").read_text())["minimum_support"]
    assert meta2["observation_threshold"] == 45
    assert "/amcl::cb_count" not in meta2["not_judgeable_columns"]
    assert "/rare::cb_count" in meta2["not_judgeable_columns"]
    assert json.loads((out / "P0" / key / "meta.json").read_text())["minimum_support"]["n_not_judgeable"] > 0


def test_simulation_blocks_flag_off_touches_nothing(tmp_path):
    out1 = _build(tmp_path / "a", _deposit(tmp_path / "a"))
    out2 = _build(tmp_path / "b", _deposit(tmp_path / "b", with_simulation=True), machines="tiago_pro,simulation")
    files = sorted(p.relative_to(out1) for p in out1.rglob("*.csv") if "and_simulation" not in str(p))
    for rel in files:
        assert (out1 / rel).read_bytes() == (out2 / rel).read_bytes(), rel
    man = json.loads((out2 / "manifest.json").read_text())
    assert man["rules"]["simulation_blocks"] is False
    assert all("machine_class" not in e for e in man["runs"].values())


def test_simulation_blocks_flag_on(tmp_path):
    out = _build(tmp_path, _deposit(tmp_path, with_simulation=True), "--with-simulation-blocks",
                 machines="tiago_pro,simulation")
    man = json.loads((out / "manifest.json").read_text())
    k90, k91 = "2026-08-21_block90__01_cpu_creep", "2026-08-22_block91__01_corr_publish_ratio"
    krobot = "2026-08-20_block0__01_node_cpu_runaway"
    assert man["runs"][k90]["machine_class"] == "simulation"
    assert man["runs"][k90]["anti_oracle_protocol"] is True
    assert man["runs"][k90]["protocol"]["lead_s"] == 240.0
    assert man["runs"][k91]["anti_oracle_protocol"] is False
    assert man["runs"][krobot]["machine_class"] == "robot"
    # one honest block only, below the minimum: no simulation P3 for anybody, declared
    assert man["runs"][k90]["protocols"] == ["P0", "P1", "P2"]
    assert man["runs"][k90]["p3_skipped"].startswith("no honest pool")
    assert man["runs"][k91]["p3_skipped"].startswith("block without the anti-oracle protocol")
    assert "pool_simulation" not in man["sessions"]
    assert "P4" in man["runs"][krobot]["protocols"]
    assert json.loads((out / "P1" / k90 / "meta.json").read_text())["baseline_session"] == \
        "sessions/2026-08-22_block91__baseline"
    assert json.loads((out / "P2" / k90 / "meta.json").read_text())["baseline_session"] == \
        "sessions/simulation_D_2026-08-20"
    assert json.loads((out / "P3" / krobot / "meta.json").read_text())["baseline_session"] == "sessions/pool_tiago_pro"
    assert json.loads((out / "P4" / krobot / "meta.json").read_text())["baseline_session"] == \
        "sessions/pool_tiago_pro_and_simulation"
    # the block outside the simulation catalogue gives no run and no discard
    assert not any("block89" in k for k in list(man["runs"]) + list(man["discarded"]))
    folds = json.loads((out / "folds.json").read_text())
    fold_sim = [f for f, runs in folds.items() if k90 in runs]
    assert len(fold_sim) == 1 and fold_sim[0].startswith("boot_") and k91 in folds[fold_sim[0]]
    assert krobot not in folds[fold_sim[0]]


def test_two_builds_give_the_same_files(tmp_path):
    root = _deposit(tmp_path)
    out1, out2 = _build(tmp_path / "a", root), _build(tmp_path / "b", root)
    for rel in sorted(p.relative_to(out1) for p in out1.rglob("*.csv")):
        assert (out1 / rel).read_bytes() == (out2 / rel).read_bytes(), rel


def test_a_block_folder_with_another_spelling_stops_the_build(tmp_path):
    root = _deposit(tmp_path)
    (root / "tiago_pro" / "2026-08-20_block0").rename(root / "tiago_pro" / "2026-08-20_blk0")
    with pytest.raises(names.UnknownName):
        bd.main(["--data", str(root), "--machines", "tiago_pro", "--out", str(tmp_path / "x")])


# --- 7. the launch wrapper ----------------------------------------------------------------------------------------
def test_launch_wrapper_writes_public_names(tmp_path):
    root = _deposit(tmp_path)
    table = tmp_path / "blocks.tsv"
    table.write_text("machine\tblock\tboot\trole\tstratum\ntiago_pro\t0\tboot_1\tdevelopment\tstep\n")
    out = tmp_path / "launch"
    rc = bl.main(["--data", str(root), "--machines", "tiago_pro", "--with-minimum-support", "--min-column-support",
                  "45", "--min-pre-windows", "1", "--blocks-table", str(table), "--out", str(out)])
    # the long clean blocks of the TIAGo Pro are not in this deposit: the wrapper says so and exits with 3
    assert rc == 3
    man = json.loads((out / "manifest.json").read_text())
    assert "long cleans of tiago_pro in the perimeter [], expected [207, 208]" in man["launch"]["check_errors"]
    assert man["launch"]["added_to_simulation_catalogue"] == sorted(bl.ADDED_TO_CATALOG)
    assert set(man["launch_long_cleans"]["pools"]) == {"pool_tiago_pro"}
    assert man["sessions"]["pool_tiago_pro"]["blocks_in_pool"] == ["2026-08-20_block0"]
    assert man["sessions"]["pool_tiago_pro"]["long_sessions_in_pool"] == ["tiago_pro_A"]
    assert all(r.startswith("excluded:") for r in bl.EXCLUDED.values())
    assert set(bl.EXCLUDED_MACHINE.values()) <= names.public_names("machine")
    for key in bl.EXCLUDED:
        names.run_folder(key.split("__", 1)[1])      # every excluded run has a public run type


def test_launch_wrapper_refuses_an_existing_folder(tmp_path):
    out = tmp_path / "exists"
    out.mkdir()
    with pytest.raises(SystemExit):
        bl.main(["--data", str(tmp_path), "--out", str(out)])


def test_the_side_files_of_a_session_take_the_graph_from_graphs(tmp_path):
    root = tmp_path / "deposit"
    run = root / "tiago" / "2026-10-29_block215" / "01_saturate_mem"
    trace = run / "traces" / "session_1"
    trace.mkdir(parents=True)
    csv = trace / "aggregated_000.csv"
    csv.write_text("window_id,node_name\n0,/a\n")
    graphs = root / "graphs" / "tiago" / "2026-10-29_block215" / "01_saturate_mem"
    graphs.mkdir(parents=True)
    (graphs / "graph.json").write_text('{"n_topics": 0}')
    out = tmp_path / "session"
    assert bd.copy_sidecar(bd.sidecar_sources([csv], run, root), out) == ["graph.json"]
    assert (out / "graph.json").read_text() == '{"n_topics": 0}'
    archive_run = tmp_path / "archive" / "2026-10-29_block215" / "01_saturate_mem"
    archive_run.mkdir(parents=True)
    (archive_run / "graph.json").write_text('{"n_topics": 1}')
    out2 = tmp_path / "session2"
    assert bd.copy_sidecar(bd.sidecar_sources([], archive_run, tmp_path / "archive"), out2) == ["graph.json"]
    assert (out2 / "graph.json").read_text() == '{"n_topics": 1}'


def _runs_tsv(root: Path, rows: list[tuple[str, int, str, str, str]]) -> None:
    """runs.tsv of the deposit with the given (machine, block, run folder, kept, reason) rows."""
    head = ("machine", "block", "boot", "role", "run", "type", "catalogue_name", "family", "duration_s", "windows",
            "outcome", "kept_by_analysis", "reason_not_kept")
    lines = ["\t".join(head)]
    for machine, block, run, kept, reason in rows:
        typ = run.split("_", 1)[1]
        lines.append("\t".join((machine, str(block), "boot_1", "development", run, typ, "Sham", "sham", "1059", "106",
                                "sham_ok", kept, reason)))
    (root / "runs.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_a_run_whose_empty_aggregate_is_not_deposited_is_discarded_as_the_launch_did(tmp_path):
    root = _deposit(tmp_path)
    block = root / "tiago_pro" / "2026-08-20_block0"
    for run in ("02_sham_stack_node", "03_sham_stack_node"):
        (block / run).mkdir()
        (block / run / "anomaly_log.json").write_text(json.dumps({"anomalies": []}))
    _runs_tsv(root, [("tiago_pro", 0, "02_sham_stack_node", "no", deposit.EMPTY_AGGREGATE_REASON)])
    assert deposit.empty_aggregate_runs(root) == {("tiago_pro", 0, "02_sham_stack_node")}
    man = json.loads((_build(tmp_path, root, "--no-pooled") / "manifest.json").read_text())
    # runs.tsv says the aggregate is empty and left out: the reason and the list of the launch
    assert man["discarded"]["2026-08-20_block0__02_sham_stack_node"] == bd.NO_CALLBACKS_REASON
    assert "2026-08-20_block0__02_sham_stack_node" in man["without_callbacks"]
    # no word of runs.tsv: a missing aggregate stays a missing aggregate
    assert man["discarded"]["2026-08-20_block0__03_sham_stack_node"] == "no aggregated_000.csv"
    assert "2026-08-20_block0__03_sham_stack_node" not in man["without_callbacks"]


def test_without_runs_tsv_no_run_counts_as_an_empty_aggregate(tmp_path):
    assert deposit.empty_aggregate_runs(_deposit(tmp_path)) == frozenset()


def test_a_graph_read_through_the_private_table_gets_the_public_keys(tmp_path, monkeypatch):
    """A graph of the raw archive keeps the keys of the recorder and is translated as the deposit translates it; a graph
    of the deposit, or any graph without the private table, is copied as it is."""
    table = tmp_path / "legacy.tsv"
    table.write_text("kind\tlegacy_name\tpublic_name\twhere\tnote\njson_key\told_node\tnode\ttest\t\n", encoding="utf-8")
    graph = {"topics": [{"publisher": [{"old_node": "/a"}]}]}
    public = json.dumps({"topics": [{"publisher": [{"node": "/a"}]}]}, indent=2)
    archive, dep = tmp_path / "archive_run", tmp_path / "deposit_run"
    archive.mkdir()
    dep.mkdir()
    (archive / "graph.json").write_text(json.dumps(graph, indent=2), encoding="utf-8")
    (dep / "graph.json").write_text(public, encoding="utf-8")
    monkeypatch.setenv(names.LEGACY_ENV, str(table))
    names.clear_cache()
    try:
        bd.copy_sidecar([archive], tmp_path / "from_archive")
        bd.copy_sidecar([dep], tmp_path / "from_deposit")
    finally:
        monkeypatch.delenv(names.LEGACY_ENV)
        names.clear_cache()
    assert (tmp_path / "from_archive" / "graph.json").read_text() == public
    assert (tmp_path / "from_deposit" / "graph.json").read_text() == public
    bd.copy_sidecar([archive], tmp_path / "without_table")
    assert (tmp_path / "without_table" / "graph.json").read_text() == (archive / "graph.json").read_text()



@pytest.mark.parametrize("role_line", ["tiago_pro\t0\tboot_1\tsealed\tstep\n", "tiago_pro\t0\tboot_1\tpilot\tstep\n",
                                       "tiago_pro\t9\tboot_1\tdevelopment\tstep\n"])
def test_launch_wrapper_refuses_blocks_outside_development(tmp_path, role_line):
    """A deposit folder with blocks that are not development (or that the table does not list) is refused before the
    build: the builder would put them into the folds of the development sessions. Nothing is written."""
    root = _deposit(tmp_path)
    table = tmp_path / "blocks.tsv"
    table.write_text("machine\tblock\tboot\trole\tstratum\n" + role_line)
    out = tmp_path / "launch"
    with pytest.raises(SystemExit, match=r"outside the development sessions.*tiago_pro/2026-08-20_block0 "
                                         r"\((sealed|pilot|not in the blocks table)\)"):
        bl.main(["--data", str(root), "--machines", "tiago_pro", "--with-minimum-support", "--min-column-support",
                 "45", "--min-pre-windows", "1", "--blocks-table", str(table), "--out", str(out)])
    assert not out.exists()
