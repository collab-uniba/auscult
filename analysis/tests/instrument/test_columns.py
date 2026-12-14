"""Tests of the measurements of the columns on one synthetic fault run.

The run has 120 windows, a prologue of 60, a fault on windows 60 to 89; the target `/move_group` shares its process
with `/move_group_private`, which owns the process columns; a dummy node `/corr_probe` writes to disk only inside
the fault; the target's callback count drops in the fault, and a ratio of the publication and callback counts of
`/pub_node` moves while each count stays in its band. The expected values were computed on the same rows by the
analysis that produced the measurements of the paper.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.reproduce import columns as C

NODES = ["/move_group", "/move_group_private", "/pub_node", "/corr_probe", "/quiet"]
PID = {"/move_group": 100, "/move_group_private": 100, "/pub_node": 200, "/corr_probe": 300, "/quiet": 400}
RUN = dict(run="block1__01_freeze_stack_node", machine="simulation", anomaly_type="freeze_stack_node", route="stack_node",
           target_name="/move_group", start_seconds=600.0, end_seconds=900.0, release=None, n_pre_windows=60, first_window_id=0,
           long_clean=False, sham=False)


def synthetic_session(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(120):
        fault = 60 <= w < 90
        for n in NODES:
            r = {c: np.nan for c in C.ALL}
            r.update(window_id=w, node_name=n, pid=PID[n], psutil_owner=("/move_group_private" if n == "/move_group" else ""))
            if n != "/quiet":
                r["cb_count"] = float(rng.poisson(50) if not (fault and n == "/move_group") else rng.poisson(5))
                r["cb_mean_us"] = float(rng.normal(200, 10))
                r["cb_std_us"], r["cb_min_us"] = float(rng.normal(30, 2)), float(rng.normal(80, 5))
                r["cb_max_us"], r["cb_p95_us"], r["cb_p99_us"] = (float(rng.normal(400, 20)), float(rng.normal(300, 15)),
                                                                  float(rng.normal(350, 15)))
                r["cb_cpu_time_us"] = r["cb_count"] * r["cb_mean_us"]
                r["take_count"] = r["cb_count"] + float(rng.integers(0, 2))
                r["pub_count"] = float(rng.poisson(40) + (15 if fault and n == "/pub_node" else 0))
                r["take_lat_mean_us"], r["take_lat_p95_us"], r["take_lat_max_us"] = (
                    float(rng.normal(50, 5)), float(rng.normal(90, 8)), float(rng.normal(150, 10)))
            if n != "/move_group":
                r["cpu_pct_mean"], r["cpu_pct_max"] = float(rng.normal(5, 0.5)), float(rng.normal(8, 0.8))
                r["rss_mb_mean"] = float(100 + 0.01 * w + rng.normal(0, 0.01))
                r["rss_mb_max"] = r["rss_mb_mean"] + float(abs(rng.normal(0, 0.005)))
                r["vms_mb_mean"], r["num_threads_mean"] = 900.0, 12.0
                r["io_write_kbs"] = 4.0 if (n == "/corr_probe" and fault and w % 3 == 0) else 0.0
                r["vol_ctx_per_s"], r["invol_ctx_per_s"] = float(rng.normal(20, 2)), float(rng.normal(5, 0.5))
                r["majflt_per_s"], r["minflt_per_s"] = 0.0, float(rng.poisson(1))
            for c in C.MACHINE:
                r[c] = 10.0 + w * 0.001
            if r.get("cb_count") and not np.isnan(r["cb_count"]):
                r["r_pub_cb"] = r["pub_count"] / max(r["cb_count"], 1.0)
                r["r_p95_mean"], r["r_std_mean"] = r["cb_p95_us"] / r["cb_mean_us"], r["cb_std_us"] / r["cb_mean_us"]
                r["r_max_p95"] = r["cb_max_us"] / r["cb_p95_us"]
            rows.append(r)
    d = pd.DataFrame(rows)
    for c in C.ALL:
        d[c] = d[c].astype(np.float32)
    for c in ("node_name", "psutil_owner"):
        d[c] = d[c].astype("category")
    d["attribution_source"] = pd.Categorical(["cb=lttng_ust"] * len(d))
    return d[["window_id", "node_name", "pid", "psutil_owner", "attribution_source"] + C.ALL]


@pytest.fixture(scope="module")
def session():
    return synthetic_session()


def test_labels_of_the_meter(session):
    w = np.sort(session.window_id.unique())
    E = C.labels(RUN, w)
    assert (E["n_ref"], int(E["ref"].sum()), int(E["judged"].sum()), int(E["fault"].sum())) == (36, 35, 24, 30)
    assert int(E["tail"].sum()) == 23 and int(E["grey"].sum()) == 6


def test_target_response(session):
    r = C.target_response(session, RUN)
    st = r["roles"]["target"]["stats"]
    k = C.ALL.index("cb_count")
    assert r["target_in_graph"] and r["roles"]["target"]["process_windows_from_another_row"] == 120
    assert (bool(st["strong"][k]), float(st["z"][k]), float(st["auc"][k])) == (True, -5.935518683394038, 0.0)
    assert r["process_mates"] == 1 and int(r["mates_strong"][C.ALL.index("r_pub_cb")]) == 0
    assert [C.ALL[i] for i in np.where(st["strong"])[0]] == EXPECTED_STRONG
    assert np.any(r["machine_strong"])          # the machine columns drift linearly along the synthetic run


EXPECTED_STRONG = ["cb_count", "cb_cpu_time_us", "take_count", "rss_mb_mean", "rss_mb_max", "global_cpu_pct",
                   "global_ram_pct", "global_ram_avail_mb", "load_avg_1m", "load_avg_5m", "r_pub_cb"]


def test_blind_spot_category(session):
    b = C.blind_spot(C.target_response(session, RUN))
    assert (b["category"], b["process_category"], b["final"]) == ("metric_set", "metric_set", "metric_set")
    assert b["process_left_out_columns"] == "cb_cpu_time_us take_count rss_mb_max"


def test_disk_write_oracle(session):
    run = dict(RUN, anomaly_type="node_cpu_runaway", route="dummy_node", target_name="/corr_probe")
    o = C.disk_write_oracle(session, run)
    assert (o["target_is_dummy"], o["oracle_on_target"], o["oracle_nodes"], o["oracle_on_dummy_nodes"]) == (True, True, 1, 1)


def test_clean_exceedances(session):
    rows = {r["column"]: r for r in C.clean_exceedances(session, RUN)}
    assert rows["cb_count"]["series_judged"] == 4 and rows["majflt_per_s"]["series_judged"] == 4
    assert rows["majflt_per_s"]["exceedances_per_window"] == 0.0
    assert rows["cb_count"]["exceedances_per_window"] == EXPECTED_EXCEEDANCES["cb_count"]
    assert rows["cpu_pct_mean"]["exceedances_per_window"] == EXPECTED_EXCEEDANCES["cpu_pct_mean"]
    assert rows["minflt_per_s"]["series_judged_with_copies"] == 4


EXPECTED_EXCEEDANCES = {"cb_count": 1.875, "cpu_pct_mean": 1.4999999999999998}


def test_exceedances_per_set(session):
    per_run = pd.DataFrame(C.clean_exceedances(session, RUN) + C.clean_exceedances(session, dict(RUN, run="b2")))
    s = C.exceedances_per_set(per_run).set_index("set")
    assert list(s.index) == list(C.SETS) and s.loc["metric_set", "columns"] == 19
    assert s.loc["metric_set", "growth_over_metric_set"] == 0.0
    assert s.loc["all_twenty_three", "series_judged_median"] > s.loc["twenty", "series_judged_median"]


def test_within_node_spearman(session):
    run = dict(RUN, long_clean=True)
    nodes, Xc = C.clean_windows_of_session(session, run)
    med, n = C.within_node_spearman(C.spearman_matrices(nodes, Xc))
    assert med.loc["cb_cpu_time_us", "cb_count"] == EXPECTED_SPEARMAN
    assert int(n.loc["cb_count", "cb_mean_us"]) == 4 and np.isnan(med.loc["vms_mb_mean", "cb_count"])


EXPECTED_SPEARMAN = 0.9427883093253193


def test_busy_time_identity_and_page_faults(session):
    ok, rows = C.busy_time_identity(session)
    assert (ok, rows) == (480, 480)
    z = C.page_fault_zeros([session])
    assert z["majflt_per_s_zero_share"] == 1.0 and z["majflt_per_s_rows"] == 480


def test_page_fault_sample_is_reproducible():
    names = {"simulation": [f"s{i:02d}" for i in range(40)], "tiago": [f"t{i:02d}" for i in range(10)]}
    a, b = C.page_fault_sample(names), C.page_fault_sample(names)
    assert a == b and len(a["simulation"]) == 25 and sorted(a["tiago"]) == names["tiago"]


def test_measure_sessions_and_summary(session):
    sessions = [dict(machine="simulation", session="s", kind="fault", run=RUN, load=lambda: session),
                dict(machine="simulation", session="b", kind="baseline", run=None, load=lambda: session)]
    res = C.measure_sessions(sessions, {"simulation": [session]})
    s = C.summary(res)
    assert s["fault_runs"] == 1 and s["fault_runs_per_class"] == {"Step": 1}
    assert s["step_seen_by_the_metric_set"] == 1 and s["only_left_out_column"] == 0
    assert s["busy_time_identity_share"] == {"simulation": 1.0}
