"""The column switch: the five column sets, and nothing changes under the set of the launch."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.detectors.broken_correlation import column_sets as CS


def test_the_sets_hold_13_20_23_16_15_columns():
    assert {k: CS.columns_of(k) for k in CS.LABELS} == {"S0": 13, "S1": 20, "S2": 23, "S3": 16, "S4": 15}
    assert CS.name_of("S0") == "v1_launch" and CS.name_of("S2") == "s2_all" and CS.name_of("s3_take") == "s3_take"
    with pytest.raises(ValueError):
        CS.name_of("S5")


def test_no_set_holds_a_forbidden_column_and_every_set_holds_v1():
    for cols in CS.column_sets().values():
        assert "io_write_kbs" not in cols and not any(c.startswith("d30_") for c in cols)
        assert set(CS.V1_EFFECTIVE) <= set(cols)
    assert CS.S2_ALL[:len(CS.S1_V2)] == CS.S1_V2


def test_the_launch_set_changes_nothing(monkeypatch):
    from ros2_anomaly.bench import i_input_variants as I
    wide = pd.DataFrame({"node_name": ["/a", "/b"], "psutil_owner": ["/a", "/a"], "majflt_per_s": [1.0, 1.0]})
    for value in (None, "v1_launch", "v1", "v2"):
        if value is None:
            monkeypatch.delenv("BENCH_SET", raising=False)
        else:
            monkeypatch.setenv("BENCH_SET", value)
        assert CS.mask_faults(wide, ("majflt_per_s",)) is wide
    assert I.extra_active(metric_set="v1_launch") == [] and I.extra_active(True, "v1_launch") == []
    assert I.LAUNCH_METRIC_SETS["v1_launch"] == CS.V1_LAUNCH


def test_the_page_faults_stay_on_the_row_of_the_owner(monkeypatch):
    monkeypatch.setenv("BENCH_SET", "s1_v2")
    wide = pd.DataFrame({"node_name": ["/a", "/b", "/c"], "psutil_owner": ["/a", "/a", ""],
                         "majflt_per_s": [1.0, 2.0, 3.0], "minflt_per_s": [4.0, 5.0, 6.0], "cb_count": [7.0, 8.0, 9.0]})
    out = CS.mask_faults(wide, CS.S1_V2)
    assert np.isnan(out.loc[1, "majflt_per_s"]) and np.isnan(out.loc[1, "minflt_per_s"])
    assert out.loc[0, "majflt_per_s"] == 1.0 and out.loc[2, "minflt_per_s"] == 6.0
    assert out.cb_count.tolist() == [7.0, 8.0, 9.0]
    assert CS.mask_faults(wide, CS.S3_TAKE) is wide          # a set without page faults
    monkeypatch.setenv("BENCH_SET", "v1_launch")
    assert CS.mask_faults(wide, CS.S1_V2) is wide


def test_the_extra_columns_of_a_wider_set():
    from ros2_anomaly.bench import i_input_variants as I
    assert I.extra_active(metric_set="s4_take_min") == ["take_lat_p95_us", "cb_min_us"]
    assert I.extra_active(True, "s4_take_min") == []
    assert I.extra_active(True, "s2_all") == ["majflt_per_s", "minflt_per_s", "vms_mb_mean", "rss_mb_max"]


def test_the_scheduler_resolves_the_sets():
    from ros2_anomaly.orchestration import scheduler as S
    counts = {n: (len(S.resolve_metrics(n, True)), len(S.resolve_metrics(n, False)))
              for n in ("v1", "s1_v2", "s2_all", "s3_take", "s4_take_min")}
    assert counts == {"v1": (21, 15), "s1_v2": (26, 20), "s2_all": (29, 23), "s3_take": (24, 18), "s4_take_min": (23, 17)}
    with pytest.raises(KeyError):
        S.resolve_metrics("s9", True)


def test_the_name_free_columns(monkeypatch):
    cols = ["cb_count", "take_count", "r_pub_cb", "global_cpu_pct"]
    monkeypatch.delenv("NAME_FREE_SET", raising=False)
    assert CS.name_free_columns(cols) is cols
    monkeypatch.setenv("NAME_FREE_SET", "v1_launch")
    assert CS.name_free_columns(cols) == ["cb_count", "r_pub_cb"]
    monkeypatch.setenv("NAME_FREE_SET", "s1_v2")
    assert CS.name_free_columns(cols) == ["cb_count", "take_count", "r_pub_cb"]


def _in_child(code: str, bench_set: str | None) -> str:
    env = dict(os.environ)
    env.pop("BENCH_SET", None)
    if bench_set is not None:
        env["BENCH_SET"] = bench_set
    return subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True).stdout.strip()


@pytest.mark.parametrize("bench_set,expected", [(None, ["v1", 21]), ("v1_launch", ["v1", 21]), ("s1_v2", ["s1_v2", 26])])
def test_the_step_lane_and_the_plan_read_the_set(bench_set, expected):
    code = ("import json; from ros2_anomaly.orchestration import run_step as R, plan as P; "
            "print(json.dumps([P.launch_metric_set(), len(R.ALLOW)]))")
    assert json.loads(_in_child(code, bench_set)) == expected


def test_a_lane_cell_takes_the_set(monkeypatch):
    from ros2_anomaly.alarms import moving_reference as MR
    from ros2_anomaly.orchestration import scheduler as S
    ch = dict(metric_set="v1", metric_allowlist=list(S.resolve_metrics("v1", True)), model="m")
    cell = {MR.CELL_KEYS["call"]: ch, "signature": "x"}
    monkeypatch.setenv("BENCH_SET", "s3_take")
    new_ch, new_cell = MR._cell_with_column_set(ch, cell, "s3_take", "cell.json")
    assert new_ch["metric_set"] == "s3_take" and tuple(new_ch["metric_allowlist"]) == S.resolve_metrics("s3_take", True)
    assert new_cell[MR.CELL_KEYS["call"]] is new_ch and ch["metric_set"] == "v1"
    without = dict(ch, metric_allowlist=list(S.resolve_metrics("v1", False)))
    assert tuple(MR._cell_with_column_set(without, cell, "s3_take", "c")[0]["metric_allowlist"]) == S.resolve_metrics("s3_take", False)
    with pytest.raises(SystemExit):
        MR._cell_with_column_set(dict(ch, metric_allowlist=["cb_count"]), cell, "s3_take", "c")
    monkeypatch.setenv("BENCH_SET", "s1_v2")
    with pytest.raises(SystemExit):
        MR._cell_with_column_set(ch, cell, "s3_take", "c")
    assert MR.column_set_name(None) == "v1_launch" and MR.column_set_name("S4") == "s4_take_min"
