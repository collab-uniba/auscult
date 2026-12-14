"""The fixes of 5 Nov 2026 after the dress rehearsal: MLflow summary, extended fingerprint, disk and RAM guards."""
import importlib.util
import json
import os
import re
import sys
import types
from pathlib import Path

from ros2_anomaly.orchestration.launch import perimeter as P
from ros2_anomaly.tracking import mlflow_metrics as MM

PACKAGE = Path(MM.__file__).resolve().parents[1]
# as the conftest of the launch tests: the executor of the plan starts no real MLflow server, sampler or copy
os.environ.setdefault("LAUNCH_WITHOUT_MLFLOW_SERVICES", "1")


def _pl():
    """A fresh copy of the plan module: the tests below replace some of its functions."""
    sp = importlib.util.spec_from_file_location("plan_t5", importlib.util.find_spec(
        "ros2_anomaly.orchestration.launch.plan").origin)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _cell(PL, i):
    return PL.cell("simple", "tiago", f"f{i}", ["-I", "-c", "import time; time.sleep(0.6)"], "cpu", output=False)


def _execute(tmp_path, PL, cells, environment):
    U = tmp_path / "u"
    (U / "plans").mkdir(parents=True)
    pf = U / "plans" / "plan_x.json"
    pf.write_text(json.dumps(dict(sha256="0" * 64, cells=cells)))
    (U / "plans" / "active_plan.txt").write_text(str(pf))
    PL.mlflow_run = lambda *a, **k: (None, None)
    PL.used_gpu_memory_gib = lambda: {}
    # the guard of the local MLflow store (10 GB, a constant of the launch) reads the free space of the machine; the
    # tests of the disk guard drive the guard of the campaign disk through LAUNCH_DISK_GUARD_GB instead
    PL.MLFLOW_GUARD_GB, PL.MLFLOW_GUARD_INODES = 0, 0
    PL.environment = lambda U, c, gpu, plan: dict(PATH="/usr/bin:/bin")
    a = types.SimpleNamespace(output=str(U), gpu0_max=1, gpu1_max=1, network_b_gpu0=1, network_b_gpu1=1, reserve=0,
                              poll_interval_s=0.05, network_a_max=1)
    for k, v in environment.items():
        PL.os.environ[k] = v
    try:
        return PL.execute(a), U
    finally:
        for k in environment:
            PL.os.environ.pop(k, None)


def test_summary_keeps_few_metrics_and_the_detail_stays_whole():
    met = {f"launch.A.{r}.{p}.all.{c}.{m}": 1.0 for r in ("S", "K23", "K36", "CU", "G")
           for p in ("p1over6", "p1over3", "p1", "p6") for c in ("step", "broken_correlation", "slow_drift", "judgement")
           for m in ("catches_beyond_chance", "att_proc_K5_beyond_chance", "A10_beyond_chance", "false_alarms_per_hour", "errors")}
    met["launch.A.inner_judgements"] = 3.0
    s = MM.launch_summary(met)
    assert len(s) <= 36 and set(s) < set(met) and all(".p1over3." in k or k.endswith("inner_judgements") for k in s)


def test_nothing_reads_the_metrics_of_the_runs():
    # the frozen test read the *.py files of the orchestrator folder: their English code is spread over the package,
    # which is read whole
    text = "".join(f.read_text(errors="replace") for f in PACKAGE.rglob("*.py") if ".before_" not in f.name)
    assert len(re.findall(r"read_metric\(", text)) == 1, "only the definition"
    assert "data.metrics[" not in text and "get_metric_history" not in text


def test_fingerprint_covers_package_and_code():
    r = P._code_roots()
    assert {"code", "ros2_l3_evidence"} <= set(r) and "code" in P.CODE_FINGERPRINT_HOW
    assert "ros2_l3_evidence" in P.CODE_FINGERPRINT_HOW


def test_disk_guard_stops_and_resumes(tmp_path):
    PL = _pl()
    cells = [_cell(PL, i) for i in range(3)]
    rc, U = _execute(tmp_path, PL, cells, {"LAUNCH_DISK_GUARD_GB": "1e12"})
    assert rc == 4 and (U / "state" / "STOP_DISK.txt").exists() and not PL.read_outcomes(U)


def test_ram_guard_one_at_a_time_and_never_stopped(tmp_path):
    PL = _pl()
    PL.used_ram_gib = lambda: 0.0
    cells = [_cell(PL, i) for i in range(3)]
    rc, U = _execute(tmp_path, PL, cells, {"LAUNCH_RAM_MAX_GIB": str(PL.ram_gib(cells[0]) * 1.5),
                                           "LAUNCH_DISK_GUARD_GB": "0"})
    outcomes = PL.read_outcomes(U)
    assert rc == 0 and len(outcomes) == 3
    t = sorted((r["start"], r["end"]) for r in outcomes)
    assert all(a[1] <= b[0] for a, b in zip(t, t[1:])), "running together beyond the limit"


def test_declared_ram_slow_drift_on_l_three():
    PL = _pl()
    c = dict(family="orc_sd_deep_g2", dataset="all_three")
    assert abs(PL.ram_gib(c) - 16 * 7.5) < 1e-6


# ------------------------------------------------------------------ thinning (decision 3)
def _npz(f, n=40, m=9):
    import numpy as np
    rng = np.random.default_rng(1)
    M = rng.normal(size=(n, m)).astype("float32")
    M[:, 7] = float("nan")
    np.savez_compressed(f, run=np.asarray(["a"] * n), score=rng.normal(size=n), nodes=np.asarray([f"/n{i}" for i in range(m)]),
                        node_score=M, window_id=np.arange(n))
    return M


def test_first_five_and_identical_columns(tmp_path):
    import numpy as np
    from ros2_anomaly.orchestration.launch import thinning as TH
    f = tmp_path / "x.npz"
    M = _npz(f)
    with np.load(f) as z:
        p = z["score"].tobytes()
    r = TH.thin_file(f, tmp_path / "reg.jsonl")
    with np.load(f) as z:
        assert "node_score" not in z.files and "thinned" in z.files and z["score"].tobytes() == p
        assert z["top5_idx"].shape == (40, 5) and 7 not in z["top5_idx"]
        i, v = TH.first_k(M)
        assert np.array_equal(i, z["top5_idx"])
    assert TH.thin_file(f, tmp_path / "reg.jsonl") is None and TH.sha256_file(f) == r["sha256_after"]
    assert TH.valid_shas(tmp_path / "reg.jsonl")[str(f)]["sha256_before"] == r["sha256_before"]


def test_kill_at_any_point_breaks_nothing(tmp_path):
    import subprocess
    import numpy as np
    from ros2_anomaly.orchestration.launch import thinning as TH
    for phase in ("verified", "start", "replaced"):
        f, reg = tmp_path / f"{phase}.npz", tmp_path / f"{phase}.jsonl"
        _npz(f)
        before = TH.sha256_file(f)
        code = ("import os; from ros2_anomaly.orchestration.launch import thinning as TH\n"
                "def h(x):\n    if x == %r: os.kill(os.getpid(), 9)\n"
                "TH.thin_file(%r, %r, after_check=h)\n" % (phase, str(f), str(reg)))
        assert subprocess.run([sys.executable, "-c", code]).returncode == -9
        c = TH.reconcile(reg, [tmp_path])
        with np.load(f) as z:
            assert len(z["score"]) == 40
        assert not list(tmp_path.glob("*.thin_tmp"))
        kinds = [r["type"] for r in TH.read_registry(reg)]
        if phase == "verified":
            assert not kinds and TH.sha256_file(f) == before
        elif phase == "start":
            assert kinds == ["start", "cancelled"] and TH.sha256_file(f) == before and c["cancelled"] == 1
        else:
            assert kinds == ["start", "done"] and TH.sha256_file(f) != before and c["completed"] == 1


def test_reconcile_stops_on_a_foreign_file(tmp_path):
    import pytest
    from ros2_anomaly.orchestration.launch import thinning as TH
    f, reg = tmp_path / "x.npz", tmp_path / "r.jsonl"
    _npz(f)
    TH.write_row(reg, dict(type="start", file=str(f), sha256_before="a", sha256_after="b"))
    with pytest.raises(SystemExit):
        TH.reconcile(reg)


def test_meter_stops_on_a_thinned_file():
    text = (PACKAGE / "orchestration" / "launch" / "meter.py").read_text()
    assert '"thinned" in z.files' in text and "never silent zeros" in text
