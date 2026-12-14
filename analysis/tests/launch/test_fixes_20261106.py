"""Defects found by the final trial of the launch.

The checks on the source read the English modules of the package (the frozen test read the old orchestrator folder).
"""
import subprocess
from pathlib import Path

import ros2_anomaly

PKG = Path(ros2_anomaly.__file__).resolve().parent


def test_mlflow_copy_store_tested_and_last_three(tmp_path):
    from ros2_anomaly.tracking import mlflow_copy as cm
    a = tmp_path / "mlruns"
    (a / "0").mkdir(parents=True)
    (a / "0" / "meta.yaml").write_text("x")
    d = tmp_path / "copies"
    for n in range(4):
        (d).mkdir(exist_ok=True)
        (d / f"mlruns_2026010{n}_000000.tar.zst").write_bytes(b"old")
    f = cm.copy_store(a, d)
    assert f.is_file() and not list(d.glob("*.tmp"))
    assert len(list(d.glob("*.tar.zst"))) == 3
    assert subprocess.run(["zstd", "-q", "-t", str(f)]).returncode == 0
    out = tmp_path / "out"
    out.mkdir()
    subprocess.run(["tar", "--zstd", "-xf", str(f), "-C", str(out)], check=True)
    assert (out / "mlruns" / "0" / "meta.yaml").read_text() == "x"


def test_mlflow_copy_does_not_touch_the_store(tmp_path):
    from ros2_anomaly.tracking import mlflow_copy as cm
    a = tmp_path / "mlruns"
    a.mkdir()
    (a / "f").write_text("y")
    cm.copy_store(a, tmp_path / "c")
    assert (a / "f").read_text() == "y"


def test_real_uri_on_the_local_disk():
    t = (PKG / "orchestration" / "launch" / "plan.py").read_text()
    assert 'REAL_URI = "http://127.0.0.1:5000"' in t
    # the tracking module takes its default from the configuration (mlflow_uri, the server of the launch on the
    # analysis server), not from a literal in the code
    assert "DEFAULT_URI = MLFLOW_URI" in (PKG / "tracking" / "mlflow_tracking.py").read_text()


def test_atomic_cache_write_in_the_source():
    b = PKG / "bench"
    t = (b / "measurement_bench.py").read_text()
    assert "f.write_bytes(pickle.dumps(out))" not in t and t.count("write_cache(f, pickle.dumps(out))") == 2
    assert "f.write_bytes(pickle.dumps(d))" not in (b / "r_pretrained.py").read_text()


def test_shared_network_excluded_on_p1_in_simulation():
    t = (PKG / "orchestration" / "launch" / "plan.py").read_text()
    assert 'EXCLUDED_P1 = {("orc_mech_network_g2", "simulation"), ("orc_mech_network_g2", "all_three")}' in t
    assert '(c["family"], ds) not in EXCLUDED_P1' in t


def test_identity_without_seed_equal_across_repeats():
    from ros2_anomaly.orchestration.launch import meter as ML
    a = dict(model="gradient_boosted_trees", hyperparameters="{'n': 3, 'random_state': [0, 1], 'l': 2}")
    b = dict(model="gradient_boosted_trees", hyperparameters="{'n': 3, 'random_state': [2, 3], 'l': 2}")
    c = dict(model="gradient_boosted_trees", hyperparameters="{'n': 4, 'random_state': [2, 3], 'l': 2}")
    assert ML.model_identity(a) == ML.model_identity(b) != ML.model_identity(c)


def test_c_tcn_is_not_thinned():
    from ros2_anomaly.orchestration.launch import thinning
    assert "C5_tcn_max__tiago_pro.npz".startswith(thinning.DO_NOT_THIN)
    assert not "mahalanobis_node_plain__tiago_pro.npz".startswith(thinning.DO_NOT_THIN)


def test_launch_slow_drift_historical_calibration_only():
    t = (PKG / "orchestration" / "worker.py").read_text()
    assert "in the launch the calibration is historical only" in t


def test_plain_metrics_and_names():
    from ros2_anomaly.tracking import mlflow_tracking as TM
    s = {"launch.name_free_quantile_depth_share_outside_44136fa355.CU.p1over3.all.step.catches_beyond_chance": 3.0,
         "launch.x#ab.G.p1over3.all.slow_drift.A10_beyond_chance": 1.0,
         "launch.x.S.p6.all.judgement.false_alarms_per_hour": 9.0}
    assert TM.plain_metrics(s) == {"p1over3/CU/step_catches": 3.0, "p1over3/G/sd_A10": 1.0}
    assert TM.readable_name(dict(model="B1", dataset="tiago_pro", fold="[0, 1]", repetition="2"), {}, "x") == \
        "B1 · tiago_pro · P0 · fold 0-1 · r2"
    assert "Lane sd_g2" in TM.experiment_description("wave/single_launch_orc_sd_g2_all_three_P1")


def test_curves_from_log(tmp_path):
    from ros2_anomaly.orchestration.launch import plan as LP
    f = tmp_path / "x.log"
    # the progress lines as the bench programs of the launch print them (the interface the curves are read from)
    f.write_text("R_A seme 0 piega 1 passo 1000 perdita di controllo 0.15 AUC finestra 0.89 (1 s)\n"
                 "C2 tiago_pro seme 3: 10 nodi\n    C2 passo 5 val 0.1 migliore 0.1\n")
    assert LP.curves_from_log(f) == [("curve/R_A_s0_fold1/loss", 0.15, 1000), ("curve/R_A_s0_fold1/auc", 0.89, 1000),
                                     ("curve/C2_s3/val", 0.1, 5)]


def test_model_description_does_not_loop_forever():
    from ros2_anomaly.tracking import mlflow_tracking as TM
    assert TM.model_description("C1_masked_P37_max_ins") is not None
    assert TM.model_description("A7z_max") is not None
    assert TM.model_description("zzz") == {}


def test_identity_without_seeds_in_the_scalar():
    from ros2_anomaly.orchestration.launch import meter as ML
    a = dict(model="gradient_boosted_trees", hyperparameters="{'n': 3, 'random_state': [0, 1]}",
             scalar="odds del massimo logit sui nodi (media dei logit di riga sui semi [0, 1])")
    b = dict(model="gradient_boosted_trees", hyperparameters="{'n': 3, 'random_state': [2, 3]}",
             scalar="odds del massimo logit sui nodi (media dei logit di riga sui semi [2, 3])")
    assert ML.model_identity(a) == ML.model_identity(b)


def test_database_copy_is_one_file(tmp_path):
    import sqlite3
    from ros2_anomaly.tracking import mlflow_copy as cm
    a = tmp_path / "mlflow_x"
    a.mkdir()
    with sqlite3.connect(a / "mlflow.db") as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("create table runs (id int)")
        c.execute("insert into runs values (1)")
    f = cm.copy_store(a, tmp_path / "c")
    out = tmp_path / "out"
    out.mkdir()
    subprocess.run(["tar", "--zstd", "-xf", str(f), "-C", str(out)], check=True)
    names = sorted(p.name for p in (out / "mlflow_x").iterdir())
    assert names == ["copy.db"], names
    with sqlite3.connect(out / "mlflow_x" / "copy.db") as c:
        assert c.execute("select count(*) from runs").fetchone()[0] == 1


def test_wave_admits_internal_condition(tmp_path, monkeypatch):
    import argparse
    from ros2_anomaly.orchestration.launch import plan as LP
    d = tmp_path / "waves" / "x"
    (d / "state").mkdir(parents=True)
    (d / "outcomes").mkdir()
    (d / "plan.jsonl").write_text('{"signature": "a1", "label": "A"}\n{"signature": "b2", "label": "B"}\n')
    (d / "state" / "campaign.json").write_text('{"terminals": {"internal_condition_not_satisfied": 1}}')
    (d / "outcomes" / "worker_0.jsonl").write_text('{"signature": "a1", "outcome": "ok"}\n'
                                                     '{"signature": "b2", "outcome": "internal_condition_not_satisfied"}\n')
    monkeypatch.setenv("WAVES_ROOT", str(tmp_path / "waves"))
    assert LP.wave_outcome(argparse.Namespace(wave="x", output=str(tmp_path))) == 0
    assert "b2" in (d / "excluded.json").read_text()
    (d / "outcomes" / "worker_0.jsonl").write_text('{"firma": "a1", "esito": "ok"}\n{"firma": "b2", "esito": "fallita"}\n')
    assert LP.wave_outcome(argparse.Namespace(wave="x", output=str(tmp_path))) == 3


def test_downstream_meter_waits_only_for_the_cells_to_finish():
    t = (PKG / "orchestration" / "launch" / "plan.py").read_text()
    assert 'm["depends_terminal"] = list(proto_ids)' in t
    assert "cells_not_finite_" in t
