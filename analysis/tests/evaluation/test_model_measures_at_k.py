"""Tests of ros2_anomaly.evaluation.model_measures_at_k on a small synthetic launch.

fake_launch writes the score files of one configuration on three machines and five folds: in every file a step fault,
a broken correlation fault and a long clean run; in two step runs the level moves at a regime change. The expected table comes from the
launch code of the measures at k of the units run on the same files written with the names of the launch.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import MACHINES
from ros2_anomaly.evaluation.measures_at_k import Context
from ros2_anomaly.evaluation.model_measures_at_k import model_measures, right_node_runs
from ros2_anomaly.evaluation.operating_points import POINT_LABELS

DATA = Path(__file__).resolve().parent / "data"
UNITS = pd.DataFrame([("step", "A", "c1", "S", "S"), ("step", "B", "c1", "K36", "K36"), ("broken_correlation", "A", "c1", "K36", "K23")],
                     columns=["fault_class", "model", "configuration", "rule", "transform_at_k"]).assign(role="candidate", without_names=False)
CHANGES_AT = {0: 10, 1: 20}                       # (machine index) -> window of the regime change of the step run of fold 0


def fake_launch(folder: Path, seed: int = 7):
    """(files, runs, per_run, changes): score files with the keys run, window_id, score, role and info."""
    rng = np.random.default_rng(seed)
    files, runs, rows, changes = {}, {}, [], {}
    for im, m in enumerate(MACHINES):
        for k in range(5):
            names = [f"{m}_f{k}_step", f"{m}_f{k}_corr", f"{m}_f{k}_clean"]
            run, wid, score = [], [], []
            for j, r in enumerate(names):
                w = np.arange(120)
                s = rng.normal(0, 1, 120)
                if j < 2:
                    s[70:100] += rng.uniform(0.5, 3.0)
                if j == 0 and k == 0 and im in CHANGES_AT:
                    s[CHANGES_AT[im]:] += 2.5                      # the level moves at the regime change
                    s[rng.random(120) < 0.05] = np.nan
                run += [r] * 120; wid += list(w); score += list(s)
                runs[r] = dict(machine=m, fold=k, n_prologue=30, start_s=700.0, end_s=1000.0, long_clean=j == 2,
                               fault_class=("step", "broken_correlation", None)[j], run_type=("freeze", "broken_link", "none")[j])
                if j < 2:
                    for rule in ("S", "K36"):
                        for p in POINT_LABELS:
                            rows.append(dict(configuration="c1", rule=rule, repetition=0, run=r, fault_class=runs[r]["fault_class"], point=p,
                                             catch=bool(rng.random() < 0.6), right_process_k1=bool(rng.random() < 0.5)))
            if k == 0 and im in CHANGES_AT:
                changes[names[0]] = CHANGES_AT[im]
            f = folder / f"c1__{m}__r0__f{k}.npz"
            np.savez(f, run=np.array(run), window_id=np.array(wid), score=np.array(score), role=np.array(["judged"] * len(run)),
                     info=np.array(json.dumps({"protocol": "P0", "kept": True, "step": 1})))
            files[("c1", 0, m, k)] = str(f)
    return files, runs, pd.DataFrame(rows), changes


def load(f):
    z = np.load(f, allow_pickle=False)
    role = z["role"].astype(str)
    return dict(info=json.loads(str(z["info"])), role=role, baseline=np.char.endswith(role, "_base"), run=z["run"],
                window_id=z["window_id"], score=z["score"])


def _table(tmp_path, changes=None):
    files, runs, per_run, ch = fake_launch(tmp_path)
    ctx = Context(runs, files, {}, {}, {}, load)
    table, _ = model_measures(UNITS, ctx, right_node_runs(per_run, {"c1"}), ch if changes is None else changes, processes=1)
    return table.to_csv(index=False, float_format="%.6f")


def test_the_measures_are_those_of_the_launch_code(tmp_path):
    assert _table(tmp_path) == (DATA / "model_measures_expected.csv").read_text()


def test_without_the_regime_changes_the_rebased_measures_move(tmp_path):
    got = pd.read_csv(pd.io.common.StringIO(_table(tmp_path, changes={})))
    exp = pd.read_csv(DATA / "model_measures_expected.csv")
    assert (got.filter(like="_not_rebased") == exp.filter(like="_not_rebased")).all().all()
    assert not np.allclose(got["auf1_at_k_node_rebased"], exp["auf1_at_k_node_rebased"])
