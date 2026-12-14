"""Controls of group 3 in the single launch.

Four controls of the floors of the screening (ros2_anomaly.orchestration.floors) brought onto the launch meter: per-run files in the format of measurement_bench.write, judged by the launch meter like every configuration, role «check» (the roles of the launch plan), never candidates in the launch selection (ros2_anomaly.orchestration.launch.selection).

  run-fitted  (without --fold, fitted on the run, no label read)
    clock                score = index of the window in the run (floors.stopwatch_score_floor)
    steadiness           log of the ratio between the expanding causal deviation and the rolling one over 6 windows,
                         sum over the columns of the node, maximum over the nodes (formula of floors.stillness_floor,
                         in wide form)
  positional  (with --fold annidati: supervised, they read the labels of the pool runs ONLY, B.labels)
    positional_oracle  template, as a fraction of the recording, of the labels of the pool (floors.leave_out_template)
    blind_decider       1 where the template is at least the threshold of the operational criterion, 0 elsewhere
                         (floors.blind_decider_floor)

Deterministic: one repeat, seed 0. Usage: python -m ros2_anomaly.bench.s_launch_controls adattati|posizionali
--dataset tiago [--fold annidati].
"""
import sys

import numpy as np
import pandas as pd

from ros2_anomaly.bench import measurement_bench as B

RUN_FITTED = ("clock", "steadiness")
POSITIONAL = ("positional_oracle", "blind_decider")
STILLNESS_WINDOW = 6


def node_stillness(v):
    """floors.stillness_floor for the columns of one node: expanding deviation with at least 6 finite values,
    rolling deviation over the last 6 rows with at least 3, ddof 1; log((expanding + 1e-9) / (rolling + 1e-9)) with
    NaN to 0, sum over the columns."""
    df = pd.DataFrame(np.asarray(v, float))
    expanding = df.expanding(min_periods=6).std().to_numpy()
    rolling = df.rolling(STILLNESS_WINDOW, min_periods=3).std().to_numpy()
    r = np.log((np.nan_to_num(expanding, nan=0.0) + 1e-9) / (np.nan_to_num(rolling, nan=0.0) + 1e-9))
    return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0).sum(axis=1)


def stillness(r):
    node = np.array(r.node)
    nodes = sorted(set(r.node))
    S = np.stack([node_stillness(r.z[:, node == n]) for n in nodes], axis=1)[r.idx]
    return S.max(axis=1), (S, nodes)


# The scalar and how texts, catalogue_role and pool_in_sample are written into the npz info: they stay as they are.
def run_fitted(ds):
    with B.cell(list(RUN_FITTED), ds):
        data = B.load(ds)
        stopwatch = {k: np.asarray(r.idx, float) for k, r in data.items()}
        st, nd = {}, {}
        for k, r in data.items():
            st[k], nd[k] = stillness(r)
        B.write("clock", ds, stopwatch, scalar="index of the window in the run (score_clock_floor)",
                calibration_pool_in_sample=False, attribution="not_attributed", catalogue_role="control",
                how="does not read the data: only the position of the window")
        B.write("steadiness", ds, st, scalar="maximum over the nodes of the steadiness (floors.floor_steadiness)",
                calibration_pool_in_sample=False, nodes=nd, attribution="node", check=B.check_max(empty=0.0),
                how="steadiness of the node, sum over its columns", catalogue_role="control")


def positional(ds):
    from ros2_anomaly.orchestration import floors as FL                                      # noqa: PLC0415
    threshold = float(FL._operational_criterion()[1])
    folds = B.fold_sets()
    if folds == [None]:
        raise SystemExit("STOP: the positional controls read the labels of the pool: --fold annidati is required")
    for T in folds:
        B.set_folds(T)
        with B.cell(list(POSITIONAL), ds, supervised=True):
            data = B.load(ds)
            others = [(B.labels(r) == 1).astype(float) for r in data.values() if r.role == "calibration_pool"]
            if not others:
                raise SystemExit(f"STOP {ds} {B.fold_label()}: empty pool, the template would be all zero")
            oracle, dec = {}, {}
            for k, r in data.items():
                if r.role == "calibration_pool":
                    continue
                tmpl = FL.leave_out_template(others, len(r.z), "fraction")[r.idx]
                oracle[k], dec[k] = tmpl.astype(float), (tmpl >= threshold).astype(float)
            B.write("positional_oracle", ds, oracle, scalar="template as a fraction of the labels of the pool",
                    supervised=True, calibration_pool_in_sample=False, attribution="not_attributed",
                    how="does not read the data of the run: only its length", catalogue_role="control")
            B.write("blind_decider", ds, dec, scalar=f"template >= {threshold} (operating criterion)",
                    supervised=True, calibration_pool_in_sample=False, attribution="not_attributed",
                    how="does not read the data of the run: only its length", catalogue_role="control")


if __name__ == "__main__":
    sys.argv = B.options(sys.argv)
    which = [x for x in sys.argv[1:] if x in ("adapted", "positional")]
    if len(which) != 1:
        raise SystemExit("usage: python -m ros2_anomaly.bench.s_launch_controls adattati|posizionali --dataset DS "
                         "[--fold annidati]")
    for ds in B.DATASET:
        (run_fitted if which[0] == "adapted" else positional)(ds)
        print("written", which[0], ds, flush=True)
