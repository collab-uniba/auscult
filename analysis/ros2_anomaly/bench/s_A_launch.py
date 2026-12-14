"""Family A of the external pre-trained models in the single launch.

Fitted on the run: pre-trained weights (Chronos 2, Toto, MOMENT) never touched, forecast or reconstruction on the reference of the run itself; no --fold, one file per dataset and configuration (all the development runs judged), written with measurement_bench.write -> write_launch under BENCH_SET=v1_launch (no io_write_kbs, no d30_*: measurement_bench.load stops them). The historical scripts (s_A_A1 ... s_A_A7) stay as they are: their functions are imported here, with three differences: (1) the card is the one given by the executor of the launch (CUDA_VISIBLE_DEVICES 0 or 1, not only 1), (2) no meter downstream (in the launch the meter is ros2_anomaly.orchestration.launch.meter), (3) every variant also writes the node score (attribution, as A6 in the historical runs).
Usage: python -m ros2_anomaly.bench.s_A_launch A1|A2|A3|A4|A5|A6|A7z --dataset tiago [--seed 2 --repetition 1]
  A2 reads the caches chronos_uni (A3) and chronos_multi (A1): those two cells first.
  A6 (Toto) samples: the cell is a repeat r with the seeds (2r, 2r+1); the forecasts of every seed run in the Toto environment with torch.manual_seed(seed), cache toto_s<seed>; the ensemble of the two seeds is the mean of the 21 quantiles of the two seeds, then the scores once only (seed «ins:2r,2r+1» in the file).
  A7z: MOMENT-1-large WITHOUT fine-tuning (causal reconstruction as R4, functions of s_A_A7_moment). The fine-tuning of A7 on the references of the pool is not fitted on the run: it belongs to the fitting axes, not here.
Excluded (not silently): A7 fine-tuned (see above; its cache moment_a7_<SEQ> does not carry the set of folds, and between two sets of folds the forecast of a model fine-tuned also on the judged run would be needed), R1-R6 of r_pretrained (R1 = A3_R1 on the same forecasts, R2 = A4 without the recent rows, R3 fine-tuned in pool, R4 = A7z, R6 trained).
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

from ros2_anomaly.bench import s_A_common as A
from ros2_anomaly.config import REPO_ROOT, TOTO_PYTHON

B = A.B
TOTO_PY = os.environ.get("TOTO_PY", str(TOTO_PYTHON))
CARDS = ("0", "1")
VARIANTS = {"A1": ["A1_max", "A1_top5", "A1_A3_max", "A1_A3_top5"],
            "A3": ["A3_p1_max", "A3_p1_top5", "A3_p025_max", "A3_p025_top5", "A3_R1_max", "A3_R1_top5"],
            "A4": ["A4_max", "A4_top5", "A4_A3_max", "A4_A3_top5"],
            "A2": [f"A2_{s}_{a}_{b}" for s in ("uni", "multi") for a, b in (("bonf", "b025"), ("cauchy", "b025"),
                                                                          ("bonf", "b1"))],
            "A5": ["A5_max", "A5_top5"],
            "A6": ["A6_max", "A6_top5", "A6_A3_max", "A6_A3_top5", "A6_A2_bonf_b025"],
            "A7z": ["A7z_max", "A7z_top5", "A7z_A3_max", "A7z_A3_top5"]}
STOCHASTIC = ("A6",)


def launch_gpu(limit_gb=20.0):
    """A.gpu of the launch: one single card, the one given by the executor; at most 20 GB as in the historical runs."""
    import torch
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if v not in CARDS or not torch.cuda.is_available():
        raise SystemExit(f"STOP: one single card is required (CUDA_VISIBLE_DEVICES 0 or 1), there is {v!r}")
    tot = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit_gb / tot), 0)
    return torch


def _peak():
    try:
        import torch
        return round(torch.cuda.max_memory_reserved() / 2**30, 3) if torch.cuda.is_initialized() else 0.0
    except Exception:  # noqa: BLE001
        return None


# The dicts of nd are the keyword arguments of B.write for the attribution: their keys ("nodes", "check", ...) are
# the parameter names of measurement_bench.write; the `how` texts are written into the npz info and stay as they are.
def _series(var, nd, prefix, run, r, S):
    """One family of series scores S (rows, series): max and top5, with the node score maximum of the series."""
    M = A.series_to_nodes(r, S)
    for k, v in A.reduce_series(S).items():
        name = f"{prefix}{k}"
        var.setdefault(name, {})[run] = v
        nd.setdefault(name, dict(A.SERIES_ATTR[k], nodes={}))["nodes"][run] = M


def _a2(var, nd, name, run, r, c, beta_min, which=("bonf", "cauchy")):
    s, (M, names), ctl = A.a2_scores(r, c, beta_min, with_nodes=True)
    for agg in which:
        var.setdefault(name.format(agg=agg), {})[run] = s[agg]
        d = nd.setdefault(name.format(agg=agg), dict(attribution="node", nodes={}, check={},
                                                     how="-log p of the Cauchy combination of the metrics of the node"))
        d["nodes"][run] = (M, names)
        d["check"][run] = ctl if agg == "bonf" else None
    return s


def _chronos(cache_name, function, data, ds, contexts_of=A.sliding_contexts):
    pipe = A.load_chronos()
    return A.forecasts(cache_name, ds, function, pipe, data, contexts_of=contexts_of)


def compute(which, ds, data):
    """{variant: {run: window}}, {variant: arguments of B.write for the attribution}, extra info."""
    var, nd, info = {}, {}, {}
    if which in ("A1", "A3", "A4"):
        if which == "A1":
            cache, sec = _chronos("chronos_multi", A.chronos_multi, data, ds)
            fam = lambda r, c: (("A1_", A.p_interval(r, c)), ("A1_A3_", A.p_conformal(r, c, 1.0)))  # noqa: E731
        elif which == "A3":
            cache, sec = _chronos("chronos_uni", A.chronos_uni, data, ds)
            fam = lambda r, c: (("A3_p1_", A.p_conformal(r, c, 1.0)), ("A3_p025_", A.p_conformal(r, c, 0.25)),  # noqa: E731
                                ("A3_R1_", A.p_interval(r, c)))
        else:
            from ros2_anomaly.bench import s_A_A4_anchored_recent as A4  # noqa: PLC0415
            cache, sec = _chronos("chronos_a4", A.chronos_uni, data, ds, contexts_of=A4.contexts_a4)
            fam = lambda r, c: (("A4_", A.p_interval(r, c)), ("A4_A3_", A.p_conformal(r, c, 1.0)))  # noqa: E731
        for run, r in data.items():
            for pref, S in fam(r, cache[run]):
                _series(var, nd, pref, run, r, S)
        info["forecast_seconds"] = round(sec, 1)
    elif which == "A2":
        for source in ("uni", "multi"):
            for run, r in data.items():
                c = A.read_cache(f"chronos_{source}", ds, run, r.columns)
                if c is None:
                    raise SystemExit(f"STOP: the cache chronos_{source} of {ds} {run} is missing: the cells A3 and A1 first")
                _a2(var, nd, f"A2_{source}_{{agg}}_b025", run, r, c, 0.25)
                _a2(var, nd, f"A2_{source}_{{agg}}_b1", run, r, c, 1.0, which=("bonf",))
    elif which == "A5":
        from ros2_anomaly.bench import s_A_A5_embeddings as A5  # noqa: PLC0415
        pipe = A.load_chronos()
        for run, r in data.items():
            rows = np.arange(A5.LW, int(r.idx.max()) + 1)
            E = A5.embeddings(pipe, r, rows)
            S = A5.knn_scores(r, E, rows)                       # already per node, in the order of per_node
            names = list(A.per_node(r))
            for k, v in A.reduce_series(S).items():
                var.setdefault(f"A5_{k}", {})[run] = v
                d = nd.setdefault(f"A5_{k}", dict(attribution="node", nodes={}, check=B.check_max()
                                                  if k == "max" else None,
                                                  how=("kNN distance of the node in the reference" if k == "max" else
                                                       "kNN distance of the node; the window is the mean of the 5 nodes "
                                                       "with the highest score")))
                d["nodes"][run] = (np.nan_to_num(S, nan=0.0, posinf=1e6), names)
            del E
    elif which == "A6":
        q = _toto(ds, data)
        for run, r in data.items():
            c = q[run]
            _series(var, nd, "A6_", run, r, A.p_interval(r, c))
            _series(var, nd, "A6_A3_", run, r, A.p_conformal(r, c, 1.0))
            _a2(var, nd, "A6_A2_{agg}_b025", run, r, c, 0.25, which=("bonf",))
        info["seed_ensemble"] = "mean of the 21 forecast quantiles of the two seeds, then the scores once"
    elif which == "A7z":
        from ros2_anomaly.bench import s_A_A7_moment as A7  # noqa: PLC0415
        model = A7.load_moment().eval()
        for run, r in data.items():
            cache_name = f"moment_zero_{A7.SEQ}"
            c = A.read_cache(cache_name, ds, run, r.columns)
            if c is None:
                rows = np.arange(A.MIN_REF_ROW, int(r.idx.max()) + 1)
                # the keys are the npz keys of the cache file
                c = {"rows": rows, "res": A7.causal_reconstruction(model, r, rows)}
                A.save_cache(cache_name, ds, run, r.columns, **c)
            res_t = c["res"][A.rows_of(c, r.idx)]
            res_r = c["res"][A.rows_of(c, np.arange(A.MIN_REF_ROW, r.n_ref))]
            scale = np.maximum(np.quantile(res_r, 0.9, axis=0), A7.FLOOR_A7)
            _series(var, nd, "A7z_", run, r, res_t)
            _series(var, nd, "A7z_A3_", run, r, res_t / scale[None, :])
        info.update(seq=A7.SEQ, tuning="none (pretrained weights)")
    else:
        raise SystemExit(f"STOP: model {which!r}; known {sorted(VARIANTS)}")
    if sorted(var) != sorted(VARIANTS[which]):
        raise SystemExit(f"STOP: {which} wrote {sorted(var)}, expected {VARIANTS[which]}")
    return var, nd, info


def _toto(ds, data):
    """Forecasts of Toto for the two seeds of the repeat, in the Toto environment (one process per seed), and mean of
    the quantiles. The z are exported into the folder of the cell (never a folder shared by two cells)."""
    if B.SEED is None or B.REPEAT is None:
        raise SystemExit("STOP: A6 samples: --seed 2r and --repetition r are required")
    seeds = (int(B.SEED), int(B.SEED) + 1)
    if seeds[0] != 2 * int(B.REPEAT):
        raise SystemExit(f"STOP: A6 repeat {B.REPEAT} with the seed {B.SEED}: the seeds are (2r, 2r+1)")
    zdir = B.OUTPUT_DIR / "z_export"
    zdir.mkdir(parents=True, exist_ok=True)
    for run, r in data.items():
        nodes = {n: k for k, n in enumerate(dict.fromkeys(r.node))}
        np.savez(zdir / f"{run}.npz", z=r.z, n_ref=r.n_ref, idx=r.idx, rows=A.forecast_rows(r),
                 node=np.array([nodes[n] for n in r.node]),
                 columns=np.array(B.I.check_columns(B.METRIC_SET, list(r.columns)), dtype=str))
    out = {}
    for s in seeds:
        tdir = A.a_folder(f"toto_s{s}", ds)
        root = B.OUTPUT_DIR / f"root_toto_s{s}"                 # the Toto folder lookup of s_A_A6_toto reads here
        (root / "cache_measures_A").mkdir(parents=True, exist_ok=True)
        (root / "cache_measures_A" / f"folders_A6_{B.METRIC_SET}.json").write_text(
            json.dumps({ds: {"z_export": str(zdir), "toto": str(tdir)}}, indent=1))
        # The Toto environment runs in isolated mode (-I) and has not installed this package: the code puts the
        # repository root on its path, as the launch put the bench folder there.
        code = (f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); import torch; torch.manual_seed({s}); "
                f"from ros2_anomaly.bench import s_A_A6_toto as T; T.log = lambda m: print(m, flush=True); "
                f"T.forecasts([{ds!r}]); "
                f"print('PEAK_GIB', round(torch.cuda.max_memory_reserved() / 2**30, 3), flush=True)")
        env = dict(os.environ, BENCH_ROOT=str(root), HF_HUB_OFFLINE="1")
        t0 = time.time()
        p = subprocess.run([TOTO_PY, "-I", "-c", code], env=env, cwd=str(REPO_ROOT), capture_output=True, text=True)
        sys.stdout.write(p.stdout)
        sys.stderr.write(p.stderr)
        if p.returncode:
            raise RuntimeError(f"A6 toto forecasts seed {s}: rc {p.returncode}: {p.stderr[-800:]}")
        print(f"A6 {ds} seed {s}: forecasts in {time.time() - t0:.0f} s", flush=True)
        for run, r in data.items():
            c = A.read_cache(f"toto_s{s}", ds, run, r.columns)
            if c is None:
                raise SystemExit(f"STOP: the cache toto_s{s} of {ds} {run} is missing")
            if run in out:
                if not np.array_equal(out[run]["rows"], c["rows"]):
                    raise SystemExit(f"STOP: {run}: rows differ between the two seeds")
                out[run]["q"] = (out[run]["q"] + c["q"]) / 2.0
            else:
                out[run] = {"rows": c["rows"], "q": c["q"].astype(np.float64)}
    return out


def main(argv):
    argv = B.options(argv)
    if len(argv) != 2 or argv[1] not in VARIANTS:
        raise SystemExit(f"usage: python -m ros2_anomaly.bench.s_A_launch {'|'.join(VARIANTS)} --dataset L_x "
                         f"[--seed 2r --repetition r]")
    which = argv[1]
    if not B.is_launch(B.DATASET):
        raise SystemExit("STOP: s_A_launch is only for the launch datasets (launch registry)")
    if B.REQUESTED_FOLDS:
        raise SystemExit("STOP: family A is fitted on the run: no --fold")
    if (which in STOCHASTIC) != (B.SEED is not None):
        raise SystemExit(f"STOP: {which}: --seed only and always for the models that sample ({STOCHASTIC})")
    A.gpu = launch_gpu                                     # load_chronos and load_moment call it by name
    B.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    A.LOG = B.OUTPUT_DIR / "s_A.log"                            # never the historical log of the bench
    A.measure_models = lambda *a, **k: None                 # in the launch the meter is the launch meter
    seed = f"ins:{B.SEED},{B.SEED + 1}" if which in STOCHASTIC else None
    for ds in B.DATASET:
        with B.cell(VARIANTS[which], ds, seed=seed, repeat=B.REPEAT):
            t0 = time.time()
            data = B.load(ds)
            var, nd, info = compute(which, ds, data)
            info.update(gpu_peak_gib=_peak(), cell_seconds=round(time.time() - t0, 1),
                        family="A pretrained externally, adapted on the run (s_A_launch.py)")
            for v in VARIANTS[which]:
                B.write(v, ds, var[v], scalar=v, seed=seed, repeat=B.REPEAT, **nd[v], **info)
            print(f"{which} {ds}: {len(VARIANTS[which])} files in {time.time() - t0:.0f} s, GPU peak "
                  f"{info['gpu_peak_gib']} GiB", flush=True)


if __name__ == "__main__":
    main(sys.argv)
