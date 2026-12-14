"""Step R: pre-trained models and transformers (plan written before the numbers).

The meter (ros2_anomaly.evaluation.event_metrics) with P0 held out: reference is the first 60% of __pre (without the first window), clean is the rest of __pre, fault and tail after. Every model writes an npz in the format of the meter contract.
  SIMPLE  maximum |z|, per-node maha, theil_sen_pair_residual on the strong pairs (the same as p_persistence)
  R1  Chronos 2 one step ahead, sliding context
  R2  Chronos 2 anchored to the reference
  R3  Chronos 2 fine-tuned on the references of the training boots
  R4  MOMENT-1-large, causal reconstruction
  R6  small transformer from scratch, one-step univariate forecast, trained pooled on the references of the training boots (all the series), Gaussian output
Usage (GPU 1 only):
  CUDA_VISIBLE_DEVICES=1 python -m ros2_anomaly.bench.r_pretrained SIMPLE R1 R2 ...
Attribution: the SIMPLE also write `nodes` and `node_score`; with PRETRAINED_OUTPUT=<folder> (relative to the bench folder, or absolute) the files go there and not to pretrained_npz, which stays the source of E12 and is never overwritten with the new files. The SIMPLE run on CPU:
  PRETRAINED_OUTPUT=preaddestrati_npz_attr python -m ros2_anomaly.bench.r_pretrained SIMPLE
R1-R6 stay without attribution (outside E12).
Z cache in bench_paths (BENCH_ROOT) with the key of the dataset (root and md5 of the manifest; bare name for the historical C1_sim and C2_robot), metric set from BENCH_SET (v1 by default; under v1_launch no io_write_kbs nor d30_*, and the info of the file carries the metric set and the metrics read).
The launch datasets (named in the launch registry) go through main_launch: only the SIMPLE, fitted on the run (`--dataset`, `--fold`, `--seed`, `--repetition` as in measurement_bench.options).
"""
import io
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

from ros2_anomaly.bench import bench_paths as PB
from ros2_anomaly.bench import i_input_variants as I
from ros2_anomaly.bench import j_relations as J
from ros2_anomaly.bench import o_pool as O
from ros2_anomaly.compat import load_pickle
from ros2_anomaly.config import BENCH_DIR
from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer

CACHE = PB.ROOT / PB.R_Z2
METRIC_SET = I.active_metric_set()
DATASET = ("C1_sim", "C2_robot")
NPZ = BENCH_DIR / os.environ.get("PRETRAINED_OUTPUT", "pretrained_npz")
REF_SHARE = 0.6
L_MAX = 64
FLOOR = 1.0
Q = [0.1, 0.5, 0.9]


def z_run(ds, run):
    """z of __test on the held-out reference; rows to write: from the reference on, without the last one.

    The returned dict is pickled to the cache: its keys are part of the cache format."""
    I.check_metric_set(ds, METRIC_SET)
    key = PB.dataset_key(I.DATASETS_DIR, ds, METRIC_SET, I.ALL_METRIC_SETS[METRIC_SET])
    f = CACHE / (f"{key}__{run}.pkl" if METRIC_SET == PB.HISTORICAL_METRIC_SET else f"{key}__{METRIC_SET}__{run}.pkl")
    if f.exists():
        d = load_pickle(io.BytesIO(f.read_bytes()))
        I.check_columns(METRIC_SET, d["columns"], f"{ds} {run}")
        return d
    P, T, a, b = I.matrices(ds, run, I.ALL_METRIC_SETS[METRIC_SET])
    I.check_columns(METRIC_SET, list(P.columns), f"{ds} {run}")
    n_ref = I.n_reference(len(P))      # P0 ceil(0.6 len(P)) as before, P1 the whole baseline
    Pf = P.iloc[1:n_ref]
    norm = RobustNormalizer().fit(Pf)
    zt = np.asarray(norm.transform(T), dtype=float).clip(-O.CLIP, O.CLIP)
    zt = np.nan_to_num(zt, nan=0.0).astype(np.float32)
    idx = np.arange(n_ref, len(T) - 1)
    d = {"z": zt, "n_ref": n_ref, "n_pre": len(P), "idx": idx, "columns": list(P.columns)}
    CACHE.mkdir(parents=True, exist_ok=True)
    t = f.with_name(f"{f.name}.{os.getpid()}.tmp")   # Cells in parallel, never a half-written file
    t.write_bytes(pickle.dumps(d))
    os.replace(t, f)
    return d


def reduce_series(S):
    k = min(5, S.shape[1])
    top = -np.sort(-S, axis=1)[:, :k]
    return {"max": S.max(axis=1), "top5": top.mean(axis=1)}


# The names under which the three simple models are written and read (the floors of the launch, E12, the many-stream
# bench and the networks read them by these names), from the keys of simple_models().
SIMPLE_NAMES = {"maha": "mahalanobis_node_plain", "max_z": "zscore_largest_column", "rel_strong": "theil_sen_strong_pairs"}


def simple_models(d):
    """Window scores {model: (rows,)} and, for the attribution, {model: (M (rows, nodes), names, how, check)}: the matrices are those that the three models already compute before reducing to the window."""
    from ros2_anomaly.bench import measurement_bench as B
    z, idx, n_ref = d["z"], d["idx"], d["n_ref"]
    zp = pd.DataFrame(z[1:n_ref].astype(float), columns=d["columns"])
    zt = pd.DataFrame(z[idx].astype(float), columns=d["columns"])
    node_of_col = [c.split("::")[0] for c in d["columns"]]
    az = np.abs(zt.to_numpy())
    maha, Mm, nm = O.Maha().fit(zp).score(zt, per_node=True)
    rel = O.rel(zp)
    rf, Mr = J.score(rel, zt.to_numpy())
    Mr = np.zeros((len(idx), 0)) if Mr is None else Mr
    p = {"max_z": az.max(axis=1), "maha": maha, "rel_strong": rf}
    # the description texts are written into the npz info
    n = {"max_z": (*B.nodes_from_series(node_of_col, az), "maximum of the |z| of the series of the node", B.check_max()),
         "maha": (Mm, nm, "Mahalanobis Ledoit-Wolf of the node divided by the number of its columns (o_pool.Maha)",
                  B.check_max(f=lambda v: np.maximum(v, 0.0), empty=0.0)),
         "rel_strong": (Mr, list(rel._nodes), "maximum normalised residual of the strong pairs of the node "
                       "(theil_sen_pair_residual); NaN for the nodes without strong pairs", B.check_max(empty=0.0))}
    return p, n


def chronos_sliding(pipe, d):
    z, idx = d["z"], d["idx"]
    L = min(L_MAX, d["n_ref"] - 1)
    ctx = np.stack([z[i - L:i].T for i in idx])
    nf, ns, _ = ctx.shape
    q, _ = pipe.predict_quantiles(torch.from_numpy(ctx.reshape(nf * ns, 1, L)), prediction_length=1,
                                  quantile_levels=Q, batch_size=4096)
    q = torch.stack([v[0, 0] for v in q]).numpy().reshape(nf, ns, 3)
    return reduce_series(np.abs(z[idx] - q[:, :, 1]) / np.maximum(q[:, :, 2] - q[:, :, 0], FLOOR))


def chronos_anchored(pipe, d):
    z, idx, n_ref = d["z"], d["idx"], d["n_ref"]
    h = int(idx.max()) - n_ref + 1
    x = torch.from_numpy(np.ascontiguousarray(z[1:n_ref].T[:, None, :]))
    q, _ = pipe.predict_quantiles(x, prediction_length=h, quantile_levels=Q, limit_prediction_length=False,
                                  batch_size=1024)
    q = torch.stack([v[0] for v in q]).numpy()[:, idx - n_ref, :].transpose(1, 0, 2)
    return reduce_series(np.abs(z[idx] - q[:, :, 1]) / np.maximum(q[:, :, 2] - q[:, :, 0], FLOOR))


def moment_causal(model, d):
    z, idx = d["z"], d["idx"]
    ns, out = z.shape[1], []
    for i in idx:
        seq = np.zeros((ns, 512), np.float32)
        m = np.zeros((ns, 512), np.float32)
        length = min(i, 511)
        seq[:, 512 - length:] = z[i + 1 - length:i + 1].T
        m[:, 512 - length:] = 1.0
        with torch.no_grad():
            r = model(x_enc=torch.from_numpy(seq[:, None, :]).cuda(),
                      input_mask=torch.from_numpy(m).cuda()).reconstruction
        out.append(np.abs(z[i] - r[:, 0, -1].float().cpu().numpy()))
    return reduce_series(np.stack(out))


# ---------------------------------------------------------------- R6, transformer from scratch
L6 = 32


class Forecaster(torch.nn.Module):
    def __init__(self, L=L6, d=64, layers=2, heads=4):
        super().__init__()
        self.ing = torch.nn.Linear(1, d)
        self.pos = torch.nn.Parameter(torch.randn(1, L, d) * 0.02)
        enc = torch.nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True)
        self.enc = torch.nn.TransformerEncoder(enc, layers)
        self.usc = torch.nn.Linear(d, 2)

    def forward(self, x):                       # x (B, L)
        h = self.enc(self.ing(x[..., None]) + self.pos[:, -x.shape[1]:])
        mu, ls = self.usc(h[:, -1]).unbind(-1)
        return mu, ls.clamp(-5, 5)


def train_r6(train_runs, steps=3000, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    series = [d["z"][1:d["n_ref"], j] for d in train_runs for j in range(d["z"].shape[1])]
    series = [s for s in series if len(s) > 8]
    m = Forecaster().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    for p in range(steps):
        xb, yb = [], []
        for _ in range(1024):
            s = series[rng.integers(len(series))]
            t = int(rng.integers(4, len(s)))
            c = s[max(0, t - L6):t]
            xb.append(np.pad(c, (L6 - len(c), 0), mode="edge"))
            yb.append(s[t])
        x = torch.tensor(np.array(xb), dtype=torch.float32).cuda()
        y = torch.tensor(np.array(yb), dtype=torch.float32).cuda()
        mu, ls = m(x)
        loss = (ls + 0.5 * ((y - mu) / ls.exp()) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if p % 500 == 0:
            print(f"    R6 step {p} loss {loss.item():.3f}", flush=True)
    return m.eval()


def transformer_r6(m, d):
    z, idx = d["z"], d["idx"]
    ctx = []
    for i in idx:                                                # (windows, series, L6), left-padded
        c = z[max(1, i - L6):i].T
        ctx.append(np.pad(c, ((0, 0), (L6 - c.shape[1], 0)), mode="edge") if c.shape[1] < L6 else c)
    ctx = np.stack(ctx)
    nf, ns, _ = ctx.shape
    x = torch.from_numpy(np.ascontiguousarray(ctx.reshape(nf * ns, L6)))
    mus, sig = [], []
    with torch.no_grad():
        for i in range(0, len(x), 65536):
            mu, ls = m(x[i:i + 65536].cuda())
            mus.append(mu.cpu())
            sig.append(ls.exp().cpu())
    mu = torch.cat(mus).numpy().reshape(nf, ns)
    sg = torch.cat(sig).numpy().reshape(nf, ns)
    return reduce_series(np.abs(z[idx] - mu) / np.maximum(2.56 * sg, FLOOR))


def load_model(which, train_runs):
    if which in ("R1", "R2", "R3"):
        from chronos import Chronos2Pipeline
        p = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
        if which != "R3":
            return p
        series = [d["z"][1:d["n_ref"], j][None, :] for d in train_runs for j in range(d["z"].shape[1])]
        return p.fit(series, prediction_length=1, context_length=L_MAX, learning_rate=1e-5, num_steps=1000,
                     batch_size=256, output_dir=str(PB.folder(PB.R3_TUNING, I.DATASETS_DIR, DATASET, METRIC_SET,
                                                              I.ALL_METRIC_SETS[METRIC_SET])))
    if which == "R4":
        from momentfm import MOMENTPipeline
        m = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-large", model_kwargs={"task_name": "reconstruction"})
        m.init()
        return m.cuda().eval()
    return train_r6(train_runs)


FUNCTIONS = {"R1": chronos_sliding, "R2": chronos_anchored, "R3": chronos_sliding, "R4": moment_causal,
             "R6": transformer_r6}


def main():
    which_models = sys.argv[1:]
    NPZ.mkdir(parents=True, exist_ok=True)
    times = []
    for ds in DATASET:
        folds = json.loads((I.DATASETS_DIR / ds / "folds.json").read_text())
        man = json.loads((I.DATASETS_DIR / ds / "manifest.json").read_text())["runs"]
        data = {}
        for r in sorted(r for rs in folds.values() for r in rs):
            bl = O.block_of(r)
            if bl in O.TRAINING[ds] | O.VALIDATION[ds] and not man[r].get("sham"):
                if bl in I.FORBIDDEN:
                    raise SystemExit(f"STOP: {r}")
                data[r] = z_run(ds, r)
                data[r]["role"] = "calibration_pool" if bl in O.TRAINING[ds] else "judged"
                data[r]["s"] = {}
        train_runs = [v for v in data.values() if v["role"] == "calibration_pool"]
        print(f"{ds}: {len(train_runs)} calibration pool, {len(data) - len(train_runs)} judged", flush=True)
        for which in which_models:
            t0 = time.time()
            if which == "SIMPLE":
                for d in data.values():
                    p, nn = simple_models(d)
                    d["s"].update({SIMPLE_NAMES[k]: v for k, v in p.items()})
                    d.setdefault("n", {}).update({SIMPLE_NAMES[k]: v for k, v in nn.items()})
            else:
                model = load_model(which, train_runs)
                for d in data.values():
                    d["s"].update({f"{which}_{k}": v for k, v in FUNCTIONS[which](model, d).items()})
                del model
                torch.cuda.empty_cache()
            times.append(f"{ds} {which} {time.time() - t0:.0f} s")
            print(f"  {times[-1]}", flush=True)
        for mod in sorted(next(iter(data.values()))["s"]):
            R = np.concatenate([[r] * len(d["idx"]) for r, d in data.items()])
            U = np.concatenate([[d["role"]] * len(d["idx"]) for d in data.values()])
            W = np.concatenate([d["idx"] for d in data.values()])
            S = np.concatenate([d["s"][mod] for d in data.values()]).astype(float)
            info = dict(signature=f"{mod}_{ds}", arm="pretrained", model=mod, protocol="P0", holdout=True,
                        seed=0, dataset=str(I.DATASETS_DIR / ds), scalar=mod)
            if METRIC_SET != PB.HISTORICAL_METRIC_SET:      # Under v1 the info does not change
                from ros2_anomaly.bench import measurement_bench as B
                info.update(B.metric_set_info(ds, [d["columns"] for d in data.values()], METRIC_SET))
            extra = attribution(mod, data, info) if "n" in next(iter(data.values())) and \
                mod in next(iter(data.values()))["n"] else {}
            f = NPZ / f"{mod}_{ds}.npz"
            if METRIC_SET != PB.HISTORICAL_METRIC_SET:      # Name with the metric set, never in the sources, never overwritten
                from ros2_anomaly.bench import measurement_bench as B
                f = B.output_file(NPZ, f.name, METRIC_SET)
            if extra and f.exists() and NPZ.resolve() == (BENCH_DIR / "pretrained_npz").resolve():
                raise SystemExit(f"STOP: {f} is a source of E12; write the attribution elsewhere (PRETRAINED_OUTPUT)")
            with open(f, "wb") as h:
                np.savez_compressed(h, run=R, role=U, window_id=W, score=S, info=json.dumps(info), **extra)
            if os.environ.get("MLFLOW_LAUNCH") == "1":   # MLflow run of the file, never a stop
                from ros2_anomaly.bench import measurement_bench as B
                B.log_to_mlflow(mod, ds, f, info)
    (NPZ if os.environ.get("PRETRAINED_OUTPUT") else BENCH_DIR).joinpath(
        f"times_pretrained_{'_'.join(which_models)}.txt").write_text("\n".join(times) + "\n")


def attribution(mod, data, info):
    """nodes and node_score of the file, with the check that the window comes from the nodes."""
    from ros2_anomaly.bench import measurement_bench as B
    nodes, scores, check, how = {}, {}, {}, set()
    for r, d in data.items():
        M, names, c, ctl = d["n"][mod]
        nodes[r], scores[r], check[r] = (M, names), d["s"][mod], ctl
        how.add(c)
    extra, ia = B._attribution(mod, scores, nodes, "node", "; ".join(sorted(how)), check)
    info.update(ia)
    return extra


def main_launch(which_models):
    """Launch datasets (in the launch registry). Only the SIMPLE, fitted on
    the run: one file per model and dataset, written by measurement_bench.write (same runs as the assignment, same
    info, row in bench_outcomes.jsonl, MLflow) in the folder BENCH_OUTPUT. R1-R6 outside the launch."""
    from ros2_anomaly.bench import measurement_bench as B
    if set(which_models) != {"SIMPLE"}:
        raise SystemExit(f"STOP: in the launch only SEMPLICI (requested {which_models})")
    if B.REQUESTED_FOLDS:
        raise SystemExit("STOP: the SEMPLICI are fitted on the run: no --fold")
    names = ["mahalanobis_node_plain", "zscore_largest_column", "theil_sen_strong_pairs"]
    for ds in B.DATASET:
        with B.cell(names, ds):
            kept, _ = B.launch_runs(ds)
            s, n = {m: {} for m in names}, {m: {} for m in names}
            for r in kept:
                p, nn = simple_models(z_run(ds, r))
                for k in p:
                    s[SIMPLE_NAMES[k]][r] = p[k]
                    n[SIMPLE_NAMES[k]][r] = nn[k]
            for mod in names:
                how = sorted({v[2] for v in n[mod].values()})
                B.write(mod, ds, s[mod], scalar=mod, family="preaddestrati SEMPLICI (r_pretrained.py)",
                        # rel_strong without strong pairs: matrix (rows, 0) and the names of all the nodes in
                        # simple_models(); here the names are dropped, the window (0) is the `empty` case of the check
                        nodes={r: (v[0], v[1] if np.asarray(v[0]).shape[1] else []) for r, v in n[mod].items()},
                        attribution="node",
                        how="; ".join(how), check={r: v[3] for r, v in n[mod].items()})


if __name__ == "__main__":
    from ros2_anomaly.bench import measurement_bench as B
    sys.argv = B.options(sys.argv)          # --dataset, --fold, --seed, --repetition
    DATASET = B.DATASET
    if B.is_launch(DATASET):
        main_launch(sys.argv[1:])
    else:
        main()
