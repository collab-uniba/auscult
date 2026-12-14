"""A6: Toto (Datadog, Toto-Open-Base-1.0, trained on observability metrics) without fine-tuning (family A).

Two steps in two venvs, because the project venv is not touched:
  forecasts  in the separate venv of Toto (config.TOTO_PYTHON; toto-ts 0.2.0, torch 2.7.0), reads the z exported by s_A_A6_export.py and writes the "toto" cache in the same format as Chronos ({rows, q} with the 21 quantiles 0.01 ... 0.99); this step imports only numpy, torch, toto and ros2_anomaly.config (a pure module), so it runs from the repository root without installing the package;
  scores     in the project venv, writes the scores with the bench and measures them with the meter.
One-step forecast with the same sliding context as R1 and A3 (the last min(64, n_ref - 1) rows, inside the reference from row 1), right-aligned in one Toto patch (64), with the padding mask on the left. All the series of the run are variates of the same item and id_mask = node: Toto looks together only at the metrics of the same node (as A1). One single pass of the model: 2000 draws from the Student t mixture of the first future step, empirical quantiles, then the affine transformation of the causal scaler.
Scores: A6_max/top5 as R1, A6_A3_max/top5 with the conformal scale of A3 (floor 1), A6_A2_bonf_b025 with the p-values of A2.
Usage (from the repository root):
  CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 <Toto python> -m ros2_anomaly.bench.s_A_A6_toto forecasts
  OMP_NUM_THREADS=6 python -m ros2_anomaly.bench.s_A_A6_toto scores
Attribution: the scores also write the node score (maximum of the series of the node for A6_max/top5 and A6_A3_*, -log p of the Cauchy of the node for A6_A2_bonf_b025); CPU only from the toto cache. With BENCH_OUTPUT it writes elsewhere (measurement_bench).
Outside the historical cache (C1_sim and C2_robot under v1) the folders of z_export and toto are written by s_A_A6_export.py into <BENCH_ROOT>/cache_measures_A/folders_A6_<metric set>.json (the Toto venv does not have the bench), and the toto file carries the columns of the run copied from the export. In the launch, s_A_launch runs `forecasts` in the Toto venv (python -I -c, with the repository root put on sys.path), one process per seed, and writes that json file itself.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from ros2_anomaly.config import BENCH_CACHE_DIR, BENCH_DIR, BENCH_FORECAST_CACHE_DIR

CACHE_A = BENCH_FORECAST_CACHE_DIR          # the historical cache (C1_sim and C2_robot under v1)


def toto_folders(ds):
    """(z_export, toto) of the dataset: from the file written by the export if there is one, otherwise the
    historical ones, which hold only under v1."""
    import json
    ins = os.environ.get("BENCH_SET", "v1")
    f = Path(os.environ.get("BENCH_ROOT", BENCH_CACHE_DIR)) / "cache_measures_A" / \
        f"folders_A6_{ins}.json"
    v = json.loads(f.read_text()).get(ds) if f.exists() else None
    if v:
        return Path(v["z_export"]), Path(v["toto"])
    if ins != "v1":
        raise SystemExit(f"STOP: {ds} under {ins} without {f}: s_A_A6_export.py first")
    return CACHE_A / "z_export" / ds, CACHE_A / "toto" / ds


QL = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85,
      0.9, 0.95, 0.99]
L_MAX = 64
P = 64
DRAWS = 2000


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(BENCH_DIR / "s_A.log", "a") as h:
        h.write(line + "\n")


def toto_quantiles(model, x, m, ids):
    """x, m (B, V, 64), ids (V,): quantiles (B, V, 21) of the first future step."""
    import torch
    from toto.inference.forecaster import TotoForecaster
    with torch.no_grad():
        out = model(inputs=x, input_padding_mask=m, id_mask=ids[None, :, None].expand(x.shape[0], -1, x.shape[2]),
                    kv_cache=None, scaling_prefix_length=x.shape[-1])
        base, loc, scale = out
        # the mixture at the first step of the forecast patch
        mix = base.mixture_distribution.probs[:, :, 0]
        comp = base.component_distribution
        df, mu, sg = comp.df[:, :, 0], comp.loc[:, :, 0], comp.scale[:, :, 0]
        T = base.mean.shape[-1]
        l0, s0 = loc[:, :, -T], scale[:, :, -T]
        B, V, K = mix.shape
        n = DRAWS
        k = torch.multinomial(mix.reshape(-1, K), n, replacement=True).T.reshape(n, B, V)
        g = lambda a: torch.gather(a.expand(n, B, V, K), 3, k[..., None])[..., 0]  # noqa: E731
        t = torch.distributions.StudentT(g(df[None]), g(mu[None]), g(sg[None])).sample()
        t = torch.sort(t, dim=0).values
        pos = torch.tensor([round(q * (n - 1)) for q in QL], device=t.device)
        qb = t[pos].permute(1, 2, 0)                                  # (B, V, 21)
        _ = TotoForecaster                                              # same transformation as the forecaster
        return (l0[..., None] + s0[..., None] * qb).float().cpu().numpy()


def forecasts(dss):
    import torch
    # In the launch the card is given by the executor (the launch plan, LAUNCH_PLAN), 0 or 1
    cards = ("0", "1") if os.environ.get("LAUNCH_PLAN") else ("1",)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in cards:
        raise SystemExit(f"STOP: CUDA_VISIBLE_DEVICES in {cards} is required")
    tot = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, 20.0 / tot), 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    from toto.model.toto import Toto
    toto = Toto.from_pretrained("Datadog/Toto-Open-Base-1.0").cuda().eval()
    model = toto.model
    for ds in dss:
        t0 = time.time()
        source, output = toto_folders(ds)
        output.mkdir(parents=True, exist_ok=True)
        new = 0
        for f in sorted(source.glob("*.npz")):
            if (output / f.name).exists():
                continue
            with np.load(f) as h:
                z, n_ref, rows, node = h["z"], int(h["n_ref"]), h["rows"], h["node"]
                more = {"columns": h["columns"]} if "columns" in h.files else {}
            L = min(L_MAX, n_ref - 1)
            V = z.shape[1]
            ids = torch.from_numpy(node.astype(np.int64)).cuda()
            batch = max(1, 20000 // V)
            q = np.zeros((len(rows), V, len(QL)), np.float32)
            for a in range(0, len(rows), batch):
                rr = rows[a:a + batch]
                x = np.zeros((len(rr), V, P), np.float32)
                m = np.zeros((len(rr), V, P), bool)
                for k, i in enumerate(rr):
                    s = max(1, i - L)
                    x[k, :, P - (i - s):] = z[s:i].T
                    m[k, :, P - (i - s):] = True
                q[a:a + len(rr)] = toto_quantiles(model, torch.from_numpy(x).cuda(), torch.from_numpy(m).cuda(), ids)
            # the keys are the npz keys of the cache file
            np.savez(output / f.name, rows=rows, q=q, **more)
            new += 1
        log(f"toto forecasts {ds}: {new} new runs, {time.time() - t0:.0f} s")


def scores(dss):
    from ros2_anomaly.bench import s_A_common as A
    names = set()
    for ds in dss:
        data = A.B.load(ds)
        var, nd = run_scores(ds, data)
        names |= set(A.write_variants("A6", ds, var, "Toto-Open-Base-1.0 multivariate per node, one step ahead",
                                      nodes=nd))
    A.measure_models(sorted(names), "A6")


def run_scores(ds, data):
    """{variant: {run: window}} and, for the attribution, {variant: keyword arguments of B.write}. CPU only."""
    from ros2_anomaly.bench import s_A_common as A
    var, nd = {}, {}
    for run, r in data.items():
        c = A.read_cache("toto", ds, run, r.columns)
        if c is None:
            raise SystemExit(f"missing toto cache of {ds} {run}")
        for name, S in (("", A.p_interval(r, c)), ("A3_", A.p_conformal(r, c, 1.0))):
            M = A.series_to_nodes(r, S)
            for k, v in A.reduce_series(S).items():
                var.setdefault(f"{name}{k}", {})[run] = v
                nd.setdefault(f"{name}{k}", dict(A.SERIES_ATTR[k], nodes={}))["nodes"][run] = M
        s, M, ctl = A.a2_scores(r, c, 0.25, with_nodes=True)
        var.setdefault("A2_bonf_b025", {})[run] = s["bonf"]
        # the keys are the parameter names of B.write; the `how` text is written into the npz info: it stays as it is
        a2 = nd.setdefault("A2_bonf_b025", dict(attribution="node", nodes={}, check={},
                                                how="-log p of the Cauchy combination of the metrics of the node"))
        a2["nodes"][run], a2["check"][run] = M, ctl
    return var, nd


def main():
    which, dss = sys.argv[1], sys.argv[2:] or ["C1_sim", "C2_robot"]
    {"forecasts": forecasts, "scores": scores}[which](dss)


if __name__ == "__main__":
    main()
