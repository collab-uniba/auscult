"""R-A: Network A, learned per-column CUSUM conditioned on the reference.

Rules R1-R6, written before any number on the validation.

One single network for C1_sim and C2_robot (it sees no names). Training only on a synthetic prior and on the pool runs (pool labels only to decide which windows are clean and who is the target). Pool out of sample with 4 folds per boot; judged runs scored once, with the network frozen (phase `write`).
The attribute names of Network are the keys of the saved state dicts (network_*.pt): they are part of the saved weights.

Usage (GPU 0 only, with an explicit permission; the phase words are the command-line interface):
  CUDA_VISIBLE_DEVICES=0 GPU_0_GRANTED=1 OMP_NUM_THREADS=6 python -m ros2_anomaly.bench.s_R_network_a train 0
  ...                                                           ros2_anomaly.bench.s_R_network_a development 0
  ...                                                           ros2_anomaly.bench.s_R_network_a write 0 1 2
  ...                                                           ros2_anomaly.bench.s_R_network_a measure
In the launch the plan adds --dataset, --fold, --seed, --repetition (and --protocol), read by measurement_bench.options when the module runs as a script; the launch phases are train, weights_p0 (P1 with the weights of P0), write and without_training (P37).

Importing the module computes, as the old module did at import, the datasets, the families of the active metric set, the folds of the launch (one set of folds per process) and the working folder: the launch modules that import it (the transfer runs) rely on that. The GPU setup is in setup_gpu(), which an importer that trains or scores must call.
"""
import json
import math
import os
import sys
import time

# must precede the import of numpy and torch to take effect (as in the old script)
os.environ.setdefault("OMP_NUM_THREADS", "6")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ros2_anomaly.bench import measurement_bench as B  # noqa: E402
from ros2_anomaly.config import BENCH_DIR  # noqa: E402

if __name__ == "__main__":
    sys.argv = B.options(sys.argv)   # --dataset, --fold, --seed, --repetition

DEV = torch.device("cuda:0")


def setup_gpu():
    """GPU check, thread count and GPU memory cap (the old script did this at import time; s_E1c and s_E12b call it too)."""
    if not (os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and os.environ.get("GPU_0_GRANTED") == "1"):
        raise SystemExit("STOP: launch with CUDA_VISIBLE_DEVICES=0 GPU_0_GRANTED=1 (explicit permission)")
    torch.set_num_threads(6)
    torch.cuda.set_per_process_memory_fraction(15.0 / 70.0, 0)

NAME = "R_A_cusum"
DATASET = B.DATASET            # BENCH_DATASET or --dataset, by default C1_sim and C2_robot
# Restricted to the active metric set (BENCH_SET); under v1 the list as before, under v1_launch without io_write_kbs
FAMILIES = B.families(["cb_count", "cb_max_us", "cb_mean_us", "cb_p95_us", "cb_p99_us", "cb_std_us", "cpu_pct_max",
                       "cpu_pct_mean", "invol_ctx_per_s", "io_write_kbs", "num_threads_mean", "pub_count", "rss_mb_mean",
                       "vol_ctx_per_s"] + B.I.extra_active())  # the columns outside V1 of a wider set, none under v1_launch
PSUTIL = set(B.families(["cpu_pct_max", "cpu_pct_mean", "invol_ctx_per_s", "io_write_kbs", "num_threads_mean",
                         "rss_mb_mean", "vol_ctx_per_s"] + B.I.extra_active(process=True)))  # none under v1_launch
IO = FAMILIES.index("io_write_kbs") if "io_write_kbs" in FAMILIES else None   # None under v1_launch
N_FOLDS = 4
# The without_training phase does not train, hence no --fold (fitted on the run)
NO_TRAINING = __name__ == "__main__" and sys.argv[1:2] == ["without_training"]
if B.is_launch(DATASET) and not NO_TRAINING:   # One set of folds per process (--fold)
    N_FOLDS = len(B.single_fold())
T_SER = 400                     # length of the training series (the real runs are <= 322)
NQ = 128                        # grid of the quantiles of the copula donors
LEVELS = torch.tensor([0, .01, .03, .06, .1, .2, .3, .4, .5, .6, .7, .8, .9, .94, .97, 1.0])
STEPS, LR, WD = 6000, 2e-3, 1e-4
SHARE = 64                      # series per group in the batch: real null, real+fault, synthetic, synthetic+fault
NULL_WEIGHT = 4.0
SMAX = 8.0
SCRATCH = B.cache_dir("network_a", DATASET)  # bench_paths, key of root, manifest and metric set
LOG = BENCH_DIR / "s_R_network_a.log"


def write_log(row):
    print(row, flush=True)
    with open(LOG, "a") as h:
        h.write(time.strftime("%H:%M:%S ") + row + "\n")


def slog(v):
    return torch.sign(v) * torch.log1p(torch.abs(v))


def is_slow_drift(fault_type):
    """Slow Drift according to the class map of the meter (cpu_creep and the four saturations), so that the saturations also enter the delay and attribution diagnostics."""
    from ros2_anomaly.evaluation import event_metrics as meter
    return meter.fault_class(fault_type) == "Slow Drift"


def target_name(r):
    return "/" + r.target_name.lstrip("/") if r.target_name else ""


OUT_OF_GRAPH = "outside_graph"     # As attribution.OUT_OF_GRAPH, the answer of the shadow runs (a value of the attribuita column)


def dataset_routes(ds):
    """{run: via} from the manifest (s_B_common.routes); used by the per-node diagnostics."""
    from ros2_anomaly.bench import s_B_common as SB
    return SB.routes(ds)


def is_attributed(r, top, route):
    """Per-node diagnostics: in the runs of the shadow saturation (route=shadow) no node is the culprit and the answer is "out of the graph"; otherwise whether the target is among the top nodes."""
    if route == "shadow":
        return OUT_OF_GRAPH
    return target_name(r) in top


def no_node_info(ds, data):
    """In the launch, in the info of the file: the pool runs without a culprit node (shadow saturation), treated as in B1. On the historical datasets nothing (the files stay identical). Keys and text are written into the npz info and stay as they are."""
    if not B.is_launch(DATASET):
        return {}
    from ros2_anomaly.bench import s_B_common as SB
    v = dataset_routes(ds)
    listed = sorted(n for n, r in data.items() if r.role == "calibration_pool" and v.get(n) == "shadow")
    return dict(labels_without_node=dict(
        rule=SB.NO_NODE_RULE + "; in the networks: fault windows outside the clean data, no injectable "
        "column, per-node diagnostics «out of the graph»", run=len(listed), list=listed))


def folds(data):
    if B.is_launch_data(data):       # The inner folds are the training folds of the assignment
        return B.inner_folds(data)
    boots = sorted({r.boot for r in data.values() if r.role == "calibration_pool"})
    return {a: i % N_FOLDS for i, a in enumerate(boots)}


# ------------------------------------------------------------------ data
def run_columns(r):
    """For every column of the run: z series (window 0 = window 1), family, node, z of the raw zero."""
    Z = r.z.astype(np.float32).copy()
    Z[0] = Z[1]
    fam = np.array([FAMILIES.index(m) for m in r.metric])
    x = r.x.astype(np.float64)
    z = r.z.astype(np.float64)
    z0 = np.empty(Z.shape[1], np.float32)
    for j in range(Z.shape[1]):
        ok = np.isfinite(x[:, j]) & (np.abs(z[:, j]) < 49.9)
        if ok.sum() < 2:
            z0[j] = -3.0
            continue
        xi, zi = x[ok, j], z[ok, j]
        i, k = int(np.argmin(xi)), int(np.argmax(xi))
        if xi[k] > xi[i]:
            z0[j] = zi[i] - (zi[k] - zi[i]) / (xi[k] - xi[i]) * xi[i]
        else:
            z0[j] = zi[i] if xi[i] == 0 else zi[i] - 3.0
    return Z, fam, np.clip(z0, -50, 50)


def target_process(r, b):
    """Nodes that share the process with the target: an identical non-constant psutil column."""
    nodes = set(r.node)
    col = {(n, m): j for j, (n, m) in enumerate(zip(r.node, r.metric))}
    same = {b}
    for m in PSUTIL:
        if (b, m) not in col:
            continue
        xb = r.x[:, col[(b, m)]]
        if not np.isfinite(xb).all() or np.nanstd(xb) == 0:
            continue
        for n in nodes - same:
            if (n, m) in col and np.allclose(r.x[:, col[(n, m)]], xb, rtol=1e-6, atol=1e-6):
                same.add(n)
    return same


class Bench:
    """All the columns of all the runs of the two datasets; those of the pool as tensors on the GPU."""

    def __init__(self):
        t0 = time.time()
        self.data = {ds: B.load(ds) for ds in DATASET}
        from ros2_anomaly.bench import s_B_common as SB   # routes() and no_node_reason() of B1, the same rule
        routes = {ds: SB.routes(ds) for ds in DATASET}
        self.no_node = {}            # {pool run: reason} of the runs without a culprit node (shadow saturation)
        Zs, Ws, NR, LN, FA, INJ, Z0, QS, RUN, PIE = [], [], [], [], [], [], [], [], [], []
        self.calibration_pool_runs = []           # (ds, name, fold, start, n columns)
        self.n_far = 0
        self.n_clean = 0
        start = 0
        for ds in DATASET:
            data = self.data[ds]
            fold_of_boot = folds(data)
            for name, r0 in data.items():
                if r0.role != "calibration_pool":
                    continue
                for r in SB.pieces_of(r0, T_SER):   # Long clean runs in pieces
                    Z, fam, z0 = run_columns(r)
                    T, C = Z.shape
                    # Shadow saturation (route=shadow) without a culprit node; a non-shadow run without a
                    # target in the graph stops the cell (STOP of no_node_reason)
                    reason = SB.no_node_reason(r, set(r.node), routes[ds].get(name))
                    if reason is None:
                        proc = target_process(r, target_name(r))
                    else:
                        self.no_node[name] = reason
                    t0s = np.arange(T) * 10.0
                    alive = (np.arange(T) >= r.n_ref) & (np.arange(T) < T - 1)
                    pre = alive & (t0s + 10 <= r.a)
                    if reason is not None:  # shadow: clean only where labels == 0 (before the onset, or from the
                        pre = alive & (B.labels(r) == 0)   # release + 60 s), fault windows out
                        proc = set(r.node)                   # no injectable column, no "far" one
                    bound = np.array([n in proc for n in r.node])
                    W = np.where(bound[None, :], pre[:, None], alive[:, None]).astype(np.uint8)   # (T, C)
                    self.n_clean += int(pre.sum()) * C
                    self.n_far += int((W.astype(bool) & ~pre[:, None]).sum())
                    # copula donors: clean z (reference and clean data before the onset), lower quantile
                    clean = (np.arange(T) >= 1) & (t0s + 10 <= r.a)
                    Q = np.quantile(Z[clean], np.linspace(0, 1, NQ), axis=0, method="lower").T.astype(np.float32)
                    Zp = np.zeros((C, T_SER), np.float32)
                    Zp[:, :T] = Z.T
                    Wp = np.zeros((C, T_SER), np.uint8)
                    Wp[:, :T] = W.T
                    Zs.append(Zp)
                    Ws.append(Wp)
                    NR.append(np.full(C, r.n_ref))
                    LN.append(np.full(C, T))
                    FA.append(fam)
                    INJ.append(~bound)
                    Z0.append(z0)
                    QS.append(Q)
                    RUN.append(np.full(C, len(self.calibration_pool_runs)))
                    PIE.append(np.full(C, fold_of_boot[r.boot]))
                    self.calibration_pool_runs.append((ds, name, fold_of_boot[r.boot], start, C))
                    start += C
        cat = lambda L, dt=None: torch.from_numpy(np.concatenate(L) if dt is None else np.concatenate(L).astype(dt))
        self.Z = cat(Zs).to(DEV)
        self.W = cat(Ws).to(DEV)
        self.NR = cat(NR, np.int64).to(DEV)
        self.LN = cat(LN, np.int64).to(DEV)
        self.FA = cat(FA, np.int64).to(DEV)
        self.INJ = cat(INJ).to(DEV)
        self.Z0 = cat(Z0).to(DEV)
        self.Q = cat(QS).to(DEV)
        self.RUN = cat(RUN, np.int64).to(DEV)
        self.PIE = cat(PIE, np.int64).to(DEV)
        write_log(f"bench: {len(self.calibration_pool_runs)} pool runs, {len(self.Z)} columns, null window-columns "
                  f"clean before the onset {self.n_clean}, far from the reference (after the onset, nodes not "
                  f"of the target) {self.n_far}, {time.time() - t0:.0f} s")
        if self.no_node:
            write_log(f"bench: {len(self.no_node)} pool runs without a culprit node (fault windows out of the "
                      f"clean data, no injectable column): {sorted(self.no_node)}")

    def subset(self, fold_out, only=False):
        """Indices of runs and columns usable by a network that does not see the fold `fold_out` (None = everything); with only=True only the runs of the fold (the held-out control). The keys of the returned dict stay as they are."""
        runs = [i for i, x in enumerate(self.calibration_pool_runs)
                if fold_out is None or ((x[2] == fold_out) if only else (x[2] != fold_out))]
        starts = torch.tensor([self.calibration_pool_runs[i][3] for i in runs], device=DEV)
        counts = torch.tensor([self.calibration_pool_runs[i][4] for i in runs], device=DEV)
        inj = []
        for i in runs:
            a, c = self.calibration_pool_runs[i][3], self.calibration_pool_runs[i][4]
            inj.append(torch.nonzero(self.INJ[a:a + c])[:, 0] + a)
        inj = [v for v in inj if len(v)]   # The shadow runs have no injectable columns
        if not inj:
            raise SystemExit(f"STOP: no injectable column in the subset (fold out {fold_out})")
        inj_starts = torch.tensor(np.cumsum([0] + [len(v) for v in inj[:-1]]), device=DEV)
        inj_counts = torch.tensor([len(v) for v in inj], device=DEV)
        return dict(starts=starts, counts=counts, inj=torch.cat(inj), inj_starts=inj_starts, inj_counts=inj_counts)


def draw(sub, n, g, injectable=False):
    """Random columns: first a uniform run, then a uniform column in the run."""
    k = torch.randint(0, len(sub["starts"]), (n,), device=DEV, generator=g)
    u = torch.rand(n, device=DEV, generator=g)
    if injectable:                 # The run among those with injectable columns (the same if all have them)
        if len(sub["inj_counts"]) != len(sub["starts"]):
            k = torch.randint(0, len(sub["inj_counts"]), (n,), device=DEV, generator=g)
        return sub["inj"][sub["inj_starts"][k] + (u * sub["inj_counts"][k]).long()]
    return sub["starts"][k] + (u * sub["counts"][k]).long()


# ------------------------------------------------------------------ features
def ref_statistics(V, nref):
    """Median, sd (without floor), rho1 and sorted values of the reference (windows 1..nref-1)."""
    Bn, T = V.shape
    t = torch.arange(T, device=V.device)[None]
    rm = (t >= 1) & (t < nref[:, None])
    n = rm.sum(1).clamp(min=1)
    Vs = torch.where(rm, V, torch.full_like(V, float("inf"))).sort(1).values
    med = Vs.gather(1, ((n - 1) // 2)[:, None])[:, 0]
    rmf = rm.float()
    mu = (V * rmf).sum(1) / n
    sd = torch.sqrt((((V - mu[:, None]) ** 2) * rmf).sum(1) / n)
    ma = (rm & (t >= 2)).float()
    na = ma.sum(1).clamp(min=1)
    Vp = torch.roll(V, 1, 1)
    a = V - ((V * ma).sum(1) / na)[:, None]
    b = Vp - ((Vp * ma).sum(1) / na)[:, None]
    num = (a * b * ma).sum(1)
    den = torch.sqrt((a * a * ma).sum(1) * (b * b * ma).sum(1))
    rho = torch.where(den > 0, num / den.clamp(min=1e-12), torch.zeros_like(den))
    return med, sd, rho, Vs, n, rm


def features(V, nref):
    """V (B, T) z; nref (B,). Returns channels (B, 7, T) and the summary of the reference (B, 21)."""
    Bn, T = V.shape
    t = torch.arange(T, device=V.device)[None]
    med, sd, rho, Vs, n, rm = ref_statistics(V, nref)
    lv = LEVELS.to(V.device)
    pos = torch.round(lv[None] * (n - 1)[:, None].float()).long()
    q = slog(Vs.gather(1, pos))
    feq = (((V - med[:, None]).abs() < 1e-6) & rm).sum(1) / n
    j = torch.arange(T - 1, device=V.device)[None]
    dif = ((Vs[:, 1:] - Vs[:, :-1]) > 1e-6) & (j + 1 < n[:, None])
    fdist = (dif.sum(1) + 1) / n
    rv = torch.cat([q, rho[:, None], feq[:, None], fdist[:, None], (torch.log(n.float()) / math.log(233))[:, None],
                    slog(sd)[:, None]], 1)
    sdf = sd.clamp(min=0.25)
    rc = rho.clamp(0.0, 0.8)
    sf = torch.sqrt((1 + rc) / (1 - rc))[:, None]
    zc = (V - med[:, None]) / sdf[:, None]
    live = (t >= nref[:, None]).float()
    nl = torch.cumsum(live.expand(Bn, T), 1).clamp(min=1)
    u0 = torch.cumsum(zc * live, 1) / torch.sqrt(nl) / sf * live
    Cz = torch.cumsum(zc * (t >= 1).float(), 1)
    Cz0 = torch.cat([torch.zeros(Bn, 1, device=V.device), Cz], 1)          # Cz0[:, k] = sum up to k-1
    us = []
    for w in (30, 60):
        lo = torch.clamp(t - w + 1, min=1).expand(Bn, T)
        S = Cz - Cz0.gather(1, lo)
        nw = (t - lo + 1).float().clamp(min=1)
        us.append(S / torch.sqrt(nw) / sf * live)
    Cu = torch.cumsum((zc - 0.5) * live, 1)
    Su = Cu - torch.cummin(torch.minimum(Cu, torch.zeros_like(Cu)), 1).values
    Cd = torch.cumsum((-zc - 0.5) * live, 1)
    Sd = Cd - torch.cummin(torch.minimum(Cd, torch.zeros_like(Cd)), 1).values
    feat = torch.stack([slog(V), live.expand(Bn, T), slog(u0), slog(us[0]), slog(us[1]), slog(Su), slog(Sd)], 1)
    return feat, rv


# ------------------------------------------------------------------ network
class Network(torch.nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.emb = torch.nn.Embedding(len(FAMILIES), 8)
        self.ref = torch.nn.Sequential(torch.nn.Linear(29, 32), torch.nn.GELU(), torch.nn.Linear(32, 32),
                                       torch.nn.GELU())
        self.inp = torch.nn.Conv1d(7, c, 1)
        self.dil = (1, 2, 4, 8)
        self.conv = torch.nn.ModuleList([torch.nn.Conv1d(c, c, 3, dilation=d) for d in self.dil])
        self.film = torch.nn.ModuleList([torch.nn.Linear(32, 2 * c) for _ in self.dil])
        self.head = torch.nn.Sequential(torch.nn.Conv1d(c, 16, 1), torch.nn.GELU(), torch.nn.Conv1d(16, 1, 1))

    def forward(self, feat, rv, fam):
        hr = self.ref(torch.cat([rv, self.emb(fam)], 1))
        h = self.inp(feat)
        for conv, film, d in zip(self.conv, self.film, self.dil):
            y = conv(F.pad(h, (2 * d, 0)))
            g, b = film(hr).chunk(2, -1)
            h = h + F.gelu(y * (1 + g[:, :, None]) + b[:, :, None])
        return SMAX * torch.tanh(self.head(h)[:, 0] / SMAX)


# ------------------------------------------------------------------ prior
def lu(n, lo, hi, g):
    return torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * torch.rand(n, device=DEV, generator=g))


def synthetic_null(bn, sub, g):
    T = T_SER
    nref = torch.randint(25, 235, (bn,), device=DEV, generator=g)
    rho = -0.5 + 1.4 * torch.rand(bn, device=DEV, generator=g)
    jump = torch.rand(bn, T, device=DEV, generator=g) < 0.01
    seg = torch.cumsum(jump.long(), 1)
    fac = lu(bn * T, 0.7, 1.4, g).view(bn, T)
    fac[:, 0] = 1.0
    sig = fac.gather(1, seg)
    eps = torch.randn(bn, T, device=DEV, generator=g) * sig
    s1 = torch.sqrt(1 - rho ** 2)
    u = torch.empty(bn, T, device=DEV)
    u[:, 0] = eps[:, 0]
    for t in range(1, T):
        u[:, t] = rho * u[:, t - 1] + s1 * eps[:, t]
    p = 0.5 * (1 + torch.erf(u / math.sqrt(2)))
    d = draw(sub, bn, g)
    qi = (p * NQ).long().clamp(0, NQ - 1)
    V = BENCH.Q[d].gather(1, qi)
    med = BENCH.Q[d, NQ // 2]
    f = lu(bn, 0.5, 4.0, g)
    V = med[:, None] + f[:, None] * (V - med[:, None])
    z0 = med + f * (BENCH.Z0[d] - med)
    t = torch.arange(T, device=DEV)[None]
    W = ((t >= nref[:, None]) & (t < T - 1)).float()
    return V.clamp(-50, 50), W, nref, torch.full((bn,), T, device=DEV), BENCH.FA[d], z0


def inject(V, nref, length, z0, g):
    """One random fault per series; returns the series and the boolean label (B, T)."""
    bn, T = V.shape
    t = torch.arange(T, device=DEV)[None]
    med, sd, _, _, _, _ = ref_statistics(V, nref)
    sig = sd.clamp(min=0.25)
    span = (length - 5 - nref - 1).clamp(min=1)
    onset = nref + 1 + (torch.rand(bn, device=DEV, generator=g) * span).long()
    onset = torch.minimum(onset, length - 2)
    kind = torch.randint(0, 6, (bn,), device=DEV, generator=g)
    D = torch.randint(3, 201, (bn,), device=DEV, generator=g)
    Dr = torch.randint(20, 201, (bn,), device=DEV, generator=g)
    sign = torch.where(torch.rand(bn, device=DEV, generator=g) < 0.5, -1.0, 1.0)
    rel = t - onset[:, None]
    inside = (rel >= 0) & (rel < D[:, None])
    A = (sig * lu(bn, 0.3, 30, g) * sign)[:, None]
    gpend = (sig * lu(bn, 0.003, 1.0, g) * sign)[:, None]
    k = lu(bn, 1.5, 5.0, g)[:, None]
    before = V.gather(1, (onset - 1)[:, None])
    pp = (0.05 + 0.25 * torch.rand(bn, device=DEV, generator=g))[:, None]
    spikes = (torch.rand(bn, T, device=DEV, generator=g) < pp).float()
    signs = torch.where(torch.rand(bn, T, device=DEV, generator=g) < 0.5, -1.0, 1.0)
    amp = sig[:, None] * lu(bn * T, 3, 30, g).view(bn, T) * signs
    tt = kind[:, None]
    m = med[:, None]
    new = torch.where(tt == 0, V + A * inside,
            torch.where(tt == 1, V + gpend * torch.clamp(rel + 1, min=0, max=None).minimum(Dr[:, None]).float(),
            torch.where(tt == 2, m + (V - m) * torch.where(inside, k, torch.ones_like(k)),
            torch.where(tt == 3, torch.where(inside, before.expand(bn, T), V),
            torch.where(tt == 4, torch.where(inside, z0[:, None].expand(bn, T), V),
                        V + inside * spikes * amp)))))
    lab = torch.where(tt == 1, rel >= 0, (rel >= 0) & (rel < (D + 3)[:, None])) & (t < (length - 1)[:, None])
    return new.clamp(-50, 50), lab, kind


def batch(sub, g):
    bn = SHARE
    c1 = draw(sub, bn, g)
    c2 = draw(sub, bn, g, injectable=True)
    cc = torch.cat([c1, c2])
    Vr, Wr, nr, lr_, fr, z0r = BENCH.Z[cc].clone(), BENCH.W[cc].float(), BENCH.NR[cc], BENCH.LN[cc], BENCH.FA[cc], BENCH.Z0[cc]
    Vi, lab_i, _ = inject(Vr[bn:], nr[bn:], lr_[bn:], z0r[bn:], g)
    Vr = torch.cat([Vr[:bn], Vi])
    lab_r = torch.cat([torch.zeros(bn, T_SER, dtype=torch.bool, device=DEV), lab_i])
    Vs, Ws, ns, ls, fs, z0s = synthetic_null(2 * bn, sub, g)
    Vj, lab_j, _ = inject(Vs[bn:], ns[bn:], ls[bn:], z0s[bn:], g)
    Vs = torch.cat([Vs[:bn], Vj])
    lab_s = torch.cat([torch.zeros(bn, T_SER, dtype=torch.bool, device=DEV), lab_j])
    V = torch.cat([Vr, Vs])
    W = torch.cat([Wr, Ws])
    lab = torch.cat([lab_r, lab_s])
    weight = torch.where(lab, torch.ones_like(W), NULL_WEIGHT * W)
    return V, torch.cat([nr, ns]), torch.cat([fr, fs]), lab.float(), weight


def auc(s, y, w):
    s, y = s[w > 0], y[w > 0]
    o = torch.argsort(s)
    r = torch.empty_like(s)
    r[o] = torch.arange(1, len(s) + 1, device=s.device, dtype=s.dtype)
    npos = y.sum()
    nneg = len(y) - npos
    return float(((r * y).sum() - npos * (npos + 1) / 2) / (npos * nneg))


def train(sub, seed, name, sub_control):
    torch.manual_seed(seed)
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    m = Network().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda p: min(1.0, (p + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(p, STEPS) / STEPS)))
    gv = torch.Generator(device=DEV)
    gv.manual_seed(999)
    control = [batch(sub_control, gv) for _ in range(8)]       # held-out synthetic and semi-synthetic
    t0 = time.time()
    for step in range(STEPS + 1):
        if step % 1000 == 0:
            m.eval()
            with torch.no_grad():
                S, Y, Wt, L = [], [], [], []
                for V, nr, fa, y, w in control:
                    ft, rv = features(V, nr)
                    s = m(ft, rv, fa)
                    L.append(float((F.binary_cross_entropy_with_logits(s, y, reduction="none") * w).sum() / w.sum()))
                    S.append(s.flatten()), Y.append(y.flatten()), Wt.append(w.flatten())
                a = auc(torch.cat(S), torch.cat(Y), torch.cat(Wt))
            m.train()
            # the plan parses this line into the training curves (plan.curves_from_log): its words must not change
            write_log(f"    {name} passo {step} perdita di controllo {np.mean(L):.4f} AUC finestra {a:.4f} "
                       f"({time.time() - t0:.0f} s)")
        if step == STEPS:
            break
        V, nr, fa, y, w = batch(sub, g)
        ft, rv = features(V, nr)
        s = m(ft, rv, fa)
        l = (F.binary_cross_entropy_with_logits(s, y, reduction="none") * w).sum() / w.sum()
        opt.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
    write_log(f"    {name} end, {time.time() - t0:.0f} s")
    return m.eval()


# ------------------------------------------------------------------ scoring
@torch.no_grad()
def column_s(m, r, cols=None):
    """s per column and window of a run: (C, T)."""
    Z, fam, _ = run_columns(r)
    V = torch.from_numpy(Z.T.copy()).to(DEV)
    fa = torch.from_numpy(fam).to(DEV)
    nr = torch.full((V.shape[0],), r.n_ref, device=DEV)
    out = []
    for i in range(0, V.shape[0], 4096):
        ft, rv = features(V[i:i + 4096], nr[i:i + 4096])
        out.append(m(ft, rv, fa[i:i + 4096]))
    return torch.cat(out).cpu().numpy()


def node_lse(s, r):
    """log-sum-exp per node, with and without io_write_kbs: (N, T) each, and the list of the nodes."""
    nodes = sorted(set(r.node))
    idx = {n: i for i, n in enumerate(nodes)}
    ni = np.array([idx[n] for n in r.node])
    io = np.array([m == "io_write_kbs" for m in r.metric])
    e = np.exp(s.astype(np.float64))
    tot = np.zeros((len(nodes), s.shape[1]))
    np.add.at(tot, ni, e)
    sio = np.zeros_like(tot)
    np.add.at(sio, ni[~io], e[~io])
    with np.errstate(divide="ignore"):
        return np.log(tot).astype(np.float32), np.log(sio).astype(np.float32), nodes


def window(L, idx):
    """From (N, T) node log-sum-exp to the window scores (maximum and mean of the 5 highest), aligned to idx. The keys are variant names."""
    X = L[:, idx]
    X = np.where(np.isfinite(X), X, -50.0)
    top = -np.sort(-X, axis=0)[:min(5, X.shape[0])]
    return {"max": X.max(axis=0), "top5": top.mean(axis=0)}


def odds(v):
    return np.exp(np.clip(v, -30, 30))


# written into the npz info: the text stays as it is
NODE_SCORE_DESCRIPTION = ("log-sum-exp of the s of the columns of the node (nodes_lse; without_io: without io_write_kbs); the window is "
             "the odds of the maximum (or of the mean of the 5 highest) over the nodes")


def seed_dir(seed):
    p = SCRATCH / f"seed{seed}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def weights_dir(seed):
    """On P1 there is no training: the weights are those of P0, same seed and set of folds."""
    if B.PB.protocol() == "P0":
        return seed_dir(seed)
    p = B.p0_cache_dir("network_a", DATASET) / f"seed{seed}"
    if B.PB.weights_file(p, "network_all.pt") is None:
        raise SystemExit(f"STOP: P1 with the weights of P0: {p}/network_all.pt missing")
    return p


def phase_p0_weights(seed):
    """P1 with the weights of P0, scoring only: every pool run with the model of its fold, trained on P0 without that fold, with the P1 reference of the cell. No training, no T_SER."""
    if B.PB.protocol() == "P0" and not os.environ.get("LAUNCH_REGENERATE"):      # on P0 only for the cell regeneration
        raise SystemExit("STOP: weights_p0 is the phase of P1")
    for ds in DATASET:
        data = B.load(ds)
        fold_of_boot = folds(data)
        for p in range(N_FOLDS):
            m = Network().to(DEV)
            m.load_state_dict(B.PB.load_weights(weights_dir(seed), f"network_{p}.pt", map_location=DEV))
            m.eval()
            t0 = time.time()
            for n, r in data.items():
                if r.role == "calibration_pool" and fold_of_boot[r.boot] == p:
                    L, Lio, nodes = node_lse(column_s(m, r), r)
                    np.savez(seed_dir(seed) / f"lse__{ds}__{n}.npz", L=L, Lio=Lio, nodes=np.array(nodes))
            write_log(f"TIMES {NAME} seed {seed} fold {p}: weights of P0, scoring of the pool {time.time() - t0:.0f} s, "
                      f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
            del m
            torch.cuda.empty_cache()


def phase_train(seed):
    global BENCH
    BENCH = Bench()
    for p in list(range(N_FOLDS)) + [None]:
        sub = BENCH.subset(p)
        # the plan parses this name into the training curves (plan.curves_from_log): its words must not change
        name = f"{NAME} seme {seed} piega {'all' if p is None else p}"
        write_log(f"{name}: {len(sub['starts'])} runs, {int(sub['counts'].sum())} columns, "
                  f"{len(sub['inj'])} injectable")
        t0 = time.time()
        m = train(sub, seed, name, BENCH.subset(p, only=True))
        npar = sum(x.numel() for x in m.parameters())
        f = seed_dir(seed) / f"network_{'all' if p is None else p}.pt"
        torch.save(m.state_dict(), f)
        t_train = time.time() - t0
        t1 = time.time()
        if p is not None:     # the held-out fold of the pool; the judged runs are NOT scored here
            for ds, nm, fold_of_boot in dict.fromkeys(x[:3] for x in BENCH.calibration_pool_runs):   # Once per run
                if fold_of_boot != p:
                    continue
                r = BENCH.data[ds][nm]
                L, Lio, nodes = node_lse(column_s(m, r), r)
                np.savez(seed_dir(seed) / f"lse__{ds}__{nm}.npz", L=L, Lio=Lio, nodes=np.array(nodes))
        write_log(f"TIMES {name}: {npar} parameters, training {t_train:.0f} s, scoring of the pool "
                  f"{time.time() - t1:.0f} s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        del m
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ measurements on a set of runs (meter)
def segments_from(ds, scores, data, role_of):
    from ros2_anomaly.evaluation import event_metrics as meter
    R, U, W, S = [], [], [], []
    for r, s in scores.items():
        d = data[r]
        R += [r] * len(s)
        U += [role_of(d)] * len(s)
        W += list(B.windows(d))          # window_id of the __test, also on P1
        S += list(s)
    d = {"run": np.array(R), "role": np.array(U), "window_id": np.array(W), "score": np.array(S, float)}
    info = {**B.protocol_info(), "file": "memory", "dataset": str(B.DATASETS_DIR / ds)}
    return meter.segments(d, info, meter.manifest(str(B.DATASETS_DIR / ds)))


def thresholds(calibration_pool_segs, point_value):
    from ros2_anomaly.evaluation import event_metrics as meter
    v = np.concatenate([r["s"][r["clean"]] for r in calibration_pool_segs])
    v = v[np.isfinite(v)]
    k = float(np.quantile(np.log1p(np.maximum(v, 0)), meter.QUANTILE_K_CU))
    return k, {reg: meter.calibrate(calibration_pool_segs, reg, k, point_value) for reg in meter.RULES}


def alarm_row(r, rule, theta, k):
    """Index (in the segment) of the alarm row that counts as a catch, or None."""
    from ros2_anomaly.evaluation import event_metrics as meter
    if not np.isfinite(theta):
        return None
    st = meter.onsets(meter.alarms(r, rule, theta, k), rule)
    inside = [i for i in st if r["t1"][i] > r["a"] and r["t0"][i] <= r["b"] + meter.CATCH_TOLERANCE]
    return inside[0] if inside else None


def top_nodes(Lnodes, nodes, w, k=5):
    v = np.where(np.isfinite(Lnodes[:, w]), Lnodes[:, w], -np.inf)
    o = np.argsort(-v)[:k]
    return [nodes[i] for i in o]


def maxz_nodes(r):
    nodes = sorted(set(r.node))
    idx = {n: i for i, n in enumerate(nodes)}
    ni = np.array([idx[n] for n in r.node])
    M = np.full((len(nodes), r.z.shape[0]), -np.inf)
    a = np.abs(r.z.astype(float)).T
    np.maximum.at(M, ni, a)
    return M, nodes


def phase_develop(seed):
    """Pool only: thresholds at 1/h on the clean out-of-sample data of the pool, catches of the real faults of the pool, attributed catch of the probe of the pool, and the same for max_z. No judged run is touched."""
    rows = []
    for ds in DATASET:
        data = B.load(ds)
        routes = dataset_routes(ds)
        # the runs with the calibration_pool role are the clean runs of the training folds: the models learn from them here, and out of sample the meter calibrates its threshold on the same runs
        training_pool = [n for n, r in data.items() if r.role == "calibration_pool"]
        L = {n: np.load(seed_dir(seed) / f"lse__{ds}__{n}.npz") for n in training_pool}
        models = {"R_A_max": {n: odds(window(L[n]["L"], data[n].idx)["max"]) for n in training_pool},
                   "R_A_top5": {n: odds(window(L[n]["L"], data[n].idx)["top5"]) for n in training_pool},
                   "R_A_without_io": {n: odds(window(L[n]["Lio"], data[n].idx)["max"]) for n in training_pool},
                   "max_z": {n: np.abs(data[n].z[data[n].idx].astype(float)).max(axis=1) for n in training_pool}}
        for mod, P in models.items():
            segs = segments_from(ds, P, data, lambda d: "calibration_pool")
            for point_value in (1.0, 6.0):
                k, th = thresholds(segs, point_value)
                for reg, theta in th.items():
                    from ros2_anomaly.evaluation import event_metrics as meter
                    fp = meter.false_alarms_per_hour(segs, reg, theta, k)
                    caught = {cl: 0 for cl in ("Step", "Broken Correlation", "Slow Drift")}
                    for sg in segs:
                        i = alarm_row(sg, reg, theta, k)
                        if i is not None:
                            caught[sg["fault_class"]] += 1
                        if is_slow_drift(sg["type"]):
                            if i is None:
                                delay, attributed, top = np.nan, False, []
                            else:
                                w = int(round(sg["t1"][i] / 10.0)) - 1
                                if mod == "max_z":
                                    M, nd = maxz_nodes(data[sg["run"]])
                                else:
                                    Lr = L[sg["run"]]
                                    M, nd = (Lr["Lio"] if mod == "R_A_without_io" else Lr["L"]), list(Lr["nodes"])
                                top = top_nodes(M, nd, w)
                                delay, attributed = sg["t1"][i] - sg["a"], is_attributed(data[sg["run"]], top, routes.get(sg["run"]))
                            rows.append(dict(ds=ds, model=mod, point_value=point_value, rule=reg, run=sg["run"][-28:],
                                              delay_s=delay, attributed=attributed, top=" ".join(top[:5])))
                    rows.append(dict(ds=ds, model=mod, point_value=point_value, rule=reg, run="ALL", calibration_pool_false_alarms=fp,
                                      **{f"catches_{c}": v for c, v in caught.items()}))
    d = pd.DataFrame(rows)
    d.to_csv(seed_dir(seed) / "calibration_pool_development.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    t = d[d.run == "ALL"].drop(columns=["delay_s", "attributed", "top"], errors="ignore")
    print(t[t.point_value == 1.0].round(2).to_string(index=False))
    s = d[d.run != "ALL"][["ds", "model", "point_value", "rule", "run", "delay_s", "attributed", "top"]]
    print(s[s.point_value == 1.0].to_string(index=False))


# ------------------------------------------------------------------ judged runs, network frozen
def phase_write(seeds):
    all_runs = {}
    for seed in seeds:
        m = Network().to(DEV)
        m.load_state_dict(B.PB.load_weights(weights_dir(seed), "network_all.pt", map_location=DEV))
        m.eval()
        t0 = time.time()
        for ds in DATASET:
            data = B.load(ds)
            for n, r in data.items():
                f = seed_dir(seed) / f"lse__{ds}__{n}.npz"
                if r.role == "judged":
                    L, Lio, nodes = node_lse(column_s(m, r), r)
                    np.savez(f, L=L, Lio=Lio, nodes=np.array(nodes))
                all_runs.setdefault((ds, n), []).append(np.load(f))
        write_log(f"TIMES {NAME} seed {seed}: scoring of the judged runs {time.time() - t0:.0f} s")
    names = []
    for ds in DATASET:
        data = B.load(ds)
        for j, seed in enumerate(list(seeds) + ["ins"]):
            P = {"max": {}, "top5": {}, "without_io": {}}
            N = {"max": {}, "top5": {}, "without_io": {}}          # attribution
            for n, r in data.items():
                if seed == "ins":
                    L = np.mean([x["L"] for x in all_runs[(ds, n)]], axis=0)
                    Lio = np.mean([x["Lio"] for x in all_runs[(ds, n)]], axis=0)
                else:
                    L, Lio = all_runs[(ds, n)][j]["L"], all_runs[(ds, n)][j]["Lio"]
                fw = window(L, r.idx)
                P["max"][n] = odds(fw["max"])
                P["top5"][n] = odds(fw["top5"])
                P["without_io"][n] = odds(window(Lio, r.idx)["max"])
                node_names = all_runs[(ds, n)][0]["nodes"]     # It was `names`, which overwrote the list of the models
                N["max"][n] = N["top5"][n] = B.network_nodes(L, r.idx, node_names)
                N["without_io"][n] = B.network_nodes(Lio, r.idx, node_names)
            for var, v in P.items():
                if var == "without_io" and B.is_launch(DATASET):   # Under v1_launch identical to
                    continue                                     # max, not written in the launch; under v1 it stays
                mn = f"{NAME}_{var}_" + (f"s{seed}" if seed != "ins" else "ins")
                how = NODE_SCORE_DESCRIPTION + ("; ensemble of the seeds: mean of L over the seeds, then the window" if seed == "ins" else "")
                B.write(mn, ds, v, scalar=f"{mn}: Network A",
                        calibration_pool_in_sample=False, network_seed=str(seed),
                        seed=seed if seed != "ins" else "ins:" + ",".join(map(str, seeds)),
                        calibration_pool_out_of_sample="4 folds per boot; the judged runs by the network trained on the whole pool",
                        **no_node_info(ds, data), **B.network_attr(N[var], var, how))
                if mn not in names:
                    names.append(mn)
    (SCRATCH / "names.json").write_text(json.dumps(names))
    write_log(f"wrote {len(names)} models: {names}")


def phase_measure():
    from ros2_anomaly.evaluation import event_metrics as meter
    names = json.loads((SCRATCH / "names.json").read_text())
    d = B.measure(names)  # noqa: F841
    # references of the same bench
    from ros2_anomaly.bench.r_pretrained import SIMPLE_NAMES  # noqa: PLC0415
    files = [BENCH_DIR / "pretrained_npz" / f"{SIMPLE_NAMES[m]}_{ds}.npz" for m in ("max_z", "rel_strong") for ds in DATASET]
    files += [B.OUTPUT_DIR / f"C1_masked_max_ins{i}__{ds}.npz" for i in range(8) for ds in DATASET]
    cells, rows, cache = [], [], {}
    for f in files + [B.OUTPUT_DIR / f"{n}__{ds}.npz" for n in names for ds in DATASET]:
        c, rr = meter.evaluate_cell(f, cache)
        cells += c
        rows += rr
    C = pd.DataFrame(cells)
    R = pd.DataFrame(rows)
    C.to_csv(B.TABLES_DIR / f"meter_{NAME}_with_references.csv", index=False)
    R.to_csv(B.TABLES_DIR / f"meter_{NAME}_with_references_per_run.csv", index=False)
    write_log("measurement written")


def phase_attribution(seeds):
    """Slow Drift of the judged runs (creep and saturations, by the class map of the meter): delay and top nodes at the alarm."""
    from ros2_anomaly.evaluation import event_metrics as meter
    names = json.loads((SCRATCH / "names.json").read_text())
    rows = []
    for ds in DATASET:
        data = B.load(ds)
        routes = dataset_routes(ds)
        man = meter.manifest(str(B.DATASETS_DIR / ds))
        cand = [(n, B.OUTPUT_DIR / f"{n}__{ds}.npz") for n in names]
        cand += [("max_z", BENCH_DIR / "pretrained_npz" / f"zscore_largest_column_{ds}.npz")]
        for mod, f in cand:
            dd, info = meter.read(f)
            segs = meter.segments(dd, info, man)
            pool_segs_ = [r for r in segs if r["role"] == "calibration_pool"]
            for point_value in (1.0, 6.0):
                k, th = thresholds(pool_segs_, point_value)
                for reg, theta in th.items():
                    for sg in segs:
                        if sg["role"] != "judged" or not is_slow_drift(sg["type"]):
                            continue
                        r = data[sg["run"]]
                        i = alarm_row(sg, reg, theta, k)
                        row = dict(ds=ds, model=mod, point_value=point_value, rule=reg, run=sg["run"][-30:],
                                    target_name=r.target_name)
                        if i is not None:
                            w = int(round(sg["t1"][i] / 10.0)) - 1
                            if mod == "max_z":
                                M, nd = maxz_nodes(r)
                            else:
                                seed = mod.rsplit("_", 1)[1]
                                if seed == "ins":
                                    Ls = [np.load(seed_dir(s) / f"lse__{ds}__{sg['run']}.npz") for s in seeds]
                                    key = "Lio" if "without_io" in mod else "L"
                                    M = np.mean([x[key] for x in Ls], axis=0)
                                    nd = list(Ls[0]["nodes"])
                                else:
                                    x = np.load(seed_dir(int(seed[1:])) / f"lse__{ds}__{sg['run']}.npz")
                                    M, nd = x["Lio" if "without_io" in mod else "L"], list(x["nodes"])
                            top = top_nodes(M, nd, w)
                            row.update(delay_s=sg["t1"][i] - sg["a"], attributed=is_attributed(r, top, routes.get(sg["run"])),
                                       top=" ".join(top))
                        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(B.TABLES_DIR / f"attribution_{NAME}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 140)
    print(d.to_string(index=False))


def phase_no_training(seeds):
    """P37: the same network with the initial weights of the seeds of the repeat, no training step.

    torch.manual_seed(seed) and Network() as in train(), so the weights are those the trained network would start from; every run is scored with the same function as phase_write (node_lse(column_s(m, r), r): normalization and reference of the run), the ensemble of the seeds as the mean, then window and odds. Without --fold: fitted on the run, one file per dataset and repeat, all the runs."""
    for ds in DATASET:
        data = B.load(ds)
        per_run = {}
        for seed in seeds:
            torch.manual_seed(seed)
            m = Network().to(DEV)
            m.eval()
            with torch.no_grad():
                for n, r in data.items():
                    X, _, nodes = node_lse(column_s(m, r), r)
                    per_run.setdefault(n, []).append((X, nodes))
            del m
            torch.cuda.empty_cache()
        P, N = {"max": {}, "top5": {}}, {"max": {}, "top5": {}}
        for n, r in data.items():
            X = np.mean([x[0] for x in per_run[n]], axis=0)
            fw = window(X, r.idx)
            P["max"][n], P["top5"][n] = odds(fw["max"]), odds(fw["top5"])
            N["max"][n] = N["top5"][n] = B.network_nodes(X, r.idx, per_run[n][0][1])
        for var, v in P.items():
            mn = f"{NAME}_P37_{var}_ins"
            B.write(mn, ds, v, scalar=f"{mn}: untrained weights (P37)", calibration_pool_in_sample=False,
                    network_seed="ins", seed="ins:" + ",".join(map(str, seeds)), without_training=True,
                    catalogue_role="control", **B.network_attr(N[var], var, NODE_SCORE_DESCRIPTION + "; untrained weights"))
        write_log(f"P37 {NAME} {ds} seeds {list(seeds)}: wrote {len(P)} files")


def main():
    setup_gpu()
    phase = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]]
    if phase == "train":
        for s in seeds:
            phase_train(s)
    elif phase == "weights_p0":                      # (decision 1a)
        for s in seeds:
            phase_p0_weights(s)
    elif phase == "development":
        for s in seeds:
            phase_develop(s)
    elif phase == "write":
        phase_write(seeds)
    elif phase == "without_training":          # P37
        phase_no_training(seeds)
    elif phase == "measure":
        phase_measure()
    elif phase == "attribution":
        phase_attribution(seeds)


if __name__ == "__main__":
    main()
