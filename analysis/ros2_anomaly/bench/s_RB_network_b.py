"""RB: Network B, node PFN with explicit reference.

Rules R1-R6, written before any number on the validation or on the cross meter. Structure (folds, real nulls, target and process, writing) as in s_R_network_a.py.

One single network for C1_sim and C2_robot (it sees no names). Training only on a synthetic prior (Gaussian copula fitted on the real nodes of the pool) and on the pool runs. Pool out of sample with 4 folds per boot; judged runs scored once, with the network frozen (phase `write`).
The attribute names of the torch modules are the keys of the saved state dicts (network_*.pt), and the Bench attributes Z, PR, MS, ... are set by name: they are part of the saved weights.

Usage (GPU 1, by exception; the phase words are the command-line interface):
  CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 python -m ros2_anomaly.bench.s_RB_network_b tempi
  ...                                                ros2_anomaly.bench.s_RB_network_b train 0 1 2
  ...                                                ros2_anomaly.bench.s_RB_network_b development 0
  ...                                                ros2_anomaly.bench.s_RB_network_b write 0 1 2 [3 ... 7]
  ...                                                ros2_anomaly.bench.s_RB_network_b attribution <models>
In the launch the plan adds --dataset, --fold, --seed, --repetition (and --protocol), read by measurement_bench.options when the module runs as a script; the launch phases are train, weights_p0 (P1 with the weights of P0), write and without_training (P37).

Importing the module computes, as the old module did at import, the datasets, the families of the active metric set, the folds of the launch (one set of folds per process) and the working folder: the launch modules that import it (the transfer runs) rely on that. The GPU setup, TF32 included, is in setup_gpu(), which an importer that trains or scores must call.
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

DEV = torch.device("cuda:0")          # the only visible one


def setup_gpu():
    """GPU check, thread count, GPU memory cap and TF32 (the old script did this at import time; s_E1d and s_RB_probe_columns call it too)."""
    if not (os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
            or (os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and os.environ.get("GPU_0_GRANTED") == "1")):
        raise SystemExit("STOP: launch with CUDA_VISIBLE_DEVICES=1 (GPU 0 only with GPU_0_GRANTED=1)")
    torch.set_num_threads(6)
    torch.cuda.set_per_process_memory_fraction(20.0 / 70.0, 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

NAME = "RB"
DATASET = B.DATASET            # BENCH_DATASET or --dataset, by default C1_sim and C2_robot
# Restricted to the active metric set (BENCH_SET); under v1 the list as before, under v1_launch without io_write_kbs
FAMILIES = B.families(["cb_count", "cb_max_us", "cb_mean_us", "cb_p95_us", "cb_p99_us", "cb_std_us", "cpu_pct_max",
                       "cpu_pct_mean", "invol_ctx_per_s", "io_write_kbs", "num_threads_mean", "pub_count", "rss_mb_mean",
                       "vol_ctx_per_s"] + B.I.extra_active())  # the columns outside V1 of a wider set, none under v1_launch
NF = len(FAMILIES)
PSUTIL = set(B.families(["cpu_pct_max", "cpu_pct_mean", "invol_ctx_per_s", "io_write_kbs", "num_threads_mean",
                         "rss_mb_mean", "vol_ctx_per_s"] + B.I.extra_active(process=True)))  # none under v1_launch
IO = FAMILIES.index("io_write_kbs") if "io_write_kbs" in FAMILIES else None   # None under v1_launch
COUNT_FAMILIES = [FAMILIES.index("cb_count"), FAMILIES.index("pub_count")]
N_FOLDS = 4
# The without_training phase does not train, hence no --fold (fitted on the run)
NO_TRAINING = __name__ == "__main__" and sys.argv[1:2] == ["without_training"]
if B.is_launch(DATASET) and not NO_TRAINING:   # One set of folds per process (--fold)
    N_FOLDS = len(B.single_fold())
T_SER = 360                     # training length (the real runs are <= 322)
NQ = 128
STEPS = int(os.environ.get("RB_STEPS", "3000"))
LR, WD = 1e-3, 1e-4
SHARE = 32                      # nodes per group in the batch: real, real+fault, synthetic, synthetic+fault
NULL_WEIGHT = 4.0
SMAX = 8.0
K_LIVE = 6
D = 48
HEADS = 4
CURRICULUM = 0.15
SCRATCH = B.cache_dir("network_b", DATASET)  # bench_paths, key of root, manifest and metric set
LOG = BENCH_DIR / "s_RB_network_b.log"


def write_log(row):
    print(row, flush=True)
    with open(LOG, "a") as h:
        h.write(time.strftime("%H:%M:%S ") + row + "\n")


def slog(v):
    return torch.sign(v) * torch.log1p(torch.abs(v))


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


# ------------------------------------------------------------------ data (copied from Network A)
def z_zero(r):
    """z of the raw zero of every column (as run_columns of Network A)."""
    x = r.x.astype(np.float64)
    z = r.z.astype(np.float64)
    z0 = np.empty(z.shape[1], np.float32)
    for j in range(z.shape[1]):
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
    return np.clip(z0, -50, 50)


def target_process(r, b):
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


def run_nodes(r):
    """Tensors per node: Z (N, T, NF), presence (N, NF), missing (N, T, NF), z0 (N, NF), list of the nodes."""
    Z = r.z.astype(np.float32).copy()
    Z[0] = Z[1]
    z0c = z_zero(r)
    nodes = sorted(set(r.node))
    ni = {n: i for i, n in enumerate(nodes)}
    T = Z.shape[0]
    ZN = np.zeros((len(nodes), T, NF), np.float32)
    PR = np.zeros((len(nodes), NF), bool)
    MS = np.zeros((len(nodes), T, NF), np.uint8)
    Z0 = np.zeros((len(nodes), NF), np.float32)
    for j, (n, m) in enumerate(zip(r.node, r.metric)):
        i, f = ni[n], FAMILIES.index(m)
        ZN[i, :, f] = Z[:, j]
        PR[i, f] = True
        MS[i, :, f] = ~np.isfinite(r.x[:, j])
        Z0[i, f] = z0c[j]
    return ZN, PR, MS, Z0, nodes


def node_copula(Zn, pres, rows):
    """Marginals (NF, NQ), Ledoit-Wolf correlation of the normal scores (NF, NF), rho1 (NF)."""
    from scipy.stats import norm, rankdata
    from sklearn.covariance import ledoit_wolf
    X = Zn[rows]
    n = len(X)
    Q = np.zeros((NF, NQ), np.float32)
    R = np.eye(NF, dtype=np.float32)
    rho = np.zeros(NF, np.float32)
    ok = []
    U = np.zeros_like(X, dtype=np.float64)
    for f in range(NF):
        if not pres[f]:
            continue
        Q[f] = np.quantile(X[:, f], np.linspace(0, 1, NQ), method="lower")
        if np.ptp(X[:, f]) <= 0:
            continue
        U[:, f] = norm.ppf(rankdata(X[:, f]) / (n + 1))
        u = U[:, f]
        a, b = u[1:] - u[1:].mean(), u[:-1] - u[:-1].mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        rho[f] = np.clip((a * b).sum() / den if den > 0 else 0.0, -0.5, 0.9)
        ok.append(f)
    if len(ok) >= 2:
        C, _ = ledoit_wolf(U[:, ok])
        d = np.sqrt(np.diag(C))
        C = C / d[:, None] / d[None, :]
        R[np.ix_(ok, ok)] = C
    return Q, R, rho


def ref_spearman(Zn, pres, rows):
    from scipy.stats import spearmanr
    S = np.zeros((NF, NF), np.float32)
    ok = [f for f in range(NF) if pres[f] and np.ptp(Zn[rows, f]) > 0]
    if len(ok) >= 2:
        c = spearmanr(Zn[rows][:, ok]).correlation
        c = np.atleast_2d(np.nan_to_num(c))
        S[np.ix_(ok, ok)] = c
    np.fill_diagonal(S, 0.0)
    return S


class Bench:
    """All the nodes of the pool runs of the two datasets, as tensors on the GPU."""

    def __init__(self):
        t0 = time.time()
        self.data = {ds: B.load(ds) for ds in DATASET}
        from ros2_anomaly.bench import s_B_common as SB   # routes() and no_node_reason() of B1, the same rule
        routes = {ds: SB.routes(ds) for ds in DATASET}
        self.no_node = {}            # {pool run: reason} of the runs without a culprit node (shadow saturation)
        L = {k: [] for k in ("Z", "PR", "MS", "Z0", "W", "NR", "LN", "INJ", "Q", "R", "RHO", "SP")}
        self.calibration_pool_runs = []           # (ds, name, fold, start, n nodes)
        self.n_clean = self.n_far = self.n_excluded = 0
        start = 0
        for ds in DATASET:
            data = self.data[ds]
            fold_of_boot = folds(data)
            for name, r0 in data.items():
                if r0.role != "calibration_pool":
                    continue
                for r in SB.pieces_of(r0, T_SER):   # Long clean runs in pieces
                    ZN, PR, MS, Z0, nodes = run_nodes(r)
                    N, T, _ = ZN.shape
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
                    bound = np.array([n in proc for n in nodes])
                    W = np.where(bound[:, None], pre[None, :], alive[None, :]).astype(np.uint8)   # (N, T)
                    self.n_clean += int(pre.sum()) * N
                    self.n_far += int((W.astype(bool) & ~pre[None, :]).sum())
                    self.n_excluded += int((alive & ~pre).sum()) * int(bound.sum())
                    clean = np.nonzero((np.arange(T) >= 1) & (t0s + 10 <= r.a))[0]
                    ref = np.arange(1, r.n_ref)
                    for i in range(N):
                        Q, R, rho = node_copula(ZN[i], PR[i], clean)
                        L["Q"].append(Q), L["R"].append(R), L["RHO"].append(rho)
                        L["SP"].append(ref_spearman(ZN[i], PR[i], ref))
                    Zp = np.zeros((N, T_SER, NF), np.float32)
                    Zp[:, :T] = ZN
                    Mp = np.zeros((N, T_SER, NF), np.uint8)
                    Mp[:, :T] = MS
                    Wp = np.zeros((N, T_SER), np.uint8)
                    Wp[:, :T] = W
                    L["Z"].append(Zp), L["MS"].append(Mp), L["W"].append(Wp), L["PR"].append(PR), L["Z0"].append(Z0)
                    L["NR"].append(np.full(N, r.n_ref)), L["LN"].append(np.full(N, T)), L["INJ"].append(~bound)
                    self.calibration_pool_runs.append((ds, name, fold_of_boot[r.boot], start, N))
                    start += N
        for k, v in L.items():
            a = np.concatenate(v) if k in ("Z", "MS", "W", "PR", "Z0", "NR", "LN", "INJ") else np.stack(v)
            if k in ("NR", "LN"):
                a = a.astype(np.int64)
            setattr(self, k, torch.from_numpy(a).to(DEV))
        self.PR = self.PR.bool()
        self.INJ = self.INJ.bool()
        write_log(f"bench: {len(self.calibration_pool_runs)} pool runs, {len(self.Z)} nodes; null node-rows clean before "
                  f"the onset {self.n_clean}, far from the reference (after the onset, nodes not of the target) "
                  f"{self.n_far}, excluded (target and process after the onset) {self.n_excluded}, "
                  f"{time.time() - t0:.0f} s")
        if self.no_node:
            write_log(f"bench: {len(self.no_node)} pool runs without a culprit node (fault windows out of the "
                      f"clean data, no injectable column): {sorted(self.no_node)}")

    def subset(self, fold_out, only=False):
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
    k = torch.randint(0, len(sub["starts"]), (n,), device=DEV, generator=g)
    u = torch.rand(n, device=DEV, generator=g)
    if injectable:                 # The run among those with injectable columns (the same if all have them)
        if len(sub["inj_counts"]) != len(sub["starts"]):
            k = torch.randint(0, len(sub["inj_counts"]), (n,), device=DEV, generator=g)
        return sub["inj"][sub["inj_starts"][k] + (u * sub["inj_counts"][k]).long()]
    return sub["starts"][k] + (u * sub["counts"][k]).long()


# ------------------------------------------------------------------ features (as Network A)
def ref_statistics(V, nref):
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


def memory_channels(V, nref):
    """V (B, T) z; returns (B, 7, T): slog z, alive, u from the start of the alive part, u30, u60, CUSUM up and down."""
    Bn, T = V.shape
    t = torch.arange(T, device=V.device)[None]
    med, sd, rho, Vs, n, rm = ref_statistics(V, nref)
    sdf = sd.clamp(min=0.25)
    rc = rho.clamp(0.0, 0.8)
    sf = torch.sqrt((1 + rc) / (1 - rc))[:, None]
    zc = (V - med[:, None]) / sdf[:, None]
    live = (t >= nref[:, None]).float()
    nl = torch.cumsum(live.expand(Bn, T), 1).clamp(min=1)
    u0 = torch.cumsum(zc * live, 1) / torch.sqrt(nl) / sf * live
    Cz = torch.cumsum(zc * (t >= 1).float(), 1)
    Cz0 = torch.cat([torch.zeros(Bn, 1, device=V.device), Cz], 1)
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
    return torch.stack([slog(V), live.expand(Bn, T), slog(u0), slog(us[0]), slog(us[1]), slog(Su), slog(Sd)], 1)


def cell_inputs(V, pres, miss, z0, nref):
    """V (B, T, NF) -> cells (B, T, NF, 8)."""
    Bn, T, _ = V.shape
    m = memory_channels(V.permute(0, 2, 1).reshape(Bn * NF, T), nref.repeat_interleave(NF))
    m = m.view(Bn, NF, 7, T).permute(0, 3, 1, 2)
    X = torch.cat([m, miss.float()[..., None]], -1)       # v2: no zero indicator
    return X * pres[:, None, :, None].float()


# ------------------------------------------------------------------ network
class Attention(torch.nn.Module):
    def __init__(self, d=D, h=HEADS):
        super().__init__()
        self.h = h
        self.q = torch.nn.Linear(d, d)
        self.kv = torch.nn.Linear(d, 2 * d)
        self.o = torch.nn.Linear(d, d)

    def forward(self, x, ctx, mask):
        """x (N, Lq, d), ctx (N, Lk, d), mask bool (N, 1, Lq, Lk) True = attends."""
        N, Lq, d = x.shape
        Lk = ctx.shape[1]
        q = self.q(x).view(N, Lq, self.h, d // self.h).transpose(1, 2)
        k, v = self.kv(ctx).view(N, Lk, 2, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(y.transpose(1, 2).reshape(N, Lq, d))


class FFN(torch.nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.n = torch.nn.LayerNorm(d)
        self.f = torch.nn.Sequential(torch.nn.Linear(d, 4 * d), torch.nn.GELU(), torch.nn.Linear(4 * d, d))

    def forward(self, x):
        return x + self.f(self.n(x))


class ColumnLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.n = torch.nn.LayerNorm(D)
        self.a = Attention()
        self.f = FFN()

    def forward(self, x, mask):
        y = self.n(x)
        return self.f(x + self.a(y, y, mask))


class RowLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.n1 = torch.nn.LayerNorm(D)
        self.a1 = Attention()
        self.n2 = torch.nn.LayerNorm(D)
        self.n2c = torch.nn.LayerNorm(D)
        self.a2 = Attention()
        self.f = FFN()

    def forward(self, x, m_self, m_cross, alive):
        y = self.n1(x)
        x = x + self.a1(y, y, m_self)
        x = x + self.a2(self.n2(x), self.n2c(x), m_cross) * alive[..., None]
        return self.f(x)


class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = torch.nn.Linear(8, D)
        self.fam = torch.nn.Embedding(NF, D)
        self.role = torch.nn.Embedding(2, D)
        self.col = torch.nn.ModuleList([ColumnLayer() for _ in range(2)])
        self.np_ = torch.nn.LayerNorm(D)
        self.pool_s = torch.nn.Linear(D, HEADS)
        self.pool_v = torch.nn.Linear(D, D)
        self.pool_m = torch.nn.Linear(2 * D, D)          # v2: plus the maximum over the cells
        self.rows = torch.nn.ModuleList([RowLayer() for _ in range(2)])
        self.head = torch.nn.Sequential(torch.nn.LayerNorm(D), torch.nn.Linear(D, D), torch.nn.GELU(),
                                         torch.nn.Linear(D, 1))

    def forward(self, X, pres, nref, length):
        Bn, T, C, _ = X.shape
        t = torch.arange(T, device=X.device)
        alive = (t[None] >= nref[:, None]) & (t[None] < length[:, None])               # (B, T)
        ref = (t[None] >= 1) & (t[None] < nref[:, None])
        h = self.cell(X) + self.fam.weight[None, None] + self.role(alive.long())[:, :, None]
        h = h.view(Bn * T, C, D)
        pm = pres[:, None, :].expand(Bn, T, C).reshape(Bn * T, 1, 1, C)
        for s in self.col:
            h = s(h, pm)
        y = self.np_(h)
        sc = self.pool_s(y).masked_fill(~pm[:, 0, 0, :, None], float("-inf")).softmax(1)   # (BT, C, H)
        v = self.pool_v(y).view(Bn * T, C, HEADS, D // HEADS)
        r = (sc[..., None] * v).sum(1).reshape(Bn * T, D)
        mx = y.masked_fill(~pm[:, 0, 0, :, None], float("-inf")).max(1).values
        r = self.pool_m(torch.cat([r, mx], -1)).reshape(Bn, T, D)
        # masks between rows
        q, k = t[:, None], t[None, :]
        diag = (q == k)[None]
        rr = ref[:, :, None] & ref[:, None, :]
        vv = alive[:, :, None] & alive[:, None, :] & ((q - k) >= 0)[None] & ((q - k) < K_LIVE)[None]
        valid = ref | alive
        m_self = (rr | vv | (~valid[:, :, None] & diag))[:, None]
        m_cross = ((alive[:, :, None] & ref[:, None, :]) | (~alive[:, :, None] & diag))[:, None]
        vf = alive.to(r.dtype)
        for s in self.rows:
            r = s(r, m_self, m_cross, vf)
        return SMAX * torch.tanh(self.head(r)[..., 0].float() / SMAX)                # (B, T)


# ------------------------------------------------------------------ prior
def lu(shape, lo, hi, g):
    return torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * torch.rand(shape, device=DEV, generator=g))


def column_subset(pres, kmin, kmax, g):
    """Mask (B, NF) of k random present columns, k uniform in [kmin, min(kmax, present)]."""
    bn = pres.shape[0]
    npres = pres.sum(1)
    hi = torch.minimum(torch.as_tensor(kmax, device=DEV).expand(bn), npres).clamp(min=1)
    k = kmin + (torch.rand(bn, device=DEV, generator=g) * (hi - kmin + 1).float()).long()
    k = torch.minimum(k, hi)
    sc = torch.where(pres, torch.rand(bn, NF, device=DEV, generator=g), torch.full((bn, NF), 2.0, device=DEV))
    rk = sc.argsort(1).argsort(1)
    return (rk < k[:, None]) & pres


def fault_params(bn, nref, length, g):
    span = (length - 5 - nref - 1).clamp(min=1)
    onset = nref + 1 + (torch.rand(bn, device=DEV, generator=g) * span).long()
    onset = torch.minimum(onset, length - 2)
    weights = torch.tensor([2.0, 1, 1, 1, 1, 1], device=DEV)
    kind = torch.multinomial(weights, bn, replacement=True, generator=g)
    Dd = torch.randint(3, 201, (bn,), device=DEV, generator=g)
    Dr = torch.randint(20, 201, (bn,), device=DEV, generator=g)
    return dict(onset=onset, type=kind, D=Dd, Dr=Dr)


def fault_label(P, length, T):
    t = torch.arange(T, device=DEV)[None]
    rel = t - P["onset"][:, None]
    lab = torch.where((P["type"] == 3)[:, None], rel >= 0, (rel >= 0) & (rel < (P["D"] + 3)[:, None]))
    return lab & (t < (length - 1)[:, None])


def ar1(e, rho, g=None, lag=160):
    """Stationary AR(1) as a filter truncated at `lag` lags via FFT; e (B, NF, T) N(0,1) innovations, rho (B, NF) in [-0.5; 0.9] (0.9^160 = 5e-8). The first `lag` innovations are a fresh warm-up."""
    Bn, C, T = e.shape
    pre = torch.randn(Bn, C, lag, device=e.device, generator=g)
    x = torch.cat([pre, e], -1)
    k = torch.arange(lag, device=e.device).float()
    h = torch.sqrt(1 - rho ** 2)[..., None] * rho[..., None].abs() ** k * torch.where(
        rho[..., None] < 0, (-1.0) ** k, torch.ones_like(k))
    n = 1 << int(math.ceil(math.log2(T + 2 * lag)))
    y = torch.fft.irfft(torch.fft.rfft(x, n) * torch.fft.rfft(h, n), n)
    return y[..., lag:lag + T]


def synthetic_nodes(bn, sub, g, P, dependent, nref=None):
    """Nodes from the copula of a donor; with P (fault parameters) it applies the correlation break in the latent space to the nodes of type 0 and sets type 2 (step) where there is no pair at 0.35."""
    T = T_SER
    d = draw(sub, bn, g)
    if nref is None:
        nref = torch.randint(24, 201, (bn,), device=DEV, generator=g)
    pres0 = BENCH.PR[d]
    drop = torch.rand(bn, NF, device=DEV, generator=g) < 0.2
    pres = pres0 & ~drop
    pres = torch.where((pres.sum(1) >= 2)[:, None], pres, pres0)
    if dependent:
        R = BENCH.R[d].clone()
        A = torch.randn(bn, NF, NF, device=DEV, generator=g)
        Qm = torch.linalg.matrix_exp(0.15 * (A - A.transpose(1, 2)) / 2)
        R = Qm @ R @ Qm.transpose(1, 2)
        ev, U = torch.linalg.eigh(R)
        ev = (ev.clamp(min=1e-4) * lu((bn, NF), 0.5, 2.0, g))
        R = U @ torch.diag_embed(ev) @ U.transpose(1, 2)
        dg = torch.sqrt(torch.diagonal(R, dim1=1, dim2=2))
        R = R / dg[:, :, None] / dg[:, None, :]
    else:
        R = torch.eye(NF, device=DEV).expand(bn, NF, NF).clone()
    Lc = torch.linalg.cholesky(R + 1e-4 * torch.eye(NF, device=DEV))
    jump = torch.rand(bn, T, device=DEV, generator=g) < 0.01
    seg = torch.cumsum(jump.long(), 1)
    fac = lu((bn, T), 0.7, 1.4, g)
    fac[:, 0] = 1.0
    sig = fac.gather(1, seg)
    e = (Lc @ torch.randn(bn, NF, T, device=DEV, generator=g)) * sig[:, None, :] / 1.00005
    rho = BENCH.RHO[d]
    u = ar1(e, rho, g)
    if P is not None:
        Rabs = (R.abs() * pres[:, None, :] * pres[:, :, None]) * (1 - torch.eye(NF, device=DEV))
        best = Rabs.max(2).values                                         # best partner per column
        cand = (best >= 0.35) & pres
        broken_correlation = (P["type"] == 0) & cand.any(1)
        P["type"] = torch.where((P["type"] == 0) & ~broken_correlation, torch.full_like(P["type"], 2), P["type"])
        sc = torch.where(cand, torch.rand(bn, NF, device=DEV, generator=g), torch.full((bn, NF), -1.0, device=DEV))
        j = sc.argmax(1)
        group = torch.nn.functional.one_hot(j, NF).bool()
        others = column_subset(pres & ~group, 1, 3, g) & (torch.rand(bn, 1, device=DEV, generator=g) < 0.5)
        group = group | others
        rj = best.gather(1, j[:, None])[:, 0].clamp(min=0.35)
        amax = 1 - 0.3 / rj
        alpha = -1 + (amax + 1) * torch.rand(bn, device=DEV, generator=g)
        w = ar1(torch.randn(bn, 1, T, device=DEV, generator=g).expand(bn, NF, T).contiguous(), rho, g)
        t = torch.arange(T, device=DEV)[None]
        rel = t - P["onset"][:, None]
        inside = (rel >= 0) & (rel < P["D"][:, None])
        where_ = (broken_correlation[:, None, None] & group[:, :, None] & inside[:, None, :])
        a = alpha[:, None, None]
        u = torch.where(where_, a * u + torch.sqrt(1 - a ** 2) * w, u)
    p = 0.5 * (1 + torch.erf(u / math.sqrt(2)))
    qi = (p * NQ).long().clamp(0, NQ - 1)                                   # (B, NF, T)
    V = BENCH.Q[d].gather(2, qi)                                            # (B, NF, T)
    med = BENCH.Q[d][:, :, NQ // 2]
    f = lu((bn, 1), 0.5, 3.0, g)
    V = (med[:, :, None] + f[:, :, None] * (V - med[:, :, None])).clamp(-50, 50)
    z0 = (med + f * (BENCH.Z0[d] - med)).clamp(-50, 50)
    V = V.permute(0, 2, 1) * pres[:, None, :]
    length = torch.full((bn,), T, device=DEV)
    t = torch.arange(T, device=DEV)[None]
    W = ((t >= nref[:, None]) & (t < T - 1)).float()
    miss = torch.zeros(bn, T, NF, dtype=torch.uint8, device=DEV)
    return V, pres, miss, z0, nref, length, W


def inject(V, pres, nref, length, z0, SP, P, g):
    """Faults of type 1-5 (and 0 on the real nodes, with SP) on V (B, T, NF). SP None: type 0 is already done."""
    bn, T, _ = V.shape
    t = torch.arange(T, device=DEV)[None]
    rel = t - P["onset"][:, None]
    inside = (rel >= 0) & (rel < P["D"][:, None]) & (t < (length - 1)[:, None])
    med, sd, _, _, _, _ = ref_statistics(V.permute(0, 2, 1).reshape(bn * NF, T), nref.repeat_interleave(NF))
    med, sig = med.view(bn, NF), sd.view(bn, NF).clamp(min=0.25)
    kind = P["type"]
    if SP is not None:                    # correlation break on the real nodes: permutation or reversed ranks
        cand = ((SP.abs() * pres[:, None, :]).max(2).values >= 0.35) & pres
        broken_correlation = (kind == 0) & cand.any(1)
        kind = torch.where((kind == 0) & ~broken_correlation, torch.full_like(kind, 2), kind)
        P["type"] = kind
        sc = torch.where(cand, torch.rand(bn, NF, device=DEV, generator=g), torch.full((bn, NF), -1.0, device=DEV))
        j = sc.argmax(1)
        col = V.gather(2, j[:, None, None].expand(bn, T, 1))[..., 0]       # (B, T)
        tf = t.float().expand(bn, T)
        pos_t = torch.where(inside, tf, T + tf).argsort(dim=1, stable=True)
        perm = torch.rand(bn, T, device=DEV, generator=g) < 0.5
        k_perm = torch.where(inside, torch.rand(bn, T, device=DEV, generator=g), 2 + tf)
        pos_r = k_perm.argsort(dim=1, stable=True)
        inf = torch.full_like(col, float("inf"))
        pos_a = torch.where(inside, col, inf).argsort(dim=1, stable=True)
        pos_d = torch.where(inside, -col, inf).argsort(dim=1, stable=True)
        new_p = torch.zeros_like(col).scatter(1, pos_t, col.gather(1, pos_r))
        new_c = torch.zeros_like(col).scatter(1, pos_a, col.gather(1, pos_d))
        use_p = perm[:, :1].expand(bn, T)
        new = torch.where(use_p, new_p, new_c)
        colv = torch.where(broken_correlation[:, None], new, col)
        V = V.scatter(2, j[:, None, None].expand(bn, T, 1), colv[..., None])
    tt = kind[:, None, None]
    dn = inside[:, :, None]
    # 1 an edge that stops: a count column towards zero
    sc = torch.rand(bn, NF, device=DEV, generator=g) + 2.0 * torch.zeros(bn, NF, device=DEV).index_fill(
        1, torch.tensor(COUNT_FAMILIES, device=DEV), 1.0)
    sc = torch.where(pres, sc, torch.full_like(sc, -1.0))
    c1 = torch.nn.functional.one_hot(sc.argmax(1), NF).bool()[:, None, :]
    fz = torch.rand(bn, 1, 1, device=DEV, generator=g) * 0.5
    z0e = z0[:, None, :]
    V = torch.where((tt == 1) & dn & c1, z0e + fz * (V - z0e), V)
    # 2 step on a subset
    sel = column_subset(pres, 1, NF, g)[:, None, :]
    signs = torch.where(torch.rand(bn, NF, device=DEV, generator=g) < 0.5, -1.0, 1.0)
    A = (sig * lu((bn, NF), 0.3, 30, g) * signs)[:, None, :]
    V = torch.where((tt == 2) & dn & sel, V + A, V)
    # 3 ramp on 1-3 columns, then plateau
    sel3 = column_subset(pres, 1, 3, g)[:, None, :]
    gp = (sig * lu((bn, NF), 0.003, 1.0, g) * signs)[:, None, :]
    steps_ = torch.clamp(rel + 1, min=0).minimum(P["Dr"][:, None]).float()[:, :, None]
    V = torch.where((tt == 3) & sel3, V + gp * steps_, V)
    # 4 frozen values (also the whole node)
    sel4 = torch.where(torch.rand(bn, 1, device=DEV, generator=g) < 0.3, pres,
                       column_subset(pres, 1, NF, g))[:, None, :]
    before = V.gather(1, (P["onset"] - 1)[:, None, None].expand(bn, 1, NF))
    V = torch.where((tt == 4) & dn & sel4, before.expand(bn, T, NF), V)
    # 5 variance
    kv = lu((bn, 1, 1), 1.5, 5.0, g)
    m = med[:, None, :]
    V = torch.where((tt == 5) & dn & sel, m + (V - m) * kv, V)
    return (V.clamp(-50, 50) * pres[:, None, :]), fault_label(P, length, T)


def batch(sub, g, step):
    bn = SHARE
    c1 = draw(sub, bn, g)
    c2 = draw(sub, bn, g, injectable=True)
    cc = torch.cat([c1, c2])
    Vr, Wr, nr, lr_ = BENCH.Z[cc].clone(), BENCH.W[cc].float(), BENCH.NR[cc], BENCH.LN[cc]
    pr, ms, z0r, SP = BENCH.PR[cc], BENCH.MS[cc], BENCH.Z0[cc], BENCH.SP[cc]
    P = fault_params(bn, nr[bn:], lr_[bn:], g)
    Vi, lab_i = inject(Vr[bn:], pr[bn:], nr[bn:], lr_[bn:], z0r[bn:], SP[bn:], P, g)
    Vr = torch.cat([Vr[:bn], Vi])
    lab_r = torch.cat([torch.zeros(bn, T_SER, dtype=torch.bool, device=DEV), lab_i])
    dep = step >= CURRICULUM * STEPS
    Vs0, ps0, ms0, z0s0, ns0, ls0, Ws0 = synthetic_nodes(bn, sub, g, None, dep)
    # the synthetic nodes with a fault: parameters first, because the correlation break lives in the latent space
    ns1 = torch.randint(24, 201, (bn,), device=DEV, generator=g)
    P2 = fault_params(bn, ns1, torch.full((bn,), T_SER, device=DEV), g)
    Vs1, ps1, ms1, z0s1, ns1, ls1, Ws1 = synthetic_nodes(bn, sub, g, P2, dep, nref=ns1)
    Vs1, lab_s1 = inject(Vs1, ps1, ns1, ls1, z0s1, None, P2, g)
    V = torch.cat([Vr, Vs0, Vs1])
    pres = torch.cat([pr, ps0, ps1])
    miss = torch.cat([ms, ms0, ms1])
    z0 = torch.cat([z0r, z0s0, z0s1])
    nref = torch.cat([nr, ns0, ns1])
    length = torch.cat([lr_, ls0, ls1])
    W = torch.cat([Wr, Ws0, Ws1])
    lab = torch.cat([lab_r, torch.zeros(bn, T_SER, dtype=torch.bool, device=DEV), lab_s1])
    weight = torch.where(lab, torch.ones_like(W), NULL_WEIGHT * W)
    return V, pres, miss, z0, nref, length, lab.float(), weight


def auc(s, y, w):
    s, y = s[w > 0], y[w > 0]
    o = torch.argsort(s)
    r = torch.empty_like(s)
    r[o] = torch.arange(1, len(s) + 1, device=s.device, dtype=s.dtype)
    npos = y.sum()
    nneg = len(y) - npos
    return float(((r * y).sum() - npos * (npos + 1) / 2) / (npos * nneg))


def forward_pass(m, V, pres, miss, z0, nref, length):
    X = cell_inputs(V, pres, miss, z0, nref)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return m(X, pres, nref, length)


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
    control = [batch(sub_control, gv, STEPS) for _ in range(6)]
    t0 = time.time()
    every = max(STEPS // 6, 1)
    for step in range(STEPS + 1):
        if step % every == 0 or step == STEPS:
            m.eval()
            with torch.no_grad():
                S, Y, Wt, L = [], [], [], []
                for V, pr, ms, z0, nr, ln, y, w in control:
                    s = forward_pass(m, V, pr, ms, z0, nr, ln)
                    L.append(float((F.binary_cross_entropy_with_logits(s, y, reduction="none") * w).sum() / w.sum()))
                    S.append(s.flatten()), Y.append(y.flatten()), Wt.append(w.flatten())
                a = auc(torch.cat(S), torch.cat(Y), torch.cat(Wt))
            m.train()
            # the plan parses this line into the training curves (plan.curves_from_log): its words must not change
            write_log(f"    {name} passo {step} perdita di controllo {np.mean(L):.4f} AUC riga {a:.4f} "
                       f"({time.time() - t0:.0f} s)")
        if step == STEPS:
            break
        V, pr, ms, z0, nr, ln, y, w = batch(sub, g, step)
        s = forward_pass(m, V, pr, ms, z0, nr, ln)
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
def node_s(m, r):
    """s per node and window of a run, with and without io_write: (N, T) each, and the list of the nodes."""
    ZN, PR, MS, Z0, nodes = run_nodes(r)
    N, T, _ = ZN.shape
    V = torch.from_numpy(ZN).to(DEV)
    pr = torch.from_numpy(PR).to(DEV)
    ms = torch.from_numpy(MS).to(DEV)
    z0 = torch.from_numpy(Z0).to(DEV)
    nr = torch.full((N,), r.n_ref, device=DEV)
    ln = torch.full((N,), T, device=DEV)
    out, outio = [], []
    for i in range(0, N, 64):
        sl = slice(i, i + 64)
        out.append(forward_pass(m, V[sl], pr[sl], ms[sl], z0[sl], nr[sl], ln[sl]))
        p2 = pr[sl].clone()
        if IO is not None:                                    # under v1_launch the column is not there
            p2[:, IO] = False
        keep = p2.any(1)
        p2 = torch.where(keep[:, None], p2, pr[sl])          # a node with only io_write stays as it is
        s2 = forward_pass(m, V[sl] * p2[:, None, :], p2, ms[sl], z0[sl], nr[sl], ln[sl])
        outio.append(torch.where(keep[:, None], s2, torch.full_like(s2, -SMAX)))
    return torch.cat(out).cpu().numpy(), torch.cat(outio).cpu().numpy(), nodes


def window(Sn, idx):
    X = Sn[:, idx]
    top = -np.sort(-X, axis=0)[:min(5, X.shape[0])]
    return {"max": X.max(axis=0), "top5": top.mean(axis=0)}


def odds(v):
    return np.exp(np.clip(v, -30, 30))


# written into the npz info: the text stays as it is
NODE_SCORE_DESCRIPTION = ("s of the node from the network (nodes_s; without_io: without io_write_kbs), mean over the seeds of the group; the window "
             "is the odds of the maximum (or of the mean of the 5 highest) over the nodes")


def seed_dir(seed):
    p = SCRATCH / f"seed{seed}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def weights_dir(seed):
    """On P1 there is no training: the weights are those of P0, same seed and set of folds."""
    if B.PB.protocol() == "P0":
        return seed_dir(seed)
    p = B.p0_cache_dir("network_b", DATASET) / f"seed{seed}"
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
                    S, Sio, nodes = node_s(m, r)
                    np.savez(seed_dir(seed) / f"s__{ds}__{n}.npz", S=S, Sio=Sio, nodes=np.array(nodes))
            write_log(f"TIMES {NAME} seed {seed} fold {p}: weights of P0, scoring of the pool {time.time() - t0:.0f} s, "
                      f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
            del m
            torch.cuda.empty_cache()


def phase_train(seed):
    global BENCH
    if "BENCH" not in globals():
        BENCH = Bench()
    for p in list(range(N_FOLDS)) + [None]:
        f = seed_dir(seed) / f"network_{'all' if p is None else p}.pt"
        sub = BENCH.subset(p)
        # the plan parses this name into the training curves (plan.curves_from_log): its words must not change
        name = f"{NAME} seme {seed} piega {'all' if p is None else p}"
        write_log(f"{name}: {len(sub['starts'])} runs, {int(sub['counts'].sum())} nodes, {len(sub['inj'])} injectable")
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        m = train(sub, seed, name, BENCH.subset(p, only=True))
        npar = sum(x.numel() for x in m.parameters())
        torch.save(m.state_dict(), f)
        t_train = time.time() - t0
        t1 = time.time()
        if p is not None:
            for ds, nm, fold_of_boot in dict.fromkeys(x[:3] for x in BENCH.calibration_pool_runs):   # Once per run
                if fold_of_boot != p:
                    continue
                r = BENCH.data[ds][nm]
                S, Sio, nodes = node_s(m, r)
                np.savez(seed_dir(seed) / f"s__{ds}__{nm}.npz", S=S, Sio=Sio, nodes=np.array(nodes))
        write_log(f"TIMES {name}: {npar} parameters, training {t_train:.0f} s, scoring of the pool "
                  f"{time.time() - t1:.0f} s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        del m
        torch.cuda.empty_cache()


def phase_timing():
    """Speed test on the prior only: 60 steps, no validation data."""
    global BENCH, STEPS
    BENCH = Bench()
    sub = BENCH.subset(None)
    m = Network().to(DEV)
    write_log(f"parameters {sum(x.numel() for x in m.parameters())}")
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    g = torch.Generator(device=DEV)
    g.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    for phase, n in (("warm-up", 5), ("measure", 40)):
        torch.cuda.synchronize()
        t0 = time.time()
        tl = 0.0
        for i in range(n):
            ta = time.time()
            V, pr, ms, z0, nr, ln, y, w = batch(sub, g, 10 ** 9)
            torch.cuda.synchronize()
            tl += time.time() - ta
            s = forward_pass(m, V, pr, ms, z0, nr, ln)
            l = (F.binary_cross_entropy_with_logits(s, y, reduction="none") * w).sum() / w.sum()
            opt.zero_grad()
            l.backward()
            opt.step()
        torch.cuda.synchronize()
        write_log(f"times {phase}: {(time.time() - t0) / n:.3f} s per step, of which batch {tl / n:.3f} s; "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB; loss {float(l.detach()):.4f}; "
                  f"positives {float((y * (w > 0)).sum() / (w > 0).sum()):.3f}")


# ------------------------------------------------------------------ meter on a set of runs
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
    from ros2_anomaly.evaluation import event_metrics as meter
    if not np.isfinite(theta):
        return None
    st = meter.onsets(meter.alarms(r, rule, theta, k), rule)
    inside = [i for i in st if r["t1"][i] > r["a"] and r["t0"][i] <= r["b"] + meter.CATCH_TOLERANCE]
    return inside[0] if inside else None


def top_nodes(M, nodes, w, k=5):
    v = np.where(np.isfinite(M[:, w]), M[:, w], -np.inf)
    return [nodes[i] for i in np.argsort(-v)[:k]]


def maxz_nodes(r):
    nodes = sorted(set(r.node))
    idx = {n: i for i, n in enumerate(nodes)}
    ni = np.array([idx[n] for n in r.node])
    M = np.full((len(nodes), r.z.shape[0]), -np.inf)
    np.maximum.at(M, ni, np.abs(r.z.astype(float)).T)
    return M, nodes


def calibration_pool_from_file(f, data):
    """Scores of the pool runs only from a file of the bench (never the judged runs)."""
    z = np.load(f)
    out = {}
    for n, r in data.items():
        if r.role != "calibration_pool":
            continue
        m = z["run"] == n
        w = z["window_id"][m].astype(int)
        s = z["score"][m].astype(float)
        o = np.argsort(w)
        assert np.array_equal(w[o], r.idx), n
        out[n] = s[o]
    return out


def phase_develop(seed):
    """Out-of-sample pool only: thresholds at 1/h on the clean data of the pool, catches per class, attributed probe; next to them max_z, maha, Network A seed 0 on the same pool runs. No judged run is touched."""
    from ros2_anomaly.evaluation import event_metrics as meter
    rows = []
    for ds in DATASET:
        data = B.load(ds)
        # the runs with the calibration_pool role are the clean runs of the training folds: the models learn from them here, and out of sample the meter calibrates its threshold on the same runs
        training_pool = [n for n, r in data.items() if r.role == "calibration_pool"]
        L = {n: np.load(seed_dir(seed) / f"s__{ds}__{n}.npz") for n in training_pool}
        models = {"RB_max": {n: odds(window(L[n]["S"], data[n].idx)["max"]) for n in training_pool},
                   "RB_top5": {n: odds(window(L[n]["S"], data[n].idx)["top5"]) for n in training_pool},
                   "RB_without_io": {n: odds(window(L[n]["Sio"], data[n].idx)["max"]) for n in training_pool},
                   "max_z": calibration_pool_from_file(BENCH_DIR / "pretrained_npz" / f"zscore_largest_column_{ds}.npz", data),
                   "maha": calibration_pool_from_file(BENCH_DIR / "pretrained_npz" / f"mahalanobis_node_plain_{ds}.npz", data),
                   "R_A_max_s0": calibration_pool_from_file(B.OUTPUT_DIR / f"R_A_cusum_max_s0__{ds}.npz", data)}
        for mod, Pm in models.items():
            segs = segments_from(ds, Pm, data, lambda d: "calibration_pool")
            for point_value in (1.0, 6.0):
                k, th = thresholds(segs, point_value)
                for reg, theta in th.items():
                    fp = meter.false_alarms_per_hour(segs, reg, theta, k)
                    caught = {cl: 0 for cl in ("Step", "Broken Correlation", "Slow Drift")}
                    for sg in segs:
                        i = alarm_row(sg, reg, theta, k)
                        if i is not None:
                            caught[sg["fault_class"]] += 1
                        if sg["fault_class"] == "Slow Drift" and mod.startswith(("RB", "max_z")):
                            r = data[sg["run"]]
                            if i is None:
                                delay, attributed, top = np.nan, False, []
                            else:
                                w = int(round(sg["t1"][i] / 10.0)) - 1
                                if mod == "max_z":
                                    M, nd = maxz_nodes(r)
                                else:
                                    M, nd = L[sg["run"]]["Sio" if mod == "RB_without_io" else "S"], list(L[sg["run"]]["nodes"])
                                top = top_nodes(M, nd, w)
                                delay, attributed = sg["t1"][i] - sg["a"], is_attributed(r, top, dataset_routes(ds).get(sg["run"]))
                            rows.append(dict(ds=ds, model=mod, point_value=point_value, rule=reg, run=sg["run"][-28:],
                                              target_name=r.target_name, delay_s=delay, attributed=attributed,
                                              top=" ".join(top[:5])))
                    rows.append(dict(ds=ds, model=mod, point_value=point_value, rule=reg, run="ALL", calibration_pool_false_alarms=fp,
                                      **{f"catches_{c}": v for c, v in caught.items()}))
    d = pd.DataFrame(rows)
    d.to_csv(seed_dir(seed) / "calibration_pool_development.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    t = d[d.run == "ALL"].drop(columns=["delay_s", "attributed", "top", "target_name"], errors="ignore")
    print(t[t.point_value == 1.0].round(2).to_string(index=False))
    s = d[d.run != "ALL"][["ds", "model", "point_value", "rule", "run", "target_name", "delay_s", "attributed", "top"]]
    print(s[(s.point_value == 1.0)].to_string(index=False))


# ------------------------------------------------------------------ judged runs, network frozen
def load_s(seed, ds, n):
    return np.load(seed_dir(seed) / f"s__{ds}__{n}.npz")


def phase_write(seeds):
    for seed in seeds:
        m = Network().to(DEV)
        m.load_state_dict(B.PB.load_weights(weights_dir(seed), "network_all.pt", map_location=DEV))
        m.eval()
        t0 = time.time()
        for ds in DATASET:
            for n, r in B.load(ds).items():
                if r.role == "judged":
                    S, Sio, nodes = node_s(m, r)
                    np.savez(seed_dir(seed) / f"s__{ds}__{n}.npz", S=S, Sio=Sio, nodes=np.array(nodes))
        write_log(f"TIMES {NAME} seed {seed}: scoring of the judged runs {time.time() - t0:.0f} s")
    groups = [(f"s{s}", [s]) for s in seeds]
    if all(s in seeds for s in (0, 1, 2)):
        groups.append(("ins3", [0, 1, 2]))
    if all(s in seeds for s in range(8)):
        groups.append(("ins8", list(range(8))))
    if B.is_launch(DATASET) and len(seeds) > 1:   # In the launch the ensemble of the seeds of the
        groups.append(("ins", list(seeds)))     # repeat enters, with the same name in every repeat
    names = []
    for ds in DATASET:
        data = B.load(ds)
        for suff, ss in groups:
            P = {"max": {}, "top5": {}, "without_io": {}}
            N = {"max": {}, "top5": {}, "without_io": {}}          # attribution
            for n, r in data.items():
                X = [load_s(s, ds, n) for s in ss]
                S = np.mean([x["S"] for x in X], axis=0)
                Sio = np.mean([x["Sio"] for x in X], axis=0)
                fw = window(S, r.idx)
                P["max"][n] = odds(fw["max"])
                P["top5"][n] = odds(fw["top5"])
                P["without_io"][n] = odds(window(Sio, r.idx)["max"])
                N["max"][n] = N["top5"][n] = B.network_nodes(S, r.idx, X[0]["nodes"])
                N["without_io"][n] = B.network_nodes(Sio, r.idx, X[0]["nodes"])
            for var, v in P.items():
                if var == "without_io" and B.is_launch(DATASET):   # Under v1_launch identical to
                    continue                                     # max, not written in the launch; under v1 it stays
                mn = f"{NAME}_{var}_{suff}"
                B.write(mn, ds, v, scalar=f"{mn}: Network B", calibration_pool_in_sample=False,
                        network_seeds=str(ss), seed=("ins:" if suff == "ins" else "") + ",".join(map(str, ss)),
                        calibration_pool_out_of_sample="4 folds per boot; the judged runs by the network trained on the whole pool",
                        **no_node_info(ds, data), **B.network_attr(N[var], var, NODE_SCORE_DESCRIPTION))
                if mn not in names:
                    names.append(mn)
    old = json.loads((SCRATCH / "names.json").read_text()) if (SCRATCH / "names.json").exists() else []
    (SCRATCH / "names.json").write_text(json.dumps(sorted(set(old) | set(names))))
    write_log(f"wrote {len(names)} models: {names}")


# ------------------------------------------------------------------ attribution of Slow Drift
def node_matrix(mod, ds, run, r):
    """Node scores (N, T) that the model uses in the window: for RB the mean over the seeds of the group."""
    if mod == "max_z":
        return maxz_nodes(r)
    parts = mod.split("_")
    suff = parts[-1]
    ss = [int(suff[1:])] if suff.startswith("s") else (list(range(3)) if suff == "ins3" else list(range(8)))
    X = [load_s(s, ds, run) for s in ss]
    key = "Sio" if "without_io" in mod else "S"
    return np.mean([x[key] for x in X], axis=0), list(X[0]["nodes"])


def phase_attribution(models):
    """For every catch of a Slow Drift run: validation meter (threshold from the pool, judged runs only) and cross meter (threshold from the other boots, all the runs). Attributed if the target is among the 5 top nodes."""
    from ros2_anomaly.evaluation import event_metrics as meter
    rows = []
    for ds in DATASET:
        data = B.load(ds)
        man = meter.manifest(str(B.DATASETS_DIR / ds))
        for mod in models:
            f = (BENCH_DIR / "pretrained_npz" / f"zscore_largest_column_{ds}.npz") if mod == "max_z" else B.OUTPUT_DIR / f"{mod}__{ds}.npz"
            dd, info = meter.read(f)
            segs = [s for s in meter.segments(dd, info, man) if not s["base"]]
            clean = [s for s in segs if s["clean"].any()]
            v = np.concatenate([s["s"][s["clean"]] for s in clean])
            kx = float(np.quantile(np.log1p(np.maximum(v[np.isfinite(v)], 0)), meter.QUANTILE_K_CU))
            pool_segs_ = [s for s in segs if s["role"] == "calibration_pool"]
            for point_value in (1.0, 6.0):
                kv, thv = thresholds(pool_segs_, point_value)
                for reg in meter.RULES:
                    for sg in segs:
                        if sg["fault_class"] != "Slow Drift":
                            continue
                        r = data[sg["run"]]
                        boots = r.boot
                        inside = [s for s in clean if data[s["run"]].boot != boots]
                        thx = meter.calibrate(inside, reg, kx, point_value)
                        cases = [("crossed", thx, kx)]
                        if sg["role"] == "judged":
                            cases.append(("validation", thv[reg], kv))
                        for meter_name, th, k in cases:
                            i = alarm_row(sg, reg, th, k)
                            row = dict(ds=ds, model=mod, meter=meter_name, point_value=point_value, rule=reg,
                                        run=sg["run"][-30:], role=sg["role"], target_name=r.target_name,
                                        dummy_node=(r.target_name.lstrip("/") == "creep_probe"), catch=i is not None)
                            if i is not None:
                                w = int(round(sg["t1"][i] / 10.0)) - 1
                                M, nd = node_matrix(mod, ds, sg["run"], r)
                                top = top_nodes(M, nd, w)
                                row.update(delay_s=sg["t1"][i] - sg["a"], attributed=is_attributed(r, top, dataset_routes(ds).get(sg["run"])),
                                           top=" ".join(top))
                            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(B.TABLES_DIR / f"attribution_{NAME}.csv", index=False)
    return d


def phase_no_training(seeds):
    """P37: the same network with the initial weights of the seeds of the repeat, no training step.

    torch.manual_seed(seed) and Network() as in train(), so the weights are those the trained network would start from; every run is scored with the same function as phase_write (node_s(m, r): normalization and reference of the run), the ensemble of the seeds as the mean, then window and odds. Without --fold: fitted on the run, one file per dataset and repeat, all the runs."""
    for ds in DATASET:
        data = B.load(ds)
        per_run = {}
        for seed in seeds:
            torch.manual_seed(seed)
            m = Network().to(DEV)
            m.eval()
            with torch.no_grad():
                for n, r in data.items():
                    X, _, nodes = node_s(m, r)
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
    seeds = [int(s) for s in sys.argv[2:] if s.isdigit()]
    if phase == "tempi":
        phase_timing()
    elif phase == "train":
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
    elif phase == "attribution":
        mods = sys.argv[2:]
        d = phase_attribution(mods)
        pd.set_option("display.width", 250)
        pd.set_option("display.max_colwidth", 140)
        print(d.to_string(index=False))


if __name__ == "__main__":
    main()
