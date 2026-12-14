"""Family J: J0, J1a, J1b, J2 and variants.
Writes the files of the bench (prefix J), the node scores of the Slow Drift runs (for the attribution) and M6.
Usage: OMP_NUM_THREADS=4 python -m ros2_anomaly.bench.s_J_models [--dataset <ds,...>]
Attribution: every file of the bench also has the node score (J0, J1a, J1b the mean of the 3 highest |q| of the node; J2 the maximum of the b statistics of the series of the node, of which the window is a monotone transformation of the maximum). With BENCH_OUTPUT it writes elsewhere and does not touch the per-node files of NODES_DIR.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, ndtri_exp
from scipy.stats import rankdata

from ros2_anomaly.bench import measurement_bench as B
from ros2_anomaly.bench import s_J_common as J

# Set by main() after the command-line options: B.cache_dir("J", B.DATASET) / "nodes". Importing does nothing but
# define.
NODES_DIR = None
N_REF = 1e5
K_PEERS, RHO_MIN, MIN_PEERS = 8, 0.3, 3
W_J2 = (30, 90, 180)


def mad(a, axis=0):
    return np.median(np.abs(a - np.median(a, axis=axis, keepdims=True)), axis=axis)


def scale(v, R):
    return np.maximum(1.4826 * mad(v[R]), 0.25)


def spearman(Z):
    Rk = np.apply_along_axis(rankdata, 0, Z)
    Rk = Rk - Rk.mean(0)
    n = np.sqrt((Rk ** 2).sum(0))
    n[n == 0] = 1
    Rk = Rk / n
    return Rk.T @ Rk


def residuals(r, cols, beta_shrink):
    """q of J1 on the columns cols (same order). beta_shrink False: J1a, True: J1b."""
    z = r.z.astype(float)
    R = slice(1, r.n_ref)
    nR = r.n_ref - 1
    q = np.zeros((len(z), len(cols)))
    pos = {c: k for k, c in enumerate(cols)}
    for f, ii in J.per_family(r, cols).items():
        Zf = z[:, ii]
        M = len(ii)
        if M - 1 >= MIN_PEERS:
            C = spearman(Zf[R])
            np.fill_diagonal(C, -np.inf)
        for a, c in enumerate(ii):
            zc = Zf[:, a]
            if M - 1 < MIN_PEERS:
                m = np.zeros(len(z))
            else:
                order = np.argsort(-C[a])
                P = [p for p in order[:K_PEERS] if C[a, p] >= RHO_MIN]
                if len(P) < MIN_PEERS:
                    P = [p for p in range(M) if p != a]
                m = np.median(Zf[:, P], axis=1)
            beta = 1.0
            if beta_shrink:
                lam = 0.25 * nR
                beta = ((zc[R] * m[R]).sum() + lam) / ((m[R] ** 2).sum() + lam)
            res = zc - beta * m
            q[:, pos[c]] = res / scale(res, R)
    return q


def per_node(r, cols, Q):
    """Q (T, len(cols)) absolute values per series -> (T, nodes) mean of the 3 highest, and the node names."""
    node = np.array(r.node)[cols]
    names = sorted(set(node))
    out = np.zeros((len(Q), len(names)))
    for k, n in enumerate(names):
        A = np.sort(Q[:, node == n], axis=1)[:, ::-1]
        out[:, k] = A[:, :3].mean(axis=1)
    return out, names


def j2(r, cols, base, W):
    """base (T, len(cols)): z or q. Returns (B' per window (T,), b per node (T, nodes), names, rho_rk)."""
    T = len(base)
    R = slice(1, r.n_ref)
    met = np.array(r.metric)[cols]
    node = np.array(r.node)[cols]
    rng = np.random.default_rng(B.block_of(r.name))
    Sall, Mall, which = [], [], []
    for f in J.FAMILIES:
        ii = np.where(met == f)[0]
        M = len(ii)
        if M < 5:
            continue
        X = base[:, ii]
        XR = np.sort(X[R], axis=0)
        nR = len(XR)
        F = np.empty_like(X)
        for a in range(M):
            lo = np.searchsorted(XR[:, a], X[:, a], side="left")
            hi = np.searchsorted(XR[:, a], X[:, a], side="right")
            F[:, a] = (lo + 0.5 * (hi - lo)) / nR
        sR = np.maximum(X[R].std(axis=0), 0.25)
        above = X > XR[-1]
        F = np.where(above, 1 + (X - XR[-1]) / sR, F)
        if f in J.TWO_TAILED:
            below = X < XR[0]
            F = np.where(below, -(XR[0] - X) / sR, F)
            F = np.abs(F - 0.5)
        key = rng.random(F.shape)
        order = np.lexsort((key, F), axis=-1)
        rk = np.empty_like(order)
        np.put_along_axis(rk, order, np.arange(M)[None, :].repeat(T, 0), axis=1)
        Sall.append(2.0 * rk / (M - 1))
        Mall.append(np.full(M, M))
        which.append(ii)
    S = np.concatenate(Sall, axis=1)
    Mv = np.concatenate(Mall)
    ii = np.concatenate(which)
    SR = S[R]
    a, b = SR[1:] - SR[1:].mean(0), SR[:-1] - SR[:-1].mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    rho = np.where(den > 0, (a * b).sum(0) / np.where(den > 0, den, 1), 0.0)
    rho_rk = float(np.clip(np.median(rho), 0.0, 0.8))
    S0 = S.copy()
    S0[0] = 0.0
    C = np.cumsum(S0, axis=0)
    t = np.arange(T)
    lo = np.maximum(1, t - W + 1)
    n = np.maximum(t - lo + 1, 1).astype(float)
    v = (C[t] - C[lo - 1]) / n[:, None]
    v[0] = 1.0
    varS = (Mv + 1) / (3.0 * (Mv - 1))
    Weff = n * (1 - rho_rk) / (1 + rho_rk)
    bstat = (v - 1) / np.sqrt(varS[None, :] / Weff[:, None])
    Bm = bstat.max(axis=1)
    N_test = len(ii) * 360.0

    def transform(Bm):
        logq = log_ndtr(-Bm) + np.log(N_test / N_REF)
        logq = np.minimum(logq, np.log(0.999999))
        return -ndtri_exp(logq)
    Bp = transform(Bm)
    j2.transform = transform                     # the last one used, for the check of the attribution
    names = sorted(set(node[ii]))
    nod = np.full((T, len(names)), -np.inf)
    for k, nm in enumerate(names):
        sel = node[ii] == nm
        nod[:, k] = bstat[:, sel].max(axis=1)
    return Bp, nod, names, rho_rk


def save_nodes(model, ds, r, M, names):
    if r.fault_class != "Slow Drift" or os.environ.get("BENCH_OUTPUT"):
        return
    NODES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NODES_DIR / f"{model}__{ds}__{r.name}.npz", M=M.astype(np.float32), nodes=np.array(names))


def main():
    global NODES_DIR
    sys.argv = B.options(sys.argv)   # --dataset, --fold, ... before the folders
    NODES_DIR = B.cache_dir("J", B.DATASET) / "nodes"  # bench_paths, key with root, manifest and metric set
    # the names the models are written under, composed below from the mode and the window
    models = ["J0_narrow", "J1a_narrow", "J1b_narrow", "J0_wide", "J1a_wide",
              "J2_W30", "J2_W90", "J2_W180", "J2r_W90", "J2_W90_wide"]
    m6, rho_log = [], []
    for ds in B.DATASET:          # BENCH_DATASET or --dataset, by default C1_sim and C2_robot
        with B.cell(models, ds):
            data = B.load(ds)
            p = {m: {} for m in models}
            nd = {m: {} for m in models}            # attribution: (M[r.idx], names) per run
            ctl = {m: {} for m in models}
            for name, r in data.items():
                z = r.z.astype(float)
                R = slice(1, r.n_ref)
                O = slice(r.n_ref, r.n_pre)
                for mode in ("narrow", "wide"):
                    cols = J.kept_columns(r, mode)
                    q0 = z[:, cols] / scale(z[:, cols], R)
                    M0, names = per_node(r, cols, np.abs(q0))
                    p[f"J0_{mode}"][name] = M0.max(axis=1)[r.idx]
                    nd[f"J0_{mode}"][name] = (M0[r.idx], names)
                    save_nodes(f"J0_{mode}", ds, r, M0, names)
                    qa = residuals(r, cols, False)
                    Ma, names = per_node(r, cols, np.abs(qa))
                    p[f"J1a_{mode}"][name] = Ma.max(axis=1)[r.idx]
                    nd[f"J1a_{mode}"][name] = (Ma[r.idx], names)
                    save_nodes(f"J1a_{mode}", ds, r, Ma, names)
                    if mode == "narrow":
                        qb = residuals(r, cols, True)
                        Mb, names = per_node(r, cols, np.abs(qb))
                        p["J1b_narrow"][name] = Mb.max(axis=1)[r.idx]
                        nd["J1b_narrow"][name] = (Mb[r.idx], names)
                        save_nodes("J1b_narrow", ds, r, Mb, names)
                        met = np.array(r.metric)[cols]
                        for stretch, sl in (("R", R), ("O", O)):
                            if sl.stop - sl.start < 8:
                                continue
                            ratio = qa[sl].std(0) / np.maximum(q0[sl].std(0), 1e-9)
                            for f in J.FAMILIES:
                                s = met == f
                                if s.any():
                                    m6.append(dict(dataset=ds, run=name, role=r.role, stretch=stretch, family=f,
                                                   n=int(s.sum()), ratio=float(np.median(ratio[s]))))
                            m6.append(dict(dataset=ds, run=name, role=r.role, stretch=stretch, family="ALL",
                                           n=len(cols), ratio=float(np.median(ratio))))
                        for W in W_J2:
                            Bp, nod, names, rr = j2(r, cols, z[:, cols], W)
                            p[f"J2_W{W}"][name] = Bp[r.idx]
                            nd[f"J2_W{W}"][name] = (nod[r.idx], names)
                            ctl[f"J2_W{W}"][name] = B.check_max(f=j2.transform)
                            save_nodes(f"J2_W{W}", ds, r, nod, names)
                            rho_log.append(dict(dataset=ds, run=name, model=f"J2_W{W}", rho_rk=rr))
                        Bp, nod, names, rr = j2(r, cols, qa, 90)
                        p["J2r_W90"][name] = Bp[r.idx]
                        nd["J2r_W90"][name] = (nod[r.idx], names)
                        ctl["J2r_W90"][name] = B.check_max(f=j2.transform)
                        save_nodes("J2r_W90", ds, r, nod, names)
                        rho_log.append(dict(dataset=ds, run=name, model="J2r_W90", rho_rk=rr))
                    else:
                        Bp, nod, names, rr = j2(r, cols, z[:, cols], 90)
                        p["J2_W90_wide"][name] = Bp[r.idx]
                        nd["J2_W90_wide"][name] = (nod[r.idx], names)
                        ctl["J2_W90_wide"][name] = B.check_max(f=j2.transform)
                        save_nodes("J2_W90_wide", ds, r, nod, names)
                        rho_log.append(dict(dataset=ds, run=name, model="J2_W90_wide", rho_rk=rr))
            for m, v in p.items():
                # the `how` texts are written into the npz info
                if m.startswith("J2"):
                    how = ("maximum of the b statistics of the series of the node; the window is the monotone transform "
                           "B' of the maximum over the nodes")
                else:
                    how = "mean of the 3 highest |q| among the series of the node (per_node)"
                B.write(m, ds, v, scalar=f"{m}, family J", calibration_pool_in_sample=False,
                        nodes=nd[m], attribution="node", how=how,
                        check=ctl[m] if m.startswith("J2") else B.check_max())
            print("written", ds, flush=True)
    B.TABLES_DIR.mkdir(parents=True, exist_ok=True)   # With a new BENCH_OUTPUT the folder did not exist
    pd.DataFrame(m6).to_csv(B.TABLES_DIR / "J_M6_scale_residual.csv", index=False)
    pd.DataFrame(rho_log).to_csv(B.TABLES_DIR / "J_J2_rho_rk.csv", index=False)


if __name__ == "__main__":
    main()
