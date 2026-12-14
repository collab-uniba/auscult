"""Family I: I1 (GLR on two-sample windows, normalized per scale) and I2 (per-node mixture with Chan's two-sided score), with rules written before the numbers.

Phases (the phase words are the command-line interface):
  kappa                 test I-b on the pool only: choice of kappa (writes kappa.json into the cache folder I/)
  write <ds>            scores of all the variants with the chosen kappa, B.write, node scores into the cache folder
  measure               B.measure on the I_ models
  attribution           Slow Drift catches and top nodes, validation meter and cross meter
Usage: OMP_NUM_THREADS=4 python -m ros2_anomaly.bench.s_I_many_streams <phase> [...]
Launch datasets: python -m ros2_anomaly.bench.s_I_many_streams write --dataset <ds,...> [--fold <folds>]: only the write phase; without --fold the models that do not read the pool, with --fold the I1 variants with tau from the pool (main_launch).
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtri_exp

from ros2_anomaly.bench import measurement_bench as B
from ros2_anomaly.config import BENCH_DIR
from ros2_anomaly.evaluation import event_metrics as meter

DATASET = ("C1_sim", "C2_robot")
# Set by main() after the command-line options: None on the launch datasets (there the historical scratch folder is
# neither needed nor touched), otherwise B.cache_dir("I", DATASET) (bench_paths, key with root, manifest and metric
# set), created. Importing does nothing but define.
SCRATCH = None
W = np.array([1, 2, 3, 4, 6, 9, 12, 18, 30, 45, 60, 90])
CM = np.pi / 2
FAMILY_TAU_FLOOR = 3.0     # declared correction: families almost always at zero gave tau 0
KAPPAS = {"inf": np.inf, "1": 1.0, "0.6": 0.6, "0.37": 0.37}
# Restricted to the active metric set (BENCH_SET); under v1 the full list, under v1_launch
# without io_write_kbs
FAMILIES = B.families(["cb_count", "cb_max_us", "cb_mean_us", "cb_p95_us", "cb_p99_us", "cb_std_us", "cpu_pct_max",
                       "cpu_pct_mean", "invol_ctx_per_s", "io_write_kbs", "num_threads_mean", "pub_count", "rss_mb_mean",
                       "vol_ctx_per_s"] + B.I.extra_active())  # the columns outside V1 of a wider set, none under v1_launch


_LAUNCH = False             # True on the launch datasets (main_launch)
WITHOUT_CALIBRATION_POOL = ("scan_statistic_no_threshold",)   # With the I2 models they do not read the pool: in the launch fitted on the run


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    if _LAUNCH:                 # In the launch nothing goes to the historical scratch folder (the log goes to the log of the cell)
        return
    with open(SCRATCH / "log.txt", "a") as h:
        h.write(msg + "\n")


# ------------------------------------------------------------------ shared step P
def V(w, rho):
    f = (1 + rho) / (1 - rho)
    return w * f - 2 * rho * (1 - rho ** w) / (1 - rho) ** 2


def statistic(r, kappa, corr=True, truncate=True):
    """|U| for the rows r.idx: array (T, len(W), J) float32, plus the mask of the degenerate columns."""
    z = r.z.astype(float)
    ref = z[1:r.n_ref]
    n = ref.shape[0]
    m = np.median(ref, axis=0)
    mad = 1.4826 * np.median(np.abs(ref - m), axis=0)
    s = np.maximum(np.clip(ref, m - 3 * mad, m + 3 * mad).std(axis=0), 0.25)
    a, b = ref[1:] - ref[1:].mean(0), ref[:-1] - ref[:-1].mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    rho = np.clip(np.where(den > 0, (a * b).sum(0) / np.where(den > 0, den, 1), 0.0), 0.0, 0.8)
    f = (1 + rho) / (1 - rho)
    q75, q25 = np.percentile(ref, [75, 25], axis=0)
    deg = (q75 - q25 == 0) | (n < 20)
    d = z - m
    dc = np.clip(d, -4 * s, 4 * s) if truncate else d
    post = d[r.n_ref:]
    postc = dc[r.n_ref:]
    C = np.vstack([np.zeros((1, z.shape[1])), np.cumsum(postc, axis=0)])
    pos = r.idx - r.n_ref               # position in the stretch after the reference
    T, J = len(r.idx), z.shape[1]
    A = np.zeros((T, len(W), J), np.float32)
    nu = np.maximum(kappa * (n / f - 1), 5.0) if np.isfinite(kappa) else None
    for k, w in enumerate(W):
        ne = np.minimum(w, pos + 1).astype(float)
        if w == 1:
            D = post[pos]
        else:
            D = C[pos + 1] - C[pos + 1 - ne.astype(int)]
        var = ne[:, None] * f[None] - 2 * rho[None] * (1 - rho[None] ** ne[:, None]) / (1 - rho[None]) ** 2
        if corr:
            var = var + CM * f[None] * ne[:, None] ** 2 / n
        U = np.abs(D / (s[None] * np.sqrt(var)))
        if nu is not None:
            ls = stats.t.logsf(U, nu[None])
            U = -ndtri_exp(ls)
            U = np.maximum(U, 0.0)
        if w == 1:
            U[:, deg] = np.abs(d[r.idx][:, deg])
        else:
            U[:, deg] = 0.0
        A[:, k, :] = U
    return A, deg


def structure(r):
    """Columns sorted by node: order, starts of the blocks, node names, family of every column."""
    node = np.array(r.node)
    o = np.argsort(node, kind="stable")
    nodes, starts = np.unique(node[o], return_index=True)
    fam = np.array([FAMILIES.index(m) if m in FAMILIES else -1 for m in r.metric])
    return o, starts, list(nodes), fam


def target_process(r, nodes):
    """Nodes of the target and of its process (raw cpu_pct_mean or rss_mb_mean equal on all the windows)."""
    b = "/" + r.target_name.lstrip("/") if r.target_name else ""
    out = {b} if b in nodes else set()
    if b not in nodes:
        return out
    col = {(n, m): i for i, (n, m) in enumerate(zip(r.node, r.metric))}
    for met in ("cpu_pct_mean", "rss_mb_mean"):
        if (b, met) not in col:
            continue
        xb = r.x[:, col[(b, met)]]
        if np.nanstd(xb) == 0:
            continue
        for n in nodes:
            if (n, met) in col and np.array_equal(r.x[:, col[(n, met)]], xb, equal_nan=True):
                out.add(n)
    return out


def masks(r):
    t1 = (r.idx + 1) * 10.0
    return t1 <= r.a, t1 > r.a      # clean (as the meter), from the onset on


# ------------------------------------------------------------------ calibration
def calibrate_S(series, masks_, point_value=1.0):
    """Lowest threshold with at most `point_value` episodes (rule S) per hour on the windows of the masks."""
    segs = [{"s": np.asarray(s, float), "clean": np.asarray(mk, bool), "row_duration_s": 10.0}
            for s, mk in zip(series, masks_) if np.asarray(mk).any()]
    th = meter.calibrate(segs, "S", 0.0, point_value)
    return th if np.isfinite(th) else np.nanmax(np.concatenate([s["s"] for s in segs]))


def episodes_S(s, mk, th):
    al = s > th
    st = al & ~np.r_[False, al[:-1]]
    return int((st & mk).sum())


# ------------------------------------------------------------------ phase kappa (pool only)
def phase_kappa():
    import statsmodels.api as sm
    rows = []
    for ds in DATASET:
        data = B.load(ds)
        # the runs with the calibration_pool role are the clean runs of the training folds: the models learn from them here, and out of sample the meter calibrates its threshold on the same runs
        training_pool = {n: r for n, r in data.items() if r.role == "calibration_pool"}
        for kn, kv in KAPPAS.items():
            M, P = {}, {}
            for n, r in training_pool.items():
                A, _ = statistic(r, kv)
                M[n] = A.max(axis=2)                     # (T, W)
                P[n] = masks(r)[0]
            tau = np.array([calibrate_S([M[n][:, k] for n in training_pool], [P[n] for n in training_pool]) for k in range(len(W))])
            S = {n: (M[n] / tau[None]).max(axis=1) for n in training_pool}
            th6 = calibrate_S(list(S.values()), [P[n] for n in training_pool], 6.0)
            ep = np.array([episodes_S(S[n], P[n], th6) for n in training_pool])
            hours = np.array([P[n].sum() * 10 / 3600 for n in training_pool])
            lnr = np.log([training_pool[n].n_ref for n in training_pool])
            X = sm.add_constant(lnr)
            fit = sm.GLM(ep, X, family=sm.families.Poisson(), offset=np.log(hours)).fit()
            rows.append(dict(ds=ds, kappa=kn, slope=fit.params[1], se=fit.bse[1], episodes=int(ep.sum()),
                              ore=hours.sum(), tau=" ".join(f"{t:.2f}" for t in tau)))
            log(rows[-1])
    d = pd.DataFrame(rows)
    d.to_csv(SCRATCH / "kappa_Ib.csv", index=False)
    crit = d.groupby("kappa").slope.apply(lambda x: np.abs(x).max())
    chosen = crit.idxmin()
    log("criterion max|slope| per kappa:", crit.to_dict(), "chosen", chosen)
    (SCRATCH / "kappa.json").write_text(json.dumps({"kappa": chosen, "criterion": crit.to_dict()}))


# ------------------------------------------------------------------ I2: Monte Carlo table
_TAB = {}


def g2(A2, p0):
    """A2 = u^2 (clipped at 400). p0 scalar or broadcastable array."""
    return np.logaddexp(np.log1p(-p0), np.log(p0) - 0.5 * np.log(2) + np.minimum(A2, 400.0) / 4)


def mc_table(k, mode):
    key = (k, mode)
    if key in _TAB:
        return _TAB[key]
    rng = np.random.default_rng(0)
    p0 = 1 / np.sqrt(k) if mode == "p0j" else 0.05
    N, T = 600, 300
    x = rng.standard_normal((N, T, k))
    xc = np.clip(x, -4, 4)
    C = np.concatenate([np.zeros((N, 1, k)), np.cumsum(xc, axis=1)], axis=1)
    t = np.arange(90, T)
    G = np.full((N, len(t)), -np.inf)
    for w in W:
        D = x[:, t] if w == 1 else C[:, t + 1] - C[:, t + 1 - w]
        G = np.maximum(G, g2(D ** 2 / w, p0).sum(axis=2))
    q50, q99 = np.quantile(G, [0.5, 0.99])
    _TAB[key] = (q50, q99)
    return q50, q99


def representatives(r, deg, o, starts):
    """Mask of the non-degenerate columns kept as representatives (|Spearman| > 0.95 on the reference)."""
    ref = r.z[1:r.n_ref].astype(float)
    keep = np.zeros(r.z.shape[1], bool)
    ends = list(starts[1:]) + [len(o)]
    for a, b in zip(starts, ends):
        cols = [j for j in o[a:b] if not deg[j]]
        if not cols:
            continue
        R = np.apply_along_axis(stats.rankdata, 0, ref[:, cols])
        Cm = np.corrcoef(R, rowvar=False) if len(cols) > 1 else np.ones((1, 1))
        Cm = np.nan_to_num(np.atleast_2d(Cm))
        reps = []
        for i, j in enumerate(cols):
            if not any(abs(Cm[i, cols.index(q)]) > 0.95 for q in reps):
                reps.append(j)
        keep[reps] = True
    return keep


# ------------------------------------------------------------------ phase write
def per_node(X, o, starts):
    """X (T, J): maximum per node, (T, V)."""
    return np.maximum.reduceat(X[:, o], starts, axis=1)


def phase_write(ds):
    # In the launch kappa is the one chosen on the historical pool and declared with the rules
    # (kappa infinite); the kappa
    # phase is not redone on the launch
    kappa = KAPPAS["inf"] if _LAUNCH else KAPPAS[json.loads((SCRATCH / "kappa.json").read_text())["kappa"]]
    data = B.load(ds)
    names = list(data)
    # the runs with the calibration_pool role are the clean runs of the training folds: the models learn from them here, and out of sample the meter calibrates its threshold on the same runs
    training_pool = [n for n in names if data[n].role == "calibration_pool"]

    def excluded_key(n):        # Historical datasets the boot; launch the fold (inner fold)
        r = data[n]
        return f"fold{r.fold}" if getattr(r, "fold", -1) >= 0 else r.boot
    calibration_pool_keys = sorted({excluded_key(n) for n in training_pool})
    # In the launch, without --fold only the models that do not read the pool (scan_statistic_no_threshold, I2),
    # with --fold only those with tau from the pool; on the historical datasets all of them, as before
    with_calibration_pool = not _LAUNCH or B.FOLD is not None
    without_calibration_pool = not _LAUNCH or B.FOLD is None
    S_, A_, D_, info = {}, {}, {}, {}  # noqa: F841
    for n in names:
        r = data[n]
        A_[n], D_[n] = statistic(r, kappa)
        o, starts, nodes, fam = structure(r)
        clean, after = masks(r)
        proc = target_process(r, nodes)
        admitted = np.array([v not in proc for v in nodes])
        info[n] = dict(o=o, starts=starts, nodes=nodes, fam=fam, pul=clean, to=after, admitted=admitted, proc=proc)
    log(ds, "base statistic done, kappa", kappa)
    rss = np.array(FAMILIES.index("rss_mb_mean"))
    io = FAMILIES.index("io_write_kbs") if "io_write_kbs" in FAMILIES else None   # None under v1_launch

    def prep_scale(A):
        """Per run: M_{w,t} (T, W) and the mask of the clean data."""
        return {n: (A[n].max(axis=2), info[n]["pul"]) for n in names}

    def tau_scale(P, which):
        """tau_w (W,) on the clean data of the runs `which`, rule S, one episode per hour."""
        return np.array([calibrate_S([P[n][0][:, k] for n in which], [P[n][1] for n in which])
                         for k in range(len(W))])

    def prep_family(A):
        """Per pool run: B_{f,w,t} (T, W, F) on the benign data: all the nodes before the onset, after it only the nodes that are neither the target nor of its process; mask clean + from the onset on."""
        series = {}
        for n in training_pool:
            I = info[n]
            Xn = np.zeros((A[n].shape[0], len(W), len(FAMILIES)), np.float32)
            colam = I["admitted"][np.searchsorted(I["starts"], np.argsort(I["o"]), side="right") - 1]
            for fi in range(len(FAMILIES)):
                cj = np.where(I["fam"] == fi)[0]
                if not len(cj):
                    continue
                all_nodes = A[n][:, :, cj].max(axis=2)
                cja = cj[colam[cj]]
                adm = A[n][:, :, cja].max(axis=2) if len(cja) else np.zeros_like(all_nodes)
                Xn[:, :, fi] = np.where(I["pul"][:, None], all_nodes, adm)
            series[n] = (Xn, I["pul"] | I["to"])
        return series

    def tau_family(P, which):
        out = np.ones((len(FAMILIES), len(W)))
        for fi in range(len(FAMILIES)):
            for k in range(len(W)):
                ss = [P[n][0][:, k, fi] for n in which]
                if max(x.max() for x in ss) <= 0:
                    continue
                out[fi, k] = max(calibrate_S(ss, [P[n][1] for n in which]), FAMILY_TAU_FLOOR)
        return out

    def taus(prep, fn, A):
        """tau per run: the pool runs without their own boot (on a launch dataset their own fold), the judged runs with the whole pool."""
        P = prep(A)
        all_pool = fn(P, training_pool)
        per_key = {a: fn(P, [n for n in training_pool if excluded_key(n) != a]) for a in calibration_pool_keys}
        return {n: (per_key[excluded_key(n)] if data[n].role == "calibration_pool" else all_pool) for n in names}, all_pool

    def nodes_and_window(Xcol, n):
        I = info[n]
        Nd = per_node(Xcol, I["o"], I["starts"])
        return Nd.max(axis=1), Nd

    models = {}

    def register(name, fin, Nd, extra):
        models[name] = dict(fin=fin, Nd=Nd, extra=extra)

    def i1(name, A, tau_r, per_family, mask=None, all_pool=None):
        fin, Nd, extra = {}, {}, {}
        for n in names:
            I = info[n]
            t = tau_r[n] if tau_r is not None else None
            if t is None:
                X = A[n]
            elif per_family:
                X = A[n] / np.maximum(t[I["fam"]].T[None], 1e-6)     # (T, W, J) / (1, W, J)
            else:
                X = A[n] / np.maximum(t[None, :, None], 1e-6)
            if mask is not None:
                X = X * mask(I)[None, :, :]
            Xc = X.max(axis=1)                                         # (T, J)
            fin[n], Nd[n] = nodes_and_window(Xc, n)
            # column of the target that pushes the most: family and scale, per window
            b = "/" + data[n].target_name.lstrip("/")
            if b in I["nodes"]:
                cj = np.where(np.array(data[n].node) == b)[0]
                sub = X[:, :, cj]
                am = sub.reshape(sub.shape[0], -1).argmax(axis=1)
                kk, jj = np.unravel_index(am, (len(W), len(cj)))
                extra[n] = dict(fam=np.array([data[n].metric[cj[j]] for j in jj]), scale=W[kk])
        register(name, fin, Nd, extra)
        if all_pool is not None:
            log(name, "tau on the whole calibration pool:", np.round(all_pool, 2).tolist())

    # N0: full I1
    if with_calibration_pool:
        tr, tt = taus(prep_scale, tau_scale, A_)
        i1("scan_statistic", A_, tr, False, all_pool=tt)
    if without_calibration_pool:
        i1("scan_statistic_no_threshold", A_, None, False)
    if with_calibration_pool:
        # N1: rss only at scale 1
        def m_rss(I):
            mk = np.ones((len(W), len(I["fam"])), np.float32)
            mk[1:, I["fam"] == rss] = 0.0
            return mk
        A1 = {n: A_[n] * m_rss(info[n])[None] for n in names}
        tr, tt = taus(prep_scale, tau_scale, A1)
        i1("scan_statistic_memory_scale1", A1, tr, False, all_pool=tt)
        del A1
        # N2: threshold per family and scale on the benign data of the pool
        trf, ttf = taus(prep_family, tau_family, A_)
        i1("scan_statistic_threshold_per_family", A_, trf, True)
        log("scan_statistic_threshold_per_family tau_{f,w} on the whole calibration pool:")
        for fi, fn in enumerate(FAMILIES):
            log(f"  {fn:18s}", " ".join(f"{v:6.2f}" for v in ttf[fi]))
        def m_io(I):
            mk = np.ones((len(W), len(I["fam"])), np.float32)
            if io is not None:
                mk[:, I["fam"] == io] = 0.0
            return mk
        if not (_LAUNCH and io is None):    # Under v1_launch, without io_write, it would be scan_statistic_threshold_per_family: not written
            i1("I_I1_fam_senzaio", A_, trf, True, mask=m_io)

    if without_calibration_pool:
        # I2, on the base statistic, with and without N1
        ext = {}
        for fix in ("", "_rss1"):
            for mode in ("p0j", "p005"):
                fmax, ftop, Ndd = {}, {}, {}
                for n in names:
                    r, I = data[n], info[n]
                    keep = representatives(r, D_[n], I["o"], I["starts"])
                    enters = np.zeros((len(W), len(I["fam"])), bool)
                    enters[:, keep] = True
                    enters[0, D_[n]] = True
                    if fix:
                        enters[1:, I["fam"] == rss] = False
                    kv = np.array([keep[I["o"][a:b]].sum() for a, b in
                                   zip(I["starts"], list(I["starts"][1:]) + [len(I["o"])])])
                    kcol = kv[np.searchsorted(I["starts"], np.argsort(I["o"]), side="right") - 1]
                    p0col = 1 / np.sqrt(np.maximum(kcol, 1)) if mode == "p0j" else np.full(len(kcol), 0.05)
                    g = g2(A_[n].astype(float) ** 2, p0col[None, None]) * enters[None]
                    Gw = np.add.reduceat(g[:, :, I["o"]], I["starts"], axis=2)                 # (T, W, V)
                    G = Gw.max(axis=1)                                                          # (T, V)
                    b = "/" + r.target_name.lstrip("/")
                    if b in I["nodes"]:
                        vb = I["nodes"].index(b)
                        kb = Gw[:, :, vb].argmax(axis=1)
                        cj = np.where(np.array(r.node) == b)[0]
                        jb = g[np.arange(len(kb)), kb][:, cj].argmax(axis=1)
                        ext.setdefault(mode + fix, {})[n] = dict(fam=np.array([r.metric[cj[j]] for j in jb]),
                                                                  scale=W[kb])
                    q = np.array([mc_table(int(max(k, 1)), mode) for k in kv])
                    Gn = (G - q[None, :, 0]) / (q[None, :, 1] - q[None, :, 0])
                    srt = np.sort(Gn, axis=1)[:, ::-1]
                    fmax[n], ftop[n], Ndd[n] = srt[:, 0], srt[:, :3].sum(axis=1), Gn
                register(f"I_I2_max_{mode}{fix}", fmax, Ndd, ext.get(mode + fix, {}))
                register(f"I_I2_top3_{mode}{fix}", ftop, Ndd, ext.get(mode + fix, {}))
                log(ds, "I2", mode, fix, "done")

    if with_calibration_pool:
        # variants of the statistic (N0 only)
        for name, kw in (("scan_statistic_no_median_uncertainty", dict(corr=False)), ("scan_statistic_no_clipping", dict(truncate=False))):
            Av = {n: statistic(data[n], kappa, **kw)[0] for n in names}
            tr, tt = taus(prep_scale, tau_scale, Av)
            i1(name, Av, tr, False, all_pool=tt)
            del Av

    # writing: the score must be positive for CU (log1p of the maximum with 0)
    for name, M in models.items():
        sc = {n: np.asarray(M["fin"][n], float) for n in names}
        if name.startswith("I_I2"):
            sc = {n: np.logaddexp(0.0, v) for n, v in sc.items()}   # softplus: monotone, positive, unbounded
        # the scalar text and the tau_pool values are written into the npz info
        if _LAUNCH:             # Tau by inner fold; no node files in the historical scratch folder
            B.write(name, ds, sc, scalar=f"{name}: family I", calibration_pool_in_sample=False,
                    kappa=str(kappa), tau_training_pool=("per inner fold, out of sample; the judged runs with the whole "
                                                 "calibration_pool" if name not in WITHOUT_CALIBRATION_POOL and not name.startswith("I_I2")
                                                 else "does not read the pool (adapted on the run)"))
            continue
        B.write(name, ds, sc, scalar=f"{name}: family I", calibration_pool_in_sample=False,
                kappa=str(kappa), tau_training_pool="per boot, out of sample; the judged runs with the whole pool")
        np.savez_compressed(SCRATCH / f"nodes__{name}__{ds}.npz",
                            **{f"N__{n}": M["Nd"][n].astype(np.float32) for n in names},
                            **{f"V__{n}": np.array(info[n]["nodes"]) for n in names},
                            **{f"F__{n}": M["extra"][n]["fam"] for n in names if n in M["extra"]},
                            **{f"W__{n}": M["extra"][n]["scale"] for n in names if n in M["extra"]})
    if _LAUNCH:
        log(ds, "written", list(models))
        return
    (SCRATCH / f"names__{ds}.json").write_text(json.dumps(list(models)))
    log(ds, "written", list(models))


# ------------------------------------------------------------------ phase measure
def model_names():
    return json.loads((SCRATCH / "names__C2_robot.json").read_text())


def phase_measure():
    B.measure(model_names())


# ------------------------------------------------------------------ phase attribution
def maxz_nodes(r):
    o, starts, nodes, _ = structure(r)
    return per_node(np.abs(r.z[r.idx].astype(float)), o, starts), nodes


def first_episode(sg, rule, th, k):
    if not np.isfinite(th):
        return None
    st = meter.onsets(meter.alarms(sg, rule, th, k), rule)
    inside = [i for i in st if sg["t1"][i] > sg["a"] and sg["t0"][i] <= sg["b"] + meter.CATCH_TOLERANCE]
    return inside[0] if inside else None


def phase_attribution():
    names = model_names() + ["zscore_largest_column"]
    rows = []
    for ds in DATASET:
        data = B.load(ds)
        man = meter.manifest(str(B.DATASETS_DIR / ds))
        for mod in names:
            f = (BENCH_DIR / "pretrained_npz" / f"zscore_largest_column_{ds}.npz" if mod == "zscore_largest_column"
                 else B.OUTPUT_DIR / f"{mod}__{ds}.npz")
            dd, info_ = meter.read(f)
            segs = [s for s in meter.segments(dd, info_, man) if not s["base"]]
            clean = [s for s in segs if s["clean"].any()]
            v = np.concatenate([s["s"][s["clean"]] for s in clean])
            k = float(np.quantile(np.log1p(np.maximum(v[np.isfinite(v)], 0)), meter.QUANTILE_K_CU))
            pool_clean = [s for s in clean if s["role"] == "calibration_pool"]
            vp = np.concatenate([s["s"][s["clean"]] for s in pool_clean])
            kp = float(np.quantile(np.log1p(np.maximum(vp[np.isfinite(vp)], 0)), meter.QUANTILE_K_CU))
            Z = None if mod == "zscore_largest_column" else np.load(SCRATCH / f"nodes__{mod}__{ds}.npz")
            for s in segs:
                s["boot"] = data[s["run"]].boot
            for rule in meter.RULES:
                for point_value in meter.OPERATING_POINTS:
                    th_val = meter.calibrate(pool_clean, rule, kp, point_value)
                    th_boot = {a: meter.calibrate([s for s in clean if s["boot"] != a], rule, k, point_value)
                              for a in sorted({s["boot"] for s in segs})}
                    for s in segs:
                        if s["fault_class"] != "Slow Drift":
                            continue
                        r = data[s["run"]]
                        if mod == "zscore_largest_column":
                            Nd, nodes = maxz_nodes(r)
                            F = Wc = None
                        else:
                            Nd, nodes = Z[f"N__{s['run']}"], list(Z[f"V__{s['run']}"])
                            F = Z[f"F__{s['run']}"] if f"F__{s['run']}" in Z.files else None
                            Wc = Z[f"W__{s['run']}"] if f"W__{s['run']}" in Z.files else None
                        pos = {w: i for i, w in enumerate(r.idx)}
                        b = "/" + r.target_name.lstrip("/")
                        for meter_name, th, kk in (("validation", th_val, kp), ("crossed", th_boot[s["boot"]], k)):
                            if meter_name == "validation" and s["role"] != "judged":
                                continue
                            i = first_episode(s, rule, th, kk)
                            row = dict(ds=ds, model=mod, meter=meter_name, rule=rule, point_value=point_value,
                                        run=s["run"][-34:], role=s["role"], dummy_node=r.target_name == "creep_probe",
                                        target_name=b, half_ramp_s=(s["b"] - s["a"]) / 2, catch=i is not None)
                            if i is not None:
                                wid = int(round(s["t1"][i] / 10.0)) - 1
                                p = pos[wid]
                                o = np.argsort(-Nd[p])[:5]
                                top = [nodes[j] for j in o]
                                row.update(delay_s=s["t1"][i] - s["a"], attributed=b in top,
                                            top=" ".join(top),
                                            pushes=(f"{F[p]}@{Wc[p]}" if F is not None else ""))
                            rows.append(row)
            log(ds, mod, "attribution done")
    d = pd.DataFrame(rows)
    d["before_half_ramp"] = d.catch & (d.delay_s < d.half_ramp_s)
    d["cpu"] = d.pushes.fillna("").str.startswith("cpu_pct")
    d.to_csv(SCRATCH / "attribution.csv", index=False)
    B.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    d.to_csv(B.TABLES_DIR / "attribution_I_many_streams.csv", index=False)
    log("attribution written", len(d))


def main_launch(phase):
    """Launch datasets, only the write phase. Without --fold the models that do not read the pool (scan_statistic_no_threshold and the eight I2, fitted on the run); with --fold (also rings) the variants of I1 with tau from the pool, the pool out of sample by inner fold."""
    global _LAUNCH
    if phase != "write":
        raise SystemExit(f"STOP: in the launch only the write phase (asked for: {phase})")
    _LAUNCH = True
    for ds in B.DATASET:
        for t in B.fold_sets():
            B.set_folds(t)
            names = ([*WITHOUT_CALIBRATION_POOL] + [f"I_I2_{a}_{m}{c}" for c in ("", "_rss1") for m in ("p0j", "p005")
                                        for a in ("max", "top3")]) if t is None else \
                ["scan_statistic", "scan_statistic_memory_scale1", "scan_statistic_threshold_per_family", "scan_statistic_no_median_uncertainty", "scan_statistic_no_clipping"]
            with B.cell(names, ds, keep_going=False):
                phase_write(ds)


def main():
    global SCRATCH
    sys.argv = B.options(sys.argv)          # Before the scratch folder; a second call changes nothing
    if B.is_launch(B.DATASET):              # In the launch the historical scratch folder is not needed (nor touched)
        SCRATCH = None
    else:
        SCRATCH = B.cache_dir("I", DATASET)  # bench_paths, key with root, manifest and metric set
        SCRATCH.mkdir(parents=True, exist_ok=True)
    sys.argv = B.options(sys.argv)          # --dataset, --fold; without them argv does not change
    if B.is_launch(B.DATASET):
        main_launch(sys.argv[1])
        sys.exit(0)
    phase = sys.argv[1]
    if phase == "kappa":
        phase_kappa()
    elif phase == "write":
        phase_write(sys.argv[2])
    elif phase == "measure":
        phase_measure()
    elif phase == "attribution":
        phase_attribution()


if __name__ == "__main__":
    main()
