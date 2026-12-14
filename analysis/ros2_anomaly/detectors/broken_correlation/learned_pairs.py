"""Learned column pairs: a Broken Correlation detector that learns, from the clean windows of the training boots, which pairs of series move together, and scores how far each pair moves from its recent past in the same recording.

A series is (stable node name, column) or (machine, total); every value goes through log1p and through the robust scale of the training rows (median and 1.4826 MAD). A pair is bonded when, inside the recordings, its common mode moves at least three times more than the residual orthogonal to the principal axis, and by at least 2% in log1p. Candidate pairs are two columns of one node, a node column against a machine total, the same column of two nodes, and two different counts of two nodes. The nodes seen in fewer than two training recordings of the machine but in at least two of all machines are learned together on the three machines.

Score, in line. For every bonded pair, the residual e from the principal axis minus its recent centre (the median of e over the windows [t - 48, t - 24) of the same recording when at least 12 are finite, otherwise the median of windows 2 to 21), divided by the within-recording spread with its floors; the evidence is minus log10 of the clean tail probability, read on 17 calibrated tail quantiles (10^(-k/4), with the quantiles of |N(0, 1)| as a floor) and growing with the logarithm past the last one. A pair goes to its node: the node itself inside a node or against the machine, between two nodes the one whose series is farther from its clean median. The node score is the mean of its three highest evidences (missing ones count zero), then the median of its last six windows; the window score is the highest node score.

The functions are pure: reading the sessions and the rows of the bench, choosing the training boots and writing the outputs belong to ros2_anomaly/reproduce/correlation.py.
"""
from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

COLUMNS = ["cb_count", "cb_mean_us", "cb_std_us", "cb_min_us", "cb_max_us", "cb_p95_us", "cb_p99_us", "cb_cpu_time_us",
           "pub_count", "take_count", "take_lat_mean_us", "take_lat_p95_us", "take_lat_max_us",
           "cpu_pct_mean", "cpu_pct_max", "rss_mb_mean", "rss_mb_max", "vms_mb_mean", "num_threads_mean",
           "vol_ctx_per_s", "invol_ctx_per_s", "majflt_per_s", "minflt_per_s"]
MACHINE_COLUMNS = ["global_cpu_pct", "global_ram_pct", "global_ram_avail_mb", "load_avg_1m", "load_avg_5m"]
COUNTS = ("cb_count", "pub_count", "take_count")
MACHINE_SERIES = "__machine__"
TEXT_COLUMNS = {"node_name", "attribution_source", "psutil_owner", "window_start", "window_end"}
INTEGER_COLUMNS = ("window_id", "pid", "generation")

BOND_RATIO = 1.0 / 3.0            # residual scale over common-mode scale, inside the recordings
MIN_COMMON_MODE = 0.05            # minimum common-mode scale inside the recordings (standardised units)
MIN_COMMON_MODE_LOG = 0.02        # ... and in log1p (2% relative)
RESIDUAL_FLOOR = 0.02             # floor of the residual scale (standardised units)
RESIDUAL_FLOOR_LOG = 0.01         # ... and 1% relative on each of the two series
CLIP = 5.0                        # centred values clipped at 5 scales for the principal axis
MIN_WINDOWS = 10                  # clean windows a recording needs to count in the statistics
CALIBRATION_FROM_ROW = 24         # the calibration uses rows from 24 on, as the judged rows
FIRST_CENTRE_ROWS = (2, 22)       # fallback centre: windows 2 to 21 of the recording
RECENT_LAG, RECENT_LENGTH, RECENT_MIN = 24, 24, 12
TOP_EVIDENCES = 3
MEMORY = 6
TAIL_PROBABILITIES = np.array([10 ** (-k / 4) for k in range(0, 17)])
SCREEN = 0.25                     # quick screen on the principal axes before the robust statistics
PAIR_BLOCK = 40000
CENTRE_BLOCK = 4000
QUANTILE = 0.99                   # calibration of a pair, a series and a node
MIN_QUANTILE = 1.0                # floor of the calibration percentiles
LONG_MEMORY, LONG_CLIP = 24, 3.0  # the long memory: mean of the last 24 node scores clipped at 3
PEERS = 3                         # peer prediction: every series from its three most bonded peers
RIDGE = 1e-3
HUBER = 1.345
_STABLE = re.compile(r"_(?:[0-9a-f]{10,16}|\d{10,20})$")


def stable_name(node: str) -> str:
    """The node name without the address suffix that changes at every start."""
    return _STABLE.sub("", node)


# ---------------------------------------------------------------- the cube of a recording
def session_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """The numeric conversion of a cleaned session: text columns kept, integers kept, every other column float32."""
    d = rows.copy()
    for c in d.columns:
        if c in TEXT_COLUMNS:
            continue
        d[c] = pd.to_numeric(d[c], errors="raise")
        if c not in INTEGER_COLUMNS:
            d[c] = d[c].astype(np.float32)
    return d


def cube(rows: pd.DataFrame, judged_windows=None, judged_clean=None, judged_fault=None, long_clean: bool = True,
         cut_at_first_unclean: bool = True) -> dict:
    """Windows x nodes x columns of a recording (`rows` from session_frame), with the training masks.

    Windows count from the first window_id; missing windows are empty rows. The training mask (`clean`) comes from the
    rows judged by the bench: their clean flag, every window before the first judged one, never the first two windows
    and the last one, and, for a recording with a fault, nothing from its first unclean judged row on (when
    `cut_at_first_unclean`). Without judged rows the masks are empty (a recording that is only scored)."""
    wv = np.sort(rows["window_id"].unique()).astype(np.int64)
    first = int(wv.min())
    w = np.arange(0, wv.max() - first + 1, dtype=np.int64)
    d = rows.assign(window_id=rows["window_id"].to_numpy() - first)
    names = np.array(sorted(d["node_name"].astype(str).unique()))
    wi = np.searchsorted(w, d["window_id"].to_numpy())
    ni = np.searchsorted(names, d["node_name"].astype(str).to_numpy())
    key = wi.astype(np.int64) * len(names) + ni
    if len(np.unique(key)) != len(key):
        raise ValueError("repeated (window, node) rows")
    X = np.full((len(w), len(names), len(COLUMNS)), np.nan, np.float32)
    X[wi, ni, :] = d[COLUMNS].to_numpy(np.float32)
    T = np.full((len(w), len(MACHINE_COLUMNS)), np.nan, np.float32)
    g = d.groupby("window_id")[MACHINE_COLUMNS].median()
    T[np.searchsorted(w, g.index.to_numpy())] = g.to_numpy(np.float32)
    judged = np.zeros(len(w), bool)
    clean = np.zeros(len(w), bool)
    fault = np.zeros(len(w), bool)
    if judged_windows is not None:
        wt = np.asarray(judged_windows, np.int64)
        if not np.all(np.isin(wt, w)):
            raise ValueError("judged rows outside the session")
        judged = np.isin(w, wt)
        pos = np.searchsorted(w, wt)
        clean[pos] = judged_clean
        fault[pos] = judged_fault
        clean[w < wt.min()] = True
        clean[0] = clean[-1] = False
        clean[1] = False
        if cut_at_first_unclean and not long_clean:
            clean[w >= wt[~np.asarray(judged_clean, bool)].min()] = False
    stable = np.array([stable_name(n) for n in names])
    return dict(first_window=first, windows=w, names=names, stable=stable, X=X, T=T, judged=judged, clean=clean, fault=fault)


def robust_scale(x, axis=0):
    """Median and scale: 1.4826 MAD, if zero 1.2533 mean absolute deviation, if zero 0 (with NaN)."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(x, axis=axis)
        dev = np.abs(x - np.expand_dims(med, axis))
        mad = np.nanmedian(dev, axis=axis)
        mead = np.nanmean(dev, axis=axis)
    return med, np.where(mad > 0, 1.4826 * mad, np.where(mead > 0, 1.2533 * mead, 0.0))


def series(c: dict, columns: Sequence[str] = COLUMNS):
    """Keys, log1p values and cube node of the series of a recording (nodes whose stable name is unique in it)."""
    X, stab = c["X"], c["stable"]
    vals, cnt = np.unique(stab, return_counts=True)
    unique = set(vals[cnt == 1].tolist())
    ci = [COLUMNS.index(x) for x in columns]
    keys, cols, node_j = [], [], []
    for j, s in enumerate(stab.tolist()):
        if s not in unique:
            continue
        block = X[:, j, ci]
        alive = np.isfinite(block).any(0)
        for k in np.flatnonzero(alive):
            keys.append((s, columns[k]))
            cols.append(block[:, k])
            node_j.append(j)
    for k, x in enumerate(MACHINE_COLUMNS):
        keys.append((MACHINE_SERIES, x))
        cols.append(c["T"][:, k])
        node_j.append(-1)
    Z = np.log1p(np.maximum(np.stack(cols, 1).astype(np.float64), 0.0))
    return keys, Z, np.array(node_j)


def moving_median(M, k):
    """Median of the last k rows (at least half of them finite), in line."""
    from numpy.lib.stride_tricks import sliding_window_view as sw
    T, N = M.shape
    P = np.vstack([np.full((k - 1, N), np.nan), M])
    W = sw(P, k, axis=0)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = np.nanmedian(W, -1)
        n = np.isfinite(W).sum(-1)
    return np.where(n >= (k + 1) // 2, out, np.nan)


def moving_mean(M, k):
    """Mean of the last k rows (at least half of them finite), in line."""
    from numpy.lib.stride_tricks import sliding_window_view as sw
    T, N = M.shape
    P = np.vstack([np.full((k - 1, N), np.nan), M])
    W = sw(P, k, axis=0)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = np.nanmean(W, -1)
        n = np.isfinite(W).sum(-1)
    return np.where(n >= (k + 1) // 2, out, np.nan)


def first_centre(rows, e):
    """Centre of every column of e from the windows 2 to 21 of the recording; `rows` is the cube row of every row of e."""
    sel = (rows >= FIRST_CENTRE_ROWS[0]) & (rows < FIRST_CENTRE_ROWS[1])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmedian(e[sel], 0) if sel.any() else np.full(e.shape[1], np.nan)


def recent_centre(rows, e):
    """For every row of e the median of e over the cube rows [t - 48, t - 24) that are among the given ones, when at
    least 12 are finite; otherwise the centre of windows 2 to 21. Only past rows of the same recording."""
    T, P = e.shape
    out = np.tile(first_centre(rows, e), (T, 1))
    n_rows = int(rows.max()) + 1
    if n_rows <= RECENT_LAG + RECENT_LENGTH:
        return out
    from numpy.lib.stride_tricks import sliding_window_view as sw
    for i0 in range(0, P, CENTRE_BLOCK):
        block = np.full((n_rows, min(CENTRE_BLOCK, P - i0)), np.nan)
        block[rows] = e[:, i0:i0 + CENTRE_BLOCK]
        W = sw(block, RECENT_LENGTH, axis=0)                 # window j: cube rows [j, j + 24)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(W, -1)
            n = np.isfinite(W).sum(-1)
        med = np.where(n >= RECENT_MIN, med, np.nan)
        j = rows - RECENT_LAG - RECENT_LENGTH                 # cube row t: window j = t - 48 (rows [t-48, t-24))
        ok = j >= 0
        cand = np.full((T, block.shape[1]), np.nan)
        cand[ok] = med[j[ok]]
        out[:, i0:i0 + CENTRE_BLOCK] = np.where(np.isfinite(cand), cand, out[:, i0:i0 + CENTRE_BLOCK])
    return out


def evidence(z, qz):
    """Minus log10 of the tail probability of z under the clean distribution, interpolated on the quantiles qz (one per
    tail probability); below the first one 0; past the last one 4 + log10(z / last quantile)."""
    lp = -np.log10(TAIL_PROBABILITIES)
    out = np.zeros_like(z)
    for i in range(z.shape[1]):
        q = qz[:, i]
        ok = np.isfinite(q)
        if ok.sum() < 2:
            out[:, i] = np.nan
            continue
        qq, ll = np.maximum.accumulate(q[ok]), lp[ok]
        zi = z[:, i]
        v = np.interp(zi, qq, ll, left=0.0, right=ll[-1])
        past = zi > qq[-1]
        v[past] = ll[-1] + np.log10(zi[past] / max(qq[-1], 1e-12))
        out[:, i] = v
    out[~np.isfinite(z)] = np.nan
    return out


class LearnedPairs:
    """The bonded pairs learned on a set of training recordings, for one machine (with the pairs inside the rare nodes
    learned together on the three machines)."""

    def __init__(self, machine: str, columns: Sequence[str] = COLUMNS, evidences: Sequence[str] = ("recent",)):
        self.machine = machine
        self.columns = list(columns)
        unknown = sorted(set(evidences) - set(EVIDENCES))
        if unknown:
            raise ValueError(f"unknown evidences {unknown}")
        self.evidences = tuple(sorted(set(evidences)))

    @classmethod
    def from_frozen(cls, doc: dict) -> "LearnedPairs":
        """The detector of one machine from its frozen state (machine, columns, nodes learned together, parts)."""
        model = cls(doc["machine"], doc["columns"])
        model.learned_together = set(doc["learned_together"])
        model.parts = [dict(P) for P in doc["parts"]]
        return model

    def fit(self, training: Sequence[str], machine_of: dict, cubes: dict, nodes_to_score=None):
        """training: runs of the three machines, in run order; machine_of: {run: machine}; cubes: {run: cube}.
        nodes_to_score (optional): stable names of the recordings to score; it limits the set of the nodes learned
        together (a shortcut that changes no score of those recordings)."""
        m = self.machine
        Rm = [r for r in training if machine_of[r] == m]
        data = {r: series(cubes[r], self.columns) for r in training}
        n_m, n_all = {}, {}
        for r in training:
            for s in {k[0] for k in data[r][0] if k[0] != MACHINE_SERIES}:
                n_all[s] = n_all.get(s, 0) + 1
                if machine_of[r] == m:
                    n_m[s] = n_m.get(s, 0) + 1
        together = {s for s in n_all if n_m.get(s, 0) < 2 and n_all[s] >= 2}
        if nodes_to_score is not None:
            together &= set(nodes_to_score)
        self.learned_together = together
        self.parts = [self._fit_part(Rm, data, cubes, lambda k: k[0] not in together,
                                     kinds=("inside", "machine", "peer", "flow"), name="machine")]
        Rall = []
        if together:
            Rall = [r for r in training if any(k[0] in together for k in data[r][0])]
            self.parts.append(self._fit_part(Rall, data, cubes, lambda k: k[0] in together, kinds=("inside",),
                                             name="three_machines"))
        calibrated = [e for e in self.evidences if e in CALIBRATED]
        if calibrated:
            self._calibrate_nodes(Rm, Rall, cubes, calibrated)
        return self

    def _fit_part(self, runs, data, cubes, keep, kinds, name):
        P = {"name": name, "empty": True}
        universe = sorted({k for r in runs for k in data[r][0] if keep(k)})
        if not universe:
            return P
        idx = {k: i for i, k in enumerate(universe)}
        S = len(universe)
        raw = []
        for r in runs:
            ch, Z, _ = data[r]
            clean = cubes[r]["clean"]
            sel = [i for i, k in enumerate(ch) if k in idx]
            if not sel or clean.sum() < MIN_WINDOWS:
                continue
            G = np.full((int(clean.sum()), S), np.nan, np.float32)
            G[:, [idx[ch[i]] for i in sel]] = Z[clean][:, sel]
            raw.append((r, G, np.flatnonzero(clean)))
        if not raw:
            return P
        med, sc = robust_scale(np.concatenate([g for _, g, _ in raw], 0).astype(np.float64), 0)
        alive = sc > 0
        sc = np.where(alive, sc, np.nan)
        std = [(r, ((g - med) / sc).astype(np.float32), pos) for r, g, pos in raw]
        node = np.array([k[0] for k in universe])
        col = np.array([k[1] for k in universe])
        is_mac = node == MACHINE_SERIES
        if not any(e in PAIR_EVIDENCES for e in self.evidences):
            P.update(universe=universe, index=idx, median=med, scale=sc, a=np.zeros(0, int), b=np.zeros(0, int),
                     cos=np.zeros(0), sin=np.zeros(0))
            self._fit_univariate(P, raw, node)
            P["empty"] = False
            return P
        cand = np.zeros((S, S), bool)
        same = node[:, None] == node[None, :]
        if "inside" in kinds:
            cand |= same & ~is_mac[:, None] & ~is_mac[None, :]
        if "machine" in kinds:
            cand |= (~is_mac[:, None] & is_mac[None, :]) | (is_mac[:, None] & ~is_mac[None, :])
        if "peer" in kinds:
            cand |= ~same & (col[:, None] == col[None, :]) & ~is_mac[:, None] & ~is_mac[None, :]
        if "flow" in kinds:
            cc = np.isin(col, COUNTS)
            cand |= ~same & cc[:, None] & cc[None, :] & (col[:, None] != col[None, :])
        cand &= np.triu(np.ones((S, S), bool), 1)
        cand &= alive[:, None] & alive[None, :]
        n_cand = int(cand.sum())
        # quick screen: covariance inside the recordings (centred on the median, clipped), in float32
        Suv = np.zeros((S, S), np.float64)
        Suu = np.zeros((S, S), np.float64)
        N = np.zeros((S, S), np.float64)
        for r, g, _ in std:
            c = np.clip(g - np.nanmedian(g, 0), -CLIP, CLIP)
            Mk = np.isfinite(c).astype(np.float32)
            c0 = np.where(np.isfinite(c), c, 0.0).astype(np.float32)
            Suv += c0.T @ c0
            Suu += (c0 * c0).T @ Mk
            N += Mk.T @ Mk
        Svv = Suu.T
        with np.errstate(all="ignore"):
            a, b, cx = Suu / N, Svv / N, Suv / N
            tr, det = a + b, a * b - cx * cx
            disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
            lmax, lmin = tr / 2 + disc, tr / 2 - disc
            ok = cand & (N >= MIN_WINDOWS) & (lmax >= MIN_COMMON_MODE ** 2) & (lmin <= SCREEN * lmax)
        del Suv, Suu, Svv, N, tr, det, disc, lmin
        ia, ib = np.nonzero(ok)
        th = 0.5 * np.arctan2(2 * cx[ia, ib], a[ia, ib] - b[ia, ib])
        lmx = lmax[ia, ib]
        del a, b, cx, lmax, ok, cand, same
        cs, sn = np.cos(th), np.sin(th)
        abs_c = np.sqrt((cs * sc[ia]) ** 2 + (sn * sc[ib]) ** 2)       # absolute movement of the common mode (log1p)
        keep_ = np.sqrt(lmx) * abs_c >= MIN_COMMON_MODE_LOG * 0.5
        ia, ib, cs, sn, abs_c = ia[keep_], ib[keep_], cs[keep_], sn[keep_], abs_c[keep_]
        n_screen = int(len(ia))
        # robust statistics per recording, in blocks of pairs
        R = len(std)
        med_e = np.full((R, len(ia)), np.nan, np.float32)
        se = np.full((R, len(ia)), np.nan, np.float32)
        scm = np.full((R, len(ia)), np.nan, np.float32)
        for j, (r, g, _) in enumerate(std):
            for i0 in range(0, len(ia), PAIR_BLOCK):
                sl = slice(i0, i0 + PAIR_BLOCK)
                U, V = g[:, ia[sl]], g[:, ib[sl]]
                e = -sn[sl] * U + cs[sl] * V
                c = cs[sl] * U + sn[sl] * V
                nf = np.isfinite(e).sum(0)
                m_e, s_e = robust_scale(e, 0)
                _, s_c = robust_scale(c, 0)
                use = nf >= MIN_WINDOWS
                med_e[j, sl] = np.where(use, m_e, np.nan)
                se[j, sl] = np.where(use, s_e, np.nan)
                scm[j, sl] = np.where(use, s_c, np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            J = np.isfinite(med_e).sum(0)
            s_w = np.nanmedian(se, 0).astype(np.float64)
            s_c = np.nanmedian(scm, 0).astype(np.float64)
            if "population" in self.evidences:
                centre = np.nanmedian(med_e, 0).astype(np.float64)
                dev = np.abs(med_e - centre)
                s_b3 = 1.4826 * np.nanmedian(dev, 0)
                s_b2 = np.nanmax(dev, 0) * math.sqrt(2)
        bonded = (J >= 1) & (s_c >= MIN_COMMON_MODE) & (s_c * abs_c >= MIN_COMMON_MODE_LOG) & (s_w <= BOND_RATIO * s_c)
        k = np.flatnonzero(bonded)
        floor = np.maximum(RESIDUAL_FLOOR, RESIDUAL_FLOOR_LOG * np.sqrt((sn[k] / sc[ia[k]]) ** 2 + (cs[k] / sc[ib[k]]) ** 2))
        P.update(universe=universe, index=idx, median=med, scale=sc, a=ia[k], b=ib[k], cos=cs[k], sin=sn[k],
                 within_spread=s_w[k], common_mode_spread=s_c[k], recordings=J[k],
                 sigma=np.sqrt(s_w[k] ** 2 + floor ** 2), candidates=n_cand, screened=n_screen, bonded=int(len(k)))
        if "population" in self.evidences:
            # the centre across recordings and the spread between them (from the medians of every recording)
            s_b = np.where(J >= 3, s_b3, np.where(J == 2, s_b2, 2 * s_w))
            P.update(centre=centre[k], between_spread=s_b[k],
                     population_sigma=np.sqrt(s_w[k] ** 2 + s_b[k] ** 2 + floor ** 2))
        if "population" in self.evidences or "start" in self.evidences:
            # 99th percentiles of z on the clean training rows: distance from the centre across recordings
            # (population) and from the centre of windows 2 to 21 of the recording (start)
            zp, zs = [], []
            for r, g, pos in std:
                U, V = g[:, P["a"]].astype(np.float64), g[:, P["b"]].astype(np.float64)
                e = -P["sin"] * U + P["cos"] * V
                cal = pos >= CALIBRATION_FROM_ROW
                if "population" in self.evidences:
                    zp.append((np.abs(e - P["centre"]) / P["population_sigma"])[cal])
                if "start" in self.evidences:
                    zs.append((np.abs(e - first_centre(pos, e)) / P["sigma"])[cal])
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if zp:
                    P["population_quantile"] = np.maximum(np.nan_to_num(np.nanquantile(np.concatenate(zp, 0), QUANTILE, 0),
                                                                        nan=MIN_QUANTILE), MIN_QUANTILE)
                if zs:
                    P["start_quantile"] = np.maximum(np.nan_to_num(np.nanquantile(np.concatenate(zs, 0), QUANTILE, 0),
                                                                   nan=MIN_QUANTILE), MIN_QUANTILE)
        if "recent" in self.evidences:
            # tail quantiles of z with the recent centre on the clean training rows, with the normal floor
            zr = []
            for r, g, pos in std:
                U, V = g[:, P["a"]].astype(np.float64), g[:, P["b"]].astype(np.float64)
                e = -P["sin"] * U + P["cos"] * V
                zr.append((np.abs(e - recent_centre(pos, e)) / P["sigma"])[pos >= CALIBRATION_FROM_ROW])
            ZR = np.concatenate(zr, 0)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                qr = np.nanquantile(ZR, 1 - TAIL_PROBABILITIES, axis=0) if ZR.shape[1] else np.zeros((len(TAIL_PROBABILITIES), 0))
            from scipy.stats import norm
            P["tail_quantiles"] = np.fmax(qr, norm.ppf(1 - TAIL_PROBABILITIES / 2)[:, None])
        if "peers" in self.evidences:
            self._fit_peers(P, std, node, s_w[k] / s_c[k])
        if any(e in UNIVARIATE_EVIDENCES for e in self.evidences):
            self._fit_univariate(P, raw, node)
        P["empty"] = False
        return P

    def _fit_peers(self, P, std, node, quality):
        """Peer prediction: every node series of a bonded pair predicted from its three most bonded peers (lowest
        within over common-mode spread; fewer than three: the last one repeated), by least squares on the values
        centred per recording and clipped, then one Huber reweighting; centre, spreads and 99th percentile as the
        pairs across recordings."""
        a, b = P["a"], P["b"]
        targets, peers = [], []
        per_series = {}
        for x, y, qq in zip(a.tolist(), b.tolist(), quality.tolist()):
            per_series.setdefault(x, []).append((qq, y))
            per_series.setdefault(y, []).append((qq, x))
        for s_, lst in per_series.items():
            if node[s_] == MACHINE_SERIES:
                continue
            lst.sort()
            comp = [y for _, y in lst[:PEERS]]
            comp += [comp[-1]] * (PEERS - len(comp))
            targets.append(s_)
            peers.append(comp)
        if not targets:
            P["peers"] = None
            return
        Yi = np.array(targets)
        Xi = np.array(peers)
        n = len(Yi)
        XtX = np.zeros((n, PEERS, PEERS))
        Xty = np.zeros((n, PEERS))

        def centred(g):
            Y = g[:, Yi].astype(np.float64)
            X = g[:, Xi].astype(np.float64)
            f = np.isfinite(Y) & np.isfinite(X).all(-1)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                Yc = np.clip(Y - np.nanmedian(np.where(f, Y, np.nan), 0), -CLIP, CLIP)
                Xc = np.clip(X - np.nanmedian(np.where(f[..., None], X, np.nan), 0), -CLIP, CLIP)
            return Y, X, Yc, Xc, f
        for _, g, _ in std:
            _, _, Yc, Xc, f = centred(g)
            Xc = np.where(f[..., None], Xc, 0.0)
            Yc = np.where(f, Yc, 0.0)
            XtX += np.einsum("tni,tnj->nij", Xc, Xc)
            Xty += np.einsum("tni,tn->ni", Xc, Yc)
        ridge = RIDGE * np.eye(PEERS)[None]
        beta = np.linalg.solve(XtX + ridge, Xty[..., None])[..., 0]
        res = []
        for _, g, _ in std:
            _, _, Yc, Xc, f = centred(g)
            res.append(np.where(f, Yc - np.einsum("tni,ni->tn", np.where(f[..., None], Xc, 0.0), beta), np.nan))
        sr = robust_scale(np.concatenate(res, 0), 0)[1]
        sr = np.where(sr > 0, sr, RESIDUAL_FLOOR)
        XtX[:] = 0
        Xty[:] = 0
        for (_, g, _), r_ in zip(std, res):
            _, _, Yc, Xc, f = centred(g)
            w = np.where(f, np.minimum(1.0, HUBER * sr / np.maximum(np.abs(np.nan_to_num(r_)), 1e-12)), 0.0)
            Xw = np.where(f[..., None], Xc, 0.0) * w[..., None]
            XtX += np.einsum("tni,tnj->nij", Xw, np.where(f[..., None], Xc, 0.0))
            Xty += np.einsum("tni,tn->ni", Xw, np.where(f, Yc, 0.0))
        beta = np.linalg.solve(XtX + ridge, Xty[..., None])[..., 0]
        meds, ses = [], []
        for _, g, _ in std:
            Y, X, _, _, f = centred(g)
            e = np.where(f, Y - np.einsum("tni,ni->tn", np.where(f[..., None], X, 0.0), beta), np.nan)
            m_e, s_e = robust_scale(e, 0)
            use = f.sum(0) >= MIN_WINDOWS
            meds.append(np.where(use, m_e, np.nan))
            ses.append(np.where(use, s_e, np.nan))
        meds, ses = np.array(meds), np.array(ses)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            J = np.isfinite(meds).sum(0)
            centre = np.nanmedian(meds, 0)
            s_w = np.nanmedian(ses, 0)
            dev = np.abs(meds - centre)
            s_b = np.where(J >= 3, 1.4826 * np.nanmedian(dev, 0), np.where(J == 2, np.nanmax(dev, 0) * math.sqrt(2), 2 * s_w))
        floor = np.maximum(RESIDUAL_FLOOR, RESIDUAL_FLOOR_LOG / P["scale"][Yi])
        sigma = np.sqrt(np.nan_to_num(s_w) ** 2 + np.nan_to_num(s_b) ** 2 + floor ** 2)
        zs = []
        for _, g, _ in std:
            Y, X, _, _, f = centred(g)
            e = np.where(f, Y - np.einsum("tni,ni->tn", np.where(f[..., None], X, 0.0), beta), np.nan)
            zs.append(np.abs(e - centre) / sigma)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q = np.maximum(np.nan_to_num(np.nanquantile(np.concatenate(zs, 0), QUANTILE, 0), nan=MIN_QUANTILE), MIN_QUANTILE)
        P["peers"] = dict(y=Yi, x=Xi, beta=beta, centre=np.nan_to_num(centre), sigma=sigma, q=q, recordings=J)

    def _fit_univariate(self, P, raw, node):
        """The univariate ablation: every node series alone, on the log1p values (also the still ones), with the
        centre and the spreads within and between recordings, an absolute floor of 0.01, the 99th percentile of the
        distance from the centre across recordings (population) and from the centre of windows 2 to 21 (start), and
        the tail quantiles with the recent centre (recent, with the normal floor)."""
        node_series = np.flatnonzero(node != MACHINE_SERIES)
        meds, ses = [], []
        for _, g, _ in raw:
            x = g[:, node_series].astype(np.float64)
            m_, s_ = robust_scale(x, 0)
            use = np.isfinite(x).sum(0) >= MIN_WINDOWS
            meds.append(np.where(use, m_, np.nan))
            ses.append(np.where(use, s_, np.nan))
        meds, ses = np.array(meds), np.array(ses)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            J = np.isfinite(meds).sum(0)
            centre = np.nanmedian(meds, 0)
            s_w = np.nan_to_num(np.nanmedian(ses, 0))
            dev = np.abs(meds - centre)
            s_b = np.where(J >= 3, 1.4826 * np.nanmedian(dev, 0), np.where(J == 2, np.nanmax(dev, 0) * math.sqrt(2), 2 * s_w))
        s_b = np.nan_to_num(s_b)
        sig0 = np.sqrt(s_w ** 2 + s_b ** 2 + RESIDUAL_FLOOR_LOG ** 2)
        sig1 = np.sqrt(s_w ** 2 + RESIDUAL_FLOOR_LOG ** 2)
        z0, z1 = [], []
        for _, g, pos in raw:
            x = g[:, node_series].astype(np.float64)
            cal = pos >= CALIBRATION_FROM_ROW
            z0.append((np.abs(x - centre) / sig0)[cal])
            z1.append((np.abs(x - first_centre(pos, x)) / sig1)[cal])
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q0 = np.maximum(np.nan_to_num(np.nanquantile(np.concatenate(z0, 0), QUANTILE, 0), nan=MIN_QUANTILE), MIN_QUANTILE)
            q1 = np.maximum(np.nan_to_num(np.nanquantile(np.concatenate(z1, 0), QUANTILE, 0), nan=MIN_QUANTILE), MIN_QUANTILE)
        ok = J >= 1
        U = dict(series=node_series[ok], centre=centre[ok], population_sigma=sig0[ok], sigma=sig1[ok],
                 population_quantile=q0[ok], start_quantile=q1[ok])
        zr = []
        for _, g, pos in raw:
            x = g[:, node_series[ok]].astype(np.float64)
            zr.append((np.abs(x - recent_centre(pos, x)) / sig1[ok])[pos >= CALIBRATION_FROM_ROW])
        ZR = np.concatenate(zr, 0)
        from scipy.stats import norm
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            qr = np.nanquantile(ZR, 1 - TAIL_PROBABILITIES, axis=0) if ZR.shape[1] else np.zeros((len(TAIL_PROBABILITIES), 0))
        U["tail_quantiles"] = np.fmax(qr, norm.ppf(1 - TAIL_PROBABILITIES / 2)[:, None])
        P["univariate"] = U

    def _calibrate_nodes(self, Rm, Rall, cubes, evidences):
        """99th percentile (floor 1) of the raw node score of every node (stable name) on the clean training rows from
        row 24: the nodes of the machine on its recordings, the nodes learned together on every recording that has
        them (with the part of the three machines only)."""
        acc = {v: {} for v in evidences}
        for group, part in ((Rm, "machine"), (Rall, "three_machines")):
            for r in group:
                clean = cubes[r]["clean"]
                if clean.sum() < MIN_WINDOWS:
                    continue
                Ms = self.raw_node_scores(cubes[r], evidences, rows=clean, only_part=part)
                st = cubes[r]["stable"]
                cal = np.flatnonzero(clean) >= CALIBRATION_FROM_ROW
                for v, M in Ms.items():
                    M = M[cal]
                    for j in np.flatnonzero(np.isfinite(M).any(0)):
                        if (part == "three_machines") != (st[j] in self.learned_together):
                            continue
                        x = M[:, j]
                        acc[v].setdefault(st[j], []).append(x[np.isfinite(x)])
        self.node_quantiles = {v: {s: max(float(np.quantile(np.concatenate(xs), QUANTILE)), MIN_QUANTILE)
                                   for s, xs in a.items()} for v, a in acc.items()}

    def raw_node_scores(self, c: dict, evidences: Sequence[str] = ("recent",), rows=None, only_part=None) -> dict:
        """{evidence: rows x nodes of the cube} of the raw node scores, on every row of the cube or on the rows of the mask
        `rows`. Pair evidences go to their node (between two nodes, to the one whose series is farther from its clean
        median); the node takes the mean of its three highest evidences for the recent centre, the highest one for the
        others."""
        keys, Z, node_j = series(c, self.columns)
        pos_rows = np.arange(Z.shape[0]) if rows is None else np.flatnonzero(rows)
        T, N = len(pos_rows), len(c["names"])
        acc = {v: ([], []) for v in evidences}
        for P in self.parts:
            if P.get("empty") or (only_part is not None and P["name"] != only_part):
                continue
            pos = np.array([P["index"].get(k, -1) for k in keys])
            ok = pos >= 0
            L = np.full((T, len(P["universe"])), np.nan)
            L[:, pos[ok]] = Z[pos_rows][:, ok]
            G = (L - P["median"]) / P["scale"]
            nj = np.full(len(P["universe"]), -2)
            nj[pos[ok]] = node_j[ok]
            na, nb = nj[P["a"]], nj[P["b"]]
            U, V = G[:, P["a"]], G[:, P["b"]]
            e = -P["sin"] * U + P["cos"] * V
            fixed = ((na == nb) & (na >= 0)) | ((na == -1) & (nb >= 0)) | ((nb == -1) & (na >= 0))
            jf = np.where(na >= 0, na, nb)[fixed]
            kk = (na >= 0) & (nb >= 0) & (na != nb)
            first = np.abs(U[:, kk]) >= np.abs(V[:, kk])
            for v in evidences:
                if v not in PAIR_EVIDENCES or v == "peers":
                    continue
                if v == "recent":
                    z = np.abs(e - recent_centre(pos_rows, e)) / P["sigma"]
                    sc = evidence(z, P["tail_quantiles"])
                elif v == "population":
                    sc = np.abs(e - P["centre"]) / P["population_sigma"] / P["population_quantile"]
                else:
                    sc = np.abs(e - first_centre(pos_rows, e)) / P["sigma"] / P["start_quantile"]
                blocks, owners = acc[v]
                blocks.append(sc[:, fixed])
                owners.append(jf)
                if kk.any():
                    blocks.append(np.where(first, sc[:, kk], np.nan))
                    owners.append(na[kk])
                    blocks.append(np.where(~first, sc[:, kk], np.nan))
                    owners.append(nb[kk])
            if P.get("univariate") is not None and any(v in UNIVARIATE_EVIDENCES for v in evidences):
                u = P["univariate"]
                Lx = L[:, u["series"]]
                nu = nj[u["series"]]
                okn = nu >= 0
                if "univariate_recent" in evidences:
                    z = np.abs(Lx - recent_centre(pos_rows, Lx)) / u["sigma"]
                    sc = evidence(z, u["tail_quantiles"])
                    acc["univariate_recent"][0].append(sc[:, okn])
                    acc["univariate_recent"][1].append(nu[okn])
                if "univariate_population" in evidences:
                    sc = np.abs(Lx - u["centre"]) / u["population_sigma"] / u["population_quantile"]
                    acc["univariate_population"][0].append(sc[:, okn])
                    acc["univariate_population"][1].append(nu[okn])
                if "univariate_start" in evidences:
                    sc = np.abs(Lx - first_centre(pos_rows, Lx)) / u["sigma"] / u["start_quantile"]
                    acc["univariate_start"][0].append(sc[:, okn])
                    acc["univariate_start"][1].append(nu[okn])
            if "peers" in evidences and P.get("peers") is not None:
                sp = P["peers"]
                Y, X = G[:, sp["y"]], G[:, sp["x"]]
                ep = Y - np.einsum("tni,ni->tn", X, sp["beta"])
                sc = np.abs(ep - sp["centre"]) / sp["sigma"] / sp["q"]
                ny = nj[sp["y"]]
                acc["peers"][0].append(sc[:, ny >= 0])
                acc["peers"][1].append(ny[ny >= 0])
        out = {}
        for v in evidences:
            M = np.full((T, N), np.nan)
            blocks, owners = acc[v]
            if blocks:
                Cm = np.hstack(blocks)
                nd = np.concatenate(owners)
                if len(nd):
                    o = np.argsort(nd, kind="stable")
                    nd, Cm = nd[o], Cm[:, o]
                    starts = np.r_[0, np.flatnonzero(np.diff(nd)) + 1]
                    if v in TOP_EVIDENCE_MEAN:
                        ends = np.r_[starts[1:], len(nd)]
                        for a_, b_ in zip(starts, ends):
                            block = Cm[:, a_:b_]
                            alive = np.isfinite(block).any(1)
                            q = np.where(np.isfinite(block), block, 0.0)
                            k_ = min(TOP_EVIDENCES, q.shape[1])
                            top = -np.sort(-q, axis=1)[:, :k_]
                            M[:, nd[a_]] = np.where(alive, top.sum(1) / TOP_EVIDENCES, np.nan)
                    else:
                        with np.errstate(all="ignore"), warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            M[:, nd[starts]] = np.fmax.reduceat(Cm, starts, axis=1)
            out[v] = M
        return out

    def node_evidence(self, c: dict) -> np.ndarray:
        """Rows x nodes of the cube: the mean of the three highest pair evidences of every node (NaN without pairs)."""
        return self.raw_node_scores(c, ("recent",))["recent"]

    def score(self, c: dict):
        """(window score float64 [rows], node scores [rows, nodes of the cube]) on every row of the cube."""
        M = moving_median(self.node_evidence(c), MEMORY)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = np.nanmax(M, 1)
        return np.where(np.isfinite(s), s, np.nan), M

    def variant_scores(self, c: dict, names: Sequence[str]) -> dict:
        """{variant: (window score float64 [rows], node scores [rows, nodes of the cube])} on every row of the cube, for
        variants of VARIANTS whose evidences the detector was fitted with."""
        need = sorted({VARIANTS[n].evidence for n in names})
        missing = [e for e in need if e not in self.evidences]
        if missing:
            raise ValueError(f"the detector was not fitted with the evidences {missing}")
        raw = self.raw_node_scores(c, need)
        out = {}
        for name in names:
            v = VARIANTS[name]
            if v.evidence in CALIBRATED:
                q = self.node_quantiles[v.evidence]
                M = raw[v.evidence] / np.array([q.get(s, np.nan) for s in c["stable"]])
            else:
                M = raw[v.evidence].copy()
            if v.memory == "median6":
                M = moving_median(M, MEMORY)
            elif v.memory == "trimmed_mean24":
                M = moving_mean(np.minimum(M, LONG_CLIP), LONG_MEMORY)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = np.nanmax(M, 1)
            out[name] = (np.where(np.isfinite(s), s, np.nan), M)
        return out


# ---------------------------------------------------------------- the variants
# The adopted detector (learned_column_pairs) is one of nine variants written and judged on the development boots;
# variant_choice.py chooses among them inside the folds. A variant says which evidence scores a node and which memory
# follows it.
PAIR_EVIDENCES = ("recent", "population", "start", "peers")
UNIVARIATE_EVIDENCES = ("univariate_recent", "univariate_population", "univariate_start")
EVIDENCES = PAIR_EVIDENCES + UNIVARIATE_EVIDENCES
TOP_EVIDENCE_MEAN = ("recent", "univariate_recent")          # the node takes the mean of its three highest evidences
CALIBRATED = ("population", "start", "peers", "univariate_population", "univariate_start")  # divided by a node percentile
MEMORIES = ("median6", "none", "trimmed_mean24")


@dataclass(frozen=True)
class Variant:
    """One variant of the learned column pairs.

    evidence  recent: the residual of a bonded pair from its recent centre, as a tail evidence (the adopted one);
              population: its distance from the centre across the training recordings, over the spreads within and
              between recordings and the 99th percentile; start: its distance from the centre of windows 2 to 21 of the
              recording; peers: every node series predicted from its three most bonded peers; univariate_recent,
              univariate_population, univariate_start: every node series alone, with the same three centres.
              The node takes the highest score of its pairs or series (the mean of the three highest for the recent
              centre), divided by its 99th percentile on the clean training rows except for the recent centre.
    memory    median6: median of the last six node scores; none; trimmed_mean24: mean of the last 24 node scores
              clipped at 3.
    """
    evidence: str = "recent"
    memory: str = "median6"

    def __post_init__(self):
        if self.evidence not in EVIDENCES:
            raise ValueError(f"unknown evidence {self.evidence!r}")
        if self.memory not in MEMORIES:
            raise ValueError(f"unknown memory {self.memory!r}")


ADOPTED = "learned_column_pairs"
VARIANTS = {
    "learned_column_pairs_population": Variant("population"),
    "learned_column_pairs_population_no_memory": Variant("population", "none"),
    "learned_column_pairs_population_long_memory": Variant("population", "trimmed_mean24"),
    "learned_column_pairs_start_centre": Variant("start"),
    "learned_column_pairs_peer_prediction": Variant("peers"),
    "column_univariate_population": Variant("univariate_population"),
    "column_univariate_start_centre": Variant("univariate_start"),
    ADOPTED: Variant(),
    "column_univariate_recent_centre": Variant("univariate_recent"),
}
