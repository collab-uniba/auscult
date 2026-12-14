"""Intervals and paired comparisons.

Clopper-Pearson for a share of faults, Garwood for a rate of false episodes per hour, the percentile and BCa intervals
of a bootstrap, the weighted median. The paired comparisons resample the boots inside every machine (all the
recordings of a boot together, the same boots for the two methods and, over several entries, for every entry); the
thresholds are not refitted at every resample: the judgements are resampled. 2,000 resamples with a fixed seed; the
machines are drawn in the order tiago, tiago_pro, simulation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ros2_anomaly.evaluation.area import MACHINES as MACHINE_ORDER, harmonic_mean, log_area
from ros2_anomaly.evaluation.operating_points import NOMINAL_RATES, POINT_LABELS as POINTS

ALPHA = 0.05
SEED = 20261126
RESAMPLES = 2000
TIE_TOLERANCE = 1e-9            # two areas closer than this are tied (CSV files read back can differ in the last digit)
P1 = POINTS.index("p1")


ARITHMETICS = ("from_alpha", "from_level")


def _tail(alpha, arithmetic):
    """The lower tail probability of the interval: alpha / 2 ("from_alpha"), or (1 - level) / 2 with the confidence
    level 1 - alpha ("from_level", which in floating point is 0.025000000000000022 for alpha 0.05, not 0.025)."""
    if arithmetic == "from_alpha":
        return alpha / 2
    if arithmetic == "from_level":
        return (1 - (1 - alpha)) / 2
    raise ValueError(f"arithmetic must be one of {ARITHMETICS}, not {arithmetic!r}")


def clopper_pearson(x, n, alpha=ALPHA, arithmetic="from_alpha"):
    """Exact interval of a share x/n.

    The arithmetic chooses how the tail probability is computed: "from_alpha" (the default) takes alpha / 2,
    "from_level" takes (1 - level) / 2 from the confidence level 1 - alpha. The two differ by at most 2.2e-16; both are
    kept so that the published outputs are given again bit for bit (the summary of the test boots uses "from_level").
    """
    x, n = float(x), float(n)
    a = _tail(alpha, arithmetic)
    low = 0.0 if x <= 0 else float(stats.beta.ppf(a, x, n - x + 1))
    high = 1.0 if x >= n else float(stats.beta.ppf(1 - a, x + 1, n - x))
    return low, high


def garwood(events, hours, alpha=ALPHA, arithmetic="from_alpha"):
    """Exact interval of a Poisson rate per hour.

    The arithmetic chooses how the tail probability is computed and how the chi-square quantile becomes a rate:
    "from_alpha" (the default) takes alpha / 2 and divides the quantile by twice the hours; "from_level" takes
    (1 - level) / 2 from the confidence level 1 - alpha, halves the quantile and then divides it by the hours. The two
    differ by at most 2.8e-14 false alarms per hour; both are kept so that the published outputs are given again bit for
    bit (the summary of the test boots uses "from_level").
    """
    e, t = float(events), float(hours)
    a = _tail(alpha, arithmetic)
    if arithmetic == "from_level":
        low = 0.0 if e <= 0 else float(stats.chi2.ppf(a, 2 * e)) / 2
        high = float(stats.chi2.ppf(1 - a, 2 * e + 2)) / 2
        return low / t, high / t
    low = 0.0 if e <= 0 else float(stats.chi2.ppf(a, 2 * e)) / (2 * t)
    high = float(stats.chi2.ppf(1 - a, 2 * e + 2)) / (2 * t)
    return low, high


def percentile_interval(values, alpha=ALPHA):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


def bca_interval(theta, replicates, jackknife, alpha=ALPHA):
    """BCa (Efron 1987) with the acceleration from a clustered jackknife (one boot left out at a time)."""
    rep = np.asarray(replicates, float)
    rep = rep[np.isfinite(rep)]
    jack = np.asarray(jackknife, float)
    jack = jack[np.isfinite(jack)]
    if len(rep) < 100 or np.ptp(rep) == 0 or len(jack) < 3:
        return np.nan, np.nan
    p0 = (np.sum(rep < theta) + 0.5 * np.sum(rep == theta)) / len(rep)
    if p0 <= 0 or p0 >= 1:
        return np.nan, np.nan
    z0 = stats.norm.ppf(p0)
    d = jack.mean() - jack
    den = 6 * (np.sum(d ** 2) ** 1.5)
    acc = np.sum(d ** 3) / den if den > 0 else 0.0
    out = []
    for q in (alpha / 2, 1 - alpha / 2):
        z = stats.norm.ppf(q)
        out.append(stats.norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z))))
    return float(np.quantile(rep, out[0])), float(np.quantile(rep, out[1]))


def weighted_median(values, weights):
    m = (weights > 0) & np.isfinite(values)
    if not m.any():
        return np.nan
    v, w = values[m], weights[m]
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w)
    h = c[-1] / 2
    i = np.searchsorted(c, h, side="left")
    if np.isclose(c[i], h) and i + 1 < len(v):     # even total weight: mean of the two central values, as the median of pandas
        return float((v[i] + v[i + 1]) / 2)
    return float(v[i])


# ------------------------------------------------------------------ paired comparisons on per-recording tables
def _machines(keys):
    return sorted(keys, key=MACHINE_ORDER.index)


def boot_sums(table: pd.DataFrame, right_column: str = "right_node") -> dict:
    """Per machine: (boots, false episodes, clean hours, faults caught, faults) as arrays [boot, repetition, ...] of a
    per-recording table of one entry; right_column «right_node» counts the catches with the right node, «caught» every
    catch."""
    out = {}
    reps = sorted(table.repetition.unique())
    for m, g in table.groupby("machine"):
        boots = sorted(g.boot.unique())
        ib = {a: i for i, a in enumerate(boots)}
        ir = {r: i for i, r in enumerate(reps)}
        ep = np.zeros((len(boots), len(reps), len(POINTS)))
        gi = np.zeros((len(boots), len(reps), len(POINTS)))
        hours = np.zeros((len(boots), len(reps)))
        nev = np.zeros((len(boots), len(reps)))
        for q in g.itertuples():
            i, j = ib[q.boot], ir[q.repetition]
            hours[i, j] += q.clean_hours
            for c, p in enumerate(POINTS):
                ep[i, j, c] += getattr(q, f"episodes_{p}")
            if q.event:
                nev[i, j] += 1
                for c, p in enumerate(POINTS):
                    gi[i, j, c] += bool(getattr(q, f"{right_column}_{p}"))
        out[m] = (boots, ep, hours, gi, nev)
    return {m: out[m] for m in _machines(out)}


def weighted_area(sums, w) -> float:
    """The area of one machine with the boots weighted by w (NaN without clean hours or faults)."""
    boots, ep, hours, gi, nev = sums
    E = np.tensordot(w, ep, 1)
    O = np.tensordot(w, hours, 1)
    Gi = np.tensordot(w, gi, 1)
    N = np.tensordot(w, nev, 1)
    if (O <= 0).any() or (N <= 0).any():
        return np.nan
    return log_area((E / O[:, None]).mean(0), (Gi / N[:, None]).mean(0))


def paired_comparison(base: pd.DataFrame, new: pd.DataFrame, replicates: int = RESAMPLES, seed: int = SEED) -> pd.DataFrame:
    """Two per-recording tables of the same entry (same scores, different thresholds): per machine and for the harmonic
    mean, the two areas, the difference, its 95% interval, and the shares of resamples where the new one is above or
    below by more than TIE_TOLERANCE."""
    Sa, Sb = boot_sums(base), boot_sums(new)
    assert set(Sa) == set(Sb), "different machines"
    rng = np.random.default_rng(seed)
    rows, da, db = [], {}, {}
    for m in _machines(Sa):
        assert Sa[m][0] == Sb[m][0], "different boots: the two tables are not of the same entry"
        na = len(Sa[m][0])
        one = np.ones(na)
        a0, b0 = weighted_area(Sa[m], one), weighted_area(Sb[m], one)
        W = rng.multinomial(na, np.full(na, 1 / na), size=replicates).astype(float)
        da[m] = np.array([weighted_area(Sa[m], w) for w in W])
        db[m] = np.array([weighted_area(Sb[m], w) for w in W])
        d = db[m] - da[m]
        ok = np.isfinite(d)
        rows.append(dict(machine=m, boots=na, area_base=a0, area_new=b0, difference=b0 - a0,
                         diff_2_5=float(np.percentile(d[ok], 2.5)), diff_97_5=float(np.percentile(d[ok], 97.5)),
                         share_new_above=float((d[ok] > TIE_TOLERANCE).mean()), share_new_below=float((d[ok] < -TIE_TOLERANCE).mean()),
                         valid_resamples=int(ok.sum())))
    ms = _machines(Sa)
    A = np.array([da[m] for m in ms])
    B = np.array([db[m] for m in ms])
    ok = np.isfinite(A).all(0) & np.isfinite(B).all(0)
    ha = np.array([harmonic_mean(A[:, i]) for i in np.flatnonzero(ok)])
    hb = np.array([harmonic_mean(B[:, i]) for i in np.flatnonzero(ok)])
    d = hb - ha
    a0, b0 = harmonic_mean([r["area_base"] for r in rows]), harmonic_mean([r["area_new"] for r in rows])
    rows.append(dict(machine="harmonic", boots=sum(r["boots"] for r in rows), area_base=a0, area_new=b0,
                     difference=b0 - a0, diff_2_5=float(np.percentile(d, 2.5)), diff_97_5=float(np.percentile(d, 97.5)),
                     share_new_above=float((d > TIE_TOLERANCE).mean()), share_new_below=float((d < -TIE_TOLERANCE).mean()),
                     valid_resamples=int(ok.sum())))
    T = pd.DataFrame(rows)
    T.insert(0, "entry", base.entry.iloc[0])
    return T


# ------------------------------------------------------------------ paired comparison over several entries at once
TOLERANCES = dict(area=0.005, ratio=0.05, distance=float(np.log2(1.05)), faults=0.1)
QUANTITIES = (["area", "area_without_node"] + [f"realized_over_nominal_{p}" for p in POINTS]
              + [f"distance_from_nominal_{p}" for p in POINTS] + ["right_node_share_p1", "caught_right_node_p1", "faults"])
TOLERANCE_OF = {"area": "area", "area_without_node": "area", "right_node_share_p1": None, "caught_right_node_p1": "faults", "faults": None}
for _p in POINTS:
    TOLERANCE_OF[f"realized_over_nominal_{_p}"] = "ratio"
    TOLERANCE_OF[f"distance_from_nominal_{_p}"] = "distance"


def _quantities(S, W, S0=None):
    """On one (entry, machine), for every row of weights of W (resamples x boots): area, area without the node,
    realized over nominal and distance from the nominal at the four points, share of faults caught with the right node
    at the point of one per hour, faults caught with the right node there and faults (means over the repetitions).
    NaN where clean hours or faults are missing, as weighted_area."""
    boots, ep, hours, gi, nev = S
    W = np.atleast_2d(W)
    E, O, Gi, N = np.tensordot(W, ep, 1), np.tensordot(W, hours, 1), np.tensordot(W, gi, 1), np.tensordot(W, nev, 1)
    bad = (O <= 0).any(1) | (N <= 0).any(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (E / O[:, :, None]).mean(1)
        xm = (np.maximum(E, 0.5) / O[:, :, None]).mean(1)
        q = (Gi / N[:, :, None]).mean(1)[:, P1]
        without = np.array([weighted_area(S0, w) for w in W]) if S0 is not None else np.full(len(W), np.nan)
        out = np.c_[np.array([weighted_area(S, w) for w in W]), without, x / NOMINAL_RATES, np.abs(np.log2(xm / NOMINAL_RATES)), q,
                    Gi[:, :, P1].mean(1), N.mean(1)]
    out[bad] = np.nan
    return out


def _outcome(d, tol):
    return "up" if d > tol else ("down" if d < -tol else "same")


def paired_comparison_over_entries(base: pd.DataFrame, new: pd.DataFrame, entries, replicates: int = RESAMPLES, seed: int = SEED,
                                   tolerances: dict | None = None):
    """The comparison of a new outcome with a base on a list of entries at once. base, new: per-recording tables of the
    two (same entries, same scores). The boots are resampled inside every machine ONCE for all the entries (they share
    the recordings), with the draws of paired_comparison (with one entry its interval is the same). Returns three
    tables: per entry (entry, machine, quantity, base, new, difference, outcome), mean over the entries (quantity,
    machine, means, difference, 95% interval, shares, valid resamples), counts of pairs up, same and down."""
    tol = dict(TOLERANCES, **(tolerances or {}))
    S = {}
    for v in entries:
        b, w = base[base.entry == v], new[new.entry == v]
        if not len(b) or not len(w):
            raise ValueError(f"entry {v} is missing " + ("in the base" if not len(b) else "in the new outcome"))
        Sb, Sn = boot_sums(b), boot_sums(w)
        if set(Sb) != set(Sn) or any(Sb[m][0] != Sn[m][0] for m in Sb):
            raise ValueError(f"entry {v}: different machines or boots in the base and the new outcome (not the same scores)")
        S[v] = (Sb, Sn, boot_sums(b, "caught"), boot_sums(w, "caught"))
    machines = _machines({m for v in entries for m in S[v][0]})
    boots = {m: sorted({a for v in entries if m in S[v][0] for a in S[v][0][m][0]}) for m in machines}
    rng = np.random.default_rng(seed)
    W = {}
    for m in machines:                         # the order and the draws of paired_comparison
        na = len(boots[m])
        W[m] = rng.multinomial(na, np.full(na, 1 / na), size=replicates).astype(float)
    nG = len(QUANTITIES)
    obs = np.full((2, len(entries), len(machines), nG), np.nan)             # base/new, entry, machine, quantity
    res = np.full((2, len(entries), len(machines), replicates, nG), np.nan)
    for iv, v in enumerate(entries):
        for im, m in enumerate(machines):
            if m not in S[v][0]:
                continue
            idx = np.array([boots[m].index(a) for a in S[v][0][m][0]])
            Wv = W[m][:, idx]
            for k in (0, 1):
                obs[k, iv, im] = _quantities(S[v][k][m], np.ones(len(idx)), S[v][k + 2][m])[0]
                res[k, iv, im] = _quantities(S[v][k][m], Wv, S[v][k + 2][m])
    iA, iS = QUANTITIES.index("area"), QUANTITIES.index("area_without_node")
    rows = []
    for iv, v in enumerate(entries):
        for g, name in enumerate(QUANTITIES):
            for im, m in enumerate(machines):
                b, w = obs[0, iv, im, g], obs[1, iv, im, g]
                t = TOLERANCE_OF[name]
                rows.append(dict(entry=v, machine=m, quantity=name, base=b, new=w, difference=w - b,
                                 outcome=_outcome(w - b, tol[t]) if (t and np.isfinite(w - b)) else ""))
        for name, i_ in (("area", iA), ("area_without_node", iS)):
            hb, hn = harmonic_mean(obs[0, iv, :, i_]), harmonic_mean(obs[1, iv, :, i_])
            rows.append(dict(entry=v, machine="harmonic", quantity=name, base=hb, new=hn, difference=hn - hb, outcome=_outcome(hn - hb, tol["area"])))
    PV = pd.DataFrame(rows)
    counts = []
    for name in QUANTITIES:
        t = TOLERANCE_OF[name]
        if not t:
            continue
        q = PV[(PV.quantity == name) & (PV.machine != "harmonic") & (PV.outcome != "")]
        counts.append(dict(quantity=name, level="entry x machine pairs", pairs=len(q), up=int((q.outcome == "up").sum()),
                           same=int((q.outcome == "same").sum()), down=int((q.outcome == "down").sum()), tolerance=tol[t]))
    for pos, name in ((1, "area"), (3, "area_without_node")):
        q = PV[(PV.quantity == name) & (PV.machine == "harmonic")]
        counts.insert(pos, dict(quantity=name, level="entries in harmonic mean", pairs=len(q), up=int((q.outcome == "up").sum()),
                                same=int((q.outcome == "same").sum()), down=int((q.outcome == "down").sum()), tolerance=tol["area"]))
    CO = pd.DataFrame(counts)

    def row(name, machine, b0, n0, d):
        ok = np.isfinite(d)
        return dict(quantity=name, machine=machine, entries=len(entries), mean_base=b0, mean_new=n0, difference=n0 - b0,
                    diff_2_5=float(np.percentile(d[ok], 2.5)) if ok.any() else np.nan, diff_97_5=float(np.percentile(d[ok], 97.5)) if ok.any() else np.nan,
                    share_new_above=float((d[ok] > TIE_TOLERANCE).mean()) if ok.any() else np.nan,
                    share_new_below=float((d[ok] < -TIE_TOLERANCE).mean()) if ok.any() else np.nan, valid_resamples=int(ok.sum()))
    means = []
    for g, name in enumerate(QUANTITIES):
        if name in ("caught_right_node_p1", "faults"):
            continue
        dm = []                                                   # per machine: mean difference over the entries at every resample
        for im, m in enumerate(machines):
            d = (res[1, :, im, :, g] - res[0, :, im, :, g]).mean(0)          # NaN if an entry is not valid in that resample
            dm.append(d)
            means.append(row(name, m, float(obs[0, :, im, g].mean()), float(obs[1, :, im, g].mean()), d))
        if name in ("area", "area_without_node"):
            valid = np.isfinite(res[:, :, :, :, g]).all(axis=(0, 1, 2))
            H = np.full((2, len(entries), replicates), np.nan)
            for k in (0, 1):
                for iv in range(len(entries)):
                    for b_ in np.flatnonzero(valid):
                        H[k, iv, b_] = harmonic_mean(res[k, iv, :, b_, g])
            hb = float(np.mean([harmonic_mean(obs[0, iv, :, g]) for iv in range(len(entries))]))
            hn = float(np.mean([harmonic_mean(obs[1, iv, :, g]) for iv in range(len(entries))]))
            means.append(row(name, "harmonic", hb, hn, (H[1] - H[0]).mean(0)))
        else:
            means.append(row(name, "machine_mean", float(obs[0, :, :, g].mean()), float(obs[1, :, :, g].mean()), np.mean(dm, axis=0)))
    ME = pd.DataFrame(means)
    return PV, ME, CO
