"""L3-DUO: contrast between blocks, per-series handicap, rank among peers.

##############################################################
# WHY IT EXISTS                                              #
##############################################################
The sequential level, as it was, did not detect: it fired BEFORE the fault
started in 100% of the runs, with a median of 310 seconds early, with the
martingale capital at 10^15 on CLEAN data.

The cause was not a threshold. Measured on the creep of block 9: the L2 score
rises BY ITSELF during the clean part, from 1.894 to 2.265 in thirteen
minutes, that is +0.371, while the fault adds +0.259. The signal to drift
ratio is 0.70. An accumulator accumulates what it receives, and what it
received was 59% drift.

Ruled out by measurement, so they are not tried again:
  - calibration: the global p has median 0.956 on clean data, the 68 per-node
    ones 0.478, the worst 0.279. None is broken.
  - a node gone mad: no node below 0.25.
  - drift common across NODES: only 56% of the nodes rise, with slopes from
    -0.063 to +0.214. Standardising across nodes did not move a number.
  - the birth of the target node inside the reference: restricting the
    reference to the node's lifetime makes it WORSE, from 0.70 to 0.37.

And the constraint that condemns any threshold remedy: for the capital to stay
below c after T updates, the mean deviation of the p-value from one half must
be below log(c)/T, that is 0.019 at T=240; the estimation noise alone with 21
calibration points is worth 0.109, five times as much. Over two hundred
windows no calibration holds. The cure is to shorten the horizon, not to
calibrate better.

##############################################################
# THE FOUR MOVES                                             #
##############################################################
1. CONTRAST BETWEEN BLOCKS instead of the level.
   D_j(b) = median(block b) - median(block b - DELTA)
   It cancels by ALGEBRA, not by estimation, any constant offset of the
   series. And it is blind to steps by construction, which the negative
   control needs: a step moves two consecutive blocks in the same way.

2. RANK AMONG THE PEERS OF THE SAME FAMILY, instead of the series' own past.
   The drift is NOT common across nodes, but it IS common within a metric: in
   the clean run of block 5 the eight most shifted series are all
   rss_mb_mean, on eight different nodes. The rank within the family cancels
   it; a standardisation on the node's aggregate score does not, and that is
   why that attempt had failed.

3. ONE-SIDED CALIBRATOR, instead of the Simple Jumper martingale.
   That one has three states eps in {-1,0,+1} and state +1 CASHES IN when p is
   above 0.5: it is a two-sided exchangeability test, it grows on any
   persistent asymmetry, even towards the too-normal. With p constant at 0.33
   it makes 1.17^n, which at n=200 is 10^13.7, and that is the 10^15 observed.
   Here: e = k * p^(k-1) with k=0.25. It equals 1 at p = k^(1/(1-k)) = 0.177:
   below it gains, above it drains. It is an e-variable, so E[e] <= 1 under
   the null hypothesis and the product is an e-process: Ville's inequality
   holds.

4. DECISION INSIDE THE NODE, with the SECOND e-process and not the first.
   A real fault moves several series of the same node; noise moves one at
   random somewhere. It is the same principle that has just solved L1, where
   counting inside the node instead of over the system brought the missed
   segments from 0.865 to 0.108.

##############################################################
# THE HANDICAP                                               #
##############################################################
Before the rank, the contrast is de-drifted and scaled with a pair (mu_j, s_j)
measured ONCE on clean sessions that do not enter the evaluation. It is needed
because the families are not homogeneous: inside rss_mb_mean live nodes that
allocate in bursts and idle nodes, and without a handicap the rank would be
dominated by whoever has the most variance instead of whoever is failing.

It is legitimate because it fixes a DRIFT RATE and a SCALE, not a level
distribution: the contrast transfers between recordings, the level does not.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# A block of 10 windows is 100 seconds. The DELTA=4 arm therefore looks back
# 400 s: enough for a ramp at +3%/min to build up 20 CPU points between the
# two arms, and short enough not to make the horizon so long that it
# reproduces the problem being solved.
BLOCK_WINDOWS = 10
DELTA_BLOCKS = 4
K_CALIBRATOR = 0.25
MIN_FAMILY_SERIES = 20
E_CAP = 1e12


@dataclass
class Bench:
    """Per-series handicap: typical offset and scale of the contrast on clean data.

    The class name and the fields (mu, scala, n) are an on-disk interface:
    instances are pickled to bench_handicap.pkl and read back by
    pipeline/run_slow_drift.py.
    """
    mu: dict[str, float] = field(default_factory=dict)
    scale: dict[str, float] = field(default_factory=dict)
    n: dict[str, int] = field(default_factory=dict)

    def normalize(self, key: str, value: float) -> float:
        m = self.mu.get(key, 0.0)
        s = self.scale.get(key, 0.0)
        if not np.isfinite(value):
            return np.nan
        # Without a handicap for this series the bare contrast is used: the
        # rank among peers stays defined, only less precise. Better than
        # discarding the series.
        return (value - m) / s if s > 1e-12 else (value - m)


def contrasts(values: pd.DataFrame, block_windows: int = BLOCK_WINDOWS,
              delta: int = DELTA_BLOCKS) -> tuple[np.ndarray, list[int]]:
    """From (windows x series) to (blocks x series).

    Returns the matrix of contrasts and, for every block, the index of the
    window to which a possible alarm is attributed, that is the LAST one of
    the block: it is the instant at which the evidence is actually available,
    and using the first would give L3 a head start it does not have.
    """
    x = values.to_numpy(dtype=float)
    n_blocks = len(x) // block_windows
    if n_blocks <= delta:
        return np.empty((0, x.shape[1])), []
    with np.errstate(all="ignore"):
        med = np.vstack([np.nanmedian(x[b * block_windows:(b + 1) * block_windows], axis=0)
                         for b in range(n_blocks)])
    d = np.full_like(med, np.nan)
    d[delta:] = med[delta:] - med[:-delta]
    windows = [(b + 1) * block_windows - 1 for b in range(n_blocks)]
    return d, windows


def build_bench(sessions: list[pd.DataFrame], block_windows: int = BLOCK_WINDOWS,
                delta: int = DELTA_BLOCKS) -> Bench:
    """Handicap from the contrast on clean sessions.

    The sessions must be passed SEPARATELY and not concatenated: a block
    straddling two recordings would produce a contrast between different
    machines, which is pure noise and would inflate everyone's scale.
    """
    per_series: dict[str, list[np.ndarray]] = {}
    for df in sessions:
        d, _ = contrasts(df, block_windows, delta)
        if d.size == 0:
            continue
        for i, key in enumerate(df.columns):
            v = d[delta:, i]
            v = v[np.isfinite(v)]
            if v.size:
                per_series.setdefault(str(key), []).append(v)
    bench = Bench()
    for key, pieces in per_series.items():
        v = np.concatenate(pieces)
        if v.size < 8:
            continue
        mu = float(np.median(v))
        mad = float(np.median(np.abs(v - mu)))
        bench.mu[key] = mu
        bench.scale[key] = 1.4826 * mad
        bench.n[key] = int(v.size)
    return bench


def eligible_series(values: pd.DataFrame, meta: pd.DataFrame,
                    min_family: int = MIN_FAMILY_SERIES
                    ) -> tuple[list[str], dict[str, list[str]]]:
    """Series with non-zero dispersion, grouped by metric family.

    The filter is not cosmetic: without it, the only live series of a
    degenerate family is first in the rank forever. Measured on robot_A,
    series with non-zero MAD per family: pub_count 1, cb_count 7,
    cpu_pct_max 19, vms_mb_mean 20, rss_mb_mean 21, cpu_pct_mean 32,
    cb_mean_us 34. The idea that all fourteen metrics have ~68 nodes is false.
    """
    families: dict[str, list[str]] = {}
    for key in values.columns:
        col = values[key].to_numpy(dtype=float)
        col = col[np.isfinite(col)]
        if col.size < 3:
            continue
        if float(np.median(np.abs(col - np.median(col)))) <= 0.0:
            continue
        try:
            metric = str(meta.loc[key, "metric"])
        except KeyError:
            continue
        families.setdefault(metric, []).append(str(key))
    families = {m: s for m, s in families.items() if len(s) >= min_family}
    eligible = [c for s in families.values() for c in s]
    return eligible, families


def _rank_p(values: np.ndarray) -> np.ndarray:
    """Conformal rank p-value, right one-sided: p_i = (1+#{v>=v_i})/(N+1).

    It is literally SplitConformal.pvalues with the calibration bag made of
    the peers of that block instead of the past. The resolution floor is
    1/(N+1), which with N=68 is 0.0145: BETTER than the 0.045 obtained with 21
    calibration windows, and it does not depend on the length of the
    reference.
    """
    v = np.asarray(values, dtype=float)
    n = v.size
    if n == 0:
        return v
    order = np.argsort(-v, kind="mergesort")
    p = np.empty(n, dtype=float)
    # #{v >= v_i} with ties handled correctly
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = j + 1      # the most conservative among ties
        i = j + 1
    p = (1.0 + ranks) / (n + 1.0)
    return np.clip(p, 1.0 / (n + 1.0), 1.0)


def calibrator(p: np.ndarray, k: float = K_CALIBRATOR) -> np.ndarray:
    """e = k * p^(k-1). It is an e-variable: under the null hypothesis E[e] <= 1.

    One-sided by construction: it equals 1 at p = k^(1/(1-k)), below it gains
    and above it drains. With k=0.25 the break-even point is p = 0.177, so a
    series sitting at p 0.5 DRAINS instead of growing, which is exactly the
    behaviour that was missing.
    """
    pp = np.clip(np.asarray(p, dtype=float), 1e-12, 1.0)
    return k * pp ** (k - 1.0)


@dataclass
class DuoOutcome:
    # The field names are read by pipeline/run_slow_drift.py and stay as they are.
    y: np.ndarray                      # alarm per window
    e_node: np.ndarray                 # statistic of the worst node, per window
    culprits: list[str]               # node flagged at each window (culprits), "" if none
    n_families: int                    # number of metric families
    n_series: int                       # number of series
    n_blocks: int                     # number of blocks


def threshold_for_blocks(n_blocks: int, c0: float = 0.80) -> float:
    """Threshold proportional to the number of blocks examined.

    A fixed threshold does not transfer between runs of different length: the
    more blocks one looks at, the more chances there are to exceed it by
    chance. It is the Bonferroni correction on the number of trials, and the
    data confirm it: on the short runs (19 blocks) the threshold that gives
    zero false alarms is 6, on the long ramp (92 blocks) it is 25. The ratio of
    the blocks is 4.8 and that of the thresholds 4.2. With c0 = 0.80, chosen as
    the trade-off between sensitivity and specificity (see below), one gets
    17.6 and 73.6.

    Trade-off measured on 54 runs, varying c0:
      0.3  creep 7/7  correlations 7/25  old 0/22  alarms before 0/54
      0.5  creep 6/7  correlations 4/25  old 0/22  alarms before 0/54
      0.8  creep 6/7  correlations 0/25  old 0/22  alarms before 0/54   <- chosen
      1.2  creep 5/7  correlations 0/25  old 0/22  alarms before 0/54
    At 0.8 the specificity is perfect: zero detections on everything that is
    NOT a slow degradation, which is the negative control of the level.
    """
    return max(3.0, c0 * float(max(n_blocks, 1)))


def run(values: pd.DataFrame, meta: pd.DataFrame, bench: Bench,
        threshold: float | None = None, block_windows: int = BLOCK_WINDOWS,
        delta: int = DELTA_BLOCKS, k: float = K_CALIBRATOR,
        min_family: int = MIN_FAMILY_SERIES,
        reset_on_alarm: bool = True) -> DuoOutcome:
    """Walks the run block by block and returns the alarm per window.

    `threshold` (the threshold) keeps its name: pipeline/run_slow_drift.py passes
    it by keyword. With None it is threshold_for_blocks(number of blocks).
    """
    n_test = len(values)
    y = np.zeros(n_test, dtype=int)
    e_max = np.ones(n_test, dtype=float)
    culprits = [""] * n_test

    eligible, families = eligible_series(values, meta, min_family)
    if not eligible:
        return DuoOutcome(y, e_max, culprits, 0, 0, 0)

    subset = values[eligible]
    d, windows = contrasts(subset, block_windows, delta)
    if d.size == 0:
        return DuoOutcome(y, e_max, culprits, len(families), len(eligible), 0)

    if threshold is None:
        threshold = threshold_for_blocks(d.shape[0])

    col_idx = {c: i for i, c in enumerate(eligible)}
    node_of = {c: str(meta.loc[c, "node_name"]) for c in eligible}
    node_series: dict[str, list[str]] = {}
    for c in eligible:
        node_series.setdefault(node_of[c], []).append(c)

    E = {c: 1.0 for c in eligible}
    for b in range(delta, d.shape[0]):
        # p-value: rank among the peers of the same family, in THIS block
        for metric, members in families.items():
            z = np.array([bench.normalize(c, d[b, col_idx[c]]) for c in members],
                         dtype=float)
            alive = np.isfinite(z)
            if alive.sum() < min_family:
                continue
            p = np.ones(len(members), dtype=float)
            p[alive] = _rank_p(z[alive])
            e = calibrator(p, k)
            for c, ev, ok in zip(members, e, alive):
                if ok:
                    E[c] = min(E[c] * float(ev), E_CAP)

        # decision inside the node: the SECOND e-process, not the first
        best, value = "", 1.0
        for node, members in node_series.items():
            if len(members) < 2:
                continue
            v = sorted((E[c] for c in members), reverse=True)
            if v[1] > value:
                best, value = node, v[1]
        w = windows[b]
        if w < n_test:
            e_max[w] = value
            if value >= threshold:
                y[w] = 1
                culprits[w] = best
                if reset_on_alarm:
                    for c in node_series.get(best, []):
                        E[c] = 1.0

    # The alarm is declared at the end of the block and holds until the next
    # block arrives: without this, y would be on in one window out of ten and
    # any per-window metric would come out distorted.
    last = 0
    for i in range(n_test):
        if i in set(windows):
            last = y[i]
        elif last:
            y[i] = 1
    return DuoOutcome(y, e_max, culprits, len(families), len(eligible), d.shape[0])
