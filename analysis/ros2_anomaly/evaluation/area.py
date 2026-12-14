"""Area of the work per machine, harmonic mean over the machines, and the per-fold statistics of a unit.

The area is the mean height of the staircase y*(x) = max{y_j : x_j <= x} between 1/6 and 6 false episodes per hour on a
logarithmic axis, where x is the false episodes per clean hour realised at an operating point and y the share of faults
caught with the right node: points below 1/6 count from 1/6, points above 6 do not count. The value of a unit over the
machines it is judged on is the harmonic mean of its areas, zero when one machine is at zero.

The judgements of a fault class are held in JudgementTensors: for every unit (configuration and rule) the catch with
the right node of every judged run at every operating point and repetition, and the false episodes and clean hours of
every machine and fold. From them come the area of every machine on the union of the folds, the area of a single fold,
and the area on the union of the folds left out by a nested choice.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation import culprit_rank
from ros2_anomaly.evaluation.operating_points import POINT_LABELS as _POINTS

AREA_LOW, AREA_HIGH = 1 / 6, 6.0
_SATURATION_TYPES = ("saturate_cpu", "saturate_mem", "saturate_cpu_shadow", "saturate_mem_shadow")   # episodes.SATURATION_TYPES
MACHINES = ("tiago", "tiago_pro", "simulation")
N_FOLDS = 5


def log_area(x, y, low=AREA_LOW, high=AREA_HIGH):
    """The area of the work on the last axis of x (false episodes per hour) and y (share caught with the right node).

    Points that are not finite or lie above `high` do not count; the others count from max(x, low). A 1-D input gives
    a scalar, an input with leading axes one area per row."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (x <= high)
    xs = np.where(ok, np.maximum(x, low), np.inf)
    ys = np.where(ok, y, 0.0)
    order = np.argsort(xs, axis=-1, kind="stable")
    xs = np.take_along_axis(xs, order, -1)
    ys = np.take_along_axis(ys, order, -1)
    ys = np.maximum.accumulate(ys, axis=-1)
    xs_c = np.minimum(xs, high)
    edges = np.concatenate([xs_c, np.full(xs_c.shape[:-1] + (1,), high)], -1)
    lg = np.log(edges)
    return np.sum(ys * (lg[..., 1:] - lg[..., :-1]), -1) / np.log(high / low)


def harmonic_mean(values) -> float:
    """Harmonic mean of the values that are not NaN: NaN if there are none, zero if one of them is <= 0."""
    v = [float(x) for x in values if x == x]
    if not v:
        return np.nan
    return 0.0 if min(v) <= 0 else len(v) / sum(1 / x for x in v)


def harmonic_rows(A) -> np.ndarray:
    """Harmonic mean of every row on the last axis: NaN if a column is NaN, zero if one is <= 0."""
    A = np.asarray(A, float)
    with np.errstate(all="ignore"):
        h = A.shape[-1] / np.sum(1.0 / A, -1)
    h = np.where((A <= 0).any(-1), 0.0, h)
    return np.where(np.isnan(A).any(-1), np.nan, h)


@dataclass
class JudgementTensors:
    """The development judgements of one fault class.

    hits: (units, runs, points, repetitions) float32, 1 when the run is caught with the right node at that operating
    point and repetition, 0 when it is not, NaN when the unit does not judge the run. episodes and hours: (units,
    machines, folds, points, repetitions), the false episodes and the clean hours of the judged folds, NaN where there
    is no judgement. run_machine, run_fold (integers) and run_boot (strings): one entry per run."""
    hits: np.ndarray
    episodes: np.ndarray
    hours: np.ndarray
    run_machine: np.ndarray
    run_fold: np.ndarray
    run_boot: np.ndarray
    run_names: np.ndarray | None = None

    KEYS = {"hits": "hits", "episodes": "episodes", "hours": "hours", "run_machine": "run_machine",
            "run_fold": "run_fold", "run_boot": "run_boot"}

    @classmethod
    def load(cls, path, keys: dict | None = None) -> "JudgementTensors":
        """Read the tensors from a .npz file; `keys` maps the field names to the names in the file."""
        keys = dict(cls.KEYS, **(keys or {}))
        z = np.load(path, allow_pickle=True)
        return cls(hits=z[keys["hits"]], episodes=z[keys["episodes"]], hours=z[keys["hours"]],
                   run_machine=z[keys["run_machine"]], run_fold=z[keys["run_fold"]],
                   run_boot=z[keys["run_boot"]].astype(str))

    @classmethod
    def from_judgements(cls, per_run: pd.DataFrame, per_judgement: pd.DataFrame, units: pd.DataFrame, runs: dict,
                        fault_class: str, run_key=None, limit: int | None = None) -> tuple["JudgementTensors", pd.DataFrame]:
        """The tensors of one fault class from the judgements of the launch (development boots only).

        per_run: one row per configuration, rule, repetition, run and operating point (columns run, machine, boot,
        fault_class, run_type, configuration, rule, repetition, point, right_process_k<limit>, and for the slow drift
        warned_10min, saturation_right, attribution, arm); per_judgement: configuration, rule, machine, outer_fold, point, repetition,
        false_episodes, hours; units: configuration and rule of every unit, in the order of the tensors; runs: per run of
        development machine, fold and long_clean. A run is caught with the right node when the detector ranks the culprit
        process within the culprit rank limit (limit; the one of the process when None); for a saturation, an alarm at least 600 s before the near death and, where the detector
        does not attribute or the arm is the shadow, the answer of the common attributor. Returns the tensors and the
        table of the judged runs (run, machine, fold, boot).
        The run axis follows run_key, the sort key of the order of the launch for the run names (alphabetical when none is
        given: with public run names that sort differently the axis moves, and so does the order of every sum over runs)."""
        def true(x):
            return x.astype(object).where(x.notna(), False).astype(str).str.lower().isin(("true", "1", "1.0"))
        right = culprit_rank.right_process_column(limit)
        if fault_class == "slow_drift":
            b = per_run[per_run.fault_class == "slow_drift"].copy()
            via_sat = (b.attribution.astype(str) == "not_attributed") | (b.arm.astype(str) == "shadow")
            b["hit"] = b.warned_10min.astype(bool) & np.where(via_sat, true(b.saturation_right), true(b[right]))
            b = b[b.run_type.astype(str).isin(_SATURATION_TYPES)]
        else:
            b = per_run[per_run.fault_class == fault_class].copy()
            b["hit"] = true(b[right])
        ukey = pd.MultiIndex.from_frame(units[["configuration", "rule"]].astype(str))
        b = b.assign(configuration=b.configuration.astype(str), rule=b.rule.astype(str), run=b.run.astype(str),
                     machine=b.machine.astype(str), point=b.point.astype(str), boot=b.boot.astype(str))
        names = sorted(b.run.unique(), key=run_key)
        for r in names:
            assert r in runs and not runs[r]["long_clean"], r
        rinfo = pd.DataFrame({"run": names, "machine": [runs[r]["machine"] for r in names], "fold": [runs[r]["fold"] for r in names]})
        boot = b.drop_duplicates("run").set_index("run").boot
        rinfo["boot"] = rinfo.run.map(boot)
        iu = ukey.get_indexer(pd.MultiIndex.from_arrays([b.configuration, b.rule]))
        assert (iu >= 0).all()
        ir = pd.Index(names).get_indexer(b.run)
        ip = pd.Index(_POINTS).get_indexer(b.point)
        rr = b.repetition.values.astype(int)
        nU, nR = len(units), len(names)
        hits = np.full((nU, nR, 4, 4), np.nan, np.float32)
        hits[iu, ir, ip, rr] = b.hit.values.astype(np.float32)
        pg = per_judgement.assign(configuration=per_judgement.configuration.astype(str), rule=per_judgement.rule.astype(str),
                                  machine=per_judgement.machine.astype(str), point=per_judgement.point.astype(str))
        ju = ukey.get_indexer(pd.MultiIndex.from_arrays([pg.configuration, pg.rule]))
        keep = ju >= 0
        pg2 = pg[keep]
        ju = ju[keep]
        im = pd.Index(MACHINES).get_indexer(pg2.machine)
        jf = pg2.outer_fold.values.astype(int)
        jp = pd.Index(_POINTS).get_indexer(pg2.point)
        jr = pg2.repetition.values.astype(int)
        episodes = np.full((nU, 3, 5, 4, 4), np.nan)
        hours = np.full((nU, 3, 5, 4, 4), np.nan)
        episodes[ju, im, jf, jp, jr] = pg2.false_episodes.values
        hours[ju, im, jf, jp, jr] = pg2.hours.values
        t = cls(hits=hits, episodes=episodes, hours=hours, run_machine=pd.Index(MACHINES).get_indexer(rinfo.machine),
                run_fold=rinfo.fold.values, run_boot=rinfo.boot.values.astype(str), run_names=np.array(names))
        return t, rinfo

    def repetition_counts(self):
        """(P, G): caught with the right node and judged runs per unit, machine, fold, point and repetition (NaN where
        the machine and fold have no judged run of the unit)."""
        nU = self.hits.shape[0]
        P = np.full((nU, 3, 5, 4, 4), np.nan)
        G = np.full((nU, 3, 5, 4, 4), np.nan)
        for m in range(3):
            for f in range(5):
                sel = (self.run_machine == m) & (self.run_fold == f)
                if sel.sum() == 0:
                    continue
                h = self.hits[:, sel]
                pres = np.isfinite(h)
                P[:, m, f] = np.where(pres.any(1), np.nansum(h, 1), np.nan)
                G[:, m, f] = np.where(pres.any(1), pres.sum(1), np.nan)
        return P, G

    def union_areas(self, P=None, G=None) -> np.ndarray:
        """(units, machines): the area on the union of the folds with the ratios taken per repetition and then averaged
        over the repetitions (the definition of the verified unit tables)."""
        if P is None:
            P, G = self.repetition_counts()
        y = np.nansum(P, 2) / np.nansum(G, 2)
        x = np.nansum(self.episodes, 2) / np.nansum(self.hours, 2)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            valid = np.isfinite(y) & np.isfinite(x) & (np.nansum(G, 2) > 0)
            y = np.where(valid, y, np.nan)
            x = np.where(valid, x, np.nan)
            ym = np.nanmean(y, -1)
            xm = np.nanmean(x, -1)
        A = log_area(xm, ym)
        return np.where(np.isfinite(ym).any(-1), A, np.nan)

    def counts(self):
        """(P, G, E, O): caught with the right node, averaged over the repetitions, per unit, machine, fold and point;
        judged runs per unit, machine and fold; false episodes averaged over the repetitions and clean hours (the
        largest over the repetitions) per unit, machine, fold and point. Missing judgements count as zero."""
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # slices without judgements are all NaN
            H = np.nanmean(self.hits, -1)
            present = np.isfinite(H)
            H = np.nan_to_num(H)
            E = np.nan_to_num(np.nanmean(self.episodes, -1))
            O = np.nan_to_num(np.nanmax(self.hours, -1))
        R = len(self.run_machine)
        RMF = np.zeros((R, len(MACHINES), N_FOLDS))
        RMF[np.arange(R), self.run_machine, self.run_fold] = 1
        P = np.einsum("urp,rmf->umfp", H, RMF)
        G = np.einsum("ur,rmf->umf", present[:, :, 0].astype(float), RMF)
        return P, G, E, O


def machine_areas(P, G, E, O, fold_weights_hits=None, fold_weights_episodes=None) -> np.ndarray:
    """(units, machines): the area of every machine on the union of the folds, each fold with its weight (machines x
    folds, all ones by default); NaN where the machine has no judged fault."""
    Wh = np.ones((len(MACHINES), N_FOLDS)) if fold_weights_hits is None else fold_weights_hits
    We = np.ones((len(MACHINES), N_FOLDS)) if fold_weights_episodes is None else fold_weights_episodes
    Pw = np.einsum("umfp,mf->ump", P, Wh)
    Gw = np.einsum("umf,mf->um", G, Wh)
    Ew = np.einsum("umfp,mf->ump", E, We)
    Ow = np.einsum("umfp,mf->ump", O, We)
    with np.errstate(all="ignore"):
        y = Pw / Gw[..., None]
        x = Ew / Ow
    A = log_area(x, y)
    A[(Gw <= 0)] = np.nan
    return A


def fold_harmonic_mean_and_std(P, G, E, O, machines: Sequence[int] = (0, 1, 2)) -> tuple[float, float, int]:
    """Mean and standard deviation (divisor n-1) over the folds of the harmonic mean of the areas of the machines judged
    in the fold, and the number of folds where at least one of `machines` is judged. P, E, O: (machines, folds,
    points) and G: (machines, folds), for one unit."""
    per = []
    for k in range(N_FOLDS):
        with np.errstate(all="ignore"):
            a = log_area(E[:, k] / O[:, k], P[:, k] / G[:, k][:, None])
        a[G[:, k] <= 0] = np.nan
        h = harmonic_mean([a[i] for i in machines])
        if h == h:
            per.append(h)
    return (float(np.mean(per)) if per else np.nan, float(np.std(per, ddof=1)) if len(per) > 1 else np.nan, len(per))


def left_out_union_area(P, G, E, O, unit_per_fold: Sequence[int]) -> np.ndarray:
    """(machines,): the area of every machine on the union of the folds left out, where in fold k the unit
    unit_per_fold[k] counts. P, G, E, O as returned by JudgementTensors.counts()."""
    n_points = P.shape[-1]
    Ps = np.zeros((len(MACHINES), n_points))
    Gs = np.zeros(len(MACHINES))
    Es = np.zeros((len(MACHINES), n_points))
    Os = np.zeros((len(MACHINES), n_points))
    for k, u in enumerate(unit_per_fold):
        Ps += P[u, :, k]
        Gs += G[u, :, k]
        Es += E[u, :, k]
        Os += O[u, :, k]
    with np.errstate(all="ignore"):
        a = log_area(Es / Os, Ps / Gs[:, None])
    a[Gs <= 0] = np.nan
    return a

