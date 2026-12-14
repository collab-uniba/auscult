"""The Slow Drift (L3) evaluation that the launch worker, the Slow Drift grid and the Broken Correlation re-measure
import: training and scoring, the calibration of the e-process and the meter of the scores. The module has no command
line.

The threshold is ALWAYS chosen on the quantile of the CALIBRATION scores, which
are the block baselines: clean, and disjoint both from training and from
evaluation. No model ever sees a label before being judged.

The four things the bench measures, and why all four are needed.

  detected_creep       how many of the five ramps are caught WITH THE RIGHT
                       NODE. It is the sensitivity, and it is the task.
  latency              how many seconds after the start of the ramp. A detection
                       at 95% of the ramp is worth little: the level exists to
                       arrive earlier.
  fa_correlation      false alarms on the twenty-five correlation anomalies.
  fa_old           false alarms on the twenty-two old anomalies.
                       These two together are the NEGATIVE CONTROL: they are
                       not slow degradations, so every trigger is an error. A
                       model that "detects" them is not more sensitive, it is
                       less specific.
  alarms before        runs in which the level fires BEFORE the fault starts.
                       It is the measure that unmasked the previous version,
                       which fired early in 100% of the cases.
"""
from __future__ import annotations

import inspect
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np



# How many past windows form the reference of a node in the "tied_delta"
# calibration, and how many are needed at least for the reference to exist.
MEM_DELTA = 12
MIN_DELTA = 4

NEW_TYPES = {"callback_correlation", "corr_publish_ratio", "corr_cpu_per_message",
             "corr_thread_leak", "corr_broken_link"}


def family(fault_type: str) -> str:
    if fault_type == "cpu_creep":
        return "creep"
    return "correlation" if fault_type in NEW_TYPES else "old"


def is_dead(x: np.ndarray) -> bool:
    """The window contains an instant in which the process no longer exists.

    THE MOST SERIOUS TRAP OF THIS BENCH, and everybody fell into it.
    The last labelled window of a run contains the DEATH of the probe: the
    process is shut down, all metrics go to zero, and the window becomes an
    object conspicuously different from anything seen in training. Every
    model flags it, and it looks like a detection.

    Measured: 16 of the 173 positive windows contain an entirely empty step,
    and they are the last of each segment. `pca_reconstruction` and `ar_residual`
    gave 3 creeps out of 5 with median latency 1200 s: 1200 s on a ramp of 1210
    is the last possible window. Net of the death they score ZERO out of five.

    Detecting that a process has died is easy and is not the task: the task is
    to notice the degradation WHILE it happens.
    """
    return bool((np.abs(x).sum(axis=1) == 0).any())


def auc(inside: np.ndarray, outside: np.ndarray) -> float:
    """Area under the ROC curve, by direct comparison of two sets."""
    if len(inside) == 0 or len(outside) == 0:
        return float("nan")
    all_values = np.concatenate([inside, outside])
    # MEAN ranks over ties: without them, a constant score would give 0 or 1
    # depending on the order in which the two groups come, and the null control
    # would look like a perfect or perfectly inverted detector.
    o = all_values.argsort()
    r = np.empty(len(all_values), dtype=float)
    i0 = 0
    while i0 < len(all_values):
        i1 = i0
        while i1 + 1 < len(all_values) and all_values[o[i1 + 1]] == all_values[o[i0]]:
            i1 += 1
        r[o[i0:i1 + 1]] = (i0 + i1) / 2.0 + 1.0
        i0 = i1 + 1
    n1, n0 = len(inside), len(outside)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def load_models(soli: list[str] | None) -> dict:
    from ros2_anomaly.detectors.slow_drift.models import BASE_REGISTRY
    reg = dict(BASE_REGISTRY)
    import importlib
    import pkgutil
    from ros2_anomaly.detectors import slow_drift as pkg
    for m in pkgutil.iter_modules(pkg.__path__):
        if not m.name.startswith("deep_"):
            continue
        try:
            mod = importlib.import_module(f"{pkg.__name__}.{m.name}")
            reg.update(getattr(mod, "REGISTRY", {}))
        except Exception as e:  # noqa: BLE001
            print(f"  ! {m.name} cannot be imported: {e}")
    return {k: v for k, v in reg.items() if not soli or k in soli}


def accumulate(scores: np.ndarray, ecdf_cal: np.ndarray, k: float = 0.25,
             threshold: float = 20.0) -> np.ndarray:
    """Turns a sequence of scores into a sequence of alarms.

    It is the stage that makes the level SEQUENTIAL, and it is identical for
    all models: this way the bench separates two things that otherwise stay
    confused, namely WHAT a model measures and HOW the evidence adds up over
    time. Without this stage every model would be judged one window at a time,
    which is exactly the task of L2 and not that of L3.

    The score becomes a p-value by comparison with the empirical distribution
    of the CALIBRATION scores, then goes through the one-sided calibrator
    e = k * p^(k-1), which gains below p = 0.177 and DRAINS above. The product
    is an e-process, so Ville's inequality gives the error control, and the
    level is reset when it fires, which is the repeated test.
    """
    p = 1.0 - np.searchsorted(ecdf_cal, scores, side="left") / (len(ecdf_cal) + 1.0)
    p = np.clip(p, 1.0 / (len(ecdf_cal) + 1.0), 1.0)
    e = k * p ** (k - 1.0)
    out = np.zeros(len(scores), dtype=float)
    cap = 1.0
    for i, ev in enumerate(e):
        cap = min(cap * float(ev), 1e12)
        out[i] = cap
        if cap >= threshold:
            cap = 1.0
    return out


def accumulate_p(p: np.ndarray, k: float = 0.25, threshold: float = 20.0) -> np.ndarray:
    """Like accumulate(), but the p-values are already given (rank among peers)."""
    e = k * np.clip(p, 1e-12, 1.0) ** (k - 1.0)
    out = np.zeros(len(p), dtype=float)
    cap = 1.0
    for i, ev in enumerate(e):
        cap = min(cap * float(ev), 1e12)
        out[i] = cap
        if cap >= threshold:
            cap = 1.0
    return out


# Default grid of restarts of the mixture, DECLARED IN ADVANCE and never chosen by
# looking at the data. It is only needed when --accumulation mixture is on: with
# the default --accumulation historical this constant is not even read.
MIXTURE_RESTARTS = (0, 5, 10, 15, 20, 25, 30, 35, 40, 45)


def _restart_grid(restarts) -> tuple[int, ...]:
    """Normalises the grid: integers, unique, sorted, non-negative.

    The grid is an INPUT fixed before seeing the data. It cannot be derived
    from the capital nor aligned to an onset: if it were, the restart time
    would become a stopping time measurable with respect to the process, the
    branches would no longer be supermartingales starting at 1 and Ville's
    inequality would fall. See the proof and the adversarial check in the
    summary of the lane.
    """
    g = tuple(sorted({int(x) for x in restarts}))
    if not g or g[0] < 0:
        raise ValueError(f"invalid restart grid: {restarts}")
    return g


def accumulate_mixture_p(p: np.ndarray, k: float = 0.25, threshold: float = 20.0,
                       restarts=MIXTURE_RESTARTS) -> np.ndarray:
    """Like accumulate_p(), but with K fixed-restart branches averaged with weights 1/K.

    NEW OPTION, OFF BY DEFAULT: it is reached only with --accumulation mistura, and
    the historical path (accumulate_p) stays intact and byte for byte identical.

    Branch j starts at window r_j counted from the last global restart; before
    starting it is worth the empty product, that is 1, so it contributes 1/K to
    the mean. The decision uses the mean of the K branches.

    WHY THE THRESHOLD IS NOT TOUCHED. Every branch is the product of the
    e-values from its own restart on, that is a non-negative supermartingale
    starting at 1 when the restart times are FIXED and the e-values are valid
    conditionally on the past. A convex combination of non-negative
    supermartingales starting at 1 is still a non-negative supermartingale
    starting at 1, so Ville's inequality holds unchanged and the threshold
    fixed in advance stays valid without recalibration. The guarantee is
    INHERITED from the branches: the mixture neither adds nor removes any. The
    price is paid in power, not in validity, and it is log K nats of capital.

    The reset on firing is the same repeated-test semantics as accumulate_p: the
    inequality covers the FIRST crossing, not the later ones.
    """
    rip = np.asarray(_restart_grid(restarts), dtype=int)
    K = len(rip)
    e = k * np.clip(np.asarray(p, dtype=float), 1e-12, 1.0) ** (k - 1.0)
    out = np.zeros(len(e), dtype=float)
    cap = np.ones(K, dtype=float)
    origin = 0
    for i in range(len(e)):
        active = i >= origin + rip
        cap[active] = np.minimum(cap[active] * float(e[i]), 1e12)
        m = float(cap.mean())
        out[i] = m
        if m >= threshold:
            cap[:] = 1.0
            origin = i + 1
    return out


def accumulate_mixture(scores: np.ndarray, ecdf_cal: np.ndarray,
                     k: float = 0.25, threshold: float = 20.0,
                     restarts=MIXTURE_RESTARTS) -> np.ndarray:
    """Like accumulate(), but with the restart mixture instead of the product.

    The three lines that turn the score into a p-value are those of accumulate()
    and have not been touched: only the accumulation stage changes.
    """
    p = 1.0 - np.searchsorted(ecdf_cal, scores, side="left") / (len(ecdf_cal) + 1.0)
    p = np.clip(p, 1.0 / (len(ecdf_cal) + 1.0), 1.0)
    return accumulate_mixture_p(p, k=k, threshold=threshold, restarts=restarts)


# Default step of the INFINITE GRID, DECLARED IN ADVANCE and chosen with the arithmetic
# of the calibrator, not by looking at the data: the number of windows needed by a
# fault starting at t0 is minimal for m = 4/|log 0.4204| = 4.62, and 5 is the integer
# next to it. It is only used with --accumulation infinite: with the default
# --accumulation historical it is not read.
INFINITE_STEP = 5


def _infinite_step(step) -> int:
    """Normalises the step of the infinite grid.

    Like the mixture grid, the step is an INPUT fixed before seeing the data:
    it is what makes the restart instants r_j = m j CONSTANTS, and without
    constants the branches are no longer supermartingales starting at 1.
    """
    m = int(step)
    if m < 1:
        raise ValueError(f"invalid step of the infinite grid: {step}")
    return m


def accumulate_infinite_p(p: np.ndarray, k: float = 0.25, threshold: float = 20.0,
                        step: int = INFINITE_STEP) -> np.ndarray:
    """Like accumulate_mixture_p(), but with a grid that NEVER ENDS.

    NEW OPTION, OFF BY DEFAULT: it is reached only with
    --accumulation infinita, and both the historical path (accumulate_p) and the
    finite-grid mixture (accumulate_mixture_p) stay intact and byte for byte
    identical.

    THE LIMIT IT REMOVES. The finite grid has K restarts up to window 45: on a
    recording of 350 or 590 windows, or over hours of operation, a fault that
    starts late finds ALL the branches running for hundreds of windows and
    drained, and the alarm does not fire. Here instead a branch is born every
    m windows as long as the recording lasts, so for any start instant of the
    fault there is always a branch born less than m windows earlier.

    THE WEIGHTS, and why they can no longer be 1/K. With a number of branches
    not known in advance, weights declared beforehand that sum to one over
    infinitely many branches are needed. The TELESCOPIC weights are used

        w_j = 1/((j+1)(j+2)),   sum_(j>=0) w_j = 1  by telescoping

    whose cost for branch j is log(1/w_j) = log((j+1)(j+2)) ~ 2 log(t/m), that
    is it grows like the LOGARITHM of the elapsed time and not proportionally.
    With geometric weights the sum would be one all the same but the cost
    would grow proportionally to time, and a late fault would never fire.

    THE TRICK NEEDED FOR THE INFINITE SUM. At each instant t only the branches
    with r_j <= t are born; all the others are worth the empty product, that
    is 1, and contribute exactly their mass. That mass has a closed form,
    again by telescoping:

        sum_(j>J) w_j = 1/(J+2)

    so the infinite sum is computed EXACTLY as a finite sum plus a tail, and
    there is no truncation and no renormalisation over the horizon.
    Renormalising over only the branches that fit in a recording of T windows
    would require knowing T beforehand, and in operation it is not known.

    WHY THE THRESHOLD IS NOT TOUCHED. Every branch is a non-negative
    supermartingale starting at 1 because r_j = m j is a constant; the weights
    are non-negative, declared beforehand and sum to one; the convex
    combination of non-negative supermartingales starting at 1 is still one,
    and swapping conditional expectation and infinite sum of non-negative
    terms is allowed by monotone convergence. So Ville's inequality holds
    unchanged, for any duration of the recording, and the threshold fixed in
    advance stays valid without recalibration. See the proof in the summary
    of the infinite grid.
    """
    m = _infinite_step(step)
    e = k * np.clip(np.asarray(p, dtype=float), 1e-12, 1.0) ** (k - 1.0)
    T = len(e)
    out = np.zeros(T, dtype=float)
    jmax = max((T - 1) // m, 0)
    j = np.arange(jmax + 1, dtype=float)
    w = 1.0 / ((j + 1.0) * (j + 2.0))
    cap = np.ones(jmax + 1, dtype=float)
    origin = 0
    for i in range(T):
        born = (i - origin) // m + 1          # branches 0 .. born-1 are alive
        alive = cap[:born]
        np.minimum(alive * float(e[i]), 1e12, out=alive)
        val = float(alive @ w[:born]) + 1.0 / (born + 1.0)
        out[i] = val
        if val >= threshold:
            # same repeated-test semantics as accumulate_p and
            # accumulate_mixture_p: the inequality covers the FIRST crossing,
            # not the later ones
            cap[:] = 1.0
            origin = i + 1
    return out


def accumulate_infinite(scores: np.ndarray, ecdf_cal: np.ndarray,
                      k: float = 0.25, threshold: float = 20.0,
                      step: int = INFINITE_STEP) -> np.ndarray:
    """Like accumulate(), but with the infinite grid instead of the product.

    The three lines that turn the score into a p-value are those of accumulate()
    and have not been touched: only the accumulation stage changes.
    """
    p = 1.0 - np.searchsorted(ecdf_cal, scores, side="left") / (len(ecdf_cal) + 1.0)
    p = np.clip(p, 1.0 / (len(ecdf_cal) + 1.0), 1.0)
    return accumulate_infinite_p(p, k=k, threshold=threshold, step=step)


def train_and_score(Cls, data: dict) -> dict:
    """Trains ONCE only and returns the scores.

    Separate from the judgement because the search for the operating point
    tries a dozen thresholds, and the scores do not depend on the threshold:
    redoing the fit at every attempt multiplied by twelve the cost of every
    deep network, for nothing.
    """
    tr = np.stack([c.x for c in data["train"]])
    cal = np.stack([c.x for c in data["cal"]])
    ev = np.stack([c.x for c in data["eval"]])
    t0 = time.time()
    m = Cls()
    if getattr(m, "training_serve", True):
        m.fit(tr)
    t_fit = time.time() - t0
    out = dict(s_cal=np.asarray(m.score(cal), dtype=float),
               s_ev=np.asarray(m.score(ev), dtype=float), t_fit=t_fit)
    # The meter bench carries the pool (the __test sessions of the training
    # boots), scored with the same model AFTER calibration and judgement, so
    # s_cal and s_ev do not change. Benches without a pool do not enter here and
    # the result does not change.
    if data.get("calibration_pool"):
        out["s_calibration_pool"] = np.asarray(
            m.score(np.stack([c.x for c in data["calibration_pool"]])), dtype=float)
    return out


def _accepts_seed(Cls) -> bool:
    """True if the constructor accepts 'seed', also through **kw."""
    try:
        par = inspect.signature(Cls).parameters
    except (TypeError, ValueError):
        return False
    if "seed" in par:
        return True
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in par.values()):
        # wrappers with **kw forward to the parent constructor: a dry test,
        # building is cheap because the real work is all in fit()
        try:
            Cls(seed=0)
            return True
        except TypeError:
            return False
    return False


# ---------------------------------------------------------------------------
# The meter of the launch. The Slow Drift scalar is, for every evaluation, the
# maximum over the nodes of log(capital) - log(threshold of the run), with the
# capital computed by the same accumulation functions but without reset
# (infinite threshold). The threshold of the run is threshold_per_series *
# n_series[run], that is 20 * n_series with the screening grid, or
# boot_threshold without a per-series threshold. Before the first crossing of
# each series the capital is the one with reset, so scalar >= 0 reproduces the
# first alarm with reset, and afterwards it differs only because with reset the
# capital restarts from 1.
# ---------------------------------------------------------------------------
METER_VERSIONS = ("v2",)


def _capital_without_reset(s: np.ndarray, ecdf: np.ndarray, k: float,
                           accumulation: str, rip, pas) -> np.ndarray:
    """The capital of a series with infinite threshold, that is never reset."""
    if accumulation == "mixture":
        return accumulate_mixture(s, ecdf, k=k, threshold=np.inf, restarts=rip)
    if accumulation == "infinite":
        return accumulate_infinite(s, ecdf, k=k, threshold=np.inf, step=pas)
    return accumulate(s, ecdf, k=k, threshold=np.inf)


def _meter_scalar(samples: list, s: np.ndarray, ecdf: np.ndarray, k: float,
                  accumulation: str, rip, pas, run_threshold) -> dict:
    """{(run, end): scalar}, the maximum over the non-dead nodes.

    Dead windows (see is_dead()) stay in the accumulation as with reset and out of
    the maximum as they stay out of the alarm count: an evaluation with
    only dead nodes comes out NaN, "not judgeable".
    It also returns, per series, the first index with capital >= threshold,
    for the fidelity check.

    In the same pass
    `per_val_nodes`, {(run, end): {node: lv}} over the non-dead samples only.
    Every sample already belongs to a node, so the node score is its lv and
    the maximum over the nodes is by construction the scalar.
    """
    per_series: dict[tuple, list[int]] = defaultdict(list)
    for i, c in enumerate(samples):
        per_series[(c.run, c.node)].append(i)
    lv = np.full(len(samples), np.nan, dtype=float)
    first_per_series: dict[tuple, int | None] = {}
    for key, idx in per_series.items():
        idx = sorted(idx, key=lambda j: samples[j].end)
        cap = _capital_without_reset(s[idx], ecdf, k, accumulation, rip, pas)
        thr = float(run_threshold(key[0]))
        # a capital that drains for hundreds of evaluations can fall below the
        # smallest double: the floor avoids log(0) = -inf
        lv[idx] = np.log(np.maximum(cap, 1e-300)) - np.log(thr)
        above = np.flatnonzero(cap >= thr)
        first_per_series[key] = int(samples[idx[above[0]]].end) if above.size else None
    per_val: dict[tuple, float] = {}
    per_val_nodes: dict[tuple, dict] = {}
    for i, c in enumerate(samples):
        key = (c.run, int(c.end))
        v = per_val.setdefault(key, np.nan)
        nodes_v = per_val_nodes.setdefault(key, {})
        if is_dead(c.x):
            continue
        per_val[key] = lv[i] if not np.isfinite(v) else max(v, lv[i])
        vn = nodes_v.get(c.node, np.nan)
        nodes_v[c.node] = lv[i] if not np.isfinite(vn) else max(vn, lv[i])
    return dict(per_val=per_val, first_series=first_per_series,
                per_val_nodes=per_val_nodes)


# Alarm grid: the scalar without reset makes at most one episode per series, and
# downstream the false alarms per hour would come out too optimistic. For each
# factor f the threshold of the run is f * n_series (f alone without a
# per-series threshold) and the e-process resets on firing. 39 geometric factors
# from 1 to 1e6 plus the factor 20 of the screening, exact.
GRID_FACTORS = tuple(sorted(set(np.geomspace(1.0, 1e6, 39).tolist()) | {20.0}))


def _grid_triggers(e: np.ndarray, thresholds: np.ndarray, accumulation: str, rip,
                   pas) -> np.ndarray:
    """Bool (T, G), true where the e-process with threshold g fires.

    Repeats accumulate, accumulate_mixture and accumulate_infinite (same floating
    point operations, same 1e12 cap, reset at capital >= threshold), with the
    G thresholds in parallel. e are the e-values already computed.
    """
    T, G = len(e), len(thresholds)
    out = np.zeros((T, G), dtype=bool)
    if accumulation == "historical":
        cap = np.ones(G, dtype=float)
        for i in range(T):
            cap = np.minimum(cap * float(e[i]), 1e12)
            sc = cap >= thresholds
            out[i] = sc
            cap[sc] = 1.0
    elif accumulation == "mixture":
        r_ = np.asarray(_restart_grid(rip), dtype=int)
        cap = np.ones((G, len(r_)), dtype=float)
        origin = np.zeros(G, dtype=int)
        for i in range(T):
            active = i >= origin[:, None] + r_[None, :]
            cap[active] = np.minimum(cap[active] * float(e[i]), 1e12)
            m = cap.mean(axis=1)
            sc = m >= thresholds
            out[i] = sc
            cap[sc] = 1.0
            origin[sc] = i + 1
    else:
        # infinita is outside the screening: better to stop than to write an
        # untested grid
        raise ValueError("alarm grid not implemented for "
                         f"accumulation {accumulation}")
    return out


def _grid_alarms(samples: list, s: np.ndarray, ecdf: np.ndarray, k: float,
                 accumulation: str, rip, pas, n_ser, factors) -> dict:
    """{(run, end): bool (G,)}, firing of a non-dead node of the run.

    Dead windows stay in the accumulation (they reset as with reset) but do not
    count as an alarm, as in the count with reset.
    """
    f = np.asarray(factors, dtype=float)
    per_series: dict[tuple, list[int]] = defaultdict(list)
    for i, c in enumerate(samples):
        per_series[(c.run, c.node)].append(i)
    out: dict[tuple, np.ndarray] = {}
    for (run, _n), idx in per_series.items():
        idx = sorted(idx, key=lambda j: samples[j].end)
        # the three p-value lines of accumulate(), identical
        p = 1.0 - np.searchsorted(ecdf, s[idx], side="left") / (len(ecdf) + 1.0)
        p = np.clip(p, 1.0 / (len(ecdf) + 1.0), 1.0)
        e = k * p ** (k - 1.0)
        thresholds = f * n_ser[run] if n_ser is not None else f
        sc = _grid_triggers(e, thresholds, accumulation, rip, pas)
        for t, j in enumerate(idx):
            c = samples[j]
            key = (run, int(c.end))
            a = out.get(key)
            if a is None:
                a = out[key] = np.zeros(len(f), dtype=bool)
            if not is_dead(c.x):
                a |= sc[t]
    return out


def _subcell_label(mode, accumulation, calibration, k_cal, accumulation_threshold,
                   threshold_per_series, rip, pas) -> str:
    """The name of the subcell in the file, from the judgement parameters.

    The scalar depends on accumulation, k, calibration and threshold: two
    subcells with the same parameters have the same scalar, two different ones
    a different name.
    """
    parts = [str(accumulation), f"k{float(k_cal):g}"]
    if calibration != "historical":
        parts.append(str(calibration))
    parts.append(f"sps{float(threshold_per_series):g}" if threshold_per_series is not None
                 else f"sacc{float(accumulation_threshold):g}")
    if accumulation == "mixture" and tuple(rip) != tuple(MIXTURE_RESTARTS):
        parts.append("rip" + "-".join(str(x) for x in rip))
    if accumulation == "infinite":
        parts.append(f"step{int(pas)}")
    return "_".join(parts)


def _write_npz_atomic(path: Path, **arrays) -> None:
    """Temporary file with the pid in the same folder, then os.replace.

    np.savez receives an open handle: with a name it would append .npz.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arrays)  # lossless: the per-node scores are heavy (register 3.16)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _meter_scores(*, name, Cls, data, man, scores, meter, scores_dir,
                  signature, subcell, mode, calibration, accumulation, k_cal, rip,
                  pas, accumulation_threshold, threshold_per_series, nser, ecdf, s_ev,
                  s_used) -> dict:
    """Writes the npz of the contract and returns the fidelity.

    Rows: one per evaluation (bench step) of the judged runs and of the well;
    the baselines judged as negatives are not included. window_id is the
    end of the sequence, in the coordinates of the __test session like the
    labels.
    """
    if meter not in METER_VERSIONS:
        raise ValueError(f"unknown meter: {meter}")
    if not scores_dir or not signature:
        raise ValueError("the meter needs scores_dir and signature")
    if mode != "accumulated" or ecdf is None:
        # the screening only runs accumulated with historical calibration: for
        # the peer calibrations the p-value of the well would have to be redone
        # among its nodes, and that is not here
        raise ValueError(f"meter {meter}: Slow Drift only covers accumulated "
                         f"mode and historical calibration, not {mode}/{calibration}")
    mb = data.get("meter") or {}
    if mb.get("version") != meter or "calibration_pool" not in data:
        raise ValueError(f"the bench is not a bench of meter {meter}: the well "
                         "or the metro key is missing (build_bench_campaign.py "
                         "--meter)")
    s_well = scores.get("s_calibration_pool")
    if s_well is None or len(s_well) != len(data["calibration_pool"]):
        raise ValueError("the scores do not carry s_calibration_pool with the length of the well: "
                         "train_and_score must be called on the meter bench")
    role_of = mb["role_of"]
    boot_of = mb["boot_of"]
    training_ok = set(mb["training_folds"])
    judged_ok = set(mb["judged_folds"])

    # contract, point 2: only well and judged runs, otherwise the cell stops
    def _check(run: str, expected: tuple) -> str:
        r_ = role_of.get(run)
        if r_ not in expected:
            raise ValueError(f"run {run} with role {r_} where {expected} is expected")
        a_ = boot_of.get(run)
        if r_ == "calibration_pool" and a_ not in training_ok:
            raise ValueError(f"run {run} of the well from boot {a_}, "
                             "which is not a training boot")
        if r_ == "judged" and a_ not in judged_ok:
            raise ValueError(f"run {run} judged from boot {a_}, "
                             "which is not among the judged ones")
        # the baselines, of calibration and judged
        if r_ == "calibration_pool_baseline" and a_ not in training_ok:
            raise ValueError(f"calibration baseline {run} from boot {a_}, "
                             "which is not a training boot")
        if r_ == "negative" and a_ not in judged_ok:
            raise ValueError(f"judged baseline {run} from boot {a_}, "
                             "which is not among the judged ones")
        if (r_ in ("negative", "calibration_pool_baseline")) == (run in man):
            raise ValueError(f"run {run}: role {r_} and manifest disagree")
        return r_

    for r_ in {c.run for c in data["eval"]}:
        _check(r_, ("judged", "negative"))
    for r_ in {c.run for c in data["calibration_pool"]}:
        _check(r_, ("calibration_pool",))
    # the calibration samples are named "cal:<session>" (build_campaign_bench)
    for r_ in {c.run for c in data["cal"]}:
        if not r_.startswith("cal:"):
            raise ValueError(f"calibration sample without the cal: prefix: {r_}")
        _check(r_[len("cal:"):], ("calibration_pool_baseline",))

    judged_idx = [i for i, c in enumerate(data["eval"])
                  if role_of[c.run] == "judged"]
    judged = [data["eval"][i] for i in judged_idx]
    s_judged = s_ev[judged_idx]
    well = data["calibration_pool"]
    nser_well: dict | None = None
    if nser is not None:
        sets: dict = defaultdict(set)
        for c in well:
            sets[c.run].add(c.node)
        nser_well = {r_: len(v) for r_, v in sets.items()}

    def _thr(n_ser):
        return lambda run: (accumulation_threshold if n_ser is None
                            else threshold_per_series * n_ser[run])

    sc_judged = _meter_scalar(judged, s_judged, ecdf, k_cal, accumulation, rip, pas, _thr(nser))
    sc_well = _meter_scalar(well, np.asarray(s_well, dtype=float), ecdf, k_cal,
                            accumulation, rip, pas, _thr(nser_well))

    # The alarm grid with reset
    factors = np.asarray(GRID_FACTORS, dtype=float)
    ag_judged = _grid_alarms(judged, s_judged, ecdf, k_cal, accumulation, rip, pas,
                             nser, factors)
    ag_well = _grid_alarms(well, np.asarray(s_well, dtype=float), ecdf, k_cal,
                           accumulation, rip, pas, nser_well, factors)

    # The baselines. judged_base are the negatives in eval, with the ECDF and
    # the thresholds with reset; pool_base are the calibration baselines,
    # already inside the ECDF: each one is scored with the ECDF of the OTHER
    # calibration sessions (leave-one-session-out)
    neg_idx = [i for i, c in enumerate(data["eval"])
               if role_of[c.run] == "negative"]
    neg = [data["eval"][i] for i in neg_idx]
    s_neg = s_ev[neg_idx]
    sc_neg = _meter_scalar(neg, s_neg, ecdf, k_cal, accumulation, rip, pas, _thr(nser))
    ag_neg = _grid_alarms(neg, s_neg, ecdf, k_cal, accumulation, rip, pas,
                          nser, factors)
    cal = data["cal"]
    s_cal = np.asarray(scores["s_cal"], dtype=float)
    per_sess: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(cal):
        per_sess[c.run].append(i)
    sc_cb: dict = {"per_val": {}, "per_val_nodes": {}}
    ag_cb: dict = {}
    n_ecdf_loso: dict[str, int] = {}
    for sess, ii in per_sess.items():
        out_s = np.ones(len(cal), dtype=bool)
        out_s[ii] = False
        others = s_cal[out_s]
        ecdf_s = np.sort(others[np.isfinite(others)])
        if ecdf_s.size == 0:
            raise ValueError(f"empty ECDF when leaving out {sess}")
        n_ecdf_loso[sess[len("cal:"):]] = int(ecdf_s.size)
        cs = [cal[i] for i in ii]
        ns_s = None
        if nser is not None:
            ns_s = {sess: len({c.node for c in cs})}
        sc_s = _meter_scalar(cs, s_cal[ii], ecdf_s, k_cal, accumulation, rip, pas,
                             _thr(ns_s))
        sc_cb["per_val"].update(sc_s["per_val"])
        sc_cb["per_val_nodes"].update(sc_s["per_val_nodes"])
        ag_cb.update(_grid_alarms(cs, s_cal[ii], ecdf_s, k_cal, accumulation,
                                  rip, pas, ns_s, factors))

    # rows: (role, name in the file, window_id, scalar, key of the grid)
    order = {"calibration_pool": 0, "calibration_pool_baseline": 1, "judged": 2, "judged_baseline": 3}
    rows = sorted(
        [("calibration_pool", r_, w, v, (r_, w)) for (r_, w), v in sc_well["per_val"].items()]
        + [("judged", r_, w, v, (r_, w))
           for (r_, w), v in sc_judged["per_val"].items()]
        + [("judged_baseline", r_, w, v, (r_, w))
           for (r_, w), v in sc_neg["per_val"].items()]
        + [("calibration_pool_baseline", r_[len("cal:"):], w, v, (r_, w))
           for (r_, w), v in sc_cb["per_val"].items()],
        key=lambda x: (order[x[0]], x[1], x[2]))
    grid_of = {"calibration_pool": ag_well, "judged": ag_judged,
               "judged_baseline": ag_neg, "calibration_pool_baseline": ag_cb}
    # The node score per row, with the same key as the grid;
    # `nodes` is the sorted union, NaN where the node is not in the evaluation
    # or its window is dead
    nodes_of = {"calibration_pool": sc_well["per_val_nodes"], "judged": sc_judged["per_val_nodes"],
                "judged_baseline": sc_neg["per_val_nodes"],
                "calibration_pool_baseline": sc_cb["per_val_nodes"]}
    node_names = sorted({n for x in rows for n in nodes_of[x[0]].get(x[4], {})})
    node_col = {n: j for j, n in enumerate(node_names)}
    node_scores = np.full((len(rows), len(node_names)), np.nan, dtype=np.float32)
    for i, x in enumerate(rows):
        for n, v in nodes_of[x[0]].get(x[4], {}).items():
            node_scores[i, node_col[n]] = v

    # fidelity: per series the first reset and the first scalar >= 0 coincide;
    # per run the first alarm with reset (non-dead windows, s > threshold) and
    # the first evaluation with scalar >= 0
    first_today_series: dict[tuple, int | None] = {}
    alarms_today: dict[str, set] = defaultdict(set)
    for j, c in zip(judged_idx, judged):
        thr = accumulation_threshold if nser is None else threshold_per_series * nser[c.run]
        if s_used[j] >= thr:
            k_ = (c.run, c.node)
            if first_today_series.get(k_) is None or c.end < first_today_series[k_]:
                first_today_series[k_] = int(c.end)
        if not is_dead(c.x) and s_used[j] > thr:
            alarms_today[c.run].add(int(c.end))
    differing_series = sum(1 for k_, v in sc_judged["first_series"].items()
                           if first_today_series.get(k_) != v)
    judged_runs = sorted({c.run for c in judged})
    first_differs, not_contained, scalar_only = [], 0, 0
    for r_ in judged_runs:
        b = {w for (rr, w), v in sc_judged["per_val"].items()
             if rr == r_ and np.isfinite(v) and v >= 0}
        a = alarms_today.get(r_, set())
        if (min(a) if a else None) != (min(b) if b else None):
            first_differs.append(r_)
        not_contained += len(a - b)
        scalar_only += len(b - a)
    # f = 20 must give exactly the alarms with reset on the judged runs
    i20 = int(np.flatnonzero(factors == 20.0)[0])
    grid_differing = sum(
        int(bool(v[i20]) != (w in alarms_today.get(r_, set())))
        for (r_, w), v in ag_judged.items())
    # the same on the negatives (judged_base)
    alarms_neg: dict[str, set] = defaultdict(set)
    for j, c in zip(neg_idx, neg):
        thr = accumulation_threshold if nser is None else threshold_per_series * nser[c.run]
        if not is_dead(c.x) and s_used[j] > thr:
            alarms_neg[c.run].add(int(c.end))
    grid_neg_differing = sum(
        int(bool(v[i20]) != (w in alarms_neg.get(r_, set())))
        for (r_, w), v in ag_neg.items())
    fidelity = dict(series=len(sc_judged["first_series"]),
                    grid_f20_evaluations_different_from_today=grid_differing,
                    grid_f20_different_negatives_from_today=grid_neg_differing,
                    negatives_in_alarm_today=sum(len(v) for v in alarms_neg.values()),
                    series_with_different_first_crossing=differing_series,
                    judged_runs=len(judged_runs),
                    runs_with_different_first_alarm=first_differs,
                    evaluations_in_alarm_today_not_covered=not_contained,
                    evaluations_scalar_above_zero_without_alarm_today=scalar_only)

    tag = subcell or _subcell_label(mode, accumulation, calibration, k_cal,
                                       accumulation_threshold, threshold_per_series,
                                       rip, pas)
    seed = (getattr(Cls, "keywords", None) or {}).get("seed")
    info = dict(
        signature=str(signature), subcell=tag, arm="slow_drift", model=name,
        protocol="-",
        adaptation="pool of the __pre of the training boots, "
                    "the same for pool and judged runs",
        seed=seed, dataset=mb.get("dataset"), meter=meter,
        scalar="per evaluation, maximum over the non-dead nodes of "
                "log(capital) - log(threshold of the run), capital of the e-process "
                "per (run, node) without reset, single ECDF of the calibration "
                "scores (baselines of the training boots); threshold "
                "of the run = threshold_per_series * n_series (or accumulation_threshold); >= 0 "
                "means the alarm with reset up to the first one",
        stride=int(mb.get("stride")), w=int(mb.get("w")),
        window_id="end of the sequence of w windows, coordinates of the __test "
                  "after the renumbering (the same as the labels)",
        judgement=dict(mode=mode, accumulation=accumulation, calibration=calibration,
                      k_calibrator=k_cal, accumulation_threshold=accumulation_threshold,
                      threshold_per_series=threshold_per_series,
                      restarts=list(rip) if accumulation == "mixture" else None,
                      infinite_accumulation_stride=pas if accumulation == "infinite" else None),
        n_series={**(nser_well or {}), **{r_: nser[r_] for r_ in judged_runs},
                 **{r_: nser[r_] for r_ in {c.run for c in neg}},
                 **{s_[len("cal:"):]: len({c.node for c in cal if c.run == s_})
                    for s_ in per_sess}}
        if nser is not None else None,
        base_ecdf="leave-one-session-out",
        ecdf_base_samples=n_ecdf_loso,
        first_window_id={r_: mb["first_window_id"].get(r_)
                         for r_ in {x[1] for x in rows}},
        n_pre_windows={r_: mb["n_pre_windows"].get(r_)
                       for r_ in {x[1] for x in rows}},
        boot={r_: boot_of.get(r_) for r_ in {x[1] for x in rows}},
        nan_evaluations=int(sum(1 for x in rows if not np.isfinite(x[3]))),
        grid="factor f of the threshold of the run f*n_series"
        if nser is not None else "factor f, threshold of the run f (without a per-series threshold)",
        fidelity=fidelity,
        # attribution rule, section 1
        attribution="node",
        node_score=("per evaluation and node, log(capital) - log(threshold of the "
                        "run) of the series of the node (capital without reset), "
                        "the same value of which the scalar is the maximum; NaN "
                        "if the node is not in the evaluation or its window is "
                        "dead; a node with fewer than MIN_WINDOWS_NODE windows "
                        "is not in the bench and cannot be attributed"
                        + ("; NULL MODEL: constant score, ties "
                           "everywhere, the order of the nodes has no meaning and "
                           "it only serves as a bar" if name == "null" else "")),
        exact_node_score=True,
        meaningful_node_score=(name != "null"),
        attribution_version="attribution_20261026 v1")
    path = Path(scores_dir) / f"{signature}__{tag}.npz"
    _write_npz_atomic(
        path,
        run=np.array([x[1] for x in rows], dtype=str),
        role=np.array([x[0] for x in rows], dtype=str),
        window_id=np.array([x[2] for x in rows], dtype=np.int64),
        score=np.array([x[3] for x in rows], dtype=np.float64),
        grid_thresholds=factors,
        grid_alarms=np.stack(
            [grid_of[x[0]][x[4]] for x in rows]
        ).astype(bool),
        nodes=np.asarray(node_names, dtype=str), node_score=node_scores,
        info=np.array(json.dumps(info, default=str, sort_keys=True)))
    return dict(npz=str(path), subcell=tag, rows=len(rows),
                fidelity=fidelity)


def evaluate(name: str, Cls, data: dict, man: dict, quantile: float = 0.999,
             mode: str = "accumulated", accumulation_threshold: float = 20.0,
             calibration: str = "historical", scores: dict | None = None,
             threshold_per_series: float | None = None,
             accumulation: str = "historical", restarts=None, step=None,
             k_calibrator: float = 0.25,
             detail_per_run: bool = False,
             meter: str | None = None, scores_dir=None, signature: str | None = None,
             subcell: str | None = None) -> dict:
    # The parameter names are passed by keyword by the worker, the CLI and the
    # positional oracle, and the worker checks the signature. metro, scores_dir,
    # signature and sottocella belong to the meter of the launch and are off by
    # default. With meter=None nothing changes; with the meter, after the
    # computation with reset, the pool is scored too and
    # scores_dir/<signature>__<subcell>.npz is written, where the subcell, if
    # not passed, is the name of the judgement parameters (_subcell_label), and
    # the result carries "meter" in addition.
    # NEW OPTION, OFF BY DEFAULT. With accumulation="historical" (the default)
    # no line below changes behaviour.
    if accumulation not in ("historical", "mixture", "infinite"):
        raise ValueError(f"unknown accumulation: {accumulation}")
    # The k of the calibrator e = k p^(k-1) is a lever of the judgement: the six
    # accumulation functions take it, with the same default 0.25, so without the
    # argument the numbers and the command line do not change. Outside (0, 1]
    # the function grows with p and is no longer a calibrator: a large p would
    # give large evidence.
    k_cal = float(k_calibrator)
    if not 0.0 < k_cal <= 1.0:
        raise ValueError(f"k_calibrator {k_calibrator} outside (0, 1]")
    rip = _restart_grid(MIXTURE_RESTARTS if restarts is None else restarts)
    pas = _infinite_step(INFINITE_STEP if step is None else step)
    if scores is None:
        scores = train_and_score(Cls, data)
    t_fit = scores["t_fit"]
    s_cal = scores["s_cal"]
    s_ev = scores["s_ev"]
    finite = s_cal[np.isfinite(s_cal)]
    threshold = float(np.quantile(finite, quantile)) if finite.size else float("inf")

    if calibration in ("peer_relative", "peer_relative_delta", "peer_relative_anchor", "peer_relative_anchor_two_sided"):
        # THE P-VALUE COMES FROM THE PEERS OF THE SAME INSTANT, not from a
        # stored distribution.
        #
        # It is the difference that matters, and the bench isolates it on
        # purpose. A calibration distribution is a snapshot: between the
        # snapshot and the test the machine changes, and the p-value moves
        # systematically. Measured: with the historical calibration ALL the
        # models, even at threshold 10^10, fire before the fault in four or
        # five runs out of five.
        #
        # The rank among the nodes present at the same instant does not have
        # this problem: the calibration bag is redrawn at every step, so
        # whatever is common to the machine at that moment cancels out. It is
        # the mechanism of L3-DUO, here given to ALL the models so that the
        # question can be decided: does a model win because of its own
        # statistic or only because it looks at the peers?
        #
        # THE "tied_delta" VARIANT EXISTS BECAUSE THE RANK SATURATES.
        #
        # The degrading node is almost always an injected probe, that is an
        # object that was not there in training. Five models out of sixteen
        # put it first among seventy-four for ONE HUNDRED PER CENT of its life,
        # before the fault and during it: p stays nailed at 1/74 and the rank
        # carries no information, because there is no higher place to climb
        # to. The detection that follows is only the accumulation of a
        # constant pedestal.
        #
        # The remedy is to rank the VARIATION instead of the level: each node
        # is compared with its own recent history, then the variations are
        # ordered among peers. This way the pedestal cancels (it is constant,
        # hence zero variation) and so does the drift of the machine (it is
        # common, hence cancelled by the rank). It is the same principle as the
        # block contrast of L3-DUO, applied to the score of any model.
        #
        # THE "tied_still" VARIANT KEEPS THE REFERENCE FIXED.
        #
        # "tied_delta" compares the score with the median of the last twelve
        # windows, and on a slow ramp this is almost blind: if the score rises
        # a little at each step, the difference with the RECENT past stays
        # always small, and the accumulated rise disappears. Measured:
        # prevseq_o15 puts the culprit first out of seventy-four in five runs
        # out of five, and with "tied_delta" it never detects it.
        #
        # "tied_still" fixes the reference to the first windows of life of
        # the node and never moves it again. This way the ramp accumulates in
        # the comparison instead of being chased, the novelty pedestal cancels
        # all the same (it is also present in the anchor), and the drift of the
        # machine cancels in the rank among peers because all the nodes have
        # their anchor in the same period. It is the online version of the
        # primary measure.
        # THE "tied_still_two_sided" VARIANT COUNTS THE DEVIATION IN ABSOLUTE VALUE.
        #
        # Identical to "tied_still" but ranks |score - anchor|: it serves the
        # scores whose SIGN under a fault depends on the training seed (the
        # NLL of the LSTM: 3 seeds out of 8 go down instead of up during the
        # ramp). On scores that are already one-sided like pure_zeta the low
        # tail is noise, not signal, and the variant gets worse: measured 3/5
        # premature runs at 40n. It is not a universal improvement.
        s_rank = s_ev
        if calibration in ("peer_relative_anchor", "peer_relative_anchor_two_sided"):
            per_series0: dict[tuple, list[int]] = defaultdict(list)
            for i, c in enumerate(data["eval"]):
                per_series0[(c.run, c.node)].append(i)
            s_rank = np.zeros_like(s_ev)
            for _k, idx in per_series0.items():
                idx = sorted(idx, key=lambda j: data["eval"][j].end)
                v = s_ev[idx]
                if len(v) < MIN_DELTA:
                    continue
                anchor = float(np.median(v[:MEM_DELTA]))
                for t in range(len(v)):
                    # Until the anchor is formed the node does not take part.
                    if t < MIN_DELTA:
                        s_rank[idx[t]] = -np.inf
                    elif calibration == "peer_relative_anchor_two_sided":
                        s_rank[idx[t]] = abs(v[t] - anchor)
                    else:
                        s_rank[idx[t]] = v[t] - anchor
        if calibration == "peer_relative_delta":
            per_series0: dict[tuple, list[int]] = defaultdict(list)
            for i, c in enumerate(data["eval"]):
                per_series0[(c.run, c.node)].append(i)
            s_rank = np.zeros_like(s_ev)
            for _k, idx in per_series0.items():
                idx = sorted(idx, key=lambda j: data["eval"][j].end)
                v = s_ev[idx]
                for t in range(len(v)):
                    base = v[max(0, t - MEM_DELTA):t]
                    s_rank[idx[t]] = v[t] - (float(np.median(base))
                                             if len(base) >= MIN_DELTA else v[t])

        per_instant: dict[tuple, list[int]] = defaultdict(list)
        for i, c in enumerate(data["eval"]):
            per_instant[(c.run, c.end)].append(i)
        p_ev = np.ones(len(s_ev), dtype=float)
        for _key, idx in per_instant.items():
            v = s_rank[idx]
            n = len(v)
            if n < 5:
                continue
            # MEAN rank over ties. Without it, a model with a constant score
            # would get different ranks only because of the order in which the
            # nodes appear in the list, and the null control would show a
            # discrimination it does not have.
            o = (-v).argsort()
            gr = np.empty(n, dtype=float)
            i0 = 0
            while i0 < n:
                i1 = i0
                while i1 + 1 < n and v[o[i1 + 1]] == v[o[i0]]:
                    i1 += 1
                gr[o[i0:i1 + 1]] = (i0 + i1) / 2.0 + 1.0
                i0 = i1 + 1
            p_ev[idx] = gr / (n + 1.0)
        # p already given: the accumulation uses it directly
        ecdf = None
    else:
        ecdf = np.sort(finite)
        p_ev = None

    # With --threshold-per-series the accumulation threshold is PER RUN: the
    # multiplier times the number of distinct nodes of the run in eval
    # (72-74), that is Ville plus Bonferroni on the number of series, fixed in
    # advance without looking at any result. It replaces --boot-threshold both in
    # the reset and in the alarm comparison and in the counts.
    nser: dict | None = None
    if threshold_per_series is not None and mode == "accumulated":
        sets: dict = defaultdict(set)
        for c in data["eval"]:
            sets[c.run].add(c.node)
        nser = {r: len(s) for r, s in sets.items()}

    if mode == "accumulated":
        # The sequence must be built PER NODE and in time order: accumulating
        # while mixing different nodes would add up evidence of different
        # objects.
        per_series: dict[tuple, list[int]] = defaultdict(list)
        for i, c in enumerate(data["eval"]):
            per_series[(c.run, c.node)].append(i)
        s_used = np.zeros_like(s_ev)
        for key, idx in per_series.items():
            idx = sorted(idx, key=lambda j: data["eval"][j].end)
            thr = (accumulation_threshold if nser is None
                   else threshold_per_series * nser[key[0]])
            # k=k_cal in all six calls
            if accumulation == "mixture":
                if p_ev is not None:
                    s_used[idx] = accumulate_mixture_p(p_ev[idx], k=k_cal,
                                                      threshold=thr,
                                                      restarts=rip)
                else:
                    s_used[idx] = accumulate_mixture(s_ev[idx], ecdf, k=k_cal,
                                                    threshold=thr, restarts=rip)
            elif accumulation == "infinite":
                if p_ev is not None:
                    s_used[idx] = accumulate_infinite_p(p_ev[idx], k=k_cal,
                                                       threshold=thr, step=pas)
                else:
                    s_used[idx] = accumulate_infinite(s_ev[idx], ecdf, k=k_cal,
                                                     threshold=thr, step=pas)
            elif p_ev is not None:
                s_used[idx] = accumulate_p(p_ev[idx], k=k_cal, threshold=thr)
            else:
                s_used[idx] = accumulate(s_ev[idx], ecdf, k=k_cal, threshold=thr)
        if nser is None:
            threshold = float(accumulation_threshold)
        else:
            # the median of the per-run thresholds is reported, descriptive only
            threshold = float(np.median([threshold_per_series * n
                                         for n in nser.values()]))
    else:
        s_used = s_ev

    # THE PRIMARY MEASURE OF THE BENCH, AND WHY NONE OF THE OTHERS WILL DO.
    #
    # "the right node above threshold inside the segment" is satisfied in three
    # ways, and two of them are not detection:
    #
    #   1. the node is really degrading;
    #   2. the node is an injected probe never seen in training, and the model
    #      finds it strange for its whole life. Measured: five models out of
    #      sixteen put it first among seventy-four in 100% of the windows,
    #      before the fault and during it;
    #   3. it is the last window of the segment, where the process is shut
    #      down and the metrics go to zero. See is_dead(): 16 positive windows
    #      out of 173.
    #
    # The measure that is fooled by none of the three is a DOUBLE COMPARISON.
    # The run is cut at the start of the fault and for EVERY node we ask how
    # much its score rose after the cut, as AUC after-versus-before. Then we
    # look at which position the culprit ends up in.
    #
    #   same node on both sides of the cut  ->  the novelty cancels
    #   same cut for all the nodes          ->  the drift of the machine
    #                                           cancels, because it hits all
    #   deaths excluded upstream            ->  no detections from shutdown
    #
    # A blind model gives AUC 0.5 and median position: the null control
    # measures 0.500 and percentile 0.507, which is the check that the measure
    # works.
    auc_per_run: list[float] = []
    perc_per_run: list[float] = []
    # the same three measures kept per run, for the per-run detail
    # (detail_per_run) needed by the per-boot mean
    auc_of_run: dict[str, tuple[float, float, bool]] = {}
    first = 0
    n_creep_auc = 0
    for run in sorted({c.run for c in data["eval"] if c.y}):
        info = man.get(run, {}) or {}
        culprit = (info.get("target") or "").lstrip("/")
        if not culprit or family(info.get("anomaly_type", "?")) != "creep":
            continue
        idx = [i for i, c in enumerate(data["eval"])
               if c.run == run and not is_dead(c.x)]
        pos = [i for i in idx if data["eval"][i].y]
        if not pos:
            continue
        t0 = min(data["eval"][i].end for i in pos)
        tf = max(data["eval"][i].end for i in pos)
        per_node: dict[str, list[int]] = defaultdict(list)
        for i in idx:
            per_node[data["eval"][i].node].append(i)
        val: dict[str, float] = {}
        for node, ii in per_node.items():
            after = [s_ev[i] for i in ii if t0 <= data["eval"][i].end <= tf]
            before = [s_ev[i] for i in ii if data["eval"][i].end < t0]
            if len(after) >= 3 and len(before) >= 3:
                val[node] = auc(np.asarray(after), np.asarray(before))
        key = next((k for k in val if k.endswith(culprit)), None)
        if key is None:
            continue
        n_creep_auc += 1
        v = val[key]
        all_values = np.fromiter(val.values(), dtype=float)
        auc_per_run.append(v)
        rank = int((all_values > v).sum()) + 1 + int((all_values == v).sum() - 1) // 2
        perc_per_run.append(rank / len(all_values))
        first += int(rank <= 5)
        auc_of_run[run] = (v, rank / len(all_values), rank <= 5)

    per_run: dict[str, dict] = defaultdict(lambda: {"pos": [], "neg": [], "type": "?"})
    for c, s in zip(data["eval"], s_used):
        if is_dead(c.x):
            continue          # no deaths: see is_dead()
        d = per_run[c.run]
        d["type"] = man.get(c.run, {}).get("anomaly_type", "?")
        (d["pos"] if c.y else d["neg"]).append((c.end, float(s), c.node))

    n_creep = det = 0
    latencies: list[float] = []
    fa: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    pre = [0, 0]
    # With detail_per_run every run and every judged baseline carries its own
    # counts, the same that are summed below into the aggregate fields. The
    # aggregate result mixes the boots with the weight of their runs, and the
    # declared statistic is the fold mean (protocol.PRIMARY_AGGREGATION):
    # without these fields it cannot be derived.
    run_rows: list[dict] = []
    for run, d in per_run.items():
        sg = threshold if nser is None else threshold_per_series * nser[run]
        f = family(d["type"])
        false_alarms = sum(1 for _, s, _ in d["neg"] if s > sg)
        fa[f][0] += false_alarms
        fa[f][1] += len(d["neg"])
        row = None
        if detail_per_run:
            a_run = auc_of_run.get(run)
            # detected, latency and alarms before stay None outside the creep:
            # the aggregate only counts them there, and a number here would
            # suggest a measure the bench does not make
            row = dict(run=run, type=d["type"], family=f,
                       negative_check=run not in man, threshold=float(sg),
                       windows_pos=len(d["pos"]), windows_neg=len(d["neg"]),
                       false_alarms=int(false_alarms), detected=None, latency_s=None,
                       alarms_before=None,
                       auc_culprit=None if a_run is None else float(a_run[0]),
                       culprit_percentile=(None if a_run is None
                                             else float(a_run[1])),
                       culprit_in_first5=(None if a_run is None
                                             else bool(a_run[2])))
            run_rows.append(row)
        if not d["pos"]:
            continue
        start = min(w for w, _, _ in d["pos"])
        hit = [w for w, s, _ in d["pos"] if s > sg]
        if f == "creep":
            n_creep += 1
            pre[1] += 1
            before = any(s > sg and w < start for w, s, _ in d["neg"])
            pre[0] += int(before)
            lat = None
            if hit:
                det += 1
                lat = (min(hit) - start) * 10.0
                latencies.append(lat)
            if row is not None:
                row.update(detected=bool(hit), latency_s=lat,
                           alarms_before=bool(before))

    r = dict(
        model=name, threshold=round(threshold, 4), t_fit_s=round(t_fit, 1),
        detected_creep=f"{det}/{max(n_creep, 1)}",
        auc_culprit=round(float(np.median(auc_per_run)), 3) if auc_per_run else None,
        culprit_percentile=round(float(np.median(perc_per_run)), 3) if perc_per_run else None,
        auc_min=round(float(np.min(auc_per_run)), 3) if auc_per_run else None,
        culprit_in_first5=f"{first}/{max(n_creep_auc, 1)}",
        median_latency_s=float(np.median(latencies)) if latencies else None,
        fa_creep=round(fa["creep"][0] / max(fa["creep"][1], 1), 4),
        fa_correlation=round(fa["correlation"][0] / max(fa["correlation"][1], 1), 4),
        fa_old=round(fa["old"][0] / max(fa["old"][1], 1), 4),
        run_with_alarms_before=f"{pre[0]}/{max(pre[1], 1)}",
        score_dispersion=round(float(np.std(finite)) if finite.size else 0.0, 4),
    )
    # the column appears only when the option is on: without new options the CSV
    # does not change, column by column
    if threshold_per_series is not None:
        r["threshold_per_series"] = threshold_per_series
    # these too appear ONLY with the option on: with --accumulation historical the
    # CSV does not change, column by column, and with --accumulation mixture it is
    # the CSV of the mixture
    #
    # With mode="instantaneous" the accumulation stage is NOT run at all, so declaring
    # the accumulation procedure in the CSV would be a false label on a row that
    # never saw that procedure: measured, `--mode istantaneo --accumulation
    # infinite` gives numbers identical to `--mode istantaneo` and a CSV that says
    # accumulation=infinite. The command line refuses the combination; here the API
    # path, which the command line does not cover, is protected too.
    if mode != "accumulated":
        accumulation = "historical"
    if accumulation == "mixture":
        r["accumulation"] = accumulation
        r["K_mixture"] = len(rip)
        r["restarts"] = ",".join(str(x) for x in rip)
    elif accumulation == "infinite":
        r["accumulation"] = accumulation
        r["infinite_accumulation_stride"] = pas
        r["weights"] = "telescopici w_j=1/((j+1)(j+2))"
    if detail_per_run:
        # A run or baseline that is in the judgement but has only dead windows
        # (see is_dead()) also gets its row, with zero windows: it was judged,
        # and a missing row cannot be told apart from a run that never passed.
        # The field exists only with the option on, so the CSV of the command
        # line does not change.
        for run in sorted({c.run for c in data["eval"]} - set(per_run)):
            fault_type = man.get(run, {}).get("anomaly_type", "?")
            run_rows.append(dict(
                run=run, type=fault_type, family=family(fault_type),
                negative_check=run not in man, threshold=None,
                windows_pos=0, windows_neg=0, false_alarms=0, detected=None,
                latency_s=None, alarms_before=None, auc_culprit=None,
                culprit_percentile=None, culprit_in_first5=None))
        r["per_run"] = sorted(run_rows, key=lambda x: x["run"])
    if meter is not None:
        # The npz of the meter, after all of the computation with reset
        r["meter"] = _meter_scores(
            name=name, Cls=Cls, data=data, man=man, scores=scores,
            meter=meter, scores_dir=scores_dir, signature=signature,
            subcell=subcell, mode=mode, calibration=calibration,
            accumulation=accumulation, k_cal=k_cal, rip=rip, pas=pas,
            accumulation_threshold=float(accumulation_threshold), threshold_per_series=threshold_per_series,
            nser=nser, ecdf=ecdf, s_ev=s_ev,
            s_used=s_used if mode == "accumulated" else None)
    return r


def curve(name: str, Cls, data: dict, man: dict, quantile: float,
          thresholds: list[float], calibration: str = "historical") -> dict:
    """The fair comparison: every model at ITS OWN operating point.

    Comparing two detectors at the same threshold makes no sense, because
    their scores live on different scales. The comparison that means something
    is: at equal OPERABILITY, that is at the lowest threshold that produces no
    alarms before the fault, how many faults does it catch and how late?

    It is the same criterion by which it was shown that L1 has no useful
    operating point on the creep: at a low threshold it always fires, at a
    high threshold it never sees the ramp, and in between there is nothing.
    """
    scores = train_and_score(Cls, data)
    best = None
    for s_boot in thresholds:
        r = evaluate(name, Cls, data, man, quantile, "accumulated", s_boot, calibration, scores)
        pre = int(r["run_with_alarms_before"].split("/")[0])
        det = int(r["detected_creep"].split("/")[0])  # noqa: F841
        if pre == 0:
            best = {**r, "accumulation_threshold": s_boot}
            break
    if best is None:
        r = evaluate(name, Cls, data, man, quantile, "accumulated", thresholds[-1], calibration, scores)
        best = {**r, "accumulation_threshold": thresholds[-1], "note": "never zero alarms before"}
    return best
