"""Five metrics for slow drift (the Slow Drift degradation class).

WHY DETECTION DELAY IS NOT ENOUGH
On a ramp the detection delay is not defined. ``detection_latency`` and ``lead_time`` look for the first positive inside the ground-truth segment and, if there is none, return ``None``: on slow drift that ``None`` is the NORMAL case, not the exception. Measured on the three blocks of the TIAGo that have a ``cpu_creep`` (168, 170, 175): the ramp rises by 0.933-0.974 percentage points per minute, the clean data are flat, and the L1 band is NEVER crossed because it would need 27 points of drift while the catalogue draws at most 25. The fault is there, it can be measured, and "when did it catch it" does not exist. A module that returns ``None`` there erases the result.

Here the five metrics answer five different questions, and none of them asks at which window a threshold fired:

1. ``slope_with_null``  is the drift there? Theil-Sen for the slope,
   Mann-Kendall for its null, and the same pair on the clean data as an
   empirical null next to the theoretical one.
2. ``monotone_rise_onset``  how early can one see that it rises? First prefix
   of the ramp that on its own is already significantly monotone increasing.
3. ``ramp_coverage``  how much of the ramp is covered by the alarms, with the
   same coverage on the clean data alongside, because a detector that always
   fires covers 100 per cent and has seen nothing.
4. ``slope_ratio``  how many times the slope in the ramp beats the one in the
   clean data.
5. ``censored_lead_time``  lead time over the reference when the reference
   never fires: a lower bound declared censored, not a NaN.

SIGN CONVENTION
Positive slopes = the value rises. Positive lead time = the challenger flagged BEFORE the reference, as in ``ros2_anomaly.evaluation.lead_time``.

WHAT THIS MODULE DOES NOT DO
It decides nothing. It does not choose operating thresholds, does not declare one detector better than another, and does not turn a slope into an alarm. It measures.

METRIC 5 HAS NO CHECK ON CLEAN DATA, AND MUST BE REPORTED WITH ITS COMPANION
Metric 3 has ``net_coverage``, which subtracts what the detector also catches on the clean windows. Metric 5 has nothing of the kind and, on its own, REWARDS THE ALWAYS-ON DETECTOR. MEASURED on 100 windows of 10 s with a reference that never fires: a detector that really sees, at window 40, gets a lower bound of 600 s; one on in every window gets 1000, i.e. the maximum possible; a random one at p = 0.5 gets 980. On 300 windows the random one reaches 3000 s out of 3000 observed. Until the module gains a net lead time, ``censored_lead_time`` and ``aggregate_lead_times`` must be read ONLY next to the ``clean_coverage`` of metric 3 of the same detector: a high lower bound with a high coverage on clean data is not a lead, it is a perpetual alarm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Optional, Sequence

import numpy as np
from scipy import stats

# --------------------------------------------------------------------------
# Declared constants. All fixed, with the measurement next to them.
# --------------------------------------------------------------------------

# Level of the monotonicity test. It is the reference value of the literature
# on trend tests and the same already used elsewhere in the project, so
# changing it here would make the numbers not comparable with the old ones.
DEFAULT_ALPHA = 0.05

# Minimum number of points of a prefix before trying the monotonicity test. The
# prefix scan ALWAYS uses the normal approximation, never the exact
# distribution, because recomputing the exact one at every prefix would cost too
# much. The number must therefore be justified with that. MEASURED on a strictly
# increasing series: normal p 0.2963 with 3 points, 0.0894 with 4 and 0.0275
# with 5, against an exact p of 0.3333, 0.0833 and 0.0167. Below 5 points
# rejection at 0.05 is impossible either way, so the earlier steps are wasted
# work. It is not a noise filter: that is done by the correction for the
# prefixes tried.
N_MIN_RISE = 5

# Beyond this length the Mann-Kendall p-value switches to the normal
# approximation. MEASURED on 200 random series for each n:
# the largest gap between exact p and normal p is 1.0e-2 at n=10, 3.3e-3 at
# n=30 and 2.5e-3 at n=40, while the exact computation costs 0.27 ms at n=40
# and grows.
N_EXACT_MAX = 40

# Default correction for the prefix scan of ``monotone_rise_onset``. MEASURED on
# 136 real clean series (``cpu_pct_mean`` of all the nodes in the clean prefix
# of two creep recordings, median length 148 windows): without correction the
# scan fires on 21 clean series out of 136, i.e. 15.4 per cent; with Bonferroni
# on the number of prefixes tried it fires on 3 out of 136, i.e. 2.2 per cent.
# The scan is a repeated test and without correction its false-alarm rate is not
# alpha.
DEFAULT_CORRECTION: Literal["bonferroni", "none"] = "bonferroni"

__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_CORRECTION",
    "N_EXACT_MAX",
    "N_MIN_RISE",
    "AggregatedLeadTimes",
    "CensoredLeadTime",
    "RampCoverage",
    "MannKendall",
    "CreepMetrics",
    "Slope",
    "SlopeWithNull",
    "SlopeRatio",
    "RiseOnsetResult",
    "aggregate_lead_times",
    "censored_lead_time",
    "ramp_coverage",
    "monotone_rise_onset",
    "mann_kendall",
    "creep_metrics",
    "slope",
    "slope_with_null",
    "slope_ratio",
]


# --------------------------------------------------------------------------
# Series preparation
# --------------------------------------------------------------------------

def _finite_series(values: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Finite values and their ORIGINAL indices.

    Holes are removed instead of filled, but the starting index stays the real one: on a ramp a missing sample shifts time, and renumbering from zero would distort the slope per minute.
    """
    v = np.asarray(values, dtype=float)
    # The check is BEFORE ravel: after ravel the shape is always one-dimensional
    # and the check would never fire, so a windows x columns matrix passed by
    # mistake would be silently flattened. MEASURED with the check after ravel:
    # slope([[1,2],[3,4]], 10) returns +6.0 pp/min mixing two columns.
    if v.ndim > 1:
        raise ValueError(f"expected a one-dimensional sequence, got {v.shape}")
    v = np.atleast_1d(v)
    good = np.isfinite(v)
    return np.flatnonzero(good).astype(float), v[good]


def _binary(x: Sequence[int] | np.ndarray) -> np.ndarray:
    # The comparison is done on the ORIGINAL values, not on astype(int): with
    # the conversion before the check, 0.9 becomes 0 and 1.999 becomes 1, so
    # whoever passes probabilities instead of decisions gets a wrong coverage
    # instead of an error.
    arr = np.asarray(x)
    if not np.all(np.isin(arr, [0, 1])):
        raise ValueError("expected only 0/1 values")
    return arr.astype(int).ravel()


def _check_step(step_s: float) -> float:
    if not np.isfinite(step_s) or step_s <= 0:
        raise ValueError(f"step_s must be > 0 and finite, got {step_s}")
    return float(step_s)


# --------------------------------------------------------------------------
# Mann-Kendall
# --------------------------------------------------------------------------

def _tie_term(t: int) -> float:
    """Contribution of a group of t equal values to the variance of S."""
    return float(t) * (t - 1.0) * (2.0 * t + 5.0)


def _s_and_ties(v: np.ndarray) -> tuple[float, float]:
    n = len(v)
    diff = v[None, :] - v[:, None]
    s = float(np.sign(diff)[np.triu_indices(n, 1)].sum())
    _, counts = np.unique(v, return_counts=True)
    return s, float(np.sum([_tie_term(int(c)) for c in counts]))


def _p_normal(s: float, n: int, tie_sum: float) -> tuple[float, float]:
    """Z with continuity correction and two-sided p. (0, 1) if the variance is zero."""
    var = (n * (n - 1.0) * (2.0 * n + 5.0) - tie_sum) / 18.0
    if var <= 0.0:
        return 0.0, 1.0
    z = (s - np.sign(s)) / np.sqrt(var)
    return float(z), float(2.0 * stats.norm.sf(abs(z)))


@dataclass(frozen=True)
class MannKendall:
    """Monotonicity test. ``direction`` is +1 rising, -1 falling, 0 undecided."""

    s: float
    z: float
    p: float
    tau: float
    n: int
    direction: int
    method: Literal["exact", "normal", "degenerate"]


def mann_kendall(values: Sequence[float] | np.ndarray) -> MannKendall:
    """Mann-Kendall test on the monotonicity of a series over time.

    Below ``N_EXACT_MAX`` points and without ties it uses Kendall's exact distribution; above it switches to the normal approximation with continuity correction and tie correction.
    """
    _, v = _finite_series(values)
    n = len(v)
    if n < 3:
        return MannKendall(0.0, 0.0, 1.0, 0.0, n, 0, "degenerate")

    s, tie_sum = _s_and_ties(v)
    z, p = _p_normal(s, n, tie_sum)
    method: Literal["exact", "normal", "degenerate"] = "normal"
    if n <= N_EXACT_MAX and tie_sum == 0.0:
        outcome = stats.kendalltau(np.arange(n), v, method="exact")
        p = float(outcome.pvalue)
        method = "exact"

    tau = float(stats.kendalltau(np.arange(n), v).statistic)
    if not np.isfinite(tau):
        tau = 0.0
    return MannKendall(s, z, p, tau, n, int(np.sign(s)), method)


def _mann_kendall_scan(v: np.ndarray, n_min: int):
    """Yield ``(j, s, p)`` for every prefix ``v[:j+1]`` at least ``n_min`` long.

    S and the tie term are updated point by point. Recomputing them from scratch at every step would cost O(n^3) in total, and on the real ramps, which are 721 windows long, it is not an academic difference.
    """
    counts: dict[float, int] = {}
    s = 0.0
    tie_sum = 0.0
    for j in range(len(v)):
        val = float(v[j])
        if j > 0:
            s += float(np.sign(val - v[:j]).sum())
        c = counts.get(val, 0)
        tie_sum += _tie_term(c + 1) - _tie_term(c)
        counts[val] = c + 1
        m = j + 1
        if m >= n_min:
            yield j, s, _p_normal(s, m, tie_sum)[1]


# --------------------------------------------------------------------------
# Slope
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Slope:
    """Theil-Sen slope per minute, with its interval and its test."""

    per_minute: float
    intercept: float
    ci_low_per_minute: float
    ci_high_per_minute: float
    ci_half_width_per_minute: float
    mk: MannKendall
    n: int
    significant: bool


def slope(
    values: Sequence[float] | np.ndarray,
    step_s: float,
    alpha: float = DEFAULT_ALPHA,
) -> Slope:
    """Theil-Sen plus Mann-Kendall on a series sampled at a fixed step.

    Theil-Sen instead of least squares because the columns of this dataset have heavy tails: a single spike of ``cpu_pct_mean`` moves a least-squares line and does not move a median of slopes.
    """
    step_s = _check_step(step_s)
    idx, v = _finite_series(values)
    n = len(v)
    mk = mann_kendall(v)
    if n < 2 or np.ptp(idx) == 0:
        return Slope(0.0, float(v[0]) if n else 0.0, 0.0, 0.0, 0.0, mk, n, False)

    minutes = idx * (step_s / 60.0)
    r = stats.theilslopes(v, minutes)
    low, high = float(r.low_slope), float(r.high_slope)
    half = float(abs(high - low) / 2.0) if np.isfinite(high - low) else float("nan")
    return Slope(
        per_minute=float(r.slope),
        intercept=float(r.intercept),
        ci_low_per_minute=low,
        ci_high_per_minute=high,
        ci_half_width_per_minute=half,
        mk=mk,
        n=n,
        significant=bool(mk.p <= alpha and mk.direction != 0),
    )


# --------------------------------------------------------------------------
# Metric 1: is the drift there?
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SlopeWithNull:
    """Slope in the ramp next to its null.

    Two nulls, not one. The THEORETICAL one is the Mann-Kendall p-value, which assumes independent samples. The EMPIRICAL one is the same measurement made on the clean windows of the same recording, which does not assume independence: if the clean data drift too, the drift of the ramp is not the fault.
    """

    ramp: Slope
    clean: Optional[Slope]
    drift_in_ramp: bool
    drift_in_clean_too: Optional[bool]
    alpha: float


def slope_with_null(
    ramp_values: Sequence[float] | np.ndarray,
    step_s: float,
    clean_values: Sequence[float] | np.ndarray | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> SlopeWithNull:
    """METRIC 1. Is the drift there? Theil-Sen slope with its null."""
    s_ramp = slope(ramp_values, step_s, alpha)
    s_clean = None if clean_values is None else slope(clean_values, step_s, alpha)
    return SlopeWithNull(
        ramp=s_ramp,
        clean=s_clean,
        drift_in_ramp=s_ramp.significant,
        drift_in_clean_too=None if s_clean is None else s_clean.significant,
        alpha=float(alpha),
    )


# --------------------------------------------------------------------------
# Metric 2: how early one can see that it rises
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class RiseOnsetResult:
    """First instant at which the monotone rise can already be declared.

    ``index`` is the index IN THE RAMP, not in the recording. ``None`` means the ramp never turned out monotone increasing: it is an outcome, and ``never_rose`` says so explicitly.

    ``null_fired`` is the check: the very same scan run on the clean windows. If it fires there too, the number of the ramp is not valid.
    """

    index: Optional[int]
    seconds_from_start: Optional[float]
    ramp_fraction_consumed: Optional[float]
    never_rose: bool
    n_ramp: int
    n_prefixes_tried: int
    nominal_alpha: float
    effective_alpha: float
    correction: str
    null_fired: Optional[bool]
    null_index: Optional[int]


def _first_monotone_prefix(
    v: np.ndarray, n_min: int, alpha_eff: float
) -> tuple[Optional[int], int]:
    """First index whose prefix rises monotonically, and how many it tried."""
    tried = 0
    for j, s, p in _mann_kendall_scan(v, n_min):
        tried += 1
        if s > 0 and p <= alpha_eff:
            return j, tried
    return None, tried


def monotone_rise_onset(
    ramp_values: Sequence[float] | np.ndarray,
    step_s: float,
    clean_values: Sequence[float] | np.ndarray | None = None,
    alpha: float = DEFAULT_ALPHA,
    n_min: int = N_MIN_RISE,
    correction: Literal["bonferroni", "none"] = DEFAULT_CORRECTION,
) -> RiseOnsetResult:
    """METRIC 2. How early the score starts rising monotonically.

    We walk forward inside the ramp and stop at the FIRST prefix that on its own is already significantly monotone increasing. It is not the latency of a threshold: there is no threshold on the value, only on the order.

    The scan tries many prefixes, so it is a repeated test. With ``correction="bonferroni"`` alpha is divided by the number of prefixes that can be tried. MEASURED on 136 real clean series: 21 false alarms out of 136 without correction against 3 out of 136 with Bonferroni.

    The direction is given by the sign of S, not by the Theil-Sen slope, because recomputing Theil-Sen at every prefix would cost O(n^3) and the sign would be the same. VERIFIED on 4000 random series, half of them with dense ties: zero cases of opposite signs between S and the Theil-Sen slope when neither is exactly zero.

    THREE THINGS TO KNOW BEFORE PUTTING THIS NUMBER IN A TABLE, all verified.

    1. With Bonferroni the declared index DEPENDS ON THE TOTAL LENGTH of the ramp, which at prefix j would not be known yet. It is a retrospective measure, not an online latency. MEASURED on a synthetic ramp whose first 120 points are bit-for-bit identical: the onset comes out at window 16 if the ramp is 120 long and at 29 if it is 721 long. Two ramps of different length are NOT compared: on the two real recordings of experiments/dataset_creep the effective thresholds are 6.97e-05 (721 windows) and 2.11e-04 (241 windows), a factor of 3.03.
    2. The null check runs on the clean data, which are SHORTER than the ramp (177 against 721, 117 against 241), so it is not matched in length: a null that does not fire on 177 points does not say what it would do on 721.
    3. The test level holds under independence. MEASURED on 2000 series per length: on white noise the scan with Bonferroni errs 0.15-0.40 per cent of the time, but on an AR(1) with phi 0.9 it errs 70.6 per cent at 177 points and 86.0 per cent at 721. The 136 real clean series on which DEFAULT_CORRECTION is calibrated have lag-1 autocorrelation with median -0.372, i.e. they are the easy case: the 2.2 per cent measured there does not carry over to a column that drifts for benign reasons.
    """
    step_s = _check_step(step_s)
    if correction not in ("bonferroni", "none"):
        raise ValueError(f"unknown correction: {correction}")
    idx, v = _finite_series(ramp_values)
    n = len(v)

    n_testable = max(0, n - n_min + 1)
    if correction == "bonferroni" and n_testable > 0:
        alpha_eff = float(alpha) / n_testable
    else:
        alpha_eff = float(alpha)

    j, tried = _first_monotone_prefix(v, n_min, alpha_eff)

    null_fired: Optional[bool] = None
    null_index: Optional[int] = None
    if clean_values is not None:
        idx_c, vc = _finite_series(clean_values)
        n_testable_clean = max(0, len(vc) - n_min + 1)
        # Same correction rule, but on the number of prefixes of the CLEAN
        # data: the check must be the same procedure, not the same threshold.
        if correction == "bonferroni" and n_testable_clean > 0:
            alpha_null = float(alpha) / n_testable_clean
        else:
            alpha_null = float(alpha)
        jn, _ = _first_monotone_prefix(vc, n_min, alpha_null)
        null_fired = jn is not None
        null_index = None if jn is None else int(idx_c[jn])

    if j is None:
        return RiseOnsetResult(
            index=None,
            seconds_from_start=None,
            ramp_fraction_consumed=None,
            never_rose=True,
            n_ramp=n,
            n_prefixes_tried=tried,
            nominal_alpha=float(alpha),
            effective_alpha=alpha_eff,
            correction=correction,
            null_fired=null_fired,
            null_index=null_index,
        )

    true_index = int(idx[j])
    return RiseOnsetResult(
        index=true_index,
        seconds_from_start=float(true_index) * step_s,
        # How much ramp has been consumed: the prefix includes window j.
        ramp_fraction_consumed=float(j + 1) / float(n),
        never_rose=False,
        n_ramp=n,
        n_prefixes_tried=tried,
        nominal_alpha=float(alpha),
        effective_alpha=alpha_eff,
        correction=correction,
        null_fired=null_fired,
        null_index=null_index,
    )


# --------------------------------------------------------------------------
# Metric 3: how much ramp is covered
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class RampCoverage:
    """How much ramp is covered by the alarms.

    ``coverage`` alone orders nothing: a detector that always fires brings it to 1.0. The number that matters is ``net_coverage``, i.e. the coverage minus the one obtained on the clean windows by the same detector. It stays ``None`` until the clean data are passed.
    """

    n_ramp: int
    n_covered: int
    coverage: float
    first_covered_index: Optional[int]
    coverage_after_first: Optional[float]
    longest_run: int
    longest_run_coverage: float
    n_clean: Optional[int]
    clean_coverage: Optional[float]
    net_coverage: Optional[float]


def _longest_run(y: np.ndarray) -> int:
    best = current = 0
    for v in y:
        current = current + 1 if v == 1 else 0
        best = max(best, current)
    return best


def ramp_coverage(
    y_pred_ramp: Sequence[int] | np.ndarray,
    y_pred_clean: Sequence[int] | np.ndarray | None = None,
) -> RampCoverage:
    """METRIC 3. How much of the ramp segment is covered.

    Three readings of the same thing, because on a ramp they give different numbers: the total coverage, the coverage from the first alarm onwards (a detector that starts late but then holds is not the same as one that blinks at random), and the longest contiguous run (an isolated window is not coverage).
    """
    y = _binary(y_pred_ramp)
    n = len(y)
    if n == 0:
        raise ValueError("the ramp is empty")
    n_cov = int(y.sum())
    firsts = np.flatnonzero(y == 1)
    first = int(firsts[0]) if firsts.size else None
    after = None if first is None else float(y[first:].mean())
    run = _longest_run(y)

    n_cl = cov_cl = net = None
    if y_pred_clean is not None:
        yc = _binary(y_pred_clean)
        n_cl = int(len(yc))
        cov_cl = float(yc.mean()) if n_cl else None
        net = None if cov_cl is None else float(n_cov / n - cov_cl)

    return RampCoverage(
        n_ramp=n,
        n_covered=n_cov,
        coverage=float(n_cov / n),
        first_covered_index=first,
        coverage_after_first=after,
        longest_run=run,
        longest_run_coverage=float(run / n),
        n_clean=n_cl,
        clean_coverage=cov_cl,
        net_coverage=net,
    )


# --------------------------------------------------------------------------
# Metric 4: how many times the ramp beats the clean data
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SlopeRatio:
    """Ratio between the slope in the ramp and the one in the clean data.

    ``ratio`` is the requested ratio, with sign. It is UNSTABLE when the clean data are flat, because it divides by noise: on the three blocks of the TIAGo the measured clean slopes are +0.002, -0.002 and +0.012 pp/min, so the same phenomenon would give +486, -481 and +81. The sign flips by chance.

    ``conservative_ratio`` divides instead by the larger of the absolute value of the clean slope and the half-width of its Theil-Sen interval. It never divides by noise, the sign is that of the ramp, and the value is an underestimate: it is the number to put in a table.
    """

    ramp_slope_per_minute: float
    clean_slope_per_minute: float
    ratio: Optional[float]
    conservative_ratio: Optional[float]
    conservative_denominator: float
    clean_flat: bool
    reason: str


def slope_ratio(
    ramp_values: Sequence[float] | np.ndarray,
    clean_values: Sequence[float] | np.ndarray,
    step_s: float,
    alpha: float = DEFAULT_ALPHA,
) -> SlopeRatio:
    """METRIC 4. Ratio between the slope in the ramp and the one in the clean data."""
    s_r = slope(ramp_values, step_s, alpha)
    s_c = slope(clean_values, step_s, alpha)

    half = s_c.ci_half_width_per_minute
    half = 0.0 if not np.isfinite(half) else float(half)
    denom = max(abs(s_c.per_minute), half)

    if s_c.per_minute == 0.0:
        ratio = None
    else:
        ratio = float(s_r.per_minute / s_c.per_minute)

    if denom > 0.0:
        conservative = float(s_r.per_minute / denom)
        reason = (
            "denominator = |clean slope|"
            if abs(s_c.per_minute) >= half
            else "denominator = CI half-width of the clean data, the clean slope is below the noise"
        )
    elif s_c.n < 2:
        # Clean data with fewer than two finite samples are not flat, they are
        # absent: the reason "constant clean data" would be false, and confusing
        # the two sends an empty column to the table instead of a missing value.
        conservative = None
        reason = f"clean data with {s_c.n} finite samples: slope cannot be estimated, not 'flat'"
    else:
        conservative = None
        reason = "constant clean data: no scale to divide by, ratio undefined"

    return SlopeRatio(
        ramp_slope_per_minute=float(s_r.per_minute),
        clean_slope_per_minute=float(s_c.per_minute),
        ratio=ratio,
        conservative_ratio=conservative,
        conservative_denominator=float(denom),
        clean_flat=not s_c.significant,
        reason=reason,
    )


# --------------------------------------------------------------------------
# Metric 5: censored lead time
# --------------------------------------------------------------------------

LEAD_TIME_OUTCOMES = (
    "observed",
    "right_censored",
    "left_censored",
    "neither",
)


@dataclass(frozen=True)
class CensoredLeadTime:
    """Lead time of the challenger over the reference, with the censoring declared.

    Four outcomes, all of them results, none a NaN:

    - ``observed``: both fire, ``lead_time_s`` is the number.
    - ``right_censored``: only the challenger fires. The true lead time is AT LEAST ``lower_bound_s``, because the reference would fire at the earliest just outside the observed window. It is the case of the slow drift on the TIAGo, where L1 never leaves the band.
    - ``left_censored``: only the reference fires. The true lead time is AT MOST ``upper_bound_s``, which is negative.
    - ``neither``: no number, and none is invented.
    """

    outcome: str
    lead_time_s: Optional[float]
    lower_bound_s: Optional[float]
    upper_bound_s: Optional[float]
    challenger_instant_s: Optional[float]
    reference_instant_s: Optional[float]
    observed_duration_s: float
    n_observed_windows: int


def _first_positive(y: np.ndarray, start: int, end: int) -> Optional[int]:
    inside = np.flatnonzero(y[start:end] == 1)
    return int(start + inside[0]) if inside.size else None


def censored_lead_time(
    y_pred_challenger: Sequence[int] | np.ndarray,
    y_pred_reference: Sequence[int] | np.ndarray,
    step_s: float,
    start: int = 0,
    end: Optional[int] = None,
) -> CensoredLeadTime:
    """METRIC 5. Lead time over the reference, with a censored lower bound.

    The first positives are searched INSIDE ``[start, end)``, as in ``detection_latency`` and ``lead_time``: an alarm that precedes the ramp is a false positive, not a lead.

    Why the lower bound is ``(end - challenger_instant)``: the reference, on the data we have, did not fire until ``end``. At the earliest it would fire at ``end``, so the lead time is at least that difference. It is right censoring in the proper sense, and a median computed by substituting these bounds is an UNDERESTIMATE of the true median.

    WARNING, the lower bound rewards whoever always fires: it is maximal for a detector on at window ``start``, whether because it saw the fault or because it is on everywhere. In here there is no way to tell them apart. It is read next to ``ramp_coverage(..., y_pred_clean)`` of the same detector: the number to look at is the pair.
    """
    step_s = _check_step(step_s)
    y_ch = _binary(y_pred_challenger)
    y_ref = _binary(y_pred_reference)
    if y_ch.shape != y_ref.shape:
        raise ValueError(f"different lengths: challenger {y_ch.shape}, reference {y_ref.shape}")
    n = len(y_ch)
    end = n if end is None else int(end)
    start = int(start)
    if not (0 <= start < end <= n):
        raise ValueError(f"invalid interval: start={start}, end={end}, n={n}")

    i_ch = _first_positive(y_ch, start, end)
    i_ref = _first_positive(y_ref, start, end)
    duration = float(end - start) * step_s
    t_ch = None if i_ch is None else float(i_ch - start) * step_s
    t_ref = None if i_ref is None else float(i_ref - start) * step_s

    common = dict(
        challenger_instant_s=t_ch,
        reference_instant_s=t_ref,
        observed_duration_s=duration,
        n_observed_windows=int(end - start),
    )
    if i_ch is not None and i_ref is not None:
        return CensoredLeadTime(
            "observed", float(i_ref - i_ch) * step_s, None, None, **common
        )
    if i_ch is not None:
        return CensoredLeadTime(
            "right_censored", None, float(end - i_ch) * step_s, None, **common
        )
    if i_ref is not None:
        return CensoredLeadTime(
            "left_censored", None, None, float(i_ref - end) * step_s, **common
        )
    return CensoredLeadTime("neither", None, None, None, **common)


@dataclass(frozen=True)
class AggregatedLeadTimes:
    """Summary of several censored lead times.

    ``conservative_median_s`` exists only when all the censoring is on the right. In that case replacing each censored value with its lower bound produces a median that is less than or equal to the true one, so reporting it is legitimate. With a single left censoring, or with a ``neither``, the substitution no longer has a guaranteed direction and the field stays ``None``.
    """

    n: int
    n_observed: int
    n_right_censored: int
    n_left_censored: int
    n_neither: int
    observed_median_s: Optional[float]
    conservative_median_s: Optional[float]
    conservative_median_reason: str


def aggregate_lead_times(results: Iterable[CensoredLeadTime]) -> AggregatedLeadTimes:
    """Count the outcomes and, when legitimate, give a median that underestimates."""
    items = list(results)
    obs = [r.lead_time_s for r in items if r.outcome == "observed" and r.lead_time_s is not None]
    n_right = sum(1 for r in items if r.outcome == "right_censored")
    n_left = sum(1 for r in items if r.outcome == "left_censored")
    n_none = sum(1 for r in items if r.outcome == "neither")

    if not items:
        # The empty list has a branch of its own: in the left-censoring branch
        # it would declare a false reason. No data is not the same thing as data
        # that cannot be substituted.
        conservative_median = None
        reason = "no lead time to aggregate"
    elif n_left == 0 and n_none == 0:
        substituted = list(obs) + [
            r.lower_bound_s for r in items
            if r.outcome == "right_censored" and r.lower_bound_s is not None
        ]
        conservative_median = float(np.median(substituted)) if substituted else None
        reason = "all censoring is on the right: the median underestimates the true one"
    else:
        conservative_median = None
        reason = (
            "there is left censoring or segments with no alarm at all: "
            "the substitution has no guaranteed direction"
        )

    return AggregatedLeadTimes(
        n=len(items),
        n_observed=len(obs),
        n_right_censored=n_right,
        n_left_censored=n_left,
        n_neither=n_none,
        observed_median_s=float(np.median(obs)) if obs else None,
        conservative_median_s=conservative_median,
        conservative_median_reason=reason,
    )


# --------------------------------------------------------------------------
# All five together
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CreepMetrics:
    """The five slow-drift metrics, on a single ramp."""

    slope: SlopeWithNull
    rise_onset: RiseOnsetResult
    coverage: Optional[RampCoverage]
    ratio: Optional[SlopeRatio]
    lead_time: Optional[CensoredLeadTime]


def creep_metrics(
    ramp_score: Sequence[float] | np.ndarray,
    clean_score: Sequence[float] | np.ndarray | None,
    step_s: float,
    y_pred_ramp: Sequence[int] | np.ndarray | None = None,
    y_pred_clean: Sequence[int] | np.ndarray | None = None,
    y_pred_reference_ramp: Sequence[int] | np.ndarray | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> CreepMetrics:
    """Compute all five metrics on a ramp.

    All sequences are already cut to the ramp: the fault boundaries are not searched for in here. ``y_pred_ramp`` is the CHALLENGER, i.e. the detector whose coverage and lead time are measured, and ``y_pred_reference_ramp`` is the comparison, typically L1.

    The first two metrics need only the score. The third and the fifth also need the binary decisions, and stay ``None`` if they do not arrive: better an empty field than a number built on a threshold invented in here.
    """
    sl = slope_with_null(ramp_score, step_s, clean_score, alpha)
    onset = monotone_rise_onset(ramp_score, step_s, clean_score, alpha)
    cov = None if y_pred_ramp is None else ramp_coverage(y_pred_ramp, y_pred_clean)
    ratio = (
        None
        if clean_score is None
        else slope_ratio(ramp_score, clean_score, step_s, alpha)
    )
    lead = None
    if y_pred_ramp is not None and y_pred_reference_ramp is not None:
        lead = censored_lead_time(y_pred_ramp, y_pred_reference_ramp, step_s)
    return CreepMetrics(sl, onset, cov, ratio, lead)
