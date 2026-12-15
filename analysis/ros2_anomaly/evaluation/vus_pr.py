"""
Range-tolerant ranking metrics for time-series anomaly detection.

Two functions live here.

vus_pr(scores, y_true, window=None)   <- USE THIS ONE
    VUS-PR, Volume Under the PR Surface. A faithful port of the TSB-AD
    reference implementation (Liu & Paparrizos, "The Elephant in the Room:
    Towards A Reliable Time-Series Anomaly Detection Benchmark", NeurIPS 2024
    Datasets & Benchmarks; metric from Paparrizos et al., VLDB 2022), which
    that benchmark identifies as the most reliable measure for TSAD. Values
    ARE comparable with published VUS-PR numbers: the best multivariate
    detector on TSB-AD-M scores ~0.31.

    Equivalence with the official package is asserted numerically in
    tests/test_vus_pr.py::TestAgreesWithOfficialTSBAD (max observed deviation
    5.6e-17 over the cases covered there). The port exists so the repository
    keeps no heavy dependency; the test is skipped when TSB-AD is absent.

dilated_ap(scores, y_true, l_max=None)
    A simpler metric: average precision over a sweep of BINARY ground-truth
    dilations. It differs from real VUS-PR in three ways, each of which
    changes the number:
      1. buffer points get weight 1 instead of a sqrt-decaying weight;
      2. recall is normalised by P instead of (P + N_labels) / 2;
      3. there is no existence-ratio multiplier on TPR.
    Do not put its output in a table headed "VUS-PR" next to literature values.

WHY THE TOLERANCE MUST FOLLOW THE DATA
--------------------------------------
Both metrics widen each anomaly segment before scoring, so a prediction that is
close but not exact still counts. The width has to be on the scale of the
events. On short series a large width makes most of the series "anomalous" and
the metric stops discriminating.

Measured on this project's data (a run of 55 windows with a 7-window anomaly,
prevalence 12.7%), perfect detector vs the mean of 500 random ones:

    VUS-PR, window derived (7)      1.000  vs  0.234     gap 0.766
    dilated_ap, l_max derived (3)   0.820  vs  0.236     gap 0.584
    dilated_ap, fixed l_max=16      0.707  vs  0.456     gap 0.251

In that last row the best of 2000 random detectors reached 0.704 against the
perfect detector's 0.702: with a fixed width of 16 the metric cannot tell them
apart.

WHY THE BUFFER HAS A CAP
------------------------
The bench ros2_anomaly/evaluation/metric_checks.py measures a second effect, different from the first. The perfect detector scores 1.000 at every prevalence, so the metric tells the perfect detector apart from chance. But without a cap the RANDOM detector does not stay close to the prevalence as it does under AUC-PR: the "half event" rule widens the buffer in proportion to the event, and on a half-anomalous run the buffer covers the whole series.

    n=55, prevalence 0.509, derived window 28, coverage 100%
        random VUS-PR 0.734    random AUC-PR 0.541    prevalence 0.509

On a grid of 36 shapes (n 30/55/120/300, prevalence 0.05/0.16/0.50, 1/2/3 segments, 200 random draws per cell) the uncapped random floor of VUS-PR sits on average 0.076 above that of AUC-PR, up to 0.208. A number with that floor cannot be read: 0.60 on a creep is worth less than 0.30 on a corr, and the table does not say so.

The cure is the cap in CLEAN_FRACTION_FOR_BUFFER: the buffer cannot eat more than 10% of the clean points. On the same grid the mean deviation from the AUC-PR floor drops to 0.015 and the maximum to 0.035. The vus_pr computation is the one of TSB-AD, so the equivalence with TSB-AD at an explicit window holds; only the default window is capped.

Both functions therefore default to deriving the width from the ground truth
(see default_vus_window and default_l_max), and dilated_ap warns when the
dilation swallows more than half the series.

TWO DEGENERATE INPUTS THAT ARE REJECTED
---------------------------------------
Without the checks below, two inputs would give a plausible number instead of an error, which is the worst way to be wrong because the number ends up in a table.

NaN scores. With NaN on the positives, on a 55-window series at prevalence 0.164, ``vus_pr`` would return -0.1148: outside the [0, 1] range declared below, and with a sign no later mean would flag. The TSB-AD reference on the same input returns ``nan``. ``dilated_ap`` with all scores NaN scores 0.4346 on the same series, twice its random floor (0.2456): a completely broken detector beats chance, because with NaN ``argsort`` keeps the row order and the anomaly sits in the middle of the series.

All-anomalous series. ``_segments`` returns an empty list both when there is no anomaly and when everything is anomalous, so ``vus_pr`` would give 0.0 in both cases. On an all-anomalous run a perfect detector would score 0.0 while ``dilated_ap`` and sklearn give 1.0. The TSB-AD reference raises ``IndexError`` on that input. Here a ``ValueError`` is raised with the reason: with ``y_true`` all 1 there are no negatives, every ordering has precision 1 at every threshold, and the metric no longer measures anything.
"""

from __future__ import annotations

import warnings

import numpy as np


def _to_binary_array(x) -> np.ndarray:
    arr = np.asarray(x).astype(int)
    if arr.ndim != 1:
        raise ValueError(f"expected 1-D array, got shape {arr.shape}")
    if not np.all(np.isin(arr, [0, 1])):
        raise ValueError("input must be binary (0/1 only)")
    return arr


def _scores(scores) -> np.ndarray:
    """Scores as a float array, with NaN rejected.

    NaN is not rejected out of pedantry. NaN loses every comparison, and ``argsort`` puts it last while keeping the row order: a rank metric notices nothing and returns a number. Measured on a 55-window series at prevalence 0.164: with NaN on the positives ``vus_pr`` gives -0.1148, and with all scores NaN ``dilated_ap`` gives 0.4346 against a random floor of 0.2456.

    Infinity stays allowed: it has a well-defined order, and a detector that saturates high is not lying about the ordering.
    """
    arr = np.asarray(scores).astype(float)
    if np.isnan(arr).any():
        raise ValueError(
            f"scores with {int(np.isnan(arr).sum())} NaN out of {arr.size}: "
            "a rank metric would silently order them as the lowest"
        )
    return arr


def _segment_lengths(y_true: np.ndarray) -> list[int]:
    """Lengths of the maximal runs of 1s in y_true."""
    lengths: list[int] = []
    run = 0
    for v in y_true:
        if v == 1:
            run += 1
        elif run:
            lengths.append(run)
            run = 0
    if run:
        lengths.append(run)
    return lengths


# How much of the CLEAN points can end up inside the tolerance buffer.
#
# Why a cap exists: every clean point that enters the buffer is a point a
# random detector can take for free, and that raises the random floor of the
# metric. Without a cap the buffer grows with the event, and on a
# half-anomalous run it covers the whole series.
#
# Why 0.10: measured with the functions of
# ros2_anomaly/evaluation/metric_checks.py on 36 shapes (n 30/55/120/300,
# prevalence 0.05/0.16/0.50, 1/2/3 segments, 200 random draws per cell, bench
# seed). Deviation between the random floor of VUS-PR and that of AUC-PR,
# mean and maximum over the grid:
#     cap      mean deviation   maximum   shapes without buffer
#     none             0.0771    0.2103                    0/36
#     0.05             0.0094    0.0302                   20/36
#     0.10             0.0149    0.0341                   11/36
#     0.15             0.0199    0.0520                    6/36
#     0.20             0.0273    0.0696                    5/36
#
# The choice is between two harms. A wide cap lets the floor rise, a narrow
# cap zeroes the buffer and reduces VUS-PR to AUC-PR. The bar is
# MAX_DEVIATION_FROM_AUC_PR = 0.05 in the bench: 0.10 is the WIDEST cap that
# meets it in the worst case (0.0341), because 0.15 already breaks it
# (0.0520). Below it, 0.05 buys 0.005 of deviation and in exchange switches
# off the buffer on 20 shapes out of 36, i.e. throws away the tolerance that
# is the reason to use VUS-PR instead of AUC-PR.
#
# The 11 shapes where 0.10 still zeroes the buffer are all short or very
# fragmented (n=30, or n=55 with 3 segments): there the tolerance cannot be
# afforded, and the bench says so instead of pretending.
CLEAN_FRACTION_FOR_BUFFER = 0.10


def _tolerance_half_width(y: np.ndarray) -> int:
    """Half-width of the buffer: half an event, but within the cap on clean points.

    Two constraints; the tighter one wins.

    The first looks at the event. The tolerance says how far off in time a detection can be and still count, and it is a property of the event, not a constant: half a typical event is generous without being absurd.

    The second looks at the noise. The buffer touches at most 2*half clean points per segment, so we impose
        2 * half * n_segments <= CLEAN_FRACTION_FOR_BUFFER * n_clean.

    Returns 0 when there is no anomaly, and also when the series is too short to afford any tolerance. Zero is not an error: it says that on that run the tolerance cannot be afforded. With a null buffer and a single segment VUS-PR equals AUC-PR to machine precision, measured over 720 draws with n up to 120 (maximum gap 3.3e-16; at n=300 it rises to 2.4e-3, but that is the grid of 250 thresholds, not the window). With more segments it stays below AUC-PR, because the existence multiplier penalises a detector that does not touch them all.
    """
    lengths = _segment_lengths(y)
    if not lengths:
        return 0
    n_clean = len(y) - int(np.sum(y))
    n_segments = len(lengths)
    half_event = max(1, int(np.median(lengths)) // 2)
    half_cap = int(CLEAN_FRACTION_FOR_BUFFER * n_clean // (2 * n_segments))
    return max(0, min(half_event, half_cap))


def default_l_max(y_true) -> int:
    """Dilation radius for :func:`dilated_ap`, derived from the data.

    It is the half-width of :func:`_tolerance_half_width`, the same one :func:`default_vus_window` uses for the buffer, so the two metrics have the same tolerance in windows and stay comparable with each other.

    Returns 0 when there is no anomaly or when the series is too short.
    """
    y = _to_binary_array(y_true)
    return _tolerance_half_width(y)


def _expand_labels(y_true: np.ndarray, L: int) -> np.ndarray:
    """Dilate each anomaly point in y_true by +/-L positions."""
    if L <= 0:
        return y_true.copy()
    n = len(y_true)
    expanded = np.zeros(n, dtype=int)
    idx = np.where(y_true == 1)[0]
    for i in idx:
        lo = max(0, i - L)
        hi = min(n, i + L + 1)
        expanded[lo:hi] = 1
    return expanded


def _pr_curve(scores: np.ndarray, y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Build precision-recall arrays by sweeping the score threshold from high to low.
    Returns (precisions, recalls) of the same length as the input, in score-descending order.
    """
    order = np.argsort(-scores)
    y_sorted = y_true[order]

    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return np.array([1.0]), np.array([0.0])

    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1)
    recall = tp_cum / n_pos
    return precision, recall


def _auc_pr(precision: np.ndarray, recall: np.ndarray) -> float:
    """
    Average-precision style AUC-PR: sum over recall steps of precision * delta_recall.
    Equivalent to sklearn.metrics.average_precision_score.
    """
    if len(precision) == 0:
        return 0.0
    ap = 0.0
    last_r = 0.0
    for p, r in zip(precision, recall):
        if r > last_r:
            ap += float(p) * (float(r) - last_r)
            last_r = float(r)
    return ap


def dilated_ap(
    scores,
    y_true,
    l_max: int | None = None,
    l_step: int = 1,
    saturation_warn_frac: float = 0.5,
) -> float:
    """
    Average precision averaged over a sweep of ground-truth dilation widths.

    Args:
        scores: 1-D continuous anomaly score, higher = more anomalous
        y_true: binary ground-truth array, same length as scores
        l_max: maximum tolerance radius. None (default) derives it from the
            ground truth via :func:`default_l_max`. Pass an int to override.
        l_step: step over the L axis
        saturation_warn_frac: warn when the dilated positive rate at the widest
            L exceeds this fraction of the series, i.e. when the metric is in
            the regime where it stops separating a perfect detector from a
            lucky random one. Set to 1.0 to silence.

    Returns:
        Value in [0, 1]: mean AUC-PR over L in {0, l_step, ..., l_max}.

    Note:
        This is NOT the VUS-PR of the TSB-AD reference: see the module
        docstring for the three differences and why the numbers are not
        comparable with published VUS-PR values.
    """
    y_true = _to_binary_array(y_true)
    scores = _scores(scores)
    if scores.shape != y_true.shape:
        raise ValueError(
            f"scores {scores.shape} and y_true {y_true.shape} must match"
        )
    if l_step <= 0:
        raise ValueError(f"invalid l_step={l_step}")
    if l_max is None:
        l_max = default_l_max(y_true)
    if l_max < 0:
        raise ValueError(f"invalid l_max={l_max}")

    n = len(y_true)
    aucs = []
    widest_frac = 0.0
    for L in range(0, l_max + 1, l_step):
        y_dilated = _expand_labels(y_true, L)
        n_pos = int(np.sum(y_dilated == 1))
        if n_pos == 0:
            continue
        widest_frac = n_pos / n
        prec, rec = _pr_curve(scores, y_dilated)
        aucs.append(_auc_pr(prec, rec))

    if widest_frac > saturation_warn_frac:
        warnings.warn(
            f"dilation saturates the series: at l_max={l_max} the dilated "
            f"ground truth covers {widest_frac:.0%} of {n} points "
            f"(> {saturation_warn_frac:.0%}). In this regime the metric barely "
            f"separates a perfect detector from a lucky random one; consider "
            f"l_max={default_l_max(y_true)} (derived from the segment length).",
            RuntimeWarning,
            stacklevel=2,
        )

    return float(np.mean(aucs)) if aucs else 0.0


# ---------------------------------------------------------------------------
# The real VUS-PR, faithful to the TSB-AD reference implementation.
# ---------------------------------------------------------------------------
#
# Ported from TSB_AD/evaluation/basic_metrics.py (TSB-AD, Apache License 2.0: see THIRD_PARTY_NOTICES at the
# root of the repository) (basic_metricor.sequencing,
# .range_convers_new, .new_sequence, .RangeAUC_volume_opt) so that the value is
# comparable with published VUS-PR numbers without taking a dependency on the
# package. Equivalence is asserted numerically in
# tests/evaluation/test_vus_pr.py::TestAgreesWithOfficialTSBAD, which is
# skipped when TSB-AD is not installed.


def _segments(label: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) pairs of the runs of 1s. Mirrors range_convers_new."""
    starts = np.where(np.diff(label) == 1)[0] + 1
    (ends,) = np.where(np.diff(label) == -1)
    if len(ends):
        if not len(starts) or ends[0] < starts[0]:
            starts = np.concatenate([[0], starts])
    if len(starts):
        if not len(ends) or ends[-1] < starts[-1]:
            ends = np.concatenate([ends, [len(label) - 1]])
    return list(zip(starts, ends))


def _merged_segments(n: int, seq: list[tuple[int, int]], window: int) -> list[tuple[int, int]]:
    """Segments widened by window//2 per side and merged when they touch.

    Mirrors new_sequence.
    """
    a = max(seq[0][0] - window // 2, 0)
    out = []
    for i in range(len(seq) - 1):
        if seq[i][1] + window // 2 < seq[i + 1][0] - window // 2:
            out.append((a, seq[i][1] + window // 2))
            a = seq[i + 1][0] - window // 2
    out.append((a, min(seq[-1][1] + window // 2, n - 1)))
    return out


def _weighted_labels(y: np.ndarray, seq: list[tuple[int, int]], window: int) -> np.ndarray:
    """Ground truth extended with a sqrt-decaying buffer. Mirrors sequencing."""
    label = y.copy().astype(float)
    n = len(label)
    for s, e in seq:
        x1 = np.arange(e + 1, min(e + window // 2 + 1, n))
        label[x1] += np.sqrt(1 - (x1 - e) / window) if window else 0.0
        x2 = np.arange(max(s - window // 2, 0), s)
        label[x2] += np.sqrt(1 - (s - x2) / window) if window else 0.0
    return np.minimum(np.ones(n), label)


def default_vus_window(y_true) -> int:
    """Buffer width for :func:`vus_pr`, derived from the data.

    The TSB-AD reference uses ``window//2`` tolerance points per side, so this returns TWICE the allowed half-width: that way ``window//2`` is exactly that half-width, with no rounding. The window is always even for the same reason.

    Without the cap it would be the median segment length, and on a half-anomalous run the buffer would cover the whole series: see the module docstring. Returns 0 without anomaly.
    """
    y = _to_binary_array(y_true)
    return 2 * _tolerance_half_width(y)


def vus_pr(scores, y_true, window: int | None = None, n_thresholds: int = 250) -> float:
    """VUS-PR, faithful to the TSB-AD reference (Liu & Paparrizos, NeurIPS 2024).

    Unlike :func:`dilated_ap`, this reproduces the reference exactly: buffer
    points carry a sqrt-decaying weight, recall is normalised by
    ``(P + N_labels) / 2``, and TPR is multiplied by the existence ratio.
    Values ARE comparable with published VUS-PR numbers.

    Args:
        scores: 1-D continuous anomaly score, higher = more anomalous.
        y_true: binary ground truth, same length.
        window: buffer width. None (default) derives it via
            :func:`default_vus_window`. The tolerance per side is ``window//2``.
        n_thresholds: number of thresholds swept (the reference uses 250).

    Returns:
        VUS-PR in [0, 1]; 0.0 when y_true has no anomaly.

    Raises:
        ValueError: scores with NaN, or ``y_true`` all anomalous (see the
        module docstring: there the metric no longer measures anything).
    """
    y = _to_binary_array(y_true)
    s = _scores(scores)
    if s.shape != y.shape:
        raise ValueError(f"scores {s.shape} and y_true {y.shape} must match")
    if n_thresholds < 2:
        raise ValueError(f"invalid n_thresholds={n_thresholds}")
    seq = _segments(y)
    if not seq:
        # _segments does not tell "no anomaly" from "all anomalous": in both
        # cases there is no edge to derive the segments from. The first case
        # is documented and is worth 0.0, the second is degenerate.
        if int(np.sum(y)) == len(y):
            raise ValueError(
                f"y_true is all anomalous ({len(y)} windows out of {len(y)}): without "
                "negatives every ordering has precision 1 at every threshold and the "
                "metric no longer tells anything apart"
            )
        return 0.0
    if window is None:
        window = default_vus_window(y)
    if window < 0:
        raise ValueError(f"invalid window={window}")

    n = len(y)
    P = float(np.sum(y))
    l_max_seg = _merged_segments(n, seq, window)
    score_sorted = -np.sort(-s)
    idxs = np.linspace(0, n - 1, n_thresholds).astype(int)

    n_pred = np.empty(n_thresholds)
    preds = []
    for k, i in enumerate(idxs):
        pred = s >= score_sorted[i]
        preds.append(pred)
        n_pred[k] = np.sum(pred)

    ap_per_window = []
    for w in range(0, window + 1):
        ext = _weighted_labels(y, seq, w)
        segs_w = _merged_segments(n, seq, w)

        tpr = np.zeros(n_thresholds + 2)
        prec = np.ones(n_thresholds + 1)

        for j, pred in enumerate(preds, start=1):
            labels = ext.copy()
            existence = 0
            for a, b in segs_w:
                labels[a:b + 1] = ext[a:b + 1] * pred[a:b + 1]
                if (pred[a:b + 1] > 0).any():
                    existence += 1
            for a, b in seq:
                labels[a:b + 1] = 1.0

            tp = 0.0
            n_labels = 0.0
            for a, b in l_max_seg:
                tp += float(np.dot(labels[a:b + 1], pred[a:b + 1]))
                n_labels += float(np.sum(labels[a:b + 1]))

            p_new = (P + n_labels) / 2.0
            recall = min(tp / p_new, 1.0) if p_new else 0.0
            tpr[j] = recall * (existence / len(segs_w))
            prec[j] = tp / n_pred[j - 1] if n_pred[j - 1] else 1.0

        tpr[n_thresholds + 1] = 1.0
        width = tpr[1:-1] - tpr[:-2]
        ap_per_window.append(float(np.dot(width, prec[1:])))

    return float(np.mean(ap_per_window))
