"""Check bench for ranking metrics (VUS-PR and its siblings).

What it is for. A ranking metric breaks silently: it keeps returning a number in [0, 1] even when it no longer tells anything apart. This bench puts the metric in front of three detectors whose right answer is known and checks that the answer comes out. It is rerun after every change to the metric, and it can be reused on any function with signature ``(scores, y_true) -> float``.

The three detectors.
    PERFECT     score equal to the label. The metric must give its maximum.
    RANDOM      score independent of the label. The metric must give its
                floor, and the floor must sit where AUC-PR puts it, i.e. close
                to the prevalence.
    INVERTED    score opposite to the label. It must sit below random.

The acceptance criteria are in :func:`violations`, in code, not in words: there are three of them. The shapes on which no metric can pass the first criterion, because the prevalence is too high, are listed separately by :func:`unmeasurable_shapes`.

Why the floor is the most important criterion. A ranking number can only be read against its floor, and the floor changes with the prevalence. Measured here with the uncapped window: random scored 0.739 on creep and 0.287 on corr. With those floors a 0.60 on creep is worth less than a 0.30 on corr, and a table that puts them in one column lies.

What this bench guards against. ``dilated_ap`` with a fixed ``l_max=16`` lets a random detector beat a perfect one, and the uncapped window of ``vus_pr`` lets its random floor rise with the prevalence, up to 0.739 against a prevalence of 0.509. The cure of the second is ``CLEAN_FRACTION_FOR_BUFFER`` in ros2_anomaly/evaluation/vus_pr.py.

Run it from the repository root:

    python -m ros2_anomaly.evaluation.metric_checks
    python -m ros2_anomaly.evaluation.metric_checks --rule old
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

import numpy as np

from ros2_anomaly.evaluation.vus_pr import _scores, _segment_lengths, vus_pr

# The three check prevalences.
#   0.05  the short injection, few positives over a whole run.
#   0.16  the mean prevalence measured in the project on the injection runs.
#   0.50  the creep, which covers half the run and is the case where the
#         metric broke: the tolerance buffer ended up covering the whole series.
CHECK_PREVALENCES = (0.05, 0.16, 0.50)

# 55 windows of 10 s, the length of the median run of the campaign. The bench
# must work HERE, not on ten-point toy arrays.
N_RUN_WINDOWS = 55

# How many random draws to estimate the floor. With 200 draws the standard
# error of the mean is below 0.01 at all three prevalences (standard
# deviations measured: 0.10 / 0.09 / 0.06).
N_DRAWS = 200

# Fixed seed: the bench must give the same number at every rerun, otherwise
# one cannot tell whether the metric changed or the lottery did.
SEED = 20261017

# Criterion 1. How much the perfect detector must beat random, as an absolute
# difference. Why 0.30: the tightest margin measured on
# the grid of 36 shapes is 0.449 (n=30, prevalence 0.50, where the random
# floor is already 0.55 because half the series is anomalous). 0.30 leaves
# room for sampling noise without accepting a blind metric.
#
# WARNING, limit measured in the adversarial check of the same day: an
# absolute difference cannot be asked at every prevalence. The margin can
# never exceed 1 minus the floor, so where the prevalence is high NO metric
# reaches the 0.30. On the real run creep_slow_05 (900 windows, prevalence
# 0.801) the random floor of AUC-PR is 0.802 and the margin ceiling is 0.198:
# the criterion failed AUC-PR itself, i.e. the bench's own yardstick. This is
# why :func:`violations` applies it only where the bar is reachable, and the
# other shapes are listed by :func:`unmeasurable_shapes`.
PERFECT_OVER_RANDOM_MARGIN = 0.30

# Criterion 2. How far the random floor of the metric can move away from the
# random floor of AUC-PR.
#
# Why the yardstick is AUC-PR and not the bare prevalence: the AUC-PR floor
# already sits above the prevalence by itself, because of small-sample bias,
# measured +0.058 / +0.052 / +0.029 at the three prevalences on n=55. Asking
# "random = prevalence" would fail AUC-PR too.
#
# Why 0.05, measured on the grid of 36 shapes: with the
# 0.10 cap the deviation is 0.0149 on average and 0.0341 in the worst case,
# and the bar sits above that maximum with a noise margin. It is not a
# comfortable bar: the 0.15 cap breaks it (0.0520), and that is why
# CLEAN_FRACTION_FOR_BUFFER stops at 0.10.
MAX_DEVIATION_FROM_AUC_PR = 0.05


def check_series(
    n: int = N_RUN_WINDOWS,
    prevalence: float = 0.16,
    n_segments: int = 1,
) -> np.ndarray:
    """Synthetic labels: ``n_segments`` contiguous anomaly blocks.

    Contiguous blocks and not scattered points because that is what our injections look like: a degradation starts, lasts, ends. The blocks are spaced at a regular step and kept off the edges, so the tolerance buffer has room on both sides and is not cut by the edge of the series.
    """
    if n < 2:
        raise ValueError(f"n={n} too short")
    if not 0.0 < prevalence < 1.0:
        raise ValueError(f"prevalence={prevalence} outside (0, 1)")
    if n_segments < 1:
        raise ValueError(f"n_segments={n_segments} must be at least 1")

    k = max(n_segments, int(round(prevalence * n)))
    if k >= n:
        raise ValueError(f"prevalence={prevalence} fills the whole series n={n}")

    y = np.zeros(n, dtype=int)
    per_segment, remainder = divmod(k, n_segments)
    step = n // (n_segments + 1)
    free = 0
    for i in range(n_segments):
        length = per_segment + (1 if i < remainder else 0)
        start = min(max(step * (i + 1) - length // 2, free), n - length)
        y[start:start + length] = 1
        free = start + length + 1

    # The requested shape does not always fit: an adversarial check found 31
    # configurations that ended on an edge and 24 that came back with FEWER
    # blocks than requested, without saying anything, for example n=10 with 5
    # segments, or prevalence 0.90 with 2 segments, which comes back as a single
    # block. A bench that measures a shape different from the requested one is
    # worse than a bench that stops. The 36 shapes of the calibration grid all
    # pass this check.
    obtained = len(_segment_lengths(y))
    if obtained != n_segments:
        raise ValueError(
            f"n={n} prevalence={prevalence} does not hold {n_segments} separate "
            f"blocks: it yields {obtained}"
        )
    if y[0] == 1 or y[-1] == 1:
        raise ValueError(
            f"n={n} prevalence={prevalence} with {n_segments} blocks touches an "
            "edge: the tolerance buffer would be cut"
        )
    return y


def perfect_score(y_true: np.ndarray) -> np.ndarray:
    """The score IS the label. No real detector can do better."""
    return np.asarray(y_true, dtype=float)


def inverted_score(y_true: np.ndarray) -> np.ndarray:
    """The score is the opposite of the label: the worst possible."""
    return 1.0 - np.asarray(y_true, dtype=float)


def random_score(y_true: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Score independent of the label: no information."""
    return rng.uniform(0.0, 1.0, size=len(y_true))


def auc_pr(scores, y_true) -> float:
    """Classic AUC-PR, the bench's yardstick.

    Computed here and not with ``dilated_ap(l_max=0)``, which was the first draft of this function. Reason measured in the adversarial check: ``dilated_ap`` walks the points one by one in ``argsort`` order, so on a score TIE its number depends on the row order. On a score with only two levels, the very same (score, label) pairs in different orders gave from 0.1358 to 0.2773, and on all-equal scores it reached 1.0000 where the right answer is 0.4000. A detector that orders nothing could score the maximum. Here ties make a single step, as in ``sklearn.metrics.average_precision_score``, and the number does not depend on the row order.

    The random floor of the bench does not change: random scores are continuous uniform and have no ties. The inverted column changes, being 0/1 and therefore all ties: it was 0.0957 and is now 0.1636, i.e. the prevalence, which is the right answer for a reversed ordering.
    """
    s = _scores(scores)
    y = np.asarray(y_true).astype(int)
    if s.shape != y.shape:
        raise ValueError(f"scores {s.shape} and y_true {y.shape} do not match")
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="stable")
    y_ord, s_ord = y[order], s[order]
    tp = np.cumsum(y_ord == 1)
    fp = np.cumsum(y_ord == 0)
    # One step per DISTINCT score value: this is what makes the result
    # independent of the row order among equal scores.
    end = np.r_[np.where(np.diff(s_ord) != 0)[0], len(s_ord) - 1]
    prec = tp[end] / (tp[end] + fp[end])
    rec = tp[end] / n_pos
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def old_rule_window(y_true) -> int:
    """The uncapped default window of ``vus_pr``.

    The median segment length, with no cap. It serves only this bench, to measure the effect of the cap. Do not use it to compute new numbers.
    """
    lengths = _segment_lengths(np.asarray(y_true).astype(int))
    if not lengths:
        return 0
    return max(1, int(np.median(lengths)))


def distribution_under_random(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    n_draws: int = N_DRAWS,
    seed: int = SEED,
) -> dict:
    """Distribution of the METRIC under the random detector.

    Mind the name: here the random detector is drawn many times and we look at how the number the metric gives it is distributed. It is not a reference detector, it is the floor of the scale.

    The maximum counts as much as the mean: it is the number a model with no information can still show on a lucky run, and therefore the threshold below which a single result says nothing.
    """
    if n_draws < 1:
        # Without this, np.max on an empty array raises a numpy ValueError
        # that does not say where it comes from.
        raise ValueError(f"n_draws={n_draws}: at least one draw is needed")
    rng = np.random.default_rng(seed)
    values = np.array(
        [float(metric(random_score(y_true, rng), y_true)) for _ in range(n_draws)]
    )
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
        "n_draws": int(n_draws),
    }


def check_row(
    metric: Callable[[np.ndarray, np.ndarray], float],
    prevalence: float,
    n: int = N_RUN_WINDOWS,
    n_segments: int = 1,
    n_draws: int = N_DRAWS,
    seed: int = SEED,
) -> dict:
    """The three detectors on one series shape, plus the AUC-PR yardstick alongside."""
    y = check_series(n, prevalence, n_segments)
    floor = distribution_under_random(metric, y, n_draws, seed)
    floor_auc = distribution_under_random(auc_pr, y, n_draws, seed)
    perfect = float(metric(perfect_score(y), y))
    return {
        "n": int(n),
        "n_segments": int(n_segments),
        "prevalence": float(y.mean()),
        "n_positives": int(y.sum()),
        "perfect": perfect,
        "random_mean": floor["mean"],
        "random_max": floor["max"],
        "random_std": floor["std"],
        # The error of the floor, not its spread: it serves criterion 3, where
        # the margin to decide is of the order of a thousandth.
        "random_standard_error": floor["std"] / np.sqrt(floor["n_draws"]),
        "inverted": float(metric(inverted_score(y), y)),
        "auc_pr_perfect": auc_pr(perfect_score(y), y),
        "auc_pr_random_mean": floor_auc["mean"],
        "margin": perfect - floor["mean"],
        "deviation_from_auc_pr": floor["mean"] - floor_auc["mean"],
    }


def check_table(
    metric: Callable[[np.ndarray, np.ndarray], float] = vus_pr,
    prevalences: Sequence[float] = CHECK_PREVALENCES,
    n: int = N_RUN_WINDOWS,
    n_segments: int = 1,
    n_draws: int = N_DRAWS,
    seed: int = SEED,
) -> list[dict]:
    """One row per prevalence. The output is printed or compared in a test."""
    return [
        check_row(metric, p, n, n_segments, n_draws, seed)
        for p in prevalences
    ]


def violations(rows: Sequence[dict]) -> list[str]:
    """The acceptance criteria, in code. Empty list = healthy metric.

    Criterion 1, the perfect detector beats chance. Without it the metric orders nothing, and it is the historical ``l_max=16`` defect.

    Criterion 2, the random floor sits where AUC-PR puts it. Without it the metric orders, but its numbers cannot be compared across different prevalences: it is the defect that the cap of the buffer closes.

    Criterion 3, the inverted detector sits below chance. It is the sign check: if it fails, the metric is rewarding the wrong ordering.

    Criterion 1 applies only where the bar is reachable, i.e. where 1 minus the AUC-PR floor reaches PERFECT_OVER_RANDOM_MARGIN. Where it does not, it is not the metric that is broken but the shape that cannot be measured: those rows are listed by :func:`unmeasurable_shapes`.
    """
    out = []
    for r in rows:
        tag = f"prevalence {r['prevalence']:.3f} (n={r['n']}, {r['n_segments']} segments)"
        reachable = (
            r["auc_pr_perfect"] - r["auc_pr_random_mean"]
            >= PERFECT_OVER_RANDOM_MARGIN
        )
        if reachable and r["perfect"] - r["random_mean"] < PERFECT_OVER_RANDOM_MARGIN:
            out.append(
                f"{tag}: the perfect detector scores {r['perfect']:.4f} against a mean "
                f"random of {r['random_mean']:.4f}, margin "
                f"{r['perfect'] - r['random_mean']:.4f} below the minimum "
                f"{PERFECT_OVER_RANDOM_MARGIN}"
            )
        if r["perfect"] <= r["random_max"]:
            out.append(
                f"{tag}: a lucky random detector scored {r['random_max']:.4f} "
                f"against the perfect one at {r['perfect']:.4f}: the metric does not tell them apart"
            )
        dev = abs(r["deviation_from_auc_pr"])
        if dev > MAX_DEVIATION_FROM_AUC_PR:
            out.append(
                f"{tag}: random floor {r['random_mean']:.4f} against "
                f"{r['auc_pr_random_mean']:.4f} for AUC-PR, deviation {dev:.4f} "
                f"above the maximum {MAX_DEVIATION_FROM_AUC_PR}"
            )
        # The comparison is against the floor PLUS three standard errors, not
        # against the bare floor. Reason measured: with
        # ``auc_pr`` corrected on ties the 0/1 inverted detector is worth
        # exactly the prevalence, and the random floor approaches it from
        # above as the prevalence grows. On n=900 and 2000 draws the gap goes
        # from +0.0059 at prevalence 0.16 to +0.0006 at prevalence 0.92, while
        # with the bench's 200 draws the standard error is already 0.002:
        # above prevalence 0.7 the bare criterion is a coin flip, and on a
        # real creep run it gave a fake violation one time in two.
        band = 3.0 * float(r.get("random_standard_error", 0.0))
        if r["inverted"] >= r["random_mean"] + band:
            out.append(
                f"{tag}: the inverted detector scores {r['inverted']:.4f}, not less than "
                f"the mean random {r['random_mean']:.4f} (band {band:.4f})"
            )
    return out


def unmeasurable_shapes(rows: Sequence[dict]) -> list[str]:
    """The rows where criterion 1 cannot be asked of anyone.

    The margin between perfect and random cannot exceed 1 minus the floor, and the floor rises with the prevalence. Where AUC-PR itself does not reach PERFECT_OVER_RANDOM_MARGIN, a violation of criterion 1 would say something false about the metric. These rows are not a failure: they are runs on which a ranking number cannot be read on its own, and that must be said.
    """
    out = []
    for r in rows:
        ceiling = r["auc_pr_perfect"] - r["auc_pr_random_mean"]
        if ceiling < PERFECT_OVER_RANDOM_MARGIN:
            out.append(
                f"prevalence {r['prevalence']:.3f} (n={r['n']}, "
                f"{r['n_segments']} segments): the margin cannot exceed "
                f"{ceiling:.4f} because the AUC-PR floor is already "
                f"{r['auc_pr_random_mean']:.4f}; criterion 1 does not apply"
            )
    return out


def print_table(rows: Sequence[dict], title: str) -> None:
    """Terminal-readable table. The columns are those of the criteria."""
    print(f"== {title} ==")
    print(
        f"{'prev':>6} {'pos':>4} {'perfect':>9} {'random':>8} {'rnd_max':>8} "
        f"{'inverted':>10} {'AUC-PR rnd':>11} {'dev':>8} {'margin':>8}"
    )
    for r in rows:
        print(
            f"{r['prevalence']:>6.3f} {r['n_positives']:>4d} {r['perfect']:>9.4f} "
            f"{r['random_mean']:>8.4f} {r['random_max']:>8.4f} "
            f"{r['inverted']:>10.4f} {r['auc_pr_random_mean']:>11.4f} "
            f"{r['deviation_from_auc_pr']:>+8.4f} "
            f"{r['perfect'] - r['random_mean']:>8.4f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=N_RUN_WINDOWS, help="windows per run")
    ap.add_argument("--segments", type=int, default=1, help="anomaly blocks")
    ap.add_argument("--extractions", type=int, default=N_DRAWS, help="random draws")
    ap.add_argument("--seed", type=int, default=SEED, help="random seed")
    ap.add_argument(
        "--rule",
        choices=("new", "old", "both"),
        default="new",
        help="default window of vus_pr: the capped one (new), the uncapped one "
             "(old), or both for comparison (entrambe)",
    )
    a = ap.parse_args(argv)

    def with_old_rule(scores, y_true):
        return vus_pr(scores, y_true, window=old_rule_window(y_true))

    todo = []
    if a.rule in ("old", "both"):
        todo.append(("VUS-PR, old rule (segment median)", with_old_rule))
    if a.rule in ("new", "both"):
        todo.append(("VUS-PR, new rule (cap on clean points)", vus_pr))

    exit_code = 0
    for title, metric in todo:
        rows = check_table(
            metric, n=a.n, n_segments=a.segments,
            n_draws=a.extractions, seed=a.seed,
        )
        print_table(rows, title)
        for nm in unmeasurable_shapes(rows):
            print(f"  UNMEASURABLE SHAPE: {nm}")
        out = violations(rows)
        if out:
            exit_code = 1
            print("  VIOLATIONS:")
            for v in out:
                print(f"    - {v}")
        else:
            print("  no violations")
        print()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
