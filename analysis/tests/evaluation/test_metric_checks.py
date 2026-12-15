"""Tests for ros2_anomaly/evaluation/metric_checks.py, the metrics check bench.

Two things to test, and they are different.

The first is that the bench SAYS YES to the good metric: ``vus_pr`` with the default window of 17 October 2026 must not violate any criterion.

The second, which matters more, is that the bench SAYS NO to the broken metric. A bench that approves everything measures nothing, so here it is fed three known faults: the uncapped window used before 17 October 2026, the historical ``l_max=16`` defect, and a constant metric.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from ros2_anomaly.evaluation.metric_checks import (PERFECT_OVER_RANDOM_MARGIN, CHECK_PREVALENCES, MAX_DEVIATION_FROM_AUC_PR, auc_pr, old_rule_window, unmeasurable_shapes, check_row, distribution_under_random, random_score, inverted_score, perfect_score, check_series, check_table, violations)
from ros2_anomaly.evaluation.vus_pr import dilated_ap, vus_pr

# Fewer draws than in the manual bench: the suite must stay under a minute.
# 120 are enough because the margins at stake are large (0.44 the tightest)
# and the spread of the floor is around 0.1.
N_TEST = 120


class TestSyntheticSeries:
    def test_length_and_prevalence(self):
        y = check_series(55, 0.16)
        assert len(y) == 55
        assert y.sum() == 9  # round(0.16*55) = 9
        assert set(np.unique(y)) <= {0, 1}

    def test_single_contiguous_block(self):
        y = check_series(55, 0.16, n_segments=1)
        indices = np.where(y == 1)[0]
        assert np.all(np.diff(indices) == 1), "injections are blocks, not scattered points"

    def test_three_separate_blocks(self):
        y = check_series(120, 0.16, n_segments=3)
        jumps = np.diff(np.where(y == 1)[0])
        assert (jumps > 1).sum() == 2, "three blocks need two gaps"

    def test_does_not_touch_the_edges(self):
        # The tolerance buffer must have room on both sides, otherwise it is
        # cut and the bench measures the edge instead of the metric.
        for prev in CHECK_PREVALENCES:
            y = check_series(55, prev)
            assert y[0] == 0 and y[-1] == 0, f"prevalence {prev} touches an edge"

    def test_out_of_range_prevalence_rejected(self):
        with pytest.raises(ValueError):
            check_series(55, 0.0)
        with pytest.raises(ValueError):
            check_series(55, 1.0)

    def test_too_short_series_rejected(self):
        with pytest.raises(ValueError):
            check_series(1, 0.5)


class TestSyntheticDetectors:
    def test_perfect_is_the_label(self):
        y = check_series(55, 0.16)
        assert np.array_equal(perfect_score(y), y.astype(float))

    def test_inverted_is_the_complement(self):
        y = check_series(55, 0.16)
        assert np.array_equal(inverted_score(y), 1.0 - y.astype(float))

    def test_random_does_not_correlate_with_the_label(self):
        y = check_series(300, 0.16)
        rng = np.random.default_rng(1)
        c = np.array([np.corrcoef(random_score(y, rng), y)[0, 1] for _ in range(200)])
        # mean of the correlations indistinguishable from zero over 200 draws
        assert abs(c.mean()) < 3 * c.std() / np.sqrt(len(c))


class TestAucPrYardstick:
    def test_matches_sklearn(self):
        """The bench's yardstick must be the real AUC-PR, not a cousin."""
        sk = pytest.importorskip("sklearn.metrics")
        rng = np.random.default_rng(3)
        for prev in CHECK_PREVALENCES:
            y = check_series(55, prev)
            for _ in range(5):
                s = rng.uniform(0, 1, size=55)
                assert auc_pr(s, y) == pytest.approx(
                    sk.average_precision_score(y, s), abs=1e-12
                )

    def test_perfect_gives_one(self):
        y = check_series(55, 0.16)
        assert auc_pr(perfect_score(y), y) == pytest.approx(1.0)

    def test_vus_pr_without_buffer_is_auc_pr_on_one_segment(self):
        """With window 0 and a single block, VUS-PR IS AUC-PR.

        It is needed to read the cases where the buffer rule returns 0: the metric does not break, it falls back to being AUC-PR. Exact to machine precision as long as the series fits inside the threshold grid, i.e. n <= n_thresholds. Our runs are 55 windows, well below the default 250.
        """
        rng = np.random.default_rng(13)
        for n in (30, 55, 120):
            for prev in CHECK_PREVALENCES:
                y = check_series(n, prev, n_segments=1)
                for _ in range(5):
                    s = rng.uniform(0, 1, size=n)
                    assert vus_pr(s, y, window=0) == pytest.approx(auc_pr(s, y), abs=1e-12)

    def test_beyond_the_thresholds_the_gap_is_discretisation(self):
        """On n longer than the grid the gap is only threshold sampling.

        Measured on 17 October 2026: on n=300 with the default 250 thresholds the gap reaches 2.4e-3, and it returns to machine precision when the thresholds are raised to n. It is not a defect of the window, it is the grid.
        """
        rng = np.random.default_rng(23)
        y = check_series(300, 0.16, n_segments=1)
        for _ in range(5):
            s = rng.uniform(0, 1, size=300)
            expected = auc_pr(s, y)
            assert vus_pr(s, y, window=0) == pytest.approx(expected, abs=5e-3)
            assert vus_pr(s, y, window=0, n_thresholds=300) == pytest.approx(
                expected, abs=1e-12
            )

    def test_with_more_segments_stays_below_auc_pr(self):
        """The existence multiplier penalises a detector that does not touch them all."""
        rng = np.random.default_rng(17)
        y = check_series(55, 0.05, n_segments=3)
        gaps = []
        for _ in range(40):
            s = rng.uniform(0, 1, size=55)
            gaps.append(vus_pr(s, y, window=0) - auc_pr(s, y))
        assert float(np.mean(gaps)) < 0.0


class TestFloor:
    def test_reproducible_with_fixed_seed(self):
        y = check_series(55, 0.16)
        a = distribution_under_random(vus_pr, y, n_draws=20, seed=7)
        b = distribution_under_random(vus_pr, y, n_draws=20, seed=7)
        assert a == b

    def test_changes_with_the_seed(self):
        y = check_series(55, 0.16)
        a = distribution_under_random(vus_pr, y, n_draws=20, seed=7)
        b = distribution_under_random(vus_pr, y, n_draws=20, seed=8)
        assert a["mean"] != b["mean"]

    def test_max_not_below_mean(self):
        y = check_series(55, 0.16)
        p = distribution_under_random(vus_pr, y, n_draws=20, seed=7)
        assert p["max"] >= p["mean"]


class TestBenchApprovesTheHealthyMetric:
    """The acceptance criterion of 17 October 2026, in code."""

    def test_vus_pr_violates_nothing(self):
        rows = check_table(vus_pr, n_draws=N_TEST)
        out = violations(rows)
        assert out == [], "\n".join(out)

    def test_perfect_gives_one_at_every_prevalence(self):
        for r in check_table(vus_pr, n_draws=20):
            assert r["perfect"] == pytest.approx(1.0, abs=1e-9)

    def test_floor_follows_the_auc_pr_floor(self):
        for r in check_table(vus_pr, n_draws=N_TEST):
            assert abs(r["deviation_from_auc_pr"]) <= MAX_DEVIATION_FROM_AUC_PR, (
                f"prevalence {r['prevalence']:.3f}: random {r['random_mean']:.4f} "
                f"against AUC-PR {r['auc_pr_random_mean']:.4f}"
            )

    def test_margin_holds_on_creep_too(self):
        # Prevalence 0.50 is the worst case: half the series is anomalous, so
        # the random floor is high by itself.
        r = check_table(vus_pr, prevalences=(0.50,), n_draws=N_TEST)[0]
        assert r["margin"] >= PERFECT_OVER_RANDOM_MARGIN

    def test_inverted_sits_below_random(self):
        for r in check_table(vus_pr, n_draws=N_TEST):
            assert r["inverted"] < r["random_mean"]


def strict_order(scores):
    """The scores as a strict order: ties broken by position, the earlier window first, every other order kept.
    `dilated_ap` walks the windows in `argsort` order, and the order that numpy gives to equal scores depends on the SIMD
    code it dispatches on the processor (AVX-512 or AVX2): on the perfect detector, a score of 0 or 1 with many ties, the
    defect showed or not depending on the processor. With the ties broken by position it shows on every processor: the
    perfect detector scores 0.5585 against a random maximum of 0.6055. The random scores have no ties and keep their order."""
    s = np.asarray(scores, float)
    order = np.lexsort((np.arange(len(s)), -s))
    out = np.empty(len(s))
    out[order] = np.arange(len(s), 0, -1, dtype=float)
    return out


class TestBenchFailsBrokenMetrics:
    """Without these the bench would prove nothing: it would just approve."""

    def test_fails_the_uncapped_window(self):
        """The rule used before 17 October 2026 must be rejected.

        It is the proof that the change was needed: same metric, same series, only the default window changes.
        """
        def old(scores, y_true):
            return vus_pr(scores, y_true, window=old_rule_window(y_true))

        rows = check_table(old, n_draws=N_TEST)
        out = violations(rows)
        assert out, "the old rule passes: the bench is not measuring anything"
        assert any("0.509" in v and "deviation" in v for v in out), out

    def test_creep_is_the_case_that_broke(self):
        """On creep the old window covered the whole series."""
        y = check_series(55, 0.50)
        assert old_rule_window(y) == 28  # the segment median
        old = distribution_under_random(
            lambda s, t: vus_pr(s, t, window=28), y, n_draws=N_TEST, seed=11
        )
        new = distribution_under_random(vus_pr, y, n_draws=N_TEST, seed=11)
        yardstick = distribution_under_random(auc_pr, y, n_draws=N_TEST, seed=11)
        assert old["mean"] - yardstick["mean"] > 0.15
        assert abs(new["mean"] - yardstick["mean"]) < 0.05

    def test_fails_the_historical_l_max_16_defect(self):
        """The declared fault: a lucky random detector beat a perfect one.

        More than a handful of draws is needed because it is a tail event: measured on 17 October 2026, on the 55-window series at prevalence 0.055, 0.65% of the random draws beat the perfect detector, and the first one arrives at draw 225 with the bench seed. With 500 draws it is caught.
        """
        def broken(scores, y_true):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return dilated_ap(strict_order(scores), y_true, l_max=16)

        rows = check_table(broken, prevalences=(0.05,), n_draws=500)
        assert rows[0]["perfect"] < rows[0]["random_max"], (
            "the historical defect no longer reproduces: perfect "
            f"{rows[0]['perfect']:.4f}, random max "
            f"{rows[0]['random_max']:.4f}"
        )
        out = violations(rows)
        assert any("does not tell them apart" in v for v in out), out

    def test_l_max_16_collapses_even_where_random_does_not_win(self):
        """At the other prevalences the fault shows as a closing margin.

        Random does not beat the perfect detector, but it gets right on top of it: the bench fails it anyway, and this is why the criterion is not just "the perfect detector wins".
        """
        def broken(scores, y_true):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return dilated_ap(scores, y_true, l_max=16)

        rows = check_table(broken, prevalences=(0.50,), n_draws=N_TEST)
        assert rows[0]["margin"] < PERFECT_OVER_RANDOM_MARGIN
        assert violations(rows)

    def test_fails_a_constant_metric(self):
        rows = check_table(lambda s, y: 0.5, n_draws=10)
        assert violations(rows)

    def test_fails_a_metric_with_flipped_sign(self):
        def flipped(scores, y_true):
            return vus_pr(-np.asarray(scores, dtype=float), y_true)

        rows = check_table(flipped, prevalences=(0.16,), n_draws=20)
        out = violations(rows)
        assert any("inverted" in v for v in out), out


class TestYardstickDoesNotDependOnRowOrder:
    """Adversarial check of 17 October 2026: the ties defect.

    The first draft of ``auc_pr`` was ``dilated_ap(l_max=0)``, which walks the points one by one in ``argsort`` order. Among equal scores the order is arbitrary, so the row order decided the number. It matters because real scores are often quantised, and the bench's inverted detector is 0/1, i.e. all ties.
    """

    def test_all_equal_scores_give_the_prevalence_not_one(self):
        """Before, it reached 1.0000 where the right answer is 0.4000."""
        y = np.array([0, 1, 0, 1, 0, 1, 0, 0, 1, 0])
        s = np.full(10, 0.5)
        assert auc_pr(s, y) == pytest.approx(float(y.mean()), abs=1e-12)

    def test_unchanged_by_permuting_rows(self):
        """Same set of pairs, different order, same number.

        Before: 42 distinct values over 50 permutations, from 0.3458 to 1.0000.
        """
        rng = np.random.default_rng(5)
        y = np.array([0, 1, 0, 1, 0, 1, 0, 0, 1, 0])
        s = np.full(10, 0.5)
        values = {round(auc_pr(s[p], y[p]), 12)
                  for p in (rng.permutation(10) for _ in range(50))}
        assert len(values) == 1, values

    def test_matches_sklearn_with_ties_too(self):
        """The test missing from the tie-free one: scores with few levels."""
        sk = pytest.importorskip("sklearn.metrics")
        rng = np.random.default_rng(31)
        y = check_series(55, 0.16)
        for levels in (2, 3, 5, 10):
            for _ in range(5):
                s = np.round(rng.uniform(0, 1, 55) * (levels - 1)) / (levels - 1)
                assert auc_pr(s, y) == pytest.approx(
                    sk.average_precision_score(y, s), abs=1e-12
                ), f"{levels} levels"

    def test_bench_inverted_is_worth_the_prevalence(self):
        """It was 0.0957 at prevalence 0.1636: the printed number was wrong."""
        y = check_series(55, 0.16)
        assert auc_pr(inverted_score(y), y) == pytest.approx(
            float(y.mean()), abs=1e-12
        )

    def test_without_ties_stays_as_before(self):
        """The link with dilated_ap stays true where there are no ties, and
        therefore the bench's random floor has not changed."""
        rng = np.random.default_rng(3)
        y = check_series(55, 0.16)
        for _ in range(10):
            s = rng.uniform(0, 1, 55)
            assert auc_pr(s, y) == pytest.approx(
                dilated_ap(s, y, l_max=0, saturation_warn_frac=1.0), abs=1e-12
            )

    def test_dilated_ap_still_wobbles(self):
        """Defect NOT fixed, written here so that it does not stay only in words.

        ``dilated_ap`` is public in ros2_anomaly/evaluation/__init__.py and still has the problem: whoever uses it on quantised scores gets a number decided by the row order. Fixing it would change every number already computed with it, so the decision does not belong to this file.
        """
        rng = np.random.default_rng(5)
        y = np.array([0, 1, 0, 1, 0, 1, 0, 0, 1, 0])
        s = np.full(10, 0.5)
        values = {round(dilated_ap(s[p], y[p], l_max=0, saturation_warn_frac=1.0), 6)
                  for p in (rng.permutation(10) for _ in range(50))}
        assert len(values) > 1, "defect gone: update this test"
        assert max(values) == pytest.approx(1.0), max(values)


class TestSyntheticSeriesRejectsShapesItCannotHold:
    """Before, it silently returned a shape different from the requested one."""

    def test_fewer_blocks_than_requested_is_an_error(self):
        # n=20 prevalence 0.90 with 2 blocks made a single one.
        with pytest.raises(ValueError, match="separate blocks"):
            check_series(20, 0.90, n_segments=2)

    def test_touching_an_edge_is_an_error(self):
        # n=10 with 5 blocks ended on the last point.
        with pytest.raises(ValueError, match="edge|separate blocks"):
            check_series(10, 0.30, n_segments=5)

    def test_the_36_calibration_shapes_all_pass(self):
        """The new check must not touch the grid on which
        CLEAN_FRACTION_FOR_BUFFER is calibrated."""
        for n in (30, 55, 120, 300):
            for prev in (0.05, 0.16, 0.50):
                for nseg in (1, 2, 3):
                    y = check_series(n, prev, nseg)
                    assert len(np.where(np.diff(y) == 1)[0]) + int(y[0] == 1) == nseg

    def test_zero_draws_is_a_readable_error(self):
        y = check_series(55, 0.16)
        with pytest.raises(ValueError, match="at least one draw"):
            distribution_under_random(auc_pr, y, n_draws=0)


class TestMarginBarCannotBeAskedEverywhere:
    """Criterion 1 failed AUC-PR itself where the prevalence is high.

    The margin between perfect and random cannot exceed 1 minus the floor. Measured on 17 October 2026 on the real run creep_lento_05 (900 windows, prevalence 0.801): AUC-PR floor 0.802, margin ceiling 0.198, against a bar of 0.30. No metric can pass it there.
    """

    def test_auc_pr_itself_no_longer_failed_at_high_prevalence(self):
        y = np.zeros(900, dtype=int)
        y[179:880] = 1  # the shape of creep_lento_05, prevalence 0.78
        assert y.mean() > 0.75
        rows = [_manual_row(auc_pr, y)]
        assert violations(rows) == [], violations(rows)
        assert unmeasurable_shapes(rows), "the shape had at least to be declared"
        # And the reason is structural, not the metric's: the margin ceiling
        # is 1 minus the floor, which here is already almost the prevalence.
        r = rows[0]
        assert r["auc_pr_perfect"] - r["auc_pr_random_mean"] < PERFECT_OVER_RANDOM_MARGIN

    def test_the_shape_is_stated_not_hidden(self):
        y = np.zeros(900, dtype=int)
        y[179:880] = 1
        text = " ".join(unmeasurable_shapes([_manual_row(auc_pr, y)]))
        assert "criterion 1 does not apply" in text
        assert "the margin cannot exceed" in text
        assert "AUC-PR floor" in text

    def test_where_the_bar_can_be_asked_the_criterion_stays(self):
        """The blind metric must stay failed at the bench prevalences."""
        rows = check_table(lambda s, y: 0.5, n_draws=10)
        assert unmeasurable_shapes(rows) == []
        assert violations(rows)


def _manual_row(metric, y, n_draws=40, seed=20261017):
    """A check row on given labels, not on synthetic series."""
    floor = distribution_under_random(metric, y, n_draws, seed)
    floor_auc = distribution_under_random(auc_pr, y, n_draws, seed)
    perfect = float(metric(perfect_score(y), y))
    return {
        "n": int(len(y)), "n_segments": 1, "prevalence": float(y.mean()),
        "n_positives": int(y.sum()), "perfect": perfect,
        "random_mean": floor["mean"], "random_max": floor["max"],
        "random_std": floor["std"],
        "random_standard_error": floor["std"] / np.sqrt(floor["n_draws"]),
        "inverted": float(metric(inverted_score(y), y)),
        "auc_pr_perfect": auc_pr(perfect_score(y), y),
        "auc_pr_random_mean": floor_auc["mean"],
        "margin": perfect - floor["mean"],
        "deviation_from_auc_pr": floor["mean"] - floor_auc["mean"],
    }


class TestSignCriterionKnowsWhenItCannotDecide:
    """Criterion 3 compares against the floor plus three standard errors.

    Measured on 17 October 2026 on n=900 with 2000 draws: the gap between the random floor and the inverted detector goes from +0.0059 at prevalence 0.16 to +0.0006 at prevalence 0.92, while the standard error of the bench at 200 draws is already 0.002. Without a band, at high prevalence the criterion was a coin toss.
    """

    def test_at_high_prevalence_does_not_invent_a_violation(self):
        y = np.zeros(900, dtype=int)
        y[100:800] = 1  # prevalence 0.778
        r = _manual_row(auc_pr, y, n_draws=40)
        assert r["inverted"] == pytest.approx(float(y.mean()), abs=1e-12)
        assert not any("inverted" in v for v in violations([r])), violations([r])

    def test_a_truly_flipped_sign_stays_failed(self):
        def flipped(scores, y_true):
            return vus_pr(-np.asarray(scores, dtype=float), y_true)

        rows = check_table(flipped, prevalences=(0.16,), n_draws=20)
        assert any("inverted" in v for v in violations(rows)), violations(rows)

    def test_band_does_not_cover_a_constant_metric(self):
        # Zero spread therefore zero band: the blind metric stays failed.
        rows = check_table(lambda s, y: 0.5, n_draws=10)
        assert rows[0]["random_standard_error"] == 0.0
        assert any("inverted" in v for v in violations(rows)), violations(rows)
