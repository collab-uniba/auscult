"""Tests of the floors.

A wrong floor is worse than no floor, because it moves the zero of the scale without saying so. The tests therefore cover three things: that the stopwatch does not look at the data, that the random floor is reproducible from the seed, and that the N-Sigma does not overflow on the columns that are constant in the reference, which really exist in this dataset.
"""

from __future__ import annotations

import numpy as np
import pytest

from ros2_anomaly.config import CREEP_DATASET_DIR
from ros2_anomaly.evaluation.floors import (K_MAD, MIN_REFERENCE_SAMPLES, NO_DATA_SCORE, RANDOM_SEED, fit_n_sigma, floor_names, random_floor, stopwatch_floor, n_sigma_floor, null_floor, all_floors)


# --------------------------------------------------------------------------
# Null
# --------------------------------------------------------------------------

class TestNullFloor:
    def test_constant_and_as_long_as_needed(self):
        p = null_floor(7)
        assert len(p) == 7
        assert len(np.unique(p)) == 1

    def test_orders_nothing(self):
        p = null_floor(50)
        assert np.ptp(p) == 0.0

    def test_non_positive_n_is_an_error(self):
        with pytest.raises(ValueError):
            null_floor(0)


# --------------------------------------------------------------------------
# Random
# --------------------------------------------------------------------------

class TestRandomFloor:
    def test_same_seed_gives_same_floor(self):
        assert np.array_equal(random_floor(100, 42), random_floor(100, 42))

    def test_different_seeds_give_different_floors(self):
        assert not np.array_equal(random_floor(100, 1), random_floor(100, 2))

    def test_default_seed_is_the_declared_one(self):
        expected = np.random.default_rng(RANDOM_SEED).random(20)
        assert np.array_equal(random_floor(20), expected)

    def test_lies_in_zero_one(self):
        p = random_floor(1000)
        assert p.min() >= 0.0 and p.max() < 1.0


# --------------------------------------------------------------------------
# Stopwatch
# --------------------------------------------------------------------------

class TestStopwatchFloor:
    def test_follows_the_repository_convention(self):
        # ros2_anomaly/pipeline/step_multi_method.py uses np.arange(n).
        assert np.array_equal(stopwatch_floor(5), np.arange(5, dtype=float))

    def test_depends_only_on_position(self):
        # Two calls with the same length give the same score, whatever the
        # data contain: the stopwatch does not receive them.
        assert np.array_equal(stopwatch_floor(30), stopwatch_floor(30))

    def test_strictly_increasing(self):
        assert np.all(np.diff(stopwatch_floor(40)) > 0)

    def test_normalised_is_a_monotone_transform(self):
        raw = stopwatch_floor(25)
        norm = stopwatch_floor(25, normalised=True)
        assert norm[0] == 0.0 and norm[-1] == 1.0
        # Same ordering: every rank metric gives the same number.
        assert np.array_equal(np.argsort(raw), np.argsort(norm))

    def test_single_window_does_not_divide_by_zero(self):
        assert stopwatch_floor(1, normalised=True).tolist() == [0.0]


# --------------------------------------------------------------------------
# N-Sigma: the estimate on the reference
# --------------------------------------------------------------------------

class TestFitNSigma:
    def test_centre_and_scale_of_a_known_gaussian(self):
        rng = np.random.default_rng(20261017)
        ref = rng.normal(10.0, 2.0, (5000, 1))
        r = fit_n_sigma(ref)
        assert r.centres[0] == pytest.approx(10.0, abs=0.1)
        assert r.scales[0] == pytest.approx(2.0, rel=0.05)
        assert r.scale_method == ["mad"]

    def test_median_withstands_a_startup_transient(self):
        """The reference of this project contains the node start-ups."""
        col = np.full(100, 5.0)
        col[:5] = 500.0  # transient
        r = fit_n_sigma(col.reshape(-1, 1))
        assert r.centres[0] == 5.0

    def test_zero_mad_falls_back_to_iqr(self):
        # More than half the samples identical: MAD = 0, IQR not.
        col = np.array([0.0] * 12 + [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        r = fit_n_sigma(col.reshape(-1, 1))
        assert r.scale_method == ["iqr"]
        assert r.scales[0] > 0.0
        assert 0 in r.used_columns.tolist()

    def test_constant_column_is_discarded_instead_of_exploding(self):
        r = fit_n_sigma(np.full((50, 1), 3.0))
        assert r.used_columns.size == 0
        assert r.discarded_columns.tolist() == [0]
        assert "constant" in r.discard_reasons[0]

    def test_too_short_column_is_discarded_with_the_reason(self):
        short = np.full((MIN_REFERENCE_SAMPLES - 1, 1), np.nan)
        short[0, 0] = 1.0
        r = fit_n_sigma(short)
        assert r.discarded_columns.tolist() == [0]
        assert "finite samples" in r.discard_reasons[0]

    def test_reference_nans_do_not_enter_the_estimate(self):
        col = np.concatenate([np.full(50, 4.0), np.full(50, np.nan)])
        col[:10] = 1.0
        r = fit_n_sigma(col.reshape(-1, 1))
        assert r.centres[0] == 4.0

    def test_consistency_constant_is_applied(self):
        col = np.array([-1.0] * 25 + [1.0] * 25)  # MAD = 1 exactly
        r = fit_n_sigma(col.reshape(-1, 1))
        assert r.scales[0] == pytest.approx(K_MAD)


# --------------------------------------------------------------------------
# N-Sigma: the score
# --------------------------------------------------------------------------

class TestNSigmaFloor:
    def test_score_is_the_largest_normalised_deviation(self):
        ref = np.tile(np.array([[0.0, 0.0]]), (40, 1))
        ref[:, 0] = np.linspace(-1.0, 1.0, 40)
        ref[:, 1] = np.linspace(-2.0, 2.0, 40)
        r = fit_n_sigma(ref)
        x = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        p = n_sigma_floor(x, r)
        assert p.score[0] < p.score[1]
        assert p.culprit_column[1] == 0
        assert p.culprit_column[2] == 1

    def test_two_tailed_by_default(self):
        ref = np.random.default_rng(1).normal(0.0, 1.0, (500, 1))
        p = n_sigma_floor(np.array([[-8.0], [8.0]]), ref)
        assert p.score[0] == pytest.approx(p.score[1], rel=0.05)

    def test_above_only_ignores_downward_deviations(self):
        ref = np.random.default_rng(1).normal(0.0, 1.0, (500, 1))
        p = n_sigma_floor(np.array([[-8.0], [8.0]]), ref, above_only=True)
        assert p.score[0] == 0.0
        assert p.score[1] > 5.0
        assert p.culprit_column[0] == -1

    def test_constant_reference_column_does_not_give_infinity(self):
        """The case that in the project had made a model win.

        A column whose deviation in the reference is zero would give a deviation divided by zero. It is discarded, and the score is decided by the others.
        """
        ref = np.column_stack([np.full(50, 7.0), np.random.default_rng(2).normal(0, 1, 50)])
        x = np.array([[999.0, 0.0]])
        p = n_sigma_floor(x, ref)
        assert np.isfinite(p.score).all()
        assert p.reference.discarded_columns.tolist() == [0]
        assert p.culprit_column[0] == 1

    def test_window_without_any_data_does_not_cry_anomaly(self):
        ref = np.random.default_rng(3).normal(0.0, 1.0, (50, 2))
        x = np.array([[np.nan, np.nan], [5.0, 0.0]])
        p = n_sigma_floor(x, ref)
        assert p.score[0] == NO_DATA_SCORE
        assert p.culprit_column[0] == -1
        assert p.no_data_indices.tolist() == [0]
        assert np.isfinite(p.score).all()

    def test_missing_column_does_not_take_the_vote_from_the_others(self):
        ref = np.random.default_rng(4).normal(0.0, 1.0, (50, 2))
        x = np.array([[np.nan, 6.0]])
        p = n_sigma_floor(x, ref)
        assert p.score[0] > 4.0
        assert p.culprit_column[0] == 1

    def test_all_columns_discarded_give_a_flat_score(self):
        ref = np.full((50, 2), 1.0)
        p = n_sigma_floor(np.random.default_rng(5).normal(0, 1, (10, 2)), ref)
        assert np.all(p.score == NO_DATA_SCORE)
        assert np.all(p.culprit_column == -1)

    def test_different_number_of_columns_is_an_error(self):
        ref = np.random.default_rng(6).normal(0.0, 1.0, (50, 3))
        with pytest.raises(ValueError):
            n_sigma_floor(np.zeros((4, 2)), ref)

    def test_accepts_an_already_fitted_reference(self):
        ref = np.random.default_rng(7).normal(0.0, 1.0, (50, 2))
        fitted = fit_n_sigma(ref)
        x = np.random.default_rng(8).normal(0.0, 1.0, (10, 2))
        a = n_sigma_floor(x, fitted).score
        b = n_sigma_floor(x, ref).score
        assert np.array_equal(a, b)

    def test_single_column_passes_as_vector(self):
        ref = np.random.default_rng(9).normal(0.0, 1.0, 100)
        p = n_sigma_floor(np.array([0.0, 7.0]), ref)
        assert p.score[1] > p.score[0]

    def test_separates_a_ramp_from_clean(self):
        """The proof that the trivial floor really does its job."""
        rng = np.random.default_rng(20261017)
        ref = rng.normal(10.0, 1.0, (200, 1))
        clean = rng.normal(10.0, 1.0, (100, 1))
        ramp = (10.0 + np.linspace(0.0, 20.0, 100)).reshape(-1, 1)
        fitted = fit_n_sigma(ref)
        s_clean = n_sigma_floor(clean, fitted).score
        s_ramp = n_sigma_floor(ramp, fitted).score
        assert s_ramp[-1] > 10.0 * np.median(s_clean)


# --------------------------------------------------------------------------
# All together
# --------------------------------------------------------------------------

class TestAllFloors:
    def test_without_data_gives_the_three_that_need_none(self):
        p = all_floors(30)
        assert set(p) == {"constant_null", "random", "clock"}
        assert all(len(v) == 30 for v in p.values())

    def test_with_data_and_reference_adds_n_sigma(self):
        rng = np.random.default_rng(20261017)
        ref = rng.normal(0.0, 1.0, (100, 3))
        x = rng.normal(0.0, 1.0, (30, 3))
        p = all_floors(30, x=x, reference=ref)
        assert set(p) == set(floor_names())
        assert all(len(v) == 30 for v in p.values())

    def test_inconsistent_length_is_an_error(self):
        rng = np.random.default_rng(1)
        with pytest.raises(ValueError):
            all_floors(30, x=rng.normal(0, 1, (29, 2)),
                       reference=rng.normal(0, 1, (50, 2)))

    def test_names_are_those_already_used_in_the_repository(self):
        # "constant_null" and "clock" are the names the outputs of the launch
        # carry: renaming them would break the comparison with those outputs.
        assert "constant_null" in floor_names()
        assert "clock" in floor_names()
        assert floor_names(with_n_sigma=False) == [
            "constant_null", "random", "clock"
        ]


# --------------------------------------------------------------------------
# On the real data
# --------------------------------------------------------------------------

DS_CREEP = CREEP_DATASET_DIR

NON_NUMERIC = {"window_start", "window_end", "window_id", "node_name"}
REAL_RAMPS = {"creep_slow_05": (179, 899), "creep_fast_10": (119, 359)}


def _real_run(name: str):
    """Test matrix, clean reference, labels and column names."""
    pd = pytest.importorskip("pandas")
    w0, w1 = REAL_RAMPS[name]
    base = DS_CREEP / "sessions"
    test = pd.read_csv(base / f"{name}__test" / "aggregated_000.csv")
    pre = pd.read_csv(base / f"{name}__pre" / "aggregated_000.csv")
    columns = [c for c in test.columns if c not in NON_NUMERIC]
    g = test[test.node_name == "/creeping_node"].sort_values("window_id")
    p = pre[pre.node_name == "/creeping_node"].sort_values("window_id")
    wid = g.window_id.to_numpy()
    y = ((wid >= w0) & (wid <= w1)).astype(int)
    return g[columns].to_numpy(float), p[columns].to_numpy(float), y, columns


@pytest.mark.skipif(not DS_CREEP.exists(), reason="creep dataset (experiments/dataset_creep) missing")
class TestOnRealData:
    def test_constant_reference_columns_are_discarded(self):
        """The case the discarding exists for: stalled counters of a probe.

        Without the discarding these four columns would divide by zero, and in this project it has already happened that the winner of a bench was decided by a column with zero deviation in the reference.
        """
        for name in REAL_RAMPS:
            _, ref, _, columns = _real_run(name)
            r = fit_n_sigma(ref)
            discarded = {columns[i] for i in r.discarded_columns}
            assert discarded == {"cb_count", "pub_count", "io_write_kbs", "r_pub_cb"}

    def test_score_stays_finite_on_all_windows(self):
        for name in REAL_RAMPS:
            x, ref, _, _ = _real_run(name)
            p = n_sigma_floor(x, ref)
            assert np.isfinite(p.score).all()

    def test_stopwatch_beats_n_sigma_on_these_two_runs(self):
        """The uncomfortable result, measured on 17 October 2026.

        The ramp occupies the tail of the recording, so "later = more anomalous" is almost a perfect classifier and the floor that opens no column beats the one that opens them all. It is not a defect of the N-Sigma: it is the reason the stopwatch must always be reported.
        """
        from ros2_anomaly.evaluation.vus_pr import vus_pr

        for name in REAL_RAMPS:
            x, ref, y, _ = _real_run(name)
            floors = all_floors(len(y), x=x, reference=ref)
            v = {k: vus_pr(s, y) for k, s in floors.items()}
            assert v["clock"] > 0.95
            assert v["clock"] > v["n_sigma"]
            assert v["n_sigma"] > v["constant_null"]

    def test_null_measures_the_prevalence_not_zero(self):
        """On these runs the blind model scores a lot: the prevalence is high."""
        from ros2_anomaly.evaluation.vus_pr import vus_pr

        x, ref, y, _ = _real_run("creep_slow_05")
        assert y.mean() > 0.75
        assert vus_pr(null_floor(len(y)), y) > 0.75

    def test_without_machine_columns_the_culprit_becomes_the_injected_one(self):
        """Machine columns are replicated on every node and dominate.

        With all the columns the largest deviation of the slow ramp comes from ``global_ram_avail_mb``, which belongs to the host and not to the node. Removing the five machine quantities, the culprit becomes ``cpu_pct_mean``, which is the column actually injected.
        """
        machine = {
            "global_cpu_pct", "global_ram_pct", "global_ram_avail_mb",
            "load_avg_1m", "load_avg_5m",
        }
        x, ref, y, columns = _real_run("creep_slow_05")
        kept = [i for i, c in enumerate(columns) if c not in machine]

        everything = n_sigma_floor(x, ref)
        inside = everything.culprit_column[y == 1]
        winner = columns[np.bincount(inside[inside >= 0]).argmax()]
        assert winner == "global_ram_avail_mb"

        node_only = n_sigma_floor(x[:, kept], ref[:, kept])
        inside2 = node_only.culprit_column[y == 1]
        kept_names = [columns[i] for i in kept]
        winner2 = kept_names[np.bincount(inside2[inside2 >= 0]).argmax()]
        assert winner2 == "cpu_pct_mean"


# --------------------------------------------------------------------------
# Adversarial check of 17 October 2026: cases the author had not tried
# --------------------------------------------------------------------------

class TestAdversarialCheck:
    """Edge cases found by rereading the module against it, not in its favour."""

    def test_overflowing_deviation_does_not_become_the_lowest_score(self):
        """The worst defect found: the most anomalous window was worth 0.0.

        With a denormal scale in the reference the ratio overflows to +inf, and the hole mask, which looked at the ratio instead of the input, mistook it for missing data.
        """
        ref = np.zeros((20, 1))
        ref[10:, 0] = 5e-324
        p = n_sigma_floor(np.array([[0.0], [1e300]]), ref)
        assert np.isfinite(p.score).all()
        assert p.score[1] > p.score[0]
        assert p.score[1] == np.finfo(float).max
        assert p.culprit_column[1] == 0
        assert p.no_data_indices.tolist() == []

    def test_downward_overflow_does_not_become_an_anomaly_with_above_only(self):
        ref = np.zeros((20, 1))
        ref[10:, 0] = 5e-324
        p = n_sigma_floor(np.array([[-1e300]]), ref, above_only=True)
        assert p.score[0] == 0.0
        assert p.culprit_column[0] == -1

    def test_non_finite_input_stays_a_hole(self):
        """+inf in the data is not a measurement: it stays out, like NaN."""
        ref = np.random.default_rng(11).normal(0.0, 1.0, (200, 1))
        p = n_sigma_floor(np.array([[0.1], [np.inf], [np.nan]]), ref)
        assert p.score[1] == NO_DATA_SCORE
        assert p.score[2] == NO_DATA_SCORE
        assert p.no_data_indices.tolist() == [1, 2]

    def test_culprit_on_equal_deviation_is_the_first_column(self):
        ref = np.tile(np.random.default_rng(13).normal(0, 1, (100, 1)), (1, 3))
        p = n_sigma_floor(np.full((1, 3), 7.0), ref)
        assert p.culprit_column[0] == 0

    def test_misspelt_stopwatch_is_an_error(self):
        """Before, any string other than 'normalised' gave the index."""
        with pytest.raises(ValueError):
            all_floors(5, stopwatch="normalized")
        assert np.array_equal(
            all_floors(5, stopwatch="normalised")["clock"],
            stopwatch_floor(5, normalised=True),
        )

    def test_one_window_reference_discards_everything_and_says_so(self):
        r = fit_n_sigma(np.array([[1.0, 2.0]]))
        assert r.used_columns.size == 0
        assert "finite samples" in r.discard_reasons[0]
        p = n_sigma_floor(np.array([[99.0, 99.0]]), r)
        assert np.all(p.score == NO_DATA_SCORE)

    def test_random_floor_is_a_sample_of_one(self):
        """A single seed is not a floor: the band is wide.

        MEASURED on 17 October 2026 on labels with prevalence 0.80 and 900 windows, i.e. the shape of creep_lento_05. Here only the direction is checked again, i.e. that the spread across seeds is not negligible compared with the gap being sought between a model and its floor.
        """
        from ros2_anomaly.evaluation.vus_pr import vus_pr

        y = np.zeros(900, dtype=int)
        y[179:900] = 1
        v = np.array([vus_pr(random_floor(900, s), y) for s in range(60)])
        assert v.max() - v.min() > 0.03
        assert v.std() > 0.005


class TestAdversarialCheckOnRealData:
    """The same doubts, on the two real recordings."""

    @pytest.mark.skipif(not DS_CREEP.exists(), reason="creep dataset (experiments/dataset_creep) missing")
    def test_declared_seed_is_a_low_floor_not_the_typical_one(self):
        """MEASURED on 17 October 2026: 0.789 against a median of 0.807.

        The seed 20261017 falls in the low tail of its distribution, so the number declared in the table is easier to beat than the typical random floor. The band is needed, not the draw.
        """
        from ros2_anomaly.evaluation.vus_pr import vus_pr

        _, _, y, _ = _real_run("creep_slow_05")
        n = len(y)
        declared = vus_pr(random_floor(n), y)
        band = np.array([vus_pr(random_floor(n, s), y) for s in range(120)])
        assert declared < np.median(band)
        assert vus_pr(null_floor(n), y) < np.percentile(band, 90)
