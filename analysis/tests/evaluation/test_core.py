"""Tests of the calibration, the persistence rules, the episodes, the intervals and the measures at k on synthetic data.

The expected values were computed once by the code that produced the numbers of the paper, on the same synthetic data
built here with the same seed; every comparison is exact.
"""
import numpy as np
import pytest

from ros2_anomaly.evaluation import episodes as EP, intervals as IV, measures_at_k as MK, operating_points as OP, persistence as PE

NAN, INF = float("nan"), float("inf")
EXPECTED = {'S11_0_cal': [8.212974183968884, 4.829614318394933, 42.71412568933825, 0.02857142857142857, 639.9999999999999],
 'S11_0_caso': [2.857142857142857, 12.972145131122181, 50.04464285714286, 98.61607142857143],
 'S11_0_casuale': [5.131688281517508, 18.272102052381506],
 'S11_0_corrette': [-0.005051725973415001, -0.005323419517009091, -0.1441004136029413],
 'S11_0_curva': [5.065306511969815, 2.8032964566229643, 43.045479910714285],
 'S11_0_misure': [-0.5051725973414992, -0.5323419517009074, -14.410041360294132],
 'S11_1_cal': [10.322036526829763, 6.642644228827042, 49.86049453318857, 0.0735632183908046, 640.0000000000002],
 'S11_1_caso': [7.356321839080458, 26.447562191804728, 50.114942528735625, 96.43678160919539],
 'S11_1_casuale': [11.827076877737323, 33.77035170280683],
 'S11_1_corrette': [0.09288946974997118, 0.11197776456566315, -0.013725186104218108],
 'S11_1_curva': [13.86537604081592, 9.494116256564304, 49.47916666666667],
 'S11_1_misure': [9.288946974997119, 11.197776456566315, -1.3725186104218248],
 'S11_2_cal': [16.98644407991328, 11.838219816958715, 67.61554621848714, 0.014492753623188406, 140.0000000000005],
 'S11_2_caso': [1.449275362318841, 7.486101471266318, 50.103519668737064, 99.37888198757764],
 'S11_2_casuale': [2.72296643670511, 11.195285816882604],
 'S11_2_corrette': [0.42244263973653867, 0.37821323010846897, 0.373349339735894],
 'S11_2_curva': [6.302035400358326, 3.732482864587007, 68.50044365572315],
 'S11_2_misure': [42.24426397365387, 37.8213230108469, 37.3349339735894],
 'S11_attesi': [[26.58228076603532, 19.978661367769956, 97.5], [8.477738781138289, 5.0, 50.0]],
 'S3': [112.0, 89.0, 109.0, 100.0],
 'S4_CU': [0.9809632883025183, 0.9224473111762268, 0.6782435037163954, 0.40210601311325883],
 'S4_CU_k': 1.6018049044193137,
 'S4_K23': [6.1501766302366825, 5.905050932159543, 5.1423233496021306, 3.979051695381386],
 'S4_K23_k': 1.6018049044193137,
 'S4_K36': [5.360174326067961, 5.151992096702363, 4.710230585527063, 3.6900189442845965],
 'S4_K36_k': 1.6018049044193137,
 'S4_S': [9.193003753866414, 8.675651858581531, 8.183168516816204, 6.191164331857472],
 'S4_S_k': 1.6018049044193137,
 'S5_sums': {'CU': [0, 0, 0, 0, 0], 'K23': [0, 0, 0, 0, 0], 'K36': [0, 0, 0, 0, 0], 'S': [0, 0, 0, 0, 0]},
 'S8_bca': [-1.8310799520679208, 2.08926438824143],
 'S8_clopper_0_10': [0.0, 0.3084971078187607],
 'S8_clopper_10_10': [0.6915028921812392, 1.0],
 'S8_clopper_1_2': [0.01257911709342505, 0.9874208829065749],
 'S8_clopper_33_34': [0.8467323304396823, 0.9992556357653097],
 'S8_clopper_3_10': [0.06673951117773447, 0.6524528500599973],
 'S8_clopper_7_34': [0.0870213054581271, 0.3789777485396833],
 'S8_cp_0_10': [0.0, 0.3084971078187607],
 'S8_cp_10_10': [0.6915028921812392, 1.0],
 'S8_cp_1_2': [0.01257911709342505, 0.9874208829065749],
 'S8_cp_33_34': [0.8467323304396823, 0.9992556357653097],
 'S8_cp_3_10': [0.06673951117773447, 0.6524528500599973],
 'S8_cp_7_34': [0.0870213054581271, 0.3789777485396833],
 'S8_garwood_0_3.5': [0.0, 1.0539655583182672],
 'S8_garwood_12_41.7': [0.14869484673194766, 0.5026759004358983],
 'S8_garwood_1_3.5': [0.007233659424082822, 1.591898111696828],
 'S8_garwood_250_98.25': [2.2388600064217536, 2.8802819851635224],
 'S8_gw_0_3.5': [0.0, 1.0539655583182672],
 'S8_gw_12_41.7': [0.14869484673194766, 0.5026759004358983],
 'S8_gw_1_3.5': [0.007233659424082822, 1.591898111696828],
 'S8_gw_250_98.25': [2.2388600064217536, 2.8802819851635224],
 'S8_pct': [-2.012774544671777, 1.8577048941553105],
 'S8_wmedian': [0.05002736382658119, 1.5]}


def synthetic():
    rng = np.random.default_rng(20261127)
    s = rng.normal(size=(6, 400))
    s[0, 10] = np.nan
    s[1, 20] = np.inf
    s[2, 30] = -np.inf
    seq = [rng.gamma(2.0, 1.0, size=int(rng.integers(60, 400))) for _ in range(5)]
    for x in seq[:2]:
        x[rng.integers(0, len(x), 3)] = np.round(x[rng.integers(0, len(x), 3)], 1)
    B = rng.random((4, 500)) < 0.3
    lists = []
    for _ in range(3):
        P, N = int(rng.integers(5, 40)), int(rng.integers(50, 1500))
        sc = np.round(rng.normal(size=P + N) + np.r_[np.full(P, 1.0), np.zeros(N)], int(rng.integers(1, 4)))
        tp = np.r_[rng.random(P) < 0.7, np.zeros(N, bool)]
        lists.append((sc, tp, P))
    return s, seq, B, lists


EXACT = True     # set for every test by `_reference_mode` below


@pytest.fixture(autouse=True)
def _reference_mode(reference):
    """Bit for bit on the reference machine, within 1e-9 elsewhere (tests/conftest.py, `reference`)."""
    global EXACT
    EXACT = reference.exact


def same(a, b):
    if EXACT:
        np.testing.assert_array_equal(np.asarray(a, float), np.asarray(b, float))
    else:
        np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-9, atol=1e-9, equal_nan=True)


def test_episodes_calibration_and_online_rules():
    s, seq, B, _ = synthetic()
    same(EP.equivalent_episodes(B), EXPECTED["S3"])
    for rule in ("S", "K23", "K36", "CU"):
        th, k = OP.calibrate(seq, rule)
        same(th, EXPECTED[f"S4_{rule}"])
        same(k, EXPECTED[f"S4_{rule}_k"])
        p = PE.OnlineRule(rule, np.r_[th, np.inf], k)
        same(np.array([p.window(x) for x in s[4]]).sum(0), EXPECTED["S5_sums"][rule])


def test_intervals():
    for x, n in [(0, 10), (3, 10), (10, 10), (7, 34), (1, 2), (33, 34)]:
        same(IV.clopper_pearson(x, n), EXPECTED[f"S8_cp_{x}_{n}"])
        same(IV.clopper_pearson(x, n), EXPECTED[f"S8_clopper_{x}_{n}"])
    for e, t in [(0, 3.5), (1, 3.5), (12, 41.7), (250, 98.25)]:
        same(IV.garwood(e, t), EXPECTED[f"S8_gw_{e}_{t}"])
        same(IV.garwood(e, t), EXPECTED[f"S8_garwood_{e}_{t}"])


def test_measures_at_k():
    _, _, _, lists = synthetic()
    for i, (sc, tp, P) in enumerate(lists):
        N = len(sc) - P
        pos = np.r_[np.ones(P, bool), np.zeros(N, bool)]
        f1, pr, rc = MK.ranking_areas(sc, tp, P)
        same([f1, pr, rc], EXPECTED[f"S11_{i}_curva"])
        same(MK.chance_and_ideal_f1(P, N), EXPECTED[f"S11_{i}_casuale"])
        same(MK.chance_and_perfect(P, N), EXPECTED[f"S11_{i}_caso"])
        u = MK.corrected_for_chance(sc, pos, tp, scale="unit")
        same([u["AUF1"], u["AUP"], u["AUR"]], EXPECTED[f"S11_{i}_corrette"])
        same(MK.calibrated_areas(sc, tp, pos), EXPECTED[f"S11_{i}_cal"])
        m = MK.corrected_for_chance(sc, pos, tp, scale="percent")
        same([m["AUF1"], m["AUP"], m["AUR"]], EXPECTED[f"S11_{i}_misure"])
    same(np.array(MK.calibrated_expected()), EXPECTED["S11_attesi"])
