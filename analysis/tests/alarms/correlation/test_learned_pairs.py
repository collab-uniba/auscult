"""Learned column pairs: regression on synthetic cubes (expected digests computed by the code that produced the published
numbers, bit for bit on the kernels of the reference machine and within a tolerance elsewhere, see conftest.py) and the
behaviour of the pieces."""
import numpy as np
import pandas as pd
import pytest
from ros2_anomaly.detectors.broken_correlation import learned_pairs as LP

# expected digests, computed by the code that produced the published numbers on the same synthetic data
EXPECTED = {
    "learned_pairs_simulation_E0": {
        "bank": "72966ee3cd86ba032d21a03fe802a5dfe3e043368ae8dddd5dc6871c736c1fff",
        "scores": "d88cdfea67641c08fdc763f12d830449427613e013cfcc4873bb4f4dbbc3278d"
    },
    "learned_pairs_simulation_E1_0": {
        "bank": "47b228989b3ee5fe508e29be60909d012b104a4e69bbbd44221c6a2bfaeea741",
        "scores": "6c472d8edb157c4ea39826b901ea619c895cd1e5288b22310caf60faafdc0ccb"
    },
    "learned_pairs_simulation_frozen": {
        "bank": "3eb671a3c322b0b3fea0d26e755c7ad6dfaa57024155e0c53a8f3cbdefd7b905",
        "bonded": [
            44
        ]
    },
    "learned_pairs_tiago_E0": {
        "bank": "3f18bf4a65d99ad07fc202d63f9868be3f58df20d4d35f11271e2179fe025f37",
        "scores": "7101977ff23cdd6f72ad87d43e1f03a8196fc00c817cb7452bc6b23995a77c2c"
    },
    "learned_pairs_tiago_E1_0": {
        "bank": "08d55e4cc0edb83be5671586ce01c968aa0647f08bfe4bc11133b869ad8d8d4e",
        "scores": "85d439771bfe03c324994dc96edf0b2bc386eaf2583d39a23b7a9829547ea8b5"
    },
    "learned_pairs_tiago_frozen": {
        "bank": "50c311f313fd033bd567cc4c4006fd911a1fe1f649de9b17c3809cc2eb14dd86",
        "bonded": [
            43
        ]
    }
}


def bank_digest(model, digest):
    arrays = [np.array(sorted(model.learned_together), dtype=str)]
    for P in model.parts:
        if P.get("empty"):
            continue
        arrays += [np.array([f"{k[0]}|{k[1]}" for k in P["universe"]])] + [np.asarray(P[k]) for k in (
            "median", "scale", "a", "b", "cos", "sin", "within_spread", "common_mode_spread", "recordings", "sigma",
            "tail_quantiles")]
    return digest(arrays)


def bank_arrays(model):
    return bank_digest(model, lambda arrays: arrays)


@pytest.mark.parametrize("machine", ["tiago", "simulation"])
@pytest.mark.parametrize("excluded", [(0,), (1, 0)])
def test_regression_on_synthetic_cubes(cubes, machine, excluded, same_as_reference):
    machine_of = {r: c["machine"] for r, c in cubes.items()}
    fold = {r: c["fold"] for r, c in cubes.items()}
    training = [r for r in sorted(machine_of) if fold[r] not in excluded]
    to_score = sorted(r for r in machine_of if machine_of[r] == machine and fold[r] == excluded[0])
    useful = {s for r in to_score for s in cubes[r]["stable"].tolist()}
    model = LP.LearnedPairs(machine).fit(training, machine_of, cubes, nodes_to_score=useful)
    arrays = []
    for r in to_score:
        s, M = model.score(cubes[r])
        arrays += [np.asarray(s, np.float64), np.asarray(M, np.float32)]
    case = f"learned_pairs_{machine}_E{'_'.join(map(str, excluded))}"
    same_as_reference(f"{case}.bank", bank_arrays(model), EXPECTED[case]["bank"])
    same_as_reference(f"{case}.scores", arrays, EXPECTED[case]["scores"])


@pytest.mark.parametrize("machine", ["tiago", "simulation"])
def test_frozen_bank_on_synthetic_cubes(cubes, machine, same_as_reference):
    machine_of = {r: c["machine"] for r, c in cubes.items()}
    model = LP.LearnedPairs(machine).fit(sorted(machine_of), machine_of, cubes, nodes_to_score=None)
    expected = EXPECTED[f"learned_pairs_{machine}_frozen"]
    same_as_reference(f"learned_pairs_{machine}_frozen.bank", bank_arrays(model), expected["bank"])
    assert [P.get("bonded") for P in model.parts] == expected["bonded"]


def test_stable_name():
    assert LP.stable_name("/talker_55d9b16a4b6012") == "/talker"
    assert LP.stable_name("/talker_1790155317") == "/talker"
    assert LP.stable_name("/talker_55d9b") == "/talker_55d9b"


def test_recent_centre_uses_rows_48_to_24_back_and_falls_back_to_the_first_ones():
    rows = np.arange(120)
    e = np.arange(120, dtype=float)[:, None]
    c = LP.recent_centre(rows, e)
    assert c[100, 0] == np.median(np.arange(52, 76)) and c[30, 0] == np.median(np.arange(2, 22))


def test_evidence_grows_with_the_tail_and_is_zero_below_the_first_quantile():
    from scipy.stats import norm
    q = norm.ppf(1 - LP.TAIL_PROBABILITIES / 2)[:, None]
    z = np.array([[0.0], [1.0], [3.0], [10.0], [100.0]])
    ev = LP.evidence(z, q)[:, 0]
    assert ev[0] == 0.0 and np.all(np.diff(ev) > 0) and abs(ev[4] - ev[3] - 1.0) < 1e-12


def test_cube_masks_from_the_judged_rows():
    rows = pd.DataFrame(dict(window_id=np.repeat(np.arange(500, 560), 2), node_name=["/a", "/b"] * 60,
                             **{c: np.ones(120, np.float32) for c in LP.COLUMNS + LP.MACHINE_COLUMNS}))
    rows = rows[rows.window_id != 530]
    w = np.arange(24, 60)
    clean = w < 40
    c = LP.cube(LP.session_frame(rows), w, clean, w >= 45, long_clean=False)
    assert c["first_window"] == 500 and len(c["windows"]) == 60 and np.isnan(c["X"][30]).all()
    assert c["clean"][2:40].all() and not c["clean"][:2].any() and not c["clean"][40:].any()
    assert c["judged"].sum() == len(w) and c["fault"].sum() == 15
