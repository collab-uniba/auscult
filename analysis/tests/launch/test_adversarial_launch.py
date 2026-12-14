"""Adversarial tests of the independent review, synthetic data only (blocks 900+). Adapted
ONLY where the decisions of the review change the interface:
- A and E: the configuration declares the model fitted on the run (decision D2), otherwise source_from_data refuses
  the file before even looking at the runs;
- D: a null without protocol does not enter the bar because the selection stops (decision D5), instead of discarding
  it silently.
B and C are identical to the original."""
import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.orchestration.launch import meter, selection
from tests.launch import synthetic_launch as S
from tests.launch import test_selection as TS


def _per_split_test():
    per = S.perimeter()
    return per, S.assignment(per)


def test_A_forbidden_block_in_the_same_boot_enters_the_meter():
    """The perimeter declares 941 as test of the split of r238 (per block). If the folds.json of the dataset puts
    blocco941 in the same boot as a development block, the run MUST stay out."""
    per, assignment = _per_split_test()
    idx, k = meter.build_index(assignment)
    assert 941 in per["machines"]["r238"]["division_test"]
    d, man, run_boot = S.universe(assignment, "good")
    boot0 = "boot_r238_00"
    # forbidden run: clean data with a huge peak
    clean = np.zeros(360); clean[[50, 100, 150]] = 1e6
    extra, mr = S.synthetic_run("block941__run_01", "callback_slowdown", clean=clean, fault=5.0)
    f, dropped = meter.source_from_data("x", S.merge([d, extra]), S.INFO, dict(man, **{"block941__run_01": mr}),
                                        dict(run_boot, **{"block941__run_01": boot0}), idx, fitted_on_run=True)
    kept = [r for r in f.segs if r["run"] == "block941__run_01"]
    # the property that must hold: a block forbidden by the perimeter never enters
    assert not kept, f"LEAK: blocco941 (division_test) kept in fold {kept[0]['fold']}"


def test_B_supervised_without_fold_training_passes_silently():
    assignment = S.assignment()
    idx, k = meter.build_index(assignment)
    base = S.source(assignment, "good")
    sup = meter.Source("sup_without_fold", base.segs, None, True)
    for sch in meter.schemes(5):
        sel, err = meter.choose_sources([sup], "simulation", sch)
        assert err is not None or any(sel[3].values()), f"LEAK: supervised without folds, scheme {sch[:3]} without flags"


def test_C_flags_not_discarded_by_the_selection():
    pr, pg = TS.tables(TS.SPEC)
    pg["judged_in_training"] = pg.configuration == "A"
    pg["calibration_sees_judged"] = pg.configuration == "A"
    pr, pg = selection.prepare(pr, pg)
    t = selection.table(pr, pg, 1 / 3, "catch")
    st = selection.choose(t, "Step")
    assert st["choice"] != "A|S", "A has judged_in_training/calibration_sees_judged and is chosen all the same"


def test_D_null_without_protocol_enters_the_bar():
    spec = dict(TS.SPEC)
    spec["random_P1"] = dict(model="random", role="null", rip={0: TS._same((9, 10, 0), (9, 10, 0))})
    pr, pg = TS.tables(spec)
    for d in (pr, pg):
        d.loc[d.configuration == "random_P1", "protocol"] = np.nan
    with pytest.raises(SystemExit, match="protocol"):
        selection.prepare(pr, pg)
    # and without the empty null the bar is the one of the P0 nulls
    pr, pg = TS.tables(TS.SPEC)
    pr, pg = selection.prepare(pr, pg)
    st = selection.choose(selection.table(pr, pg, 1 / 3, "catch"), "Step")
    assert st["bars"]["simulation"] == 2.0


@pytest.mark.parametrize("e", range(5))
@pytest.mark.parametrize("m", ["simulation", "r238"])
def test_E_held_out_fold_on_one_machine_invariant(e, m):
    """I perturb scores, type and instants of fold e on ONE machine: the inner loop of e is identical to the bit,
    on both machines; and the runs outside the perimeter with huge scores change nothing."""
    assignment = S.assignment()
    idx, k = meter.build_index(assignment)

    def judgements(perturb):
        d, man, run_boot = S.universe(assignment, "mean", seed=5)
        if perturb:
            rng = np.random.default_rng(123)
            for run, boot in run_boot.items():
                mm, f = idx[boot]
                if mm == m and f == e:
                    msk = d["run"] == run
                    d["score"][msk] = rng.uniform(0, 100, msk.sum())
                    man[run] = dict(man[run], start_seconds=600.0, end_seconds=900.0, anomaly_type="corr_publish_ratio")
            ex, mr = S.synthetic_run("block990__run_01", "callback_slowdown", clean=1e6, fault=0.0)
            d = S.merge([d, ex]); man["block990__run_01"] = mr; run_boot["block990__run_01"] = "sigillata"
        so, _ = meter.source_from_data("x", d, S.INFO, man, run_boot, idx, fitted_on_run=True)
        g, r = meter.evaluate([so], k, dict(configuration="c", repetition=0), point_values=(1 / 6, 1 / 3),
                              rules=("S", "CU", "K36"))
        return pd.DataFrame(g), pd.DataFrame(r)

    g0, r0 = judgements(False)
    g1, r1 = judgements(True)
    sel = lambda x: x[(x.schema == "inner") & (x.outer_fold == e)].reset_index(drop=True)
    pd.testing.assert_frame_equal(sel(g0), sel(g1))
    pd.testing.assert_frame_equal(sel(r0), sel(r1))
    # and the outer judgement of e on m really changes (the perturbation bites)
    ext = lambda x: x[(x.schema == "outer") & (x.outer_fold == e) & (x.machine == m)].reset_index(drop=True)
    assert not ext(r0)[["catch", "type"]].equals(ext(r1)[["catch", "type"]])
    # and the outer judgement of the OTHER folds was touched only through the calibration (that is, it changes:
    # fold e is in T)
