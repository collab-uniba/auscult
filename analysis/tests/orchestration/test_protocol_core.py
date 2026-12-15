"""Tests of the protocol core and of the plan generator.

WHY THESE AND NOT OTHERS
------------------------
Every test in here corresponds to a mistake the project has already made or was one step away from making:

  test_split_without_overlaps            the fold per block put the same boot in training and in test
  test_leak_checks_bite                  the checks must fail on a broken split, not only pass on a sound one
  test_test_pre_never_in_calibration     the __pre is clean and tempting, and it is the trap of the campaign protocol 2.3
  test_class_coverage                    the Slow Drift class sits on 4 boots in C1: an inner fold blind to the class
                                         chooses at random
  test_not_runnable_cell                 a cell on insufficient material does not fail, it produces a plausible
                                         number, and that is the worst fault
  test_plan_deterministic                the resume skips the work done by comparing signatures: signatures that
                                         change between two generations make it useless
  test_declared_cardinality              a grid changed without updating the count is a grid nobody recounted
  test_distinct_signatures               two different cells with the same signature make work be skipped: found for
                                         real on transformer_encoder_masked_tail

HOW TO RUN IT
-------------
    python -m pytest -q tests/orchestration/test_protocol_core.py

The file name does not match pytest's default `test_*.py` pattern, so the file must be named on the command line.
The assertions on messages check the Italian text that the code writes into plans and rows, on purpose.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace

import pytest
import yaml

from ros2_anomaly.config import CAMPAIGN_DIR, REPO_ROOT
from ros2_anomaly.orchestration import protocol  # noqa: E402
from ros2_anomaly.orchestration import plan  # noqa: E402

DATASETS = ("C1_sim", "C2_robot", "C3_sim_robot")


# The benches are read once: boot_map opens the raw archive for every baseline, and redoing it for every test is wasted
# time.
@pytest.fixture(scope="module")
def benches():
    return {d: protocol.load_boots(protocol.DATASET_ROOT / d) for d in DATASETS}


@pytest.fixture(scope="module")
def inventory():
    return yaml.safe_load(plan.MODELS_YAML.read_text())


# ------------------------------------------------------------------ split
def test_split_without_overlaps(benches):
    """No boot in two sets at once, on any split.

    It is the check the fold per block did not pass: blocks 21, 22 and 25 straddled reboots.
    """
    for name, bench in benches.items():
        splits = list(protocol.nested_splits(bench))
        splits.append(protocol.non_nested_split(bench))
        assert splits, f"{name}: no split generated"
        for d in splits:
            three = [set(d.training), set(d.validation), set(d.test)]
            assert not (three[0] & three[1]), f"{name} {d.identifier}"
            assert not (three[0] & three[2]), f"{name} {d.identifier}"
            assert not (three[1] & three[2]), f"{name} {d.identifier}"
            # And no forgotten boot: the sum of the three sets is exactly the bench.
            assert sum(len(t) for t in three) == len(bench.boots), (
                f"{name} {d.identifier}: "
                f"{sum(len(t) for t in three)} against {len(bench.boots)}")


def test_leak_checks_pass_on_sound_splits(benches):
    """On all the generated splits the checks find nothing."""
    for name, bench in benches.items():
        for d in list(protocol.nested_splits(bench)) + [
                protocol.non_nested_split(bench)]:
            faults = protocol.check_leak(d, bench)
            assert faults == (), f"{name} {d.identifier}: {faults}"


def test_leak_checks_bite(benches):
    """And on a split broken by hand the checks must fail.

    A check that always passes is not a check. Here the split is broken in four different ways, one for every rule that matters.
    """
    bench = benches["C2_robot"]
    sound = protocol.nested_splits(bench)[0]

    # 1. The test boot also put in training.
    broken = replace(sound, training=tuple(sorted(
        set(sound.training) | set(sound.test))))
    faults = protocol.check_leak(broken, bench)
    assert any("training and in test" in g for g in faults), faults
    assert any("test runs also in training" in g for g in faults), faults

    # 2. A forgotten boot.
    broken = replace(sound, training=sound.training[1:])
    faults = protocol.check_leak(broken, bench)
    assert any("not assigned" in g for g in faults), faults

    # 3. An invented boot.
    broken = replace(sound, training=sound.training + ("nonexistent_boot",))
    faults = protocol.check_leak(broken, bench)
    assert any("do not exist in the dataset" in g for g in faults), faults

    # 4. An orphan boot put in validation: it carries no positives and the threshold calibrated on it sees nothing.
    orphan = bench.orphans()[0].name
    broken = replace(
        sound,
        training=tuple(n for n in sound.training if n != orphan),
        validation=sound.validation + (orphan,))
    faults = protocol.check_leak(broken, bench)
    assert any("orphan" in g for g in faults), faults

    # 5. The test set with two boots in the nested scheme.
    other = sound.validation[0]
    broken = replace(sound, test=sound.test + (other,),
                     validation=sound.validation[1:])
    faults = protocol.check_leak(broken, bench)
    assert any("leave-one-boot-out" in g for g in faults), faults


def test_test_pre_never_in_calibration(benches):
    """The __pre of the test runs touches neither training nor calibration.

    the campaign protocol 2.3. They are 4,321 windows on C1 and 6,134 on C2 of clean material inside the judged runs: tempting, and forbidden.
    """
    for name, bench in benches.items():
        for d in protocol.nested_splits(bench):
            m = protocol.material(d, bench)
            assert not (set(m.reference_per_run) & set(m.calibration)), name
            assert not (set(m.reference_per_run) & set(m.training)), name
            # And the evaluation material never enters where estimates are made.
            assert not (set(m.evaluation) & set(m.training)), name
            assert not (set(m.evaluation) & set(m.calibration)), name


def test_orphans_always_in_training(benches):
    """The two orphan boots of C2 and C3 are in training everywhere."""
    for name in ("C2_robot", "C3_sim_robot"):
        bench = benches[name]
        orphans = {a.name for a in bench.orphans()}
        assert orphans, f"{name}: orphan boots expected, none found"
        for d in list(protocol.nested_splits(bench)) + [
                protocol.non_nested_split(bench)]:
            assert orphans <= set(d.training), f"{name} {d.identifier}"


def test_outer_loop_covers_all_boots(benches):
    """Every boot with runs acts as test exactly once."""
    for name, bench in benches.items():
        count = {}
        for d in protocol.nested_splits(bench):
            for n in d.test:
                count[n] = count.get(n, 0) + 1
        k = bench.k_inner()
        expected = {a.name for a in bench.with_run()}
        assert set(count) == expected, name
        # Every outer boot appears once per inner fold.
        assert set(count.values()) == {k}, f"{name}: {set(count.values())}"


# ------------------------------------------------------------ stratification
def test_class_coverage(benches):
    """Stratification holds even with a class on few boots.

    Slow Drift is prevailing in 4 boots on C1 and in 5 on C2, measured now: it is the class that decides k. No inner fold may stay blind to a class, or the choice of the hyperparameter on that fold is made without looking at the target.
    """
    # THE INVARIANT TESTED IS "no SILENT hole", not "no hole". Asking for zero holes would hold only with the six
    # sealed boots and the three reserved ones inside the pool. Keeping them out, as the
    # contract wants, the Slow Drift of C1 drops from 4 boots to 3 and with k=3 there are 3 inner folds out of 36 without
    # any run of that class. Measured, not assumed. Lowering k to make the test pass would be a choice of method made
    # by a test, and changing the assertion into "holes <= 3" would freeze a number. What is tested is that a hole
    # does not go unnoticed: the cell DECLARES itself not runnable for that class, and a class number does not come out
    # of a blind fold.
    for name, bench in benches.items():
        outcome = protocol.check_class_coverage(bench)
        index = bench.per_name()
        print(f"\n  {name} k={outcome['k']}: holes "
              f"{outcome['folds_without_class']} out of "
              f"{outcome['checked_folds']} folds")
        for d in protocol.nested_splits(bench):
            for cls in protocol.CLASSES:
                blind = not any(index[n].has_class(cls) for n in d.validation)
                if not blind:
                    continue
                ok, reason = protocol.feasibility(d, bench,
                                                  requested_class=cls)
                assert not ok, (
                    f"{name}: split {d.identifier} has no run of {cls} in "
                    "validation and the cell is runnable: the hole would pass "
                    "silently")
                assert cls in reason, reason


def test_larger_k_breaks_coverage(benches):
    """The declared k is not arbitrary: with a larger k the coverage falls.

    It is the check of the choice of the campaign protocol 1.4. On C1 with k=5 there are inner folds without Slow Drift, and this test measures it instead of believing it.
    """
    outcome = protocol.check_class_coverage(benches["C1_sim"], k=5)
    assert outcome["folds_without_class"]["Slow Drift"] > 0, (
        "with k=5 on C1 folds blind to Slow Drift are expected: if there are none any "
        "more, the data changed and k must be discussed again")


def test_isolated_rotation_per_stratum_leaves_a_hole(benches):
    """The literal reading of the campaign protocol 1.4 leaves a hole on C3.

    The text says that the first boot OF THE STRATUM goes to the first fold. If every stratum starts again from zero, on C3 with k=5 the two Slow Drift strata drop to 4 and 4 when the outer loop removes a Slow Drift boot, and together they cover only folds 0-3. Here it is measured how many times it happens, and this measurement is the reason why stratified_folds makes the rotation continue across strata.
    """
    def isolated_folds(boots, k):
        per_stratum = {}
        for a in boots:
            per_stratum.setdefault(a.stratum, []).append(a)
        folds = [[] for _ in range(k)]
        for stratum in sorted(per_stratum):
            for i, a in enumerate(sorted(per_stratum[stratum],
                                         key=lambda x: (x.instant, x.name))):
                folds[i % k].append(a.name)
        return folds

    bench = benches["C3_sim_robot"]
    index = bench.per_name()
    k = bench.k_inner()
    isolated_holes = 0
    for held_out in bench.with_run():
        rest = [a for a in bench.with_run() if a.name != held_out.name]
        for fold in isolated_folds(rest, k):
            if not any(index[n].has_class("Slow Drift") for n in fold):
                isolated_holes += 1
    continuous = protocol.check_class_coverage(bench, k)
    print(f"\n  C3 with k={k}: isolated rotation per stratum -> {isolated_holes} "
          f"folds without Slow Drift; continuous rotation -> "
          f"{continuous['folds_without_class']['Slow Drift']}")
    assert isolated_holes > 0, (
        "the literal reading no longer leaves holes: the deviation declared in "
        "stratified_folds is no longer needed and must be removed from the docstring")
    assert continuous["folds_without_class"]["Slow Drift"] == 0


def test_balanced_folds(benches):
    """The inner folds differ by at most one boot.

    A fold much smaller than the others calibrates the threshold on less material, and the campaign protocol 4.3 asks for at least three boots for calibration.
    """
    for name, bench in benches.items():
        k = bench.k_inner()
        for held_out in bench.with_run():
            rest = tuple(a for a in bench.with_run() if a.name != held_out.name)
            sizes = [len(p) for p in protocol.stratified_folds(rest, k)]
            assert max(sizes) - min(sizes) <= 1, f"{name}: {sizes}"
            assert min(sizes) >= protocol.MIN_CALIBRATION_BOOTS, (
                f"{name}: fold of {min(sizes)} boots, below the "
                f"{protocol.MIN_CALIBRATION_BOOTS} that calibration requires")


# ----------------------------------------------------------- feasibility
def test_not_runnable_cell(benches):
    """A cell without enough data declares itself, it does not run on nothing.

    Four cases, all built by hand because on the real data they do not happen: an orphan test, a validation too small for the threshold, an empty training set, and a class that is not in the test set.
    """
    bench = benches["C2_robot"]
    sound = protocol.nested_splits(bench)[0]
    assert protocol.feasibility(sound, bench)[0], protocol.feasibility(sound, bench)[1]

    # 1. Test on an orphan boot: it has no sessions to judge.
    orphan = bench.orphans()[0].name
    broken = replace(
        sound, test=(orphan,),
        training=tuple(n for n in sound.training if n != orphan)
        + sound.test)
    ok, reason = protocol.feasibility(broken, bench)
    assert not ok and "has no sessions to judge" in reason, reason

    # 2. Validation with a single boot: the threshold would have 39% relative error in simulation, measured in
    #    the campaign protocol 4.3.
    broken = replace(sound, validation=sound.validation[:1],
                     training=tuple(sorted(
                         set(sound.training) | set(sound.validation[1:]))))
    ok, reason = protocol.feasibility(broken, bench)
    assert not ok and "validation boots against the" in reason, reason

    # 3. Empty training.
    broken = replace(sound, training=(), validation=tuple(sorted(
        set(sound.validation) | set(sound.training))))
    ok, reason = protocol.feasibility(broken, bench)
    assert not ok and "training" in reason, reason

    # 4. The requested class is not in the test set. An outer boot without Slow Drift is looked for: on C2 there are
    #    some, measured.
    index = bench.per_name()
    without = [d for d in protocol.nested_splits(bench)
               if not index[d.test[0]].has_class("Slow Drift")]
    assert without, "C2 has no outer boot without Slow Drift: the data changed"
    ok, reason = protocol.feasibility(without[0], bench, requested_class="Slow Drift")
    assert not ok and "no run of class Slow Drift in the test" in reason, reason
    # And the same outer boot stays runnable when that class is not asked for.
    assert protocol.feasibility(without[0], bench)[0]


def test_unknown_class_raises(benches):
    """The three classes are called Step, Broken Correlation and Slow Drift.

    Never L1, L2 or L3: those are the levels of the observer. Asking for a class with a wrong name must stop, not pass silently.
    """
    bench = benches["C1_sim"]
    d = protocol.nested_splits(bench)[0]
    with pytest.raises(ValueError):
        protocol.feasibility(d, bench, requested_class="L3")


# ----------------------------------------------------------------- the plan
def _generate(inventory, **extra):
    options = dict(stage="screening", mode="oat",
                   dataset=["C1_sim", "C2_robot"], arms=None, models=None,
                   data_md5={"C1_sim": "aaa", "C2_robot": "bbb"},
                   code_fingerprint="ccc")
    options.update(extra)
    counts = plan.Counts.new()
    cells = list(plan.generate(inventory, counts=counts, **options))
    return cells, counts


def test_plan_deterministic(inventory):
    """Two generations of the same plan give the same signatures, in the same order.

    It is the requirement of the resume: it skips the cells already done by comparing signatures. If a signature changes between two generations, the resume redoes everything.
    """
    first, _ = _generate(inventory)
    second, _ = _generate(inventory)
    assert [c["signature"] for c in first] == [c["signature"] for c in second]
    # And the whole row, not only the signature: a column that changes moves the numbers even when the signature holds.
    canonical = lambda cells: [json.dumps(c, sort_keys=True, default=str)  # noqa: E731
                               for c in cells]
    assert canonical(first) == canonical(second)


def test_signature_independent_of_insertion_order(inventory):
    """The signature is on the canonical JSON, not on the dictionary's printout."""
    cells, _ = _generate(inventory, dataset=["C1_sim"])
    sample = cells[12]
    shuffled = {k: sample[k] for k in reversed(list(sample))}
    assert plan.signature(shuffled) == plan.signature(sample)


def test_distinct_signatures(inventory):
    """No duplicate signature.

    Measured while generating this plan: transformer_encoder_masked_tail has a hyperparameter 'calibration' with the same name as the Slow Drift judgement axis, and a flat merge of the two dictionaries collapses 80 cells of C1 into 40.
    """
    cells, _ = _generate(inventory)
    signatures = [c["signature"] for c in cells]
    duplicates = len(signatures) - len(set(signatures))
    assert duplicates == 0, f"{duplicates} duplicate signatures out of {len(signatures)} cells"


def test_declared_cardinality(inventory):
    """Every grid gives exactly the cells the YAML declares.

    It is the net that prevents a change of models.yaml from changing the count without anybody checking it again.
    """
    for entry in inventory["models"]:
        combinations = plan.full_combinations(entry)
        expected = 0 if entry["id"] in plan.ALIAS else entry["declared_cardinality"]
        assert len(combinations) == expected, entry["id"]
        # And no repeated combination inside the expanded grid.
        keys = [json.dumps(c, sort_keys=True, default=str) for c in combinations]
        assert len(keys) == len(set(keys)), f"{entry['id']}: duplicate combinations"


def test_oat_costs_the_sum_not_the_product(inventory):
    """The one-factor-at-a-time screening never exceeds the full product."""
    for entry in inventory["models"]:
        if entry["id"] in plan.ALIAS:
            continue
        oat = plan.oat_combinations(entry)
        full = plan.full_combinations(entry)
        assert len(oat) <= len(full), entry["id"]
        assert len(oat) >= 1, entry["id"]


def test_oat_does_not_write_parameters_without_effect(inventory):
    """The screening does not write topk next to aggregator=max.

    A parameter the code does not look at, written in the signature, makes two different cells out of the same cell.
    """
    entry = next(v for v in inventory["models"] if v["id"] == "mahalanobis_node_ledoit_wolf")
    for combination in plan.oat_combinations(entry):
        if combination.get("aggregator") != "topk_mean":
            assert "topk" not in combination, combination
    entry = next(v for v in inventory["models"] if v["id"] == "pca_whole_window")
    for combination in plan.oat_combinations(entry):
        if combination.get("n_components") is not None:
            assert "variance_target" not in combination, combination


def test_set_does_not_lie_about_the_harness(inventory):
    """The Broken Correlation arm does not declare 'validation'.

    Section 6.4 of the scheduler design: evaluate_all trains every run on its own baseline and judges it on its own session, so a split across boots does not exist in the code. The row says set='per_run', which is the truth, and the role stays in the 'fold' field.
    """
    cells, _ = _generate(inventory, dataset=["C1_sim"])
    for c in cells:
        if c["arm"] in ("broken_correlation", "step", "name_free"):
            assert c["set"] == "per_run", c["label"]
            assert c["fold"].endswith(("/validation", "/test")) or \
                c["cell_type"] == "gate", c["fold"]
        if c["arm"] == "slow_drift":
            assert c["set"] in ("validation", "test"), c["label"]


def test_the_pro_does_not_enter(inventory):
    """No path containing 'pro' generates a cell.

    In the screening the TIAGo Pro is the never-seen machine, kept out of every wave. The guard costs three lines and puts a method rule inside the code instead of inside the memory of whoever launches.
    """
    # Decision 4: no guard on the name. The dataset is classified from the launch registry
    # and from the manifest: a dataset of the TIAGo Pro outside the registry (or that does not exist) stops the plan, it is
    # not pruned.
    from ros2_anomaly.orchestration.launch import perimeter
    with pytest.raises(SystemExit, match="refused"):
        _generate(inventory, dataset=["C4_tiago_pro"], data_md5={"C4_tiago_pro": "zzz"})
    pro = str(CAMPAIGN_DIR / "datasets_pro_trial_20261022" / "C4_pro")
    assert perimeter.classify_dataset(pro)[0] == "refused"
    with pytest.raises(SystemExit, match="refused"):
        _generate(inventory, dataset=[pro], data_md5={pro: "zzz"})


def test_no_invented_cost(inventory):
    """The cells whose cost is not measured have a null cost, not an estimated one.

    The Step has no measured per-cell cost, and neither do the nine geom_*. The plan says so: an estimate without a measurement here costs days of machine time.
    """
    cells, _ = _generate(inventory, dataset=["C1_sim"])
    step = [c for c in cells if c["arm"] == "step"]
    assert step, "no Step cell generated"
    assert all(c["estimated_cost_s"] is None for c in step)
    geom = [c for c in cells if c["model"].startswith("geometry_")]
    assert geom, "no geom_* cell generated"
    assert all(c["estimated_cost_s"] is None for c in geom)


def test_gate_prerequisite(inventory):
    """Every model cell depends on the gate of its protocol.

    The gate costs 59 s once instead of 59 per cell, and above all the verdict must exist before the numbers it qualifies: P1 failed the gate on the robot, and a P1 row read without that flag next to it is a row somebody will cite.
    """
    cells, _ = _generate(inventory, dataset=["C2_robot"],
                         data_md5={"C2_robot": "bbb"})
    gates = {c["protocol"]: c["signature"] for c in cells
             if c["cell_type"] == "gate"}
    assert set(gates) == {"P0", "P1", "P3"}, sorted(gates)
    for c in cells:
        if c["cell_type"] == "gate":
            continue
        if c["protocol"] == "-":          # Slow Drift has no protocol
            assert c["depends_from"] is None, c["label"]
        elif c["protocol"] not in gates:
            # THE TRANSFER LEG HAS NO GATE, and it cannot have one: its protocol is P2_sim_towards_robot, that is a stage
            # that does not exist in the code, so there is not even a run folder on which to run leak_gate. Its cells
            # are declared not runnable with the reason written, and a cell that does not run does not need the verdict
            # of a gate that cannot be computed. The day the stage exists, its gate exists with it and this branch falls.
            assert c["arm"] == "transfer", c["label"]
            assert c["runnable"] is False, c["label"]
            assert c["depends_from"] is None, c["label"]
        else:
            assert c["depends_from"] == gates[c["protocol"]], c["label"]


def test_p4_only_on_c3(inventory):
    """P4 exists only in C3, and the plan does not invent it elsewhere."""
    for name in ("C1_sim", "C2_robot"):
        cells, _ = _generate(inventory, dataset=[name], data_md5={name: "x"})
        assert not [c for c in cells if c["protocol"] == "P4"], name
    cells, _ = _generate(inventory, dataset=["C3_sim_robot"],
                         data_md5={"C3_sim_robot": "x"})
    assert [c for c in cells if c["protocol"] == "P4"]


def test_signature_changes_with_the_dataset(inventory):
    """A rebuilt dataset is not the same dataset.

    The md5 of the dataset is in the signature: if it changes, the old cells are no longer valid and the resume does not skip them.
    """
    first, _ = _generate(inventory, dataset=["C1_sim"], data_md5={"C1_sim": "aaa"})
    others, _ = _generate(inventory, dataset=["C1_sim"], data_md5={"C1_sim": "AAA"})
    assert {c["signature"] for c in first}.isdisjoint({c["signature"] for c in others})


def test_write_and_reread(inventory, tmp_path):
    """The written plan is reread row by row, and the plan signature holds."""
    cells, counts = _generate(inventory, dataset=["C1_sim"], data_md5={"C1_sim": "aaa"})
    outcome = plan.write(cells, tmp_path, {"test_mode": True}, counts.splits)
    rows = [json.loads(r) for r in (tmp_path / "plan.jsonl").read_text().splitlines()]
    assert len(rows) == len(cells) == outcome["cells"]
    assert [r["signature"] for r in rows] == [c["signature"] for c in cells]
    # The splits live in a separate file and cover all the folds cited.
    splits = json.loads((tmp_path / "splits.json").read_text())
    cited = {r["fold"].rsplit("/", 1)[0] for r in rows if r["fold"] != "all"}
    assert cited <= set(splits["C1_sim"]), cited - set(splits["C1_sim"])
    # The plan signature is stable over a rewrite.
    second = plan.write(cells, tmp_path / "bis", {"test_mode": True}, counts.splits)
    assert second["plan_signature"] == outcome["plan_signature"]


def test_plan_deterministic_across_two_processes(tmp_path):
    """Two distinct processes write the same plan, byte for byte.

    The in-memory test is not enough: the abbreviation of the cost sources is assigned in order of first appearance, and an order that depended on the state of the process would show only this way. It runs with --without-md5 because the fingerprint of the datasets costs 4.4 s on C2, measured, and here it adds nothing: the test that the md5 enters the signature is test_signature_changes_with_the_dataset.
    """
    import subprocess
    outputs = []
    for round_ in ("a", "b"):
        out = tmp_path / round_
        outcome = subprocess.run(
            # FINAL stage and not screening: with the sealed and reserved boots out, the screening stage of C1 has no
            # runnable model cell, because the non-nested split leaves 2 boots in validation against the 3 of
            # calibration. The test that the screening refuses to write such a plan is
            # test_il_vaglio_non_scrive_un_piano_senza_taratura.
            [sys.executable, "-m", "ros2_anomaly.orchestration.plan", "--stage", "finale",
             "--mode", "oat", "--without-md5", "--dataset", "C1_sim",
             "--models", "zero", "ecod_simplified",
             "--output", str(out)],
            cwd=str(REPO_ROOT),
            capture_output=True, text=True, timeout=600)
        assert outcome.returncode == 0, outcome.stdout + outcome.stderr
        outputs.append(out)
    first = (outputs[0] / "plan.jsonl").read_bytes()
    second = (outputs[1] / "plan.jsonl").read_bytes()
    assert first == second, "the plan changes between two processes"
    assert (outputs[0] / "plan_signature.txt").read_text() == \
        (outputs[1] / "plan_signature.txt").read_text()


def test_from_fold_field_to_split(benches, inventory):
    """The 'fold' field of every cell leads back to its split, identical.

    It is the full loop: the plan writes the name, the protocol rebuilds the lists, and the two must coincide with what the plan put in splits.json. If they do not coincide, one of the two is old.
    """
    cells, counts = _generate(inventory, dataset=["C2_robot"],
                              data_md5={"C2_robot": "bbb"})
    bench = benches["C2_robot"]
    seen = set()
    for c in cells:
        if c["fold"] == "all":          # the gate has no split
            continue
        name = c["fold"].rsplit("/", 1)[0]
        if name in seen:
            continue
        seen.add(name)
        d = protocol.split_from_id(bench, c["fold"])
        written = counts.splits["C2_robot"][name]
        assert list(d.training) == written["training"], name
        assert list(d.validation) == written["validation"], name
        assert list(d.test) == written["test"], name
    assert seen, "no fold cited by the cells"
    with pytest.raises(KeyError):
        protocol.split_from_id(bench, "nested/est=false_boot/int=0")


def test_excluded_folds_are_the_boundary(benches, inventory):
    """Every cell says which boots it excludes, and the list is the complement.

    It is the boundary made executable: train_all.py takes --exclude-folds, and its default is the name of a July block that does not exist on these datasets. A cell that inherits it dies in 0.28 s; a cell that does not pass it at all also judges the training boots.
    """
    cells, _ = _generate(inventory, dataset=["C2_robot"],
                         data_md5={"C2_robot": "bbb"})
    bench = benches["C2_robot"]
    # THE BOUNDARY IS OVER THE WHOLE DATASET, NOT OVER THE SPLIT. Asking for `judged | excluded == boots of the
    # bench`, that is the complement over the development boots only, passes. Measured:
    # with that definition the boots outside the perimeter, the six sealed and the three reserved ones, were
    # neither judged nor excluded, and `evaluate_all` runs on the WHOLE protocol folder and MARKS them instead of
    # removing them. Result: `seen_judged_fold` in the cell's row listed NINE boots, among which 149, 150, 163, 166,
    # 174 and 175, while the fold judged THREE. The right complement is over all the boots of the dataset, sealed
    # included.
    everything = {a.name for a in bench.boots}
    everything |= {name for name, _, _ in bench.excluded}
    checked = 0
    for c in cells:
        if c["cell_type"] == "gate":
            continue
        judged, excluded = set(c["judged_folds"]), set(c["excluded_fold"])
        assert judged, c["label"]
        assert judged | excluded == everything, c["label"]
        assert not (judged & excluded), c["label"]
        # And the boots outside the perimeter are among the excluded ones, with ONE declared exception: the reserved
        # arm, which judges them. It is its whole purpose, and the test must know it instead of rejecting it.
        if c["arm"] != "reserved":
            for name, label, _ in bench.excluded:
                assert name in excluded, f"{c['label']}: {name} ({label})"
        else:
            assert judged <= {n for n, _, _ in bench.excluded}, c["label"]
        d = protocol.split_from_id(bench, c["fold"])
        if c["fold"].endswith("/test"):
            assert judged == set(d.test), c["label"]
            # The test cell judges nothing of training or of validation: it is the whole point of the scheme.
            assert set(d.training) <= excluded, c["label"]
            assert set(d.validation) <= excluded, c["label"]
        else:
            assert judged == set(d.validation), c["label"]
            assert set(d.test) <= excluded, c["label"]
        checked += 1
    assert checked > 0


def test_pruning_counts(inventory):
    """The prunings are counted, not silent.

    An exclusion that stops firing without a warning lets a contaminated run back in.
    """
    _, counts = _generate(inventory, dataset=["C1_sim"], data_md5={"C1_sim": "x"})
    assert counts.pruned, "no pruning counted: the summary would be mute"
    assert counts.pruned.get("alias of another model: the grid is counted there")
    assert counts.not_runnable, "no not-runnable cell counted"
