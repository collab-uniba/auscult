"""Tests of the five structural corrections of the protocol core and of the plan.

WHY THESE AND NOT OTHERS
------------------------
One per closed violation, and each corresponds to a measured mistake, not to a fear.

  embargo        zero occurrences of `embargo` in the whole orchestrator, while every row enters six contiguous cells with
                 paired autocorrelation plus 0.653 against minus 0.008 for disjoint cells
  seeds          a single seed on the stochastic models and the median as primary, that is the statistic that lets the
                 deep models survive
  aggregation    the median published where the mean of folds is declared, and it is the statistic that flips the lead
                 between the top two
  sealed         the six test boots inside the dataset as ordinary boots, and the reserved baseline of 173 inside the
                 material that calibrates the threshold
  resolution     a floor crowned winner on a gap of 0.0027, thirty times below the resolution of the instrument

EVERY TEST THAT MEASURES PRINTS THE NUMBER. A test that passes without saying on which numbers it passes cannot be
reread in a month.

HOW TO RUN IT
-------------
    python -m pytest -q -s tests/orchestration/test_conformance.py

The file name does not match pytest's default `test_*.py` pattern, so the file must be named on the command line.
The assertions on messages check the Italian text that the code writes into plans and rows, on purpose.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from ros2_anomaly.config import REPO_ROOT
from ros2_anomaly.orchestration import protocol  # noqa: E402
from ros2_anomaly.orchestration import plan  # noqa: E402
from tests.launch.seal_fixture import seal_for_tests  # noqa: E402  ("inside" wants the seal)

DATASETS = ("C1_sim", "C2_robot", "C3_sim_robot")
PLAN_COMMAND = [sys.executable, "-m", "ros2_anomaly.orchestration.plan"]
# The final launch added its modules to the old orchestrator folder: they are now the launch subpackage and these three
# MLflow helpers of the tracking package.
LAUNCH_MODULES_IN_TRACKING = ("ros2_anomaly.tracking.mlflow_copy", "ros2_anomaly.tracking.mlflow_machine",
                              "ros2_anomaly.tracking.mlflow_server")


# The modules of the orchestrator of the protocol core, of the scheduler and of the evaluation they use, plus the
# launch subpackage and the MLflow helpers of the launch: every place where the embargo could be defined.
ORCHESTRATOR_MODULES = (
    "ros2_anomaly.evaluation.attribution", "ros2_anomaly.evaluation.event_metrics",
    "ros2_anomaly.evaluation.fold_thresholds", "ros2_anomaly.orchestration.conditions",
    "ros2_anomaly.orchestration.floors", "ros2_anomaly.orchestration.fold_arithmetic",
    "ros2_anomaly.orchestration.plan",
    "ros2_anomaly.orchestration.plans.screening",
    "ros2_anomaly.orchestration.protocol", "ros2_anomaly.orchestration.run_mechanisms",
    "ros2_anomaly.orchestration.run_step", "ros2_anomaly.orchestration.scheduler",
    "ros2_anomaly.orchestration.signatures", "ros2_anomaly.orchestration.trace_check",
    "ros2_anomaly.orchestration.worker", "ros2_anomaly.tracking.mlflow_metrics",
    "ros2_anomaly.tracking.mlflow_tracking")


def _orchestrator_sources() -> list[Path]:
    """The files of ORCHESTRATOR_MODULES, of the launch subpackage and of LAUNCH_MODULES_IN_TRACKING."""
    modules = list(ORCHESTRATOR_MODULES)
    launch_dir = Path(importlib.util.find_spec("ros2_anomaly.orchestration.launch").origin).parent
    modules += [f"ros2_anomaly.orchestration.launch.{p.stem}" for p in sorted(launch_dir.glob("*.py"))
                if p.stem != "__init__"]
    modules += list(LAUNCH_MODULES_IN_TRACKING)
    files = []
    for m in modules:
        spec = importlib.util.find_spec(m)
        assert spec is not None and spec.origin, m
        files.append(Path(spec.origin))
    return sorted(set(files))


@pytest.fixture(scope="module")
def benches():
    return {d: protocol.load_boots(protocol.DATASET_ROOT / d)
            for d in DATASETS}


@pytest.fixture(scope="module")
def benches_with_everything(tmp_path_factory):
    """The benches with sealed and reserved boots IN, by declaration.

    It serves to test that the explicit declaration works and that without it the check bites. It is not the way the campaign runs.
    Decision 4: "inside" wants the verified seal on any dataset, so the benches are loaded with a TEST seal (tests/launch/seal_fixture.py); without it, the loading stops.
    """
    with pytest.raises(SystemExit):
        protocol.load_boots(protocol.DATASET_ROOT / "C2_robot", sealed="inside")
    with seal_for_tests(tmp_path_factory.mktemp("seal")):
        return {d: protocol.load_boots(protocol.DATASET_ROOT / d,
                                       sealed="inside",
                                       reserved="inside")
                for d in DATASETS}


@pytest.fixture(scope="module")
def inventory():
    return yaml.safe_load(plan.MODELS_YAML.read_text())


# =========================================================== 1. THE EMBARGO
def test_embargo_one_constant_one_name():
    """One constant only and one name only, which is the constraint to the letter.

    The preprocessing plan asks exactly for this: "with one constant and one name in the code". Two constants that say thirty in two files diverge at the first change, and the day they diverge half of the pipeline has the embargo and the other half does not, without any error.
    """
    sources = _orchestrator_sources()
    protocol_file = Path(protocol.__file__).resolve()
    assert protocol_file in [p.resolve() for p in sources], sources
    assignments = []
    for source in sources:
        for number, line in enumerate(source.read_text().splitlines(), 1):
            if re.match(r"^\s*EMBARGO_WINDOWS_PER_SIDE\s*=", line):
                assignments.append(f"{source.name}:{number}")
    print(f"\n  assignments of the constant: {assignments}")
    assert assignments == [f"{protocol_file.name}:{_constant_line()}"], assignments
    assert protocol.EMBARGO_WINDOWS_PER_SIDE == 30

    # And no other name that speaks of the embargo carries a number of its own.
    others = []
    for source in sources:
        for number, line in enumerate(source.read_text().splitlines(), 1):
            m = re.match(r"^\s*([A-Z_]*EMBARGO[A-Z_]*)\s*=\s*(\d+)", line)
            if m and m.group(1) != "EMBARGO_WINDOWS_PER_SIDE":
                others.append(f"{source.name}:{number} {m.group(1)}")
    assert not others, f"a second name of the embargo with a number of its own: {others}"


def _constant_line() -> int:
    for number, line in enumerate(
            Path(protocol.__file__).read_text().splitlines(), 1):
        if re.match(r"^\s*EMBARGO_WINDOWS_PER_SIDE\s*=", line):
            return number
    raise AssertionError("the embargo constant does not exist in protocol.py")


def test_embargo_removes_thirty_windows_at_every_boundary(benches):
    """The estimate loses exactly thirty windows from the tail, at every boundary.

    The real boundary of this design lies INSIDE the recording: the __pre of a judged run is its reference and the __test is the judgement. Here it is counted how many windows the cut takes away, run by run.
    """
    for name, bench in benches.items():
        d = protocol.nested_splits(bench)[0]
        m = protocol.material(d, bench)
        cut = 0
        boundaries = 0
        for session in m.reference_per_run:
            full = bench.windows[session]
            usable = m.windows_estimate[session]
            assert usable[0] == full[0]
            assert usable[1] == full[1] - protocol.EMBARGO_WINDOWS_PER_SIDE, (
                f"{name} {session}: the cut is "
                f"{full[1] - usable[1]} windows instead of "
                f"{protocol.EMBARGO_WINDOWS_PER_SIDE}")
            cut += full[1] - usable[1]
            boundaries += 1
        print(f"\n  {name} {d.identifier}: {boundaries} boundaries, "
              f"{cut} windows removed from the estimate")
        assert boundaries > 0, f"{name}: no boundary, the embargo did not work"
        assert m.embargo["discarded_windows_inside_recording"] == cut
        assert m.embargo["windows_per_side"] == protocol.EMBARGO_WINDOWS_PER_SIDE


def test_embargo_between_boots_is_vacuous_and_measured(benches):
    """Between two boots there is nothing to discard, and it is measured.

    No recording is in two branches, so at the boundary between boots there are no contiguous windows. The count comes out zero. The test serves to tell "vacuous because measured" from "vacuous because nobody looked": if one day a recording ended up in two branches, this number would become non-zero and the eighth check would bite.
    """
    for name, bench in benches.items():
        recordings = {}
        for a in bench.boots:
            for s in a.sessions():
                rec = bench.recording.get(s, s)
                recordings.setdefault(rec, set()).add(a.name)
        shared = {r: sorted(v) for r, v in recordings.items() if len(v) > 1}
        print(f"\n  {name}: recordings in two boots: {len(shared)}")
        assert not shared, shared
        d = protocol.nested_splits(bench)[0]
        m = protocol.material(d, bench)
        assert m.embargo["discarded_windows_between_boots"] == 0


def test_eighth_check_bites_without_embargo(benches):
    """Without the cut the leak check says so. Otherwise it proves nothing.

    The material cuts itself out, so a check that ran only on the real material would always pass. Here a material with whole windows is passed by hand, that is what one would have without the embargo.
    """
    bench = benches["C2_robot"]
    d = protocol.nested_splits(bench)[0]
    m = protocol.material(d, bench)
    assert protocol.check_leak(d, bench, mat=m) == ()

    without = replace(m, windows_estimate={
        s: bench.windows[s] for s in m.windows_estimate})
    faults = protocol.check_leak(d, bench, mat=without)
    print(f"\n  without embargo: {len(faults)} faults, the first is {faults[0]}")
    assert faults, "without the cut the check says nothing"
    assert all("embargo not applied" in g for g in faults)


def test_pre_is_a_prefix_of_test_and_the_number_is_declared(benches):
    """T09 reproduced: the P0 reference lies inside the judged recording.

    Measured on the manifests: in all runs the __pre occupies windows contained in those of the __test, because split_pre_injection returns the whole df as test (V53). The embargo removes the part due to the overlap of the windows; what is left is in-sample and the material COUNTS it, instead of keeping quiet.
    """
    for name, bench in benches.items():
        inside = outside = 0
        for a in bench.boots:
            for run in a.run:
                pre, test = run + "__pre", None
                for t in a.test:
                    if t.startswith(run):
                        test = t
                if pre not in bench.windows or test not in bench.windows:
                    continue
                p, q = bench.windows[pre], bench.windows[test]
                if p[0] >= q[0] and p[1] <= q[1]:
                    inside += 1
                else:
                    outside += 1
        d = protocol.nested_splits(bench)[0]
        m = protocol.material(d, bench)
        print(f"\n  {name}: __pre inside __test in {inside} runs out of "
              f"{inside + outside}; windows still in sample on the first "
              f"split: {m.embargo['windows_in_sample']}")
        assert outside == 0
        assert m.embargo["windows_in_sample"] > 0, (
            "the count of in-sample windows is zero: either the data changed or "
            "the material stopped counting them, and in neither case does it keep "
            "quiet")


def test_embargo_also_for_the_validation_role(benches):
    """A validation cell judges the VALIDATION boots.

    With a function blind to the role nobody looked at the validation boundary. Here it is tested that with the right role the judged runs are those of the inner fold and that their boundary is cut.
    """
    bench = benches["C2_robot"]
    d = protocol.nested_splits(bench)[0]
    m_test = protocol.material(d, bench, role="test")
    m_val = protocol.material(d, bench, role="validation")
    index = bench.per_name()
    expected = {t for n in d.validation for t in index[n].test}
    assert set(m_val.evaluation) == expected
    assert set(m_test.evaluation) != set(m_val.evaluation)
    print(f"\n  test role: {len(m_test.evaluation)} judged sessions; "
          f"validation role: {len(m_val.evaluation)}")
    for session in m_val.reference_per_run:
        full, usable = bench.windows[session], m_val.windows_estimate[session]
        assert usable[1] == full[1] - protocol.EMBARGO_WINDOWS_PER_SIDE
    assert protocol.check_leak(d, bench, role="validation") == ()
    # And the calibration stays empty with the reason written, because its source is an open decision. Empty and
    # declared, not full and wrong.
    assert m_val.calibration == ()
    assert "open decision" in m_val.why_absent_calibration
    print(f"  calibration of the validation role: empty, reason written of "
          f"{len(m_val.why_absent_calibration)} characters")


# ============================================================== 2. THE SEEDS
def test_eight_frozen_seeds_and_one_list_only(inventory):
    """The eight seeds, and the same list in protocol.py and in models.yaml."""
    assert protocol.DECLARED_SEEDS == (0, 1, 7, 42, 101, 555, 2024, 8888)
    assert protocol.PRIMARY_SEED_STATISTIC == "min"
    assert protocol.SIDE_SEED_STATISTICS == ("median", "max")
    declared = plan.check_seeds(inventory)
    assert tuple(sorted(declared)) == tuple(sorted(protocol.DECLARED_SEEDS))
    print(f"\n  seeds: {list(protocol.DECLARED_SEEDS)}, primary "
          f"{protocol.PRIMARY_SEED_STATISTIC}")


def test_primary_is_the_minimum_and_the_other_two_sit_next_to_it():
    """The minimum as primary, median and maximum in the same row, plus the band.

    The numbers of the example are the project's: a wide band across seeds is the case that makes a model be cited as unstable instead of with its number.
    """
    values = {s: v for s, v in zip(protocol.DECLARED_SEEDS,
                                   [0.91, 0.62, 0.88, 0.75, 0.70, 0.93, 0.31, 0.84])}
    r = protocol.statistic_across_seeds(values, resolution_of_table=0.045)
    print(f"\n  {r['riga']}")
    assert r["primary_statistic"] == "min"
    assert r["primary"] == r["min"] == 0.31
    assert r["max"] == 0.93
    assert abs(r["median"] - 0.795) < 1e-9
    assert abs(r["band"] - 0.62) < 1e-9
    assert r["unstable"] is True, (
        "band 0.62 against a resolution of 0.045 and the model is not "
        "marked unstable: the number would be cited")
    # The median and the minimum choose two different models, and that is the point.
    other = {s: 0.60 for s in protocol.DECLARED_SEEDS}
    r2 = protocol.statistic_across_seeds(other, resolution_of_table=0.045)
    assert r2["median"] < r["median"] and r2["min"] > r["min"], (
        "the example no longer shows the flip between median and minimum")
    print(f"  on the minimum the second wins ({r2['min']} against "
          f"{r['min']}), on the median the first ({r['median']} against "
          f"{r2['median']})")


def test_an_undeclared_list_of_seeds_stops():
    """The five seeds of that night do not pass, and the message says why."""
    five = {s: 0.5 for s in (0, 1, 2, 3, 4)}
    with pytest.raises(ValueError, match="eight declared"):
        protocol.statistic_across_seeds(five)
    with pytest.raises(ValueError, match="deterministic"):
        protocol.statistic_across_seeds({0: 0.5, 1: 0.6}, deterministic=True)


def test_the_plan_makes_one_cell_per_seed(inventory):
    """Eight cells per combination on the stochastic models, one on the deterministic ones."""
    cells = list(plan.generate(
        inventory, stage="finale", mode="oat", dataset=["C2_robot"],
        arms=None, models=["dense_autoencoder", "zero"], data_md5={"C2_robot": "x"},
        code_fingerprint="y", counts=plan.Counts.new()))
    dense = [c for c in cells if c["model"] == "dense_autoencoder"
             and c["fold"].endswith("/test")]
    zero = [c for c in cells if c["model"] == "zero"
            and c["fold"].endswith("/test")]
    dense_seeds = sorted({c["seed"] for c in dense})
    zero_seeds = sorted({c["seed"] for c in zero}, key=lambda x: (x is not None, x))
    print(f"\n  dense_autoencoder: {len(dense)} test cells, seeds {dense_seeds}")
    print(f"  zero: {len(zero)} test cells, seeds {zero_seeds}")
    assert dense_seeds == sorted(protocol.DECLARED_SEEDS)
    assert zero_seeds == [None]
    assert all(c["seed_statistic"] == "min" for c in dense)
    assert all(c["seed_statistic"] == "deterministic" for c in zero)
    # Eight seeds, eight distinct signatures: if the signature did not see the seed the resume would skip seven cells
    # out of eight believing them done.
    group = [c for c in dense if c["protocol"] == dense[0]["protocol"]
             and c["metric_set"] == dense[0]["metric_set"]
             and c["fold"] == dense[0]["fold"]]
    assert len({c["signature"] for c in group}) == len(group)


def test_stochastic_declared_as_a_reason_does_not_want_eight_seeds(inventory):
    """`geometry_mahalanobis` declares the reason why the seed is not an axis.

    The `stochastic` field has three forms: true, false, and the sentence that says why the seed is frozen. Read with bool() the sentence made the model stochastic with a single seed, that is the thing the rule forbids, because of a type mistake.
    """
    counts = plan.Counts.new()
    cells = list(plan.generate(
        inventory, stage="finale", mode="oat", dataset=["C2_robot"],
        arms=None, models=["geometry_mahalanobis"], data_md5={"C2_robot": "x"},
        code_fingerprint="y", counts=counts))
    # Only the cells of the entry are kept: the plan also emits the anti-leak gates, which are cross-cutting cells and
    # have no model.
    cells = [c for c in cells if c["model"] == "geometry_mahalanobis"]
    assert cells, "no cell: the entry was refused by mistake"
    assert {c["seed"] for c in cells} == {None}
    assert all(c["seed_statistic"] == "deterministic" for c in cells)
    # The reason is in the header, not on every row: it is a constant of the model, and repeating it on 1,638 cells
    # would cost 120 bytes per row.
    reason = counts.frozen_seeds["geometry_mahalanobis"]
    assert "mcd" in reason
    print(f"\n  geometry_mahalanobis: {len(cells)} cells, the seed is not an axis because "
          f"{reason[:60]}...")


def test_a_stochastic_entry_with_wrong_seeds_is_refused(inventory):
    """The entry is refused and the refusal is published, not skipped silently."""
    broken = json.loads(json.dumps(inventory))
    for v in broken["models"]:
        if v["id"] == "dense_autoencoder":
            v["stochastic"] = True
            v["seeds"] = [0, 1, 2, 3, 4]
    counts = plan.Counts.new()
    cells = list(plan.generate(
        broken, stage="finale", mode="oat", dataset=["C2_robot"],
        arms=None, models=["dense_autoencoder"], data_md5={"C2_robot": "x"},
        code_fingerprint="y", counts=counts))
    assert not [c for c in cells if c["model"] == "dense_autoencoder"]
    assert "dense_autoencoder" in counts.refused
    print(f"\n  refused: {counts.refused['dense_autoencoder']['reason']}")


# ======================================================= 3. THE AGGREGATION
def test_the_two_statistics_come_out_together_or_not_at_all():
    """Mean of folds as primary and median per recording next to it, always.

    The example is built to show the flip: a boot with many mediocre runs and one with few good runs. The median per recording follows the runs, the mean of folds follows the boots.
    """
    values = {"r1": 0.50, "r2": 0.50, "r3": 0.50, "r4": 0.50, "r5": 0.90}
    fold = {"r1": "b1", "r2": "b1", "r3": "b1", "r4": "b1", "r5": "b2"}
    a = protocol.aggregate(values, fold)
    print(f"\n  mean of folds {a['fold_mean']:.4f}, median per "
          f"recording {a['median_per_recording']:.4f}, G={a['G']}, "
          f"runs={a['n_run']}")
    assert a["primary_statistic"] == "fold_mean"
    assert a["secondary_statistic"] == "median_per_recording"
    assert abs(a["fold_mean"] - 0.70) < 1e-9
    assert abs(a["median_per_recording"] - 0.50) < 1e-9
    assert a["G"] == 2 and a["n_run"] == 5
    # The mean of folds is NOT weighted per run: if it were it would give 0.58.
    assert abs(a["fold_mean"] - 0.58) > 1e-6, (
        "the mean of folds is weighted per run, and so the block with more runs "
        "dominates, which is the mistake the per-cluster summary avoids")


def test_aggregate_stops_without_the_boot_map():
    """A run without its boot is not aggregated: the fold is not guessed."""
    with pytest.raises(ValueError, match="without a boot"):
        protocol.aggregate({"r1": 0.5}, {})
    with pytest.raises(ValueError, match="no value"):
        protocol.aggregate({}, {})


def test_every_cell_declares_the_two_aggregations(tmp_path):
    """The row carries the two statistics: a single column does not say who wins."""
    out = tmp_path / "plan"
    outcome = subprocess.run(
        PLAN_COMMAND + ["--stage", "finale",
                        "--mode", "oat", "--without-md5", "--dataset", "C2_robot",
                        "--models", "zero", "--output", str(out)],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=900)
    assert outcome.returncode == 0, outcome.stdout + outcome.stderr
    header = json.loads((out / "plan_header.json").read_text())
    print(f"\n  header: {header['primary_aggregation']} primary, "
          f"{header['secondary_aggregation']} secondary")
    assert header["primary_aggregation"] == "fold_mean"
    assert header["secondary_aggregation"] == "median_per_recording"
    # And on the row only what varies stays, because a constant repeated on every row is the defect this file has
    # already measured: 121 bytes per row make 4.1 MB on the OAT screening.
    row = json.loads((out / "plan.jsonl").read_text().splitlines()[-1])
    assert "primary_aggregation" not in row
    assert "declared_seeds" not in row
    assert row["seed_statistic"] in ("min", "deterministic")
    print(f"      the row carries seed_statistic={row['seed_statistic']} and "
          f"does not repeat the constants")


# ============================================= 4. SEALED AND RESERVED
def test_the_six_sealed_are_out_by_default(benches):
    """The six declared blocks are out, resolved by name from the manifest.

    The boot names are not guessed from the block number: they are read from the folds of the manifest. Here it is checked that the resolution finds all six where the six exist.
    """
    expected = {"C1_sim": {128, 129},
                "C2_robot": {149, 150, 163, 166},
                "C3_sim_robot": {128, 129, 149, 150, 163, 166}}
    for name, bench in benches.items():
        out = {b for _, e, bl in bench.excluded
               if e == protocol.SEALED_SET for b in bl}
        names = [n for n, e, _ in bench.excluded if e == protocol.SEALED_SET]
        print(f"\n  {name}: sealed out {sorted(out)} -> {names}")
        assert out == expected[name]
        # And none of them stayed among the bench's boots.
        inside = [a.name for a in bench.boots
                  if a.set == protocol.SEALED_SET]
        assert not inside, inside


def test_reserved_is_out_and_173_is_not_free_clean_data(benches):
    """The three reserved blocks out, and 173 is not among the orphans.

    173 is an orphan boot, that is baseline only, and the rule "orphans always go into training" is false on it: it is the negative control of the reserved arm. Measured: the campaign bench put it in calibration_fold, that is it calibrated the threshold on the regime to be measured.
    """
    for name in ("C2_robot", "C3_sim_robot"):
        bench = benches[name]
        out = {b for _, e, bl in bench.excluded
               if e == protocol.RESERVED_SET for b in bl}
        print(f"\n  {name}: reserved out {sorted(out)}")
        assert out == {173, 174, 175}
        orphans = [a.name for a in bench.orphans()]
        reserved_names = [n for n, e, _ in bench.excluded
                     if e == protocol.RESERVED_SET]
        assert not (set(orphans) & set(reserved_names)), (
            "a reserved boot is still among the orphans, that is it "
            "would end up in training as free clean data")
        print(f"      orphans left: {orphans}")


def test_without_declaration_a_sealed_boot_inside_is_a_fault(benches_with_everything):
    """The ninth check bites on a split that touches a sealed boot.

    With the explicit declaration the split passes, because the choice is written in the plan and every cell comes out marked exploratory. Removing the declaration from the bench and leaving the same boots, the check must say so: silence is the only forbidden thing.
    """
    bench = benches_with_everything["C2_robot"]
    d = protocol.nested_splits(bench)[0]
    assert protocol.check_leak(d, bench) == ()
    without = replace(bench, inside_per_declaration=())
    faults = protocol.check_leak(d, without)
    print(f"\n  without declaration: {len(faults)} faults, the first is "
          f"{faults[0]}")
    assert faults
    assert any("sealed_test" in g for g in faults)
    assert any("reserved_test" in g for g in faults)


def test_inside_by_declaration_marks_every_cell(inventory, tmp_path):
    """With the sealed boots inside, every cell carries esplorativo=True.

    It is the measured mistake: the six boots inside the pool without any row saying so. The declaration does not repair the seal, it makes it readable.
    """
    for choice, expected in (("outside", False), ("inside", True)):
        counts = plan.Counts.new()

        def generate():
            return list(plan.generate(
                inventory, stage="finale", mode="oat", dataset=["C2_robot"],
                arms=None, models=["zero"], data_md5={"C2_robot": "x"},
                code_fingerprint="y", counts=counts, sealed=choice,
                reserved=choice))
        if choice == "inside":
            # Decision 4: without the seal it stops, with the test seal it generates
            with pytest.raises(SystemExit):
                generate()
            counts = plan.Counts.new()
            with seal_for_tests(tmp_path / "seal"):
                cells = generate()
        else:
            cells = generate()
        assert all(c["exploratory"] is expected for c in cells)
        print(f"\n  sealed {choice}: {len(cells)} cells, esplorativo="
              f"{expected}, excluded {len(counts.excluded.get('C2_robot', []))}")
        if choice == "outside":
            assert len(counts.excluded["C2_robot"]) == 7
        else:
            assert not counts.excluded


def test_exclusions_are_published_in_the_plan(tmp_path):
    """The exclusion ends up in the header, with the block and the reason.

    "A fold excluded with the exclusion PUBLISHED": a plan that keeps seven boots out and does not write it is no different from a plan that keeps them in secretly.
    """
    out = tmp_path / "plan"
    outcome = subprocess.run(
        PLAN_COMMAND + ["--stage", "finale",
                        "--mode", "oat", "--without-md5", "--dataset", "C2_robot",
                        "--models", "zero", "--output", str(out)],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=900)
    assert outcome.returncode == 0, outcome.stdout + outcome.stderr
    header = json.loads((out / "plan_header.json").read_text())
    print(f"\n  header: sealed={header['sealed']}, "
          f"reserved={header['reserved']}, "
          f"sealed blocks={header['sealed_blocks']}")
    assert header["sealed"] == "outside" and header["reserved"] == "outside"
    assert header["sealed_blocks"] == list(protocol.SEALED_BLOCKS)
    assert header["reserved_blocks"] == list(protocol.RESERVED_BLOCKS)
    excluded = header["excluded_boots"]["C2_robot"]
    assert len(excluded) == 7
    for row in excluded:
        assert row["set"] in (protocol.SEALED_SET,
                                  protocol.RESERVED_SET)
        assert row["blocks"]
    print("      " + ", ".join(
        f"{r['boot']} {r['set']} {r['blocks']}" for r in excluded))
    # And the launch register carries seeds, statistic and aggregation.
    assert header["declared_seeds"] == list(protocol.DECLARED_SEEDS)
    assert header["seed_primary_statistic"] == "min"
    assert header["primary_aggregation"] == "fold_mean"
    assert header["embargo_windows_per_side"] == 30


def test_the_forbidden_threshold_stops_the_plan(inventory):
    """`pooled_pot` does not enter a grid, and the message says the source."""
    broken = json.loads(json.dumps(inventory))
    broken["campaign_axes"]["thresholds_broken_correlation"] = ["per_fold",
                                                           "pooled_pot"]
    with pytest.raises(ValueError, match="forbidden"):
        list(plan.generate(broken, stage="finale", mode="oat",
                           dataset=["C2_robot"], arms=None, models=["zero"],
                           data_md5={"C2_robot": "x"}, code_fingerprint="y",
                           counts=plan.Counts.new()))
    ambiguous = json.loads(json.dumps(inventory))
    ambiguous["campaign_axes"]["thresholds_broken_correlation"] = ["per_fold",
                                                              "quantile"]
    with pytest.raises(ValueError, match="does not say whether it crosses the runs"):
        list(plan.generate(ambiguous, stage="finale", mode="oat",
                           dataset=["C2_robot"], arms=None, models=["zero"],
                           data_md5={"C2_robot": "x"}, code_fingerprint="y",
                           counts=plan.Counts.new()))


# ========================================================= 5. RESOLUTION
def test_resolution_per_g_and_declared_interpolation():
    """The three measured points, the declared interpolation, no extrapolation."""
    for g, expected in ((4, 0.0824), (8, 0.045), (12, 0.0342)):
        v, how = protocol.resolution(g)
        assert v == expected and "measured" in how
    v, how = protocol.resolution(6)
    print(f"\n  G=6: {v:.4f} ({how})")
    assert 0.045 < v < 0.0824 and "interpolated" in how
    v2, how2 = protocol.resolution(2)
    assert v2 == 0.0824 and "below the smallest" in how2
    v3, how3 = protocol.resolution(20)
    assert v3 == 0.0342 and "without extrapolating" in how3
    with pytest.raises(ValueError):
        protocol.resolution(0)


def test_the_winner_of_that_night_becomes_indistinguishable():
    """The real case: 0.7636 against 0.7609, gap 0.0027.

    It is the row that crowned a model that the launch plan sends among the floors. Here the ranking function refuses, and writes it with the gap and the resolution next to it.
    """
    fold = {f"r{i}": f"b{i}" for i in range(8)}
    values = {
        "pca_node_two_stage": {f"r{i}": 0.7636 for i in range(8)},
        "mahalanobis_node_ledoit_wolf": {f"r{i}": 0.7609 for i in range(8)},
    }
    r = protocol.rank_models(values, fold, ndc=5.0)
    print(f"\n  {r['riga']}")
    assert r["verdict"] == "indistinguishable"
    assert abs(r["gap"] - 0.0027) < 1e-9
    assert r["G"] == 8 and abs(r["resolution"] - 0.045) < 1e-9
    assert r["publishable_ranking"] is False
    assert "0.0027" in r["reason"] and "0.0450" in r["reason"]
    assert "pca_node_two_stage" != r["verdict"]


def test_a_gap_above_resolution_names_the_winner():
    """Above the resolution, and with a good ndc, the name is written."""
    fold = {f"r{i}": f"b{i}" for i in range(8)}
    values = {"forte": {f"r{i}": 0.90 for i in range(8)},
              "weak": {f"r{i}": 0.40 for i in range(8)}}
    r = protocol.rank_models(values, fold, ndc=5.0)
    print(f"\n  {r['riga']}")
    assert r["verdict"] == "forte" and r["publishable_ranking"] is True
    assert r["ranking"][0]["model"] == "forte"


def test_the_measured_ndc_forbids_any_ranking():
    """With the bench's ndc no ranking is published, and that is the result.

    "%GRR about 100 per cent, ndc about 1. Verdict: the instrument is NOT capable of ranking the models against each other". The function's default is the measured value, not a convenient one: whoever wants a ranking remeasures the R&R, and that measurement is itself a result.
    """
    fold = {f"r{i}": f"b{i}" for i in range(8)}
    values = {"forte": {f"r{i}": 0.90 for i in range(8)},
              "weak": {f"r{i}": 0.10 for i in range(8)}}
    r = protocol.rank_models(values, fold)
    print(f"\n  default ndc {r['ndc']}: {r['riga']}")
    assert r["ndc"] == protocol.MEASURED_NDC
    assert r["verdict"] == "indistinguishable"
    assert r["publishable_ranking"] is False
    assert "R&R" in r["reason"]


def test_ranking_declares_the_statistic_and_the_mixed_g():
    """The ranking says on which statistic it ranks, and warns about different G."""
    fold = {"r1": "b1", "r2": "b2", "r3": "b3", "r4": "b4"}
    values = {"all": {"r1": 0.9, "r2": 0.9, "r3": 0.9, "r4": 0.9},
              "meta": {"r1": 0.2, "r2": 0.2}}
    r = protocol.rank_models(values, fold, ndc=5.0)
    print(f"\n  {r['riga']}")
    assert r["statistic_of_ordering"] == "fold_mean"
    assert r["G"] == 2, "the resolution must come from the smallest G"
    assert "do not have the same G" in r["reason"]
    with pytest.raises(ValueError, match="unknown"):
        protocol.rank_models(values, fold, statistic="random_median")


# ============================== 6. THE MEASURED BLOCK, which must be declared
def test_the_screening_has_three_calibration_boots(tmp_path):
    """The screening stage on C1 and C2 has three validation boots, and writes.

    Without the cure the screening stage on C1 and C2 has no runnable cells and stops, because the non-nested split leaves 2 boots in validation against the 3 that the threshold calibration requires. It is not a consequence of the contract: it is a consequence of the DISTRIBUTION. Two constraints of the protocol do not hold together on these data, the 60/20/20 of 3.4 and the minimum of three validation boots of 3.2, and with twelve or fourteen development boots one fifth is two. Measured without the cure: the plan declares 24,256 cells out of 45,772 not runnable, 53 per cent, all with that reason.

    The cure is in `non_nested_split` and moves the BARE MINIMUM: boots from training to validation, one at a time, first those whose class is missing in validation, until the minimum is reached. Training has eight and ten of them, so training pays. The deviation is not hidden: it is in `Split.scostamento`, the plan prints it and this test demands it.
    """
    for dataset, expected in (("C1_sim", (7, 3, 2)), ("C2_robot", (9, 3, 2))):
        outcome = subprocess.run(
            PLAN_COMMAND + ["--stage", "screening",
                            "--mode", "oat", "--without-md5", "--dataset", dataset,
                            "--models", "zero", "--without-arms-added",
                            "--output", str(tmp_path / dataset)],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=900)
        everything = outcome.stdout + outcome.stderr
        print(f"\n  {dataset}: exit code {outcome.returncode}")
        assert outcome.returncode == 0, everything
        assert (tmp_path / dataset / "plan.jsonl").exists()
        div = json.loads((tmp_path / dataset / "splits.json").read_text())
        d = div[dataset]["not_nested/fold=-1"]
        tr, va, te = (len(d["training"]), len(d["validation"]),
                      len(d["test"]))
        print(f"    training {tr}, validation {va}, test {te}")
        assert va >= protocol.MIN_CALIBRATION_BOOTS, (dataset, va)
        assert (tr, va, te) == expected, (dataset, tr, va, te)
        bench = protocol.load_boots(protocol.DATASET_ROOT / dataset)
        deviation = protocol.non_nested_split(bench).deviation
        assert "moved from training to validation" in deviation, deviation
        assert "campaign protocol, section 3.2" in deviation, deviation
        assert "validation boots against the 3" not in everything, everything

    # And on C3, which has 25 boots with runs, nothing needs to be moved.
    bench = protocol.load_boots(protocol.DATASET_ROOT / "C3_sim_robot")
    assert protocol.non_nested_split(bench).deviation == ""
