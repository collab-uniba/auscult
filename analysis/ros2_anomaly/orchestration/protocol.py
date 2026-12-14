"""The core of the protocol: who is in training, who in validation, who in the test set.

WHY IT EXISTS
-------------
The pipeline of the repository has no validation set at all (section 0 of the campaign protocol checks it over 45 files). Without one, every number is an optimistic estimate: the model is chosen by looking at the number that is then published. This file is the three-way split, and the checks that prevent going back without noticing.

WHAT IT DOES
------------
1. Reads the boots of a dataset, with their prevailing class, the machine, the runs and the sessions.
2. Builds the nested split of the campaign protocol, section 3.1: outer loop leave-one-boot-out, inner loop with k stratified folds.
3. Also builds the non-nested split of section 3.4, because the difference between the two is a result the paper must report (section 3) and not a check.
4. Says which material can be used to train, which to calibrate the threshold, which to measure.
5. Checks that no row of the test boot enters training or calibration, and that no statistic is estimated on the test set.
6. Declares a cell without enough data not runnable, instead of letting it run on nothing.
7. APPLIES THE EMBARGO of thirty windows per side at every fold boundary, with one constant and one name, and does it where the folds are formed, that is when the material of a split is cut out.
8. Keeps OUT the six sealed boots and the three reserved boots, by name resolved from the manifest, and refuses a split that puts them back in without an explicit declaration.
9. Carries the declared statistic: eight frozen seeds with the MINIMUM as primary and median and maximum next to it, and the MEAN OF FOLDS as primary aggregation with the per-recording median next to it.
10. Refuses to declare a winner when the gap is below the resolution of the instrument, and writes "indistinguishable".

WHAT IT DOES NOT DO
-------------------
It trains nothing and measures nothing. It does not know the models. It produces lists of boots and sessions, the two aggregation statistics and the ranking verdict, and whoever runs respects them.

HOW TO RUN IT
-------------
As a library. To see the real numbers:
    python -m ros2_anomaly.orchestration.protocol

The names of the dataclass fields of `Boot`, `Bench`, `Split` and `Material`, the keyword parameters of the public functions and the values that a function returns stay as they are: other modules read them, and plans, cells and outcome rows carry them.
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

# The boot map and the stratum label already exist in build_campaign_bench.py, which is the builder of the campaign
# bench. It is imported instead of copied: two copies of the same rule diverge, and this rule decides who ends up in
# the test set.
from ros2_anomaly.data import build_campaign_bench as cbc  # noqa: E402
# Who is development, sealed, split test, reserved, pilot or "never" is said by ONE file only,
# boot_perimeter.json, read ONLY by the perimeter module. The lists written below became reads of that module,
# per pair (machine, block).
from ros2_anomaly.orchestration.launch import perimeter  # noqa: E402
from ros2_anomaly.config import CAMPAIGN_DATASETS_DIR

DATASET_ROOT = CAMPAIGN_DATASETS_DIR

# The real names of the three degradation classes. family() of build_campaign_bench uses the internal names, here they
# are translated once only. Never L1, L2, L3: those are the levels of the observer, not the classes.
CLASS_NAME = {
    "creep": "Slow Drift",
    "correlation": "Broken Correlation",
    "abrupt": "Step",
}
CLASSES = ("Step", "Broken Correlation", "Slow Drift")


# The class map aligned with event_metrics.fault_class. build_campaign_bench.family already knows
# satura_* as Slow Drift, but not corr_link_stack_node (the fault type of the Pro and of 163/03), which fell into Step:
# here it goes into the Broken Correlation (the Pro is the TIAGo Pro). The tie-break of the prevailing class stays that
# of
# build_campaign_bench.fold_label (internal names in alphabetical order), so C1-C3 come out identical (163/03 is
# sealed).
EXTRA_BC_TYPES = frozenset({"corr_link_stack_node"})


def family(kind: str) -> str:
    return "correlation" if kind in EXTRA_BC_TYPES else cbc.family(kind)


def fold_label(run: dict, keys) -> tuple[str, str]:
    """build_campaign_bench.fold_label with the class map of event_metrics.fault_class."""
    if not keys:
        return ("orphan", "orphan")
    from ros2_anomaly.orchestration.launch.perimeter import machine_key  # noqa: PLC0415
    machines = sorted({run[k].get("machine") or "?" for k in keys}, key=machine_key)
    fam = [family(run[k]["anomaly_type"]) for k in keys]
    return (",".join(machines), max(sorted(set(fam)), key=fam.count))

# k of the inner loop, from the campaign protocol, section 3.1. The value is decided by the rarest class: with k=5 on
# C1 an inner fold would be left without Slow Drift. Measured by check_class_coverage(), which runs in the tests.
INNER_K = {"C1_sim": 3, "C2_robot": 3, "C3_sim_robot": 5,
           # Launch datasets: 5 folds per machine and nested selection with a second round of 4 folds
           # on the training boots
           "simulation": 4, "tiago": 4, "tiago_pro": 4, "two_robots": 4, "all_three": 4}

# Campaign protocol, section 3.2: with a single validation boot the 95% relative error on the threshold in simulation is
# 39%, that
# is the declared operating point would be worth between 0.6 and 1.4 alarms per hour. Below this threshold the cell is
# declared not runnable instead of producing a number that is not worth anything.
MIN_CALIBRATION_BOOTS = 3

# The non-nested split reuses the same stratified folds with k=5 and assigns three folds to training, one to
# validation, one to test. It gives about 60/20/20, which on C2 are the numbers section 3.4 of the campaign protocol
# expects.
NON_NESTED_K = 5
NON_NESTED_TRAINING_FOLDS = (0, 1, 2)
NON_NESTED_VALIDATION_FOLD = 3
NON_NESTED_TEST_FOLD = 4

# --------------------------------------------------------------- the embargo
# ONE constant, ONE name. The constraint is written twice, in the pre-registration and in the preprocessing plan, and it
# asks exactly for this: "windows overlap six times, windows of 30 steps with a stride of 5, so at the boundary of every
# fold 30 windows per side are discarded", "with one constant and one name in the code". In the contract it is M15.
#
# WHY THIRTY. With windows of 30 steps and a stride of 5 every row enters SIX contiguous cells, contiguous at 83 per
# cent, with paired autocorrelation +0.653 against -0.008 for disjoint cells, and the effective n is about 0.21 n.
# Thirty windows are six disjoint cells, that is 300 seconds.
#
# WHY GROUPING BY BOOT IS NOT ENOUGH. They are two different leaks: the boot closes the sharing of the reference across
# branches, the embargo closes the overlap of the windows at the boundary. The consolidation writes it explicitly:
# "It does not close: temporal leak, the windows overlap six times, the embargo is needed" (charge E5).
#
# THE LIMIT, which must be declared next to it and not hidden. The thirty-window embargo closes the overlap, NOT the
# ageing of the reference: with a gap of 0, 10, 20, 40 and 80 minutes the false alarms are 1.90 / 10.00 / 17.86 / 35.00
# / 40.00 per cent, and reaching the asymptote would need an embargo of about forty minutes per side.
EMBARGO_WINDOWS_PER_SIDE = 30

# ------------------------------------- the boots that are not development
# The lists are by BLOCK NUMBER declared in the documents, and the boot name is RESOLVED from the manifest: never
# guessed from the number, never matched by substring (campaign protocol, section 1.5; V13).
#
# The six sealed ones: simulation 128 and 129, TIAGo 149 and 150, TIAGo 163 and 166 of the Broken Correlation. On a
# sealed block only structural quality is done, no model run. In the contract they are D09 and D10.
#
# The tuple is the UNION of the sealed numbers over all the machines, read from the perimeter, for the
# readers that only have the name (trace_check, the header of the plan). The strata still to be extracted count as
# sealed (cautious reading). The decision per boot is taken by _set_of_blocks on the pair (machine, block).
SEALED_BLOCKS = tuple(sorted(perimeter.numbers("sealed", allow_to_extract=True)))

# The three reserved ones: 173 is the negative control of the regime, 174 and 175 carry the three injected runs. No
# reserved window enters training, validation or the choice of a hyperparameter, and the reason is mechanical: the
# purpose of the arm is to measure whether the model stays quiet on a heavier computational base than the one seen in
# training, and if that data enters training the question cancels itself. In the contract they are D24, D25 and T59.
#
# And 173 is the exception to a general rule: it is an ORPHAN boot, that is baseline only and no run, and the rule
# "orphans count as free clean data in training" is false on this boot. Measured: a bench composition that applies the
# rule puts it in calibration_fold, that is it calibrates the threshold on the regime it has to measure.
RESERVED_BLOCKS = tuple(sorted(perimeter.numbers("reserved")))     # from the perimeter: (173, 174, 175)

DEVELOPMENT_SET = "development"
SEALED_SET = "sealed_test"
RESERVED_SET = "reserved_test"
# Pilot, out of the launch and never in the paper (130, 131) are ALWAYS out
EXCLUDED_SET = "outside_perimeter"
# Decision 3: on the launch datasets the split test is never development: it stays out like
# the sealed boots and enters only as a judged test in the "only_test" mode (decision 5)
SPLIT_TEST_SET = "division_test"
# In the pilot dataset (launch registry, "uso": "pilot") the pilot boots are in the bench
# ONLY as judged boots (pilot_split)
PILOT_SET = "judged_pilot"
SETS = (DEVELOPMENT_SET, SEALED_SET, RESERVED_SET, EXCLUDED_SET, SPLIT_TEST_SET, PILOT_SET)
# perimeter role -> protocol set. On the historical datasets the split test stays "development" as before (the screening
# split keeps it out) and a pair that is not listed stays development; on the launch datasets the first is
# SPLIT_TEST_SET and the second stops the loading.
_SET_OF_ROLE = {"sealed": SEALED_SET, perimeter.TO_EXTRACT: SEALED_SET,
                "reserved": RESERVED_SET, "pilot": EXCLUDED_SET,
                "outside_launch": EXCLUDED_SET, "never_in_paper": EXCLUDED_SET,
                "division_test": DEVELOPMENT_SET, "development": DEVELOPMENT_SET,
                perimeter.UNKNOWN: DEVELOPMENT_SET}
# the modes of the sealed boots: "outside" (the contract), "inside" (exploratory, only with the verified seal, on any
# dataset), "only_test" (stage 2: with the seal, the sealed boots enter ONLY as judged test)
SEALED_MODES = ("outside", "inside", "only_test")

# ------------------------------------------------------- seeds and statistic
# The eight seeds declared a priori and the primary statistic, frozen. "For stochastic models the primary measure is
# the MINIMUM over eight seeds, not the median" (pre-registration of the campaign), with the list of the eight declared
# beforehand and frozen again by the triage decisions. In the contract it is P61.
#
# WHY THE MINIMUM, and it is the point of the rule: on the minimum the ranking REORDERS. svdd_seq goes from 8/10 to
# 0/10, lstm_ae_forecast from 10/10 to 5/10, lstm_ae from 5/10 to 0/10, and no deep model beats pca_reconstruction
# any more. The minimum over eight seeds is a ROBUSTNESS GATE, not a measure.
#
# OPEN CONFLICT, declared and not resolved here: decision 10 of the screening says five seeds with the median as
# primary. It is not a dated amendment, and changing the statistic after seeing the results is selection. It is hole
# B01 of the contract. Here the frozen pre-registration holds, and the choice is written in every row.
DECLARED_SEEDS = (0, 1, 7, 42, 101, 555, 2024, 8888)
PRIMARY_SEED_STATISTIC = "min"
SIDE_SEED_STATISTICS = ("median", "max")

# The aggregation across folds. "Aggregation: mean of folds. Where the per-run median is used it must be said, because
# it is not the same statistic and a model's lead can flip by changing it" (pre-registration of the campaign). In the
# contract they are P20 and P21.
#
# THE FLIP IS MEASURED, and precisely on the two top models: with the per-run median pca_node_fusion wins at 0.8738,
# with the mean of folds maha_node wins at 0.7932.
#
# And the per-cluster summary is NOT weighted: one statistic per recording, then a simple mean per boot, because the
# density is 72.6 rows per window on the robot against 11.9 in simulation, that is an implicit weight factor of six.
PRIMARY_AGGREGATION = "fold_mean"
SECONDARY_AGGREGATION = "median_per_recording"

# ------------------------------------------- the resolution of the instrument
# The minimum detectable difference, per number of boots: 0.0824 at G=4, 0.045 at G=8, 0.0342 at G=12. In the contract
# it is P41, and the form of the verdict is P42.
#
# THE NUMBER THAT SAYS HOW MUCH THE RULE IS NEEDED: pca_node_fusion would be crowned best on the robot with 0.7636
# against 0.7609 for maha_node, that is a gap of 0.0027. It is thirty times below the resolution at four boots. And on
# the same set with the v2 metrics the order flips, 0.7109 against 0.6752. It is not a ranking, it is a digit of noise
# (charge E7).
RESOLUTION_PER_G = {4: 0.0824, 8: 0.045, 12: 0.0342}

# The metrological verdict measured on the bench: percent GRR about 100 and ndc about 1, and the criterion is written
# beforehand: "ndc >= 5 the ranking is published; 2 <= ndc < 5 only above or below the floor; ndc < 2 no ranking, and
# the R&R itself becomes the result".
MEASURED_NDC = 1.0
MIN_NDC_FOR_RANKING = 2.0
VERDICT_INDISTINGUISHABLE = "indistinguishable"


# --------------------------------------------------------------- boot
@dataclass(frozen=True)
class Boot:
    """A boot of the robot or of the simulation: the statistical unit.

    Never the block and never the recording. Blocks 21, 22 and 25 of the old campaign straddled reboots, and a fold per block puts the same boot in training and in test.

    The class keeps its Italian name and fields: other modules read them.
    """

    name: str
    instant: float
    machine: str
    prevalent_class: str
    run: tuple[str, ...]
    baseline: tuple[str, ...]
    pre: tuple[str, ...]
    test: tuple[str, ...]
    run_classes: tuple[tuple[str, str], ...]  # (run, class), sorted
    # The set label: 'development', 'sealed_test' or 'reserved_trial'. It is not a comment: it is the column that
    # makes the boundary verifiable, and without it the rest cannot be checked (campaign design, section 9, first
    # point).
    # It is resolved from the manifest, never from the number.
    set: str = DEVELOPMENT_SET
    # The block numbers the boot comes from. They only serve to say WHY the boot carries the label it carries, and they
    # are written in the plan: an exclusion without its written reason is not published.
    blocks: tuple[int, ...] = ()

    @property
    def stratum(self) -> tuple[str, str]:
        """(machine, prevailing class): the stratification label.

        It is exactly fold_label() of the bench builder. The boots are not pure: the creep blocks also record a Step in the same boot, so the class is the prevailing one.
        """
        return (self.machine, self.prevalent_class)

    @property
    def orphan(self) -> bool:
        """Boot with baseline only and no run.

        It carries no positive, so in the test set it would measure nothing. Campaign protocol, section 3.1: it always goes into training, where it counts as free clean reference.

        WITH ONE NAMED EXCEPTION, and the morning protocol had got it wrong: block 173 is an orphan and it is NOT free clean data, it is the negative control of the reserved arm. A baseline without positives is not free clean data when it is the negative control of an arm. The exception does not live here, it lives in RESERVED_BLOCKS: 173 leaves the bench with the label of its set, and this property never sees it.
        """
        return not self.run

    def has_class(self, fault_class: str) -> bool:
        """True if at least one run of the boot is of this class."""
        return any(c == fault_class for _, c in self.run_classes)

    def sessions(self) -> tuple[str, ...]:
        """All the sessions of the boot: baseline, pre and test.

        The leak check needs it: the boundary is checked on the sessions, not on the boot names, because rows are read from the sessions.
        """
        return tuple(sorted(self.baseline + self.pre + self.test))


@dataclass(frozen=True)
class Bench:
    """The boots of a dataset, in order of boot time.

    It also carries the GEOMETRY OF THE WINDOWS, which the embargo needs: without knowing which windows every session occupies the fold boundary cannot be cut out, and the check would be done on the names. A check on the names can lie: a calibration split bit for bit identical to the evaluation one, 3,081 windows out of 3,081, passes it.

    The fields keep their Italian names: other modules read them.
    """

    dataset: str
    path: Path
    boots: tuple[Boot, ...]
    # session -> (first window, past the last one), half open.
    windows: dict[str, tuple[int, int]] = field(default_factory=dict)
    # session -> key of the RECORDING it belongs to. The __pre and the __test of a run are two sessions of the same
    # recording, and their windows overlap: this is where the embargo bites.
    recording: dict[str, str] = field(default_factory=dict)
    # The boots kept out, with the reason. They are written in the plan: "a fold that misses a blind spot is excluded
    # with the exclusion PUBLISHED".
    excluded: tuple[tuple[str, str, tuple[int, ...]], ...] = ()
    # The sets that an explicit declaration put back into THE POOL. Empty means that the split contains only
    # development, and it is the case in which the cells do not come out marked exploratory.
    inside_per_declaration: tuple[str, ...] = ()
    # How the reserved was loaded: 'outside', 'inside' or 'arm'. 'arm' is the third mode and it is not a
    # middle way: the three boots are in the bench but can ONLY act as the test set of the declared arm, so they do not
    # enter `inside_per_declaration` and make no cell exploratory. 'inside' puts them back in the pool, and it is the
    # S1 violation that can only be done by declaring it.
    reserved_mode: str = "outside"
    # Dataset of the launch registry (only the five-fold path, decision 3) and mode of the sealed boots ('outside',
    # 'inside', 'only_test')
    of_launch: bool = False
    sealed_mode: str = "outside"
    of_pilot: bool = False

    def per_name(self) -> dict[str, Boot]:
        return {a.name: a for a in self.boots}

    def with_run(self) -> tuple[Boot, ...]:
        return tuple(a for a in self.boots if not a.orphan)

    def orphans(self) -> tuple[Boot, ...]:
        return tuple(a for a in self.boots if a.orphan)

    def k_inner(self) -> int:
        if self.dataset not in INNER_K:
            raise ValueError(
                f"inner k not declared for {self.dataset}: it must be written in "
                "the campaign protocol and in K_INNER before launching, not guessed")
        return INNER_K[self.dataset]


def blocks_in_name(name: str) -> tuple[int, ...]:
    """The block numbers written in the name of a session or of a run.

    It matches `block` followed by digits, that is the form the dataset builder writes, and NEVER by free substring: the project already paid for a substring match, with `/pb27_node` attributed to the wrong process (V13).
    """
    return tuple(int(n) for n in re.findall(r"block(\d+)", name))


def _set_of_blocks(numbers: tuple[int, ...], machine: str | None = None, is_launch: bool = False) -> str:
    """The set label of a boot, from its block numbers.

    A sealed block wins over everything: if a boot carried both a sealed block and a development one, it would stay out. It does not happen on these data, because in the second pass the block coincides with the boot one to one, and this is a fact of the pass checked on the nineteen blocks, not a property (M08).
    """
    return _set_of_pairs(tuple((machine, n) for n in numbers), is_launch)


def _set_of_pairs(pairs, is_launch: bool = False, is_pilot: bool = False, known_roles=None) -> str:
    """The set from the pairs (machine, block), read from the perimeter. Precedence: sealed, then out of the perimeter, then reserved, then development. Machine None: the most closed role among the machines that have that number (perimeter.role)."""
    roles = {(known_roles or {}).get((m, n)) or perimeter.role(m, n) for m, n in pairs}
    if is_pilot:
        bad = roles - {"development", "pilot"}
        if bad:
            raise SystemExit(f"pilot dataset: boot with roles not admitted {sorted(bad)} "
                             f"({sorted(map(str, pairs))}): only development and pilot")
        return PILOT_SET if "pilot" in roles else DEVELOPMENT_SET
    if is_launch and perimeter.UNKNOWN in roles:
        raise SystemExit(f"pairs outside the perimeter in a launch dataset: {sorted(map(str, pairs))}")
    sets = {_SET_OF_ROLE[r] for r in roles}
    if is_launch and "division_test" in roles:
        sets.add(SPLIT_TEST_SET)
    for i in (SEALED_SET, EXCLUDED_SET, RESERVED_SET, SPLIT_TEST_SET):
        if i in sets:
            return i
    return DEVELOPMENT_SET


# The cache of the benches. MEASURED: without it the plan generator reread manifest, folds
# and boot map once per CELL of the reserved arm, because `reserved_split` reloads the bench from scratch and
# `split_from_id` calls it again; over 6,601 cells the unit tests went from 21 s to more than ten minutes without
# finishing. The key also carries the modification time of the manifest, so a rebuilt dataset invalidates the entry
# instead of being served by an old copy: a cache that does not invalidate is worse than no cache.
_BENCHES: dict[tuple, Bench] = {}


def load_boots(path: Path | str, *,
               sealed: str = "outside",
               reserved: str = "outside",
               allow_to_extract: bool = False) -> Bench:
    """Reads the boots of the dataset. No CSV, only manifest and folds.

    The runs take their boot from folds.json, which train_all.py calls the only right source. The baselines do not have the fold written in the dataset and are derived with the bench builder's boot_map(), which groups them with the runs of the same boot time. Out of that map also come the orphan boots, which have the baseline and no run and do not appear in folds.json.

    SEALED AND RESERVED. The two keyword arguments take 'outside' or 'inside', and the default is 'outside' for both, because that is the contract: the sealed boots are opened only once with the analysis frozen (D09, D10) and no reserved window enters training, validation or the choice of a hyperparameter (D24, D25). With 'inside' the boots stay in the bench, the set label stays the real one, and the bench carries the declaration in `inside_per_declaration`: whoever generates a plan this way must write it, and every cell comes out marked exploratory. The default is not changed in secret, because the wrong direction of this choice makes a whole campaign exploratory.

    The boots kept out do NOT disappear silently: they end up in `Bench.escluse` with their reason and their block numbers, and the plan publishes them. A row removed without a trace is the defect of this class (D54).
    """
    if sealed not in SEALED_MODES:
        raise ValueError(
            f"sealed={sealed!r}: the only values are {SEALED_MODES}, and the choice is written in the plan")
    if reserved not in ("outside", "inside", "arm"):
        raise ValueError(
            f"reserved={reserved!r}: the only values are 'outside', "
            "'inside' and 'arm', and the choice is written in the plan. "
            "'arm' is the mode of the declared arm: the three boots "
            "stay in the bench and can act ONLY as test")

    path = Path(path)
    # Decisions 3, 4 and 5: the dataset is classified from the launch registry and from the
    # content of the manifest, never from its name; "rifiutato" stops here. The sealed boots "inside" or "only_test"
    # want the verified seal on ANY dataset (the sealed boots are the same).
    dataset_class = perimeter.require_admitted(path, "load_boots")
    is_launch = dataset_class == "launch"
    is_pilot = dataset_class == "pilot"
    if is_pilot and sealed != "outside":
        raise SystemExit(f"load_boots {path.name}: pilot dataset, sealed boots only 'outside'")
    if is_launch:
        perimeter.require_complete(allow_to_extract, f"load_boots {path.name}")
    if sealed in ("inside", "only_test"):
        perimeter.require_seal(f"load_boots {path.name} with sealed={sealed!r}")
    # The name is `cache_key` and not `key` on purpose: inside this function `key` is already the run name in the
    # manifest loop, and reusing it made the cache be written under the last run identifier instead of under the
    # bench key. Measured: the cache never hit and `b is b2` was false.
    cache_key = (str(path.resolve()), sealed, reserved,
                 (path / "manifest.json").stat().st_mtime_ns, perimeter.sha256())
    if cache_key in _BENCHES:
        return _BENCHES[cache_key]
    manifest = json.loads((path / "manifest.json").read_text())
    folds = json.loads((path / "folds.json").read_text())
    manifest_runs = manifest["runs"]
    manifest_sessions = manifest["sessions"]
    known_sessions = set(manifest_sessions)

    _, fold_of_baseline, time_of_fold = cbc.boot_map(path)
    # in the pilot dataset the pilot blocks are recognised also by seed (perimeter.manifest_roles)
    pilot_roles = perimeter.manifest_roles(manifest) if is_pilot else None

    baselines_per_fold: dict[str, list[str]] = {}
    for baseline_name, fold in sorted(fold_of_baseline.items()):
        baselines_per_fold.setdefault(fold, []).append(baseline_name)

    windows: dict[str, tuple[int, int]] = {}
    recording: dict[str, str] = {}
    for session_name, row in manifest_sessions.items():
        n = int(row.get("windows") or 0)
        # The baseline is a recording of its own and starts from the first window it has. The __pre and the __test of a
        # run are read below, from the run's manifest, because first_window_id is there.
        windows[session_name] = (0, n)
        recording[session_name] = session_name
    for key, row in manifest_runs.items():
        # first_window_id is NOT zero on the robot: it is 2 on the TIAGo and 3 or 4 on the TIAGo Pro, and zero only in
        # simulation. Whoever counts the windows as max(window_id)+1 gets 40 runs out of 88 wrong (D79, D80).
        w0 = int(row.get("first_window_id") or 0)
        pre = key + "__pre"
        test = row.get("test_session")
        if pre in known_sessions:
            n_pre = int(row.get("n_pre_windows")
                        or manifest_sessions[pre].get("windows") or 0)
            windows[pre] = (w0, w0 + n_pre)
            recording[pre] = key
        if test in known_sessions:
            n_test = int(manifest_sessions[test].get("windows") or 0)
            windows[test] = (w0, w0 + n_test)
            recording[test] = key

    inside = {SEALED_SET: sealed in ("inside", "only_test"),
              RESERVED_SET: reserved in ("inside", "arm"),
              EXCLUDED_SET: False,
              SPLIT_TEST_SET: sealed == "only_test",
              PILOT_SET: is_pilot}

    boots: list[Boot] = []
    excluded: list[tuple[str, str, tuple[int, ...]]] = []
    for fold in sorted(time_of_fold, key=lambda f: (time_of_fold[f], f)):
        keys = sorted(folds.get(fold, ()))
        classes = tuple(
            (k, CLASS_NAME[family(manifest_runs[k]["anomaly_type"])])
            for k in keys)
        machine, prevailing_family = fold_label(manifest_runs, keys)
        pre = tuple(k + "__pre" for k in keys if k + "__pre" in known_sessions)
        test = tuple(manifest_runs[k]["test_session"] for k in keys
                     if manifest_runs[k]["test_session"] in known_sessions)
        base = tuple(baselines_per_fold.get(fold, ()))
        # The block numbers are read from ALL the sessions of the boot, runs and baselines: an orphan boot has no runs,
        # and 173 is precisely an orphan, so reading only the runs would miss it.
        numbers = tuple(sorted({n for name in tuple(keys) + base
                                for n in blocks_in_name(name)}))
        # The machine of every session from the manifest, and the set per pair
        pairs = {((manifest_runs.get(name) or manifest_sessions.get(name) or {}).get("machine"), n)
                 for name in tuple(keys) + base for n in blocks_in_name(name)}
        label = _set_of_pairs(tuple(sorted(pairs, key=lambda x: (str(x[0]), x[1]))), is_launch,
                              is_pilot, pilot_roles)
        boot = Boot(
            name=fold,
            instant=float(time_of_fold[fold]),
            machine=machine,
            # An orphan boot has no runs: fold_label returns ("orphan", "orphan"), and translating that into a class
            # would be inventing.
            prevalent_class=CLASS_NAME.get(prevailing_family, "orphan"),
            run=tuple(keys),
            baseline=base,
            pre=pre,
            test=test,
            run_classes=classes,
            set=label,
            blocks=numbers,
        )
        if label != DEVELOPMENT_SET and not inside[label]:
            excluded.append((fold, label, numbers))
            continue
        boots.append(boot)

    # Only what a declaration really put back in enters the pool. The 'arm' mode is NOT one of those declarations:
    # the three reserved boots are in the bench to act as test and reserved_split is the only one that puts them in
    # `test`, so they make no cell exploratory.
    # "only_test" is not a declaration that puts back into the pool: the sealed boots are in the bench only for
    # sealed_test_split, like the reserved in 'arm' mode.
    declared = tuple(sorted(
        k for k, v in inside.items()
        if v and not (k == RESERVED_SET and reserved == "arm")
        and not (k in (SEALED_SET, SPLIT_TEST_SET) and sealed == "only_test")
        and k != PILOT_SET))
    bench = Bench(dataset=path.name, path=path,
                  boots=tuple(boots), windows=windows,
                  recording=recording, excluded=tuple(excluded),
                  inside_per_declaration=declared,
                  reserved_mode=reserved,
                  of_launch=is_launch, sealed_mode=sealed, of_pilot=is_pilot)
    _BENCHES[cache_key] = bench
    return bench


_NOT_DEVELOPMENT = (SEALED_SET, SPLIT_TEST_SET)
_NEVER_IN_CALIBRATION_POOL = _NOT_DEVELOPMENT + (PILOT_SET,)


def check_sealed_in_bench(bench: Bench, who: str) -> None:
    """A bench that contains sealed boots (or split-test boots of the launch) is used only with the verified seal, on any dataset."""
    sealed = [a.name for a in bench.boots if a.set in _NOT_DEVELOPMENT]
    if sealed:
        perimeter.require_seal(f"{who}: {len(sealed)} sealed boots in {bench.dataset}")


def check_pool_without_sealed(bench: Bench, runs, who: str) -> None:
    """Decision 5: a run of a sealed or test boot NEVER enters training, calibration or the pool."""
    forbidden = {r for a in bench.boots if a.set in _NEVER_IN_CALIBRATION_POOL for r in a.run}
    inside = sorted(set(runs) & forbidden)
    if inside:
        raise SystemExit(f"{who}: runs of sealed or test boots in the pool or in the calibration: {inside[:4]}")


def _old_stages_only(bench: Bench, who: str) -> None:
    """Decision 3: on the launch datasets the old stages (screening, final, reserved) do not exist, there is only the five-fold path; and a "only_test" bench is split only with sealed_test_split."""
    if bench.of_launch:
        raise SystemExit(f"{who}: {bench.dataset} is a launch dataset, only the five-fold path is used "
                         "(fold_assignment, launch_meter)")
    if bench.sealed_mode == "only_test":
        raise SystemExit(f"{who}: bench in mode only_test: the only split is sealed_test_split")
    if bench.of_pilot:
        raise SystemExit(f"{who}: {bench.dataset} is a pilot dataset: the only split is pilot_split")


def pilot_split(bench: Bench) -> "Split":
    """The pilot mode: only on a dataset registered with "uso": "pilot".

    Training and calibration = all the development boots of the perimeter together (the specialist is refitted on the whole development, as for the final adaptation), empty validation, judged = the pilot boots only. No seal: sealed boots, split test and out of the launch are not there (load_boots refuses them).
    """
    if not bench.of_pilot:
        raise SystemExit(f"pilot_split: {bench.dataset} is not a pilot dataset in the launch registry")
    test = tuple(sorted(a.name for a in bench.boots if a.set == PILOT_SET))
    training = tuple(sorted(a.name for a in bench.boots if a.set == DEVELOPMENT_SET))
    if not test:
        raise SystemExit(f"{bench.dataset}: no pilot boot in the bench")
    if set(training) & set(test):
        raise SystemExit("pilot_split: boots both in training and judged")
    return Split(dataset=bench.dataset, schema="pilot", outer="pilot", inner=-1,
                 training=training, validation=(), test=test)


def sealed_test_split(bench: Bench) -> "Split":
    """Stage 2 (A3 point f): with the verified seal and the bench in "only_test" mode, training = all the development boots (orphans included), empty validation, test = the sealed boots (and on the launch datasets the split test, decision 5). The sealed boots are never anywhere else."""
    if bench.sealed_mode != "only_test":
        raise SystemExit("sealed_test_split wants the bench loaded with sealed='only_test'")
    perimeter.require_seal(f"sealed_test_split on {bench.dataset}")
    test = tuple(sorted(a.name for a in bench.boots if a.set in _NOT_DEVELOPMENT))
    training = tuple(sorted(a.name for a in bench.boots if a.set == DEVELOPMENT_SET))
    if not test:
        raise SystemExit(f"{bench.dataset}: no sealed boot in the bench")
    d = Split(dataset=bench.dataset, schema="sealed_test", outer="sealed_test", inner=-1,
              training=training, validation=(), test=test)
    if set(d.training) & set(d.test):
        raise SystemExit("sealed_test_split: boots both in training and in the test")
    return d


# ------------------------------------------------------------ inner folds
def stratified_folds(boots: tuple[Boot, ...], k: int) -> tuple[tuple[str, ...], ...]:
    """Distributes the boots over k folds, stratum by stratum, without a seed.

    THE RULE, from the campaign protocol, section 3.1: the boots are distributed stratum by stratum, in order of boot time, in rotation. Ordering by time and not at random makes the distribution reproducible without a seed, and one seed less is one lever less to cheat on later.

    A DEVIATION FROM THE TEXT, DECLARED AND MEASURED. The text says that the first boot OF THE STRATUM goes to the first fold. Taken literally, every stratum starts again from zero, and on C3 with k=5 this leaves one fold without any Slow Drift boot every time the outer loop removes a Slow Drift boot of the robot: the two Slow Drift strata drop to 4 and 4, and together they cover only folds 0-3. Measured by check_class_coverage(), which counts the cases. Here the rotation CONTINUES from one stratum to the next: the following stratum starts from the fold where the previous one stopped. It stays deterministic, it stays without a seed, and the coverage holds on all the outer loops of the three datasets.
    """
    if k < 2:
        raise ValueError(f"inner k must be at least 2, received {k}")
    per_stratum: dict[tuple[str, str], list[Boot]] = {}
    for a in boots:
        per_stratum.setdefault(a.stratum, []).append(a)

    folds: list[list[str]] = [[] for _ in range(k)]
    position = 0
    # The order of the strata is alphabetical: deterministic and independent of the order in which the manifest lists
    # the runs.
    for stratum in sorted(per_stratum):
        for a in sorted(per_stratum[stratum], key=lambda x: (x.instant, x.name)):
            folds[position % k].append(a.name)
            position += 1
    return tuple(tuple(sorted(p)) for p in folds)


# ---------------------------------------------------------------- split
@dataclass(frozen=True)
class Split:
    """Who is where, for one cell. All three sets, always.

    The fields keep their Italian names: other modules read them.
    """

    dataset: str
    schema: str                  # 'nested', 'not_nested' or 'reserved'
    outer: str                 # test boot, or 'fixed_block'
    inner: int                 # index of the inner fold, -1 if not nested
    training: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    # The deviations from the text of the protocol, written. Empty means that the split is exactly the one described.
    # It does not enter the identifier: the split stays the same, only what is declared about it changes.
    deviation: str = ""

    @property
    def identifier(self) -> str:
        """Stable name of the split, the one that goes into the cell's signature."""
        if self.schema == "not_nested":
            return f"not_nested/fold={self.inner}"
        if self.schema == "reserved":
            return "reserved/trial"
        if self.schema == "sealed_test":
            return "sealed_test/finale"
        if self.schema == "pilot":
            return "pilot/judged"
        return f"nested/est={self.outer}/int={self.inner}"


def nested_splits(bench: Bench, k: int | None = None) -> tuple[Split, ...]:
    """The leave-one-boot-out outer loop, with the inner loop inside.

    WHY THIS WAY AND NOT A FIXED SPLIT, from the campaign protocol, section 3.1: with a test block drawn at random, in simulation one time out of three the test does not contain even one Slow Drift boot, and stratifying gives only one, which is not a result. Here every boot acts as test exactly once, so the outer loop needs no stratification.

    The orphan boots never act as test, because they carry no positives, and do not enter the inner folds: they are in training everywhere.
    """
    _old_stages_only(bench, "nested_splits")
    k = bench.k_inner() if k is None else k
    with_runs = bench.with_run()
    orphan_names = tuple(a.name for a in bench.orphans())

    splits = []
    for held_out in with_runs:
        rest = tuple(a for a in with_runs if a.name != held_out.name)
        folds = stratified_folds(rest, k)
        for i, fold in enumerate(folds):
            training = tuple(sorted(
                [a.name for a in rest if a.name not in fold] + list(orphan_names)))
            splits.append(Split(
                dataset=bench.dataset,
                schema="nested",
                outer=held_out.name,
                inner=i,
                training=training,
                validation=fold,
                test=(held_out.name,),
            ))
    return tuple(splits)


def non_nested_split(bench: Bench) -> Split:
    """A single split in three blocks, stratified.

    It is the scheme almost all the literature uses, and the one with which our numbers are comparable with the numbers published by others. It must be done, because the difference between this and the nested one is the optimism of selection, which section 3.4 of the campaign protocol asks to publish as a result.

    The distribution reuses stratified_folds with k=5: three folds in training, one in validation, one in the test set. No seed, as above.

    A FORCED DEVIATION, MEASURED AND DECLARED IN THE SPLIT ITSELF. Two constraints of the protocol do not hold together on these data. The first is the 60/20/20 distribution of section 3.4 of the campaign protocol; the second is that at least three validation boots are needed, because with one only the 95 per cent relative error on the threshold in simulation is 39 per cent, that is the declared operating point would be worth between 0.6 and 1.4 alarms per hour (section 3.2, here MIN_CALIBRATION_BOOTS). With twelve development boots in C1_sim and fourteen in C2_robot, one fifth is TWO, that is below the minimum: measured, with the bare distribution the plan declares 24,256 cells out of 45,772 not runnable, 53 per cent, all with this reason.

    The cure is the smallest that satisfies both: boots are moved FROM TRAINING to validation, one at a time, until validation reaches the minimum. Training has eight and ten of them, so training pays. The choice of which to move is neither free nor random: first the boots whose CLASS is missing in validation, because a validation fold blind to a class cannot choose anything for that class; for equal class, the most recent boot, that is by decreasing boot time. It stays deterministic and stays without a seed.

    The result is not hidden: it ends up in `Split.deviation`, the plan prints it and every cell's row carries it. An alternative would be changing k from 5 to 4, and it is not taken because it would also move the test set and the declared distribution of the protocol; this moves the bare minimum and writes it. Choosing k=4 instead is one line.
    """
    _old_stages_only(bench, "split_not_nested")
    with_runs = bench.with_run()
    index = {a.name: a for a in with_runs}
    orphan_names = tuple(a.name for a in bench.orphans())
    folds = stratified_folds(with_runs, NON_NESTED_K)
    training = [n for i in NON_NESTED_TRAINING_FOLDS
                for n in folds[i]]
    validation = list(folds[NON_NESTED_VALIDATION_FOLD])
    test = folds[NON_NESTED_TEST_FOLD]

    moved: list[str] = []
    while len(validation) < MIN_CALIBRATION_BOOTS:
        # Training does not go below the same minimum: below that number the cell is not a validation defect,
        # it is a training defect, and it must be declared not runnable by feasibility().
        if len(training) <= MIN_CALIBRATION_BOOTS:
            break
        classes_in_validation = {index[n].prevalent_class for n in validation}
        candidates = sorted(
            training,
            key=lambda n: (index[n].prevalent_class in classes_in_validation,
                           -index[n].instant, n))
        choice = candidates[0]
        training.remove(choice)
        validation.append(choice)
        moved.append(choice)

    deviation = ""
    if moved:
        deviation = (
            f"{len(moved)} boots moved from training to "
            f"validation to reach the minimum of {MIN_CALIBRATION_BOOTS} "
            f"that the calibration of the threshold requires (campaign protocol, section 3.2): "
            + ", ".join(moved)
            + f". The declared distribution 60/20/20 becomes "
            f"{len(training)}/{len(validation)}/{len(test)} boots.")

    return Split(
        dataset=bench.dataset,
        schema="not_nested",
        outer="fixed_block",
        inner=-1,
        training=tuple(sorted(training + list(orphan_names))),
        validation=tuple(sorted(validation)),
        test=test,
        deviation=deviation,
    )


def reserved_split(bench: Bench) -> Split:
    """The split of the reserved arm: the three boots as the TEST.

    WHY IT IS A SEPARATE SPLIT AND NOT A FOLD. The reserved arm is declared separate from the campaign (reserved plan, T59) and the three boots do not enter the ten: slipping them in would make the boots not comparable. The reason is mechanical and not formal: the purpose of the arm is to measure whether the model stays quiet on a heavier computational base than the one seen in training, and if that data enters training the question cancels itself (D25).

    HOW IT IS COMPOSED, with the source of every piece.
      - test: the three reserved boots, 173 174 and 175. 173 is an ORPHAN, that is it carries the baseline and no run, and it is the negative control of the regime: every detection in there is a false alarm by construction.
      - validation: the validation boots AT REST, because the operating point is calibrated on the at-rest clean data of the TIAGo and never on the reserved clean data: calibrating it on the reserved clean data would use the data the test must judge (campaign design, section 3.5).
      - training: the at-rest training boots.

    THE BENCH MUST BE LOADED WITH reserved='arm'. With 'outside' the three boots are not there and this function has no test set; with 'inside' they would also end up in training, which is violation S1.
    """
    _old_stages_only(bench, "reserved_split")
    if bench.reserved_mode != "arm":
        raise ValueError(
            f"{bench.dataset}: the reserved arm wants the bench "
            f"loaded with reserved='arm', not "
            f"{bench.reserved_mode!r}. With 'outside' the three boots are not "
            "in the bench and the trial has no test set; with "
            "'inside' they would also enter training, which is "
            "exactly the violation this arm exists to avoid")
    reserved = tuple(sorted(a.name for a in bench.boots
                       if a.set == RESERVED_SET))
    if not reserved:
        raise ValueError(
            f"{bench.dataset}: no reserved boot in the bench. "
            f"The declared blocks are {list(RESERVED_BLOCKS)}: they are not on this "
            "dataset, and the arm does not run on a dataset that "
            "does not contain them")
    # The at-rest base is the non-nested split computed WITHOUT the three reserved boots: the development bench is
    # reloaded instead of filtering here, because the stratified folds depend on how many boots there are and filtering
    # afterwards would give folds different from those the rest of the campaign uses.
    at_rest = load_boots(bench.path, reserved="outside")
    base = non_nested_split(at_rest)
    return Split(
        dataset=bench.dataset,
        schema="reserved",
        outer="reserved_test",
        inner=-1,
        training=base.training,
        validation=base.validation,
        test=reserved,
        deviation=(
            "arm declared apart: the three reserved boots "
            "act ONLY as test, the operating point is calibrated on the clean data at "
            "rest, and the result is descriptive with G=3 on the negative "
            "control and G=1 per class on the positives, without p-values "
            "(amendments to the pre-registration, T76). "
            + (base.deviation or "")),
    )


def split_from_id(bench: Bench, identifier: str) -> Split:
    """From the string in a cell's 'fold' field to its split.

    Whoever runs needs it: the plan row carries the name of the split, not its lists, and this function rebuilds them. It is the check that closes the loop: if the rebuild does not match splits.json, one of the two is old and the cell is not run.
    """
    # The plan's 'fold' field also carries the role at the end. It is tolerated because it is the form in which it
    # arrives, and asking the caller for a clean one would only move the point where the mistake is made.
    for tail in ("/validation", "/test"):
        if identifier.endswith(tail):
            identifier = identifier[: -len(tail)]
            break
    if identifier.startswith("not_nested"):
        return non_nested_split(bench)
    if identifier.startswith("reserved"):
        # THE BENCH IS RELOADED IN THE RIGHT MODE, the caller is not expected to have guessed it. This function exists to
        # rebuild a split FROM ITS NAME, and the name says everything: a reserved split wants the bench in 'arm'
        # mode. Raising an error here would mean that the `fold` field is not enough to rebuild the split, that is that
        # the loop does not close.
        if bench.reserved_mode != "arm":
            bench = load_boots(bench.path, reserved="arm")
        return reserved_split(bench)
    for d in nested_splits(bench):
        if d.identifier == identifier:
            return d
    raise KeyError(
        f"{bench.dataset}: no split is called {identifier!r}. "
        "A plan generated on a different dataset, or with a different k, does not "
        "run on this bench.")


# ---------------------------------------------------------------- material
@dataclass(frozen=True)
class Material:
    """The sessions a cell may read, divided by use.

    reference_per_run is the trap already documented: inside every test run there is a clean part before the injection, the __pre session, and it is clean and tempting. The rule is T19 of the CONTRACT: the __pre of a run in the test set is used ONLY as the reference of that run, never to calibrate anything and never to estimate a statistic that touches other runs. It lives in a separate field precisely because whoever uses it must write it.

    The class keeps its Italian name and fields: other modules read them.
    """

    training: tuple[str, ...]
    calibration: tuple[str, ...]
    evaluation: tuple[str, ...]
    reference_per_run: tuple[str, ...]
    negatives_checks: tuple[str, ...] = field(default_factory=tuple)
    # The windows every ESTIMATION session may use after the embargo, half open. Whoever reads the rows must cut here,
    # not further on.
    windows_estimate: dict[str, tuple[int, int]] = field(default_factory=dict)
    # The embargo band around every boundary, per judged session. The windows that fall inside are not counted among
    # the false alarms and do not disappear from the denominator silently: they are declared per window (V39).
    windows_in_embargo: dict[str, tuple[int, int]] = field(default_factory=dict)
    # The embargo counts, which the plan publishes.
    embargo: dict = field(default_factory=dict)
    # Why the calibration is empty, when it is. Empty means it is not.
    why_absent_calibration: str = ""


def _trim(interval: tuple[int, int], how_many: int) -> tuple[int, int]:
    """Removes `how_many` windows from the TAIL of a half-open interval."""
    first, past = interval
    return (first, max(first, past - how_many))


def material(split: Split, bench: Bench, *,
             role: str = "test") -> Material:
    """The sessions for each use, with the embargo already applied.

    TRAINING: the baseline of every training boot plus the __pre of each of its runs. The __pre is clean by construction and its boot is not judged.

    CALIBRATION of the threshold, role 'test': the clean material of the VALIDATION boots, that is their baselines plus their __pre. The baseline follows the boot it falls in, so the two sources add up. Never the test set, never the clean data of the judged run.

    EVALUATION, role 'test': the __test sessions of the runs of the test boot, plus its baseline as a pure negative control.

    THE ROLE IS NEEDED. A validation cell judges the VALIDATION boots, not the test ones: with a function blind to the role the material would say that calibration is on the validation boots while the cell judges precisely those, that is the threshold would be calibrated inside the judged session. It is the explicitly forbidden trap: "updating because it rings is the operational definition of absorbing the fault" (T19).

    FOR THE 'validation' ROLE THE CALIBRATION STAYS EMPTY, and it is an open decision, not an oversight. The two sources of the project contradict each other: section 2.1 of the campaign protocol says the threshold is estimated on the clean data of the VALIDATION boots of the current fold, the model catalogue under `per_fold` says it is estimated on the runs of the TRAINING branch of the current fold, and the contract has both forms, M14 and M18 on the training branch and M17 on the three disjoint pools. With the first the validation cell calibrates on what it judges; with the second training and calibration share the boots, against M17. Choosing here would mean deciding on method in place of the author of the method (M73), so the calibration stays empty with the reason written.

    THE EMBARGO. The material comes out ALREADY CUT: every estimation session that touches a fold boundary loses its last EMBARGO_WINDOWS_PER_SIDE windows, and the band around the boundary is declared on the judged session. The boundary that really exists in this design is only one and it lies INSIDE the recording: the __pre of a judged run is its reference and the __test is the judgement, and the __pre is a PREFIX of the __test. Measured on the manifests: 210 runs out of 210 have the windows of the __pre contained in those of the __test. It is the declared defect T09, "P0 is in-sample by construction", with the share of test already seen in training at median 0.5290. The embargo does not erase it: it removes the part due to the overlap of the windows and COUNTS what is left, in `embargo['windows_in_sample']`.

    Between different boots the embargo is VACUOUS, and this is measured instead of assumed: no recording is in two branches, so at the boundary between two boots there are no contiguous windows to discard. The count `discarded_windows_between_boots` comes out zero, and the eighth check of check_leak stays as a guard against regression.
    """
    if role not in ("test", "validation"):
        raise ValueError(f"role={role!r}: the only roles are 'test' and "
                         "'validation', and they are the two the plan generates")
    index = bench.per_name()
    training, calibration, evaluation, reference, negatives = [], [], [], [], []
    for name in split.training:
        a = index[name]
        training.extend(a.baseline)
        training.extend(a.pre)

    judged = split.test if role == "test" else split.validation
    calibration_reason = ""
    if role == "test":
        for name in split.validation:
            a = index[name]
            calibration.extend(a.baseline)
            calibration.extend(a.pre)
    else:
        calibration_reason = (
            "validation role: the source of the per-fold calibration is an "
            "open decision. Section 2.1 of the campaign protocol says validation "
            "boots, which here are the judged ones; the model catalogue under "
            "per_fold says training branch, against the three disjoint "
            "pools of M17. Until it is written with its date, no "
            "threshold is calibrated on this cell")
    for name in judged:
        a = index[name]
        evaluation.extend(a.test)
        negatives.extend(a.baseline)
        reference.extend(a.pre)

    # --- the embargo, in one place only ---------------------------------------
    estimation = sorted(set(training) | set(calibration) | set(reference))
    judgement = sorted(set(evaluation))
    estimation_windows: dict[str, tuple[int, int]] = {}
    band_windows: dict[str, tuple[int, int]] = {}
    dropped_inside = dropped_between = in_sample = 0
    boundaries: list[dict] = []

    judged_recordings: dict[str, list[str]] = {}
    for session in judgement:
        rec = bench.recording.get(session, session)
        judged_recordings.setdefault(rec, []).append(session)

    # Which boot every session belongs to. It is needed to tell a boundary INSIDE the recording from a boundary BETWEEN
    # boots, and to count the two separately instead of writing zero by hand.
    boot_of: dict[str, str] = {}
    for a in bench.boots:
        for s in a.sessions():
            boot_of[s] = a.name

    for session in estimation:
        full = bench.windows.get(session)
        if full is None:
            # A session without geometry is not cut in the dark: it is declared.
            estimation_windows[session] = (0, 0)
            boundaries.append({"session": session,
                               "outcome": "windows unknown in the manifest"})
            continue
        rec = bench.recording.get(session, session)
        if rec in judged_recordings:
            # Boundary INSIDE the recording: the estimation loses its tail.
            cut = _trim(full, EMBARGO_WINDOWS_PER_SIDE)
            removed = (full[1] - full[0]) - (cut[1] - cut[0])
            # Two separate counts, and the distinction is not formal: the first measures the overlap of the windows
            # inside a recording, the second would measure a recording straddling two branches, which grouping by boot
            # must make impossible. If the second becomes non-zero, it is not the embargo that worked harder: it is the
            # fold that is broken.
            own = boot_of.get(session)
            elsewhere = any(boot_of.get(g) != own
                            for g in judged_recordings[rec])
            if elsewhere:
                dropped_between += removed
            else:
                dropped_inside += removed
            boundary = full[1]
            for judged_session in judged_recordings[rec]:
                g = bench.windows.get(judged_session)
                if g is None:
                    continue
                band = (max(g[0], boundary - EMBARGO_WINDOWS_PER_SIDE),
                        min(g[1], boundary + EMBARGO_WINDOWS_PER_SIDE))
                if band[1] > band[0]:
                    band_windows[judged_session] = band
                # The estimation windows that are left and that the judgement sees anyway: it is T09, and it is
                # counted instead of kept quiet.
                common = (max(cut[0], g[0]), min(cut[1], g[1]))
                in_sample += max(0, common[1] - common[0])
            estimation_windows[session] = cut
            boundaries.append({"session": session, "recording": rec,
                               "confine": boundary,
                               "inside_recording": not elsewhere})
        else:
            # No boundary: the recording is judged nowhere, so there is nothing to discard. It is written.
            estimation_windows[session] = full

    return Material(
        training=tuple(sorted(training)),
        calibration=tuple(sorted(calibration)),
        evaluation=tuple(sorted(evaluation)),
        reference_per_run=tuple(sorted(reference)),
        negatives_checks=tuple(sorted(negatives)),
        windows_estimate=estimation_windows,
        windows_in_embargo=band_windows,
        embargo={
            "windows_per_side": EMBARGO_WINDOWS_PER_SIDE,
            "role": role,
            "boundaries_inside_recording": sum(
                1 for c in boundaries if c.get("inside_recording")),
            "discarded_windows_inside_recording": dropped_inside,
            "discarded_windows_between_boots": dropped_between,
            "windows_in_band_on_judgement": sum(
                b[1] - b[0] for b in band_windows.values()),
            "windows_in_sample": in_sample,
            "zeroed_references": tuple(sorted(
                s for s, r in estimation_windows.items() if r[1] <= r[0])),
        },
        why_absent_calibration=calibration_reason,
    )


def runs_per_set(split: Split, bench: Bench) -> dict[str, tuple[str, ...]]:
    """The runs of each set. The checks and whoever runs need it.

    A boot name the dataset does not have raises with the name written inside the message. Before, it raised a bare KeyError, and a bare KeyError in the middle of a six-day campaign does not say on which split to stop.
    """
    index = bench.per_name()
    out = {}
    for label, names in (("training", split.training),
                         ("validation", split.validation),
                         ("test", split.test)):
        unknown = [n for n in names if n not in index]
        if unknown:
            raise ValueError(
                f"{bench.dataset}: the {label} set of the split "
                f"{split.identifier} names boots that do not "
                f"exist: {unknown}")
        out[label] = tuple(sorted(
            r for n in names for r in index[n].run))
    return out


# ----------------------------------------------------------------- checks
def check_leak(split: Split, bench: Bench, *,
               mat: Material | None = None,
               role: str = "test") -> tuple[str, ...]:
    """The checks that prevent a leak. An empty tuple if the split is sound.

    They are not style checks. The project has already paid for each of them: the fold per block put the same boot in training and in test, the threshold was calibrated on the same material it was measured on, and model selection looked at the table that was then published.

    `mat` serves one thing only: testing the eighth check by passing a material built by hand WITHOUT the embargo. Without that lever the check would always run on the material that cuts itself out, and a test that cannot fail proves nothing.
    """
    faults: list[str] = []
    index = bench.per_name()
    sets = {
        "training": set(split.training),
        "validation": set(split.validation),
        "test": set(split.test),
    }

    # 1. No boot in two sets at once.
    # the three pairs, written out: a comparison of the names would depend on the language of the names
    for first, second in (("training", "validation"), ("training", "test"), ("test", "validation")):
        common = sets[first] & sets[second]
        if common:
            faults.append(
                f"boots in {first} and in {second} together: "
                f"{sorted(common)}")

    # 2. No forgotten boot and no invented name.
    everything = {a.name for a in bench.boots}
    union = sets["training"] | sets["validation"] | sets["test"]
    if union - everything:
        faults.append(f"boots that do not exist in the dataset: {sorted(union - everything)}")
        # It stops here: the checks that follow read the runs and sessions of every named boot, and on an invented name
        # there is nothing to read. Returning with the fault found is more useful than raising.
        return tuple(faults)
    if everything - union and split.schema != "reserved":
        faults.append(f"boots not assigned to any set: {sorted(everything - union)}")
    elif everything - union:
        # IN THE RESERVED ARM THE AT-REST TEST BOOTS STAY OUT, AND IT MUST BE SO. The reserved test does not touch
        # them: its test set is the three reserved boots and its calibration is the at-rest clean data of the
        # validation set. Putting the at-rest test set into the same split as well would mean opening those two boots
        # for a question that does not concern them. The check is skipped here and the list of who stays out goes into
        # the cell's row, so it stays written instead of being inferred.
        pass

    # 3. No run of the test set in training or in validation. The check is redone on the runs and not on the boot
    #    names, because rows are read from the runs, and a mapping mistake would only show here.
    runs = runs_per_set(split, bench)
    for other in ("training", "validation"):
        common = set(runs["test"]) & set(runs[other])
        if common:
            faults.append(f"test runs also in {other}: {sorted(common)}")

    # 4. No session of the test set in the training or calibration material.
    if mat is None:
        mat = material(split, bench, role=role)
    test_sessions = {s for n in split.test for s in index[n].sessions()}
    for label, items in (("training", mat.training),
                         ("calibration", mat.calibration)):
        common = test_sessions & set(items)
        if common:
            faults.append(
                f"sessions of the test boot in the {label} material: "
                f"{sorted(common)}")

    # 5. The __pre of the test runs is never calibration material. It is trap T19 of the CONTRACT, and it is separate
    #    from 4 because the __pre is clean and therefore looks harmless.
    common = set(mat.reference_per_run) & (set(mat.calibration) | set(mat.training))
    if common:
        faults.append(f"__pre of a test run used to calibrate or train: {sorted(common)}")

    # 6. Orphan boots never act as test and never calibrate: they carry no positives, so in the test set they would
    #    measure nothing.
    for name in split.test + split.validation:
        if not index[name].orphan:
            continue
        # THE DECLARED EXCEPTION, AND ONLY ONE: 173 of the reserved arm. The general rule is right, "orphans carry no
        # positives so in the test set they would measure nothing", and the complementary rule, "orphans count as free
        # clean data in training", is FALSE on this boot: 173 is the negative control of the regime, and putting it in
        # training or calibration would mean calibrating the threshold on the regime to be measured (charge S1). Here it
        # is in the test set, and what it measures is not a positive: it is M5, alarms and episodes per hour on the
        # reserved clean data. The cell declares it in the `misura_del_test` field.
        if (split.schema == "reserved"
                and index[name].set == RESERVED_SET
                and name in split.test):
            continue
        faults.append(f"orphan boot {name} outside the training")

    # 7. In the nested scheme the test set is a single boot, by construction.
    if split.schema == "nested" and len(split.test) != 1:
        faults.append(
            f"nested scheme with {len(split.test)} boots in the test, "
            "leave-one-boot-outside wants one")

    # 8. THE EMBARGO, and the check is done ON THE WINDOWS and not on the names. Every estimation session that touches
    #    a boundary inside its own recording must have lost at least EMBARGO_WINDOWS_PER_SIDE windows from its tail.
    #    The reason why the windows and not the names are looked at is the same as for check 3: a calibration split
    #    bit for bit identical to the evaluation one, 3,081 windows out of 3,081, passes a check on the names.
    judged_recordings = {bench.recording.get(s, s)
                         for s in mat.evaluation}
    for session in sorted(set(mat.training) | set(mat.calibration)
                          | set(mat.reference_per_run)):
        full = bench.windows.get(session)
        if full is None:
            continue
        if bench.recording.get(session, session) not in judged_recordings:
            continue
        usable = mat.windows_estimate.get(session)
        if usable is None:
            faults.append(
                f"the estimation session {session} touches a fold boundary and "
                "the material does not declare which windows it can use: "
                "the embargo was not applied")
            continue
        removed = (full[1] - full[0]) - max(0, usable[1] - usable[0])
        if removed < EMBARGO_WINDOWS_PER_SIDE:
            faults.append(
                f"embargo not applied on {session}: at the boundary "
                f"{removed} windows were discarded against the "
                f"{EMBARGO_WINDOWS_PER_SIDE} declared")

    # 9. No sealed and no reserved boots in training or in validation, because validation is the pool that
    #    calibrates the threshold. It is skipped only if an explicit declaration put them back in, and in that case
    #    the declaration is in the plan and every cell is marked exploratory: silence is the only thing the check
    #    forbids.
    for name in split.training + split.validation + split.test:
        a = index[name]
        if a.set == DEVELOPMENT_SET:
            continue
        if a.set in bench.inside_per_declaration:
            continue
        # THE RESERVED ARM IS THE ONLY EXCEPTION, AND ONLY IN THE TEST SET. The three reserved boots are in the
        # bench to be judged, and the check that matters is that they are not also in training or in validation: if
        # they were, the question of the arm would cancel itself (D25). This branch accepts them in the test set and
        # makes them fail elsewhere, which is the right direction.
        if (split.schema == "reserved"
                and a.set == RESERVED_SET
                and bench.reserved_mode == "arm"
                and name in split.test
                and name not in split.training
                and name not in split.validation):
            continue
        faults.append(
            f"boot {name} of the set {a.set} (blocks "
            f"{list(a.blocks)}) inside a split without a declaration")

    return tuple(faults)


def feasibility(split: Split, bench: Bench, *,
                requested_class: str | None = None,
                min_calibration_boots: int = MIN_CALIBRATION_BOOTS,
                ) -> tuple[bool, str]:
    """Says whether the cell has enough data, and if not why.

    It serves not to let a cell run on nothing. A cell that runs on insufficient material does not fail: it produces a plausible number, and that is the worst fault of all.
    """
    index = bench.per_name()
    mat = material(split, bench)

    if not split.test:
        return False, "no boot in the test"
    if not mat.evaluation:
        return False, (f"the test boot {split.test[0]} has no sessions "
                       "to judge: it is an orphan or its runs were discarded")
    if not split.training:
        return False, "no boot in training"
    if not mat.training:
        return False, "no clean session in training"
    if not split.validation:
        return False, "no boot in validation: nothing to choose on"
    if len(split.validation) < min_calibration_boots:
        return False, (
            f"{len(split.validation)} validation boots against the "
            f"{min_calibration_boots} that the calibration of the threshold needs "
            "(with only one, the 95% relative error of the threshold in "
            "simulation is 39%)")
    if not mat.calibration:
        return False, "no clean session in validation: the threshold cannot be calibrated"

    # THE EMBARGO CAN ZERO A REFERENCE, and then the cell is not defined. Measured on the manifests: no run of these
    # three datasets has a __pre of thirty windows or less, so this branch does not fire on them, but the margin is
    # thin.
    # The minimum of reference windows left after the cut is 13 on C1_sim and 11 on C2_robot, against a median of 54.5
    # and 76. The branch stays because the day a shorter recording enters the perimeter the cell must say so, not run
    # on eleven windows and produce a plausible number.
    zeroed = mat.embargo.get("zeroed_references") or ()
    if zeroed:
        return False, (
            f"the embargo of {EMBARGO_WINDOWS_PER_SIDE} windows per side "
            f"zeroes the reference of {len(zeroed)} sessions, the first is "
            f"{zeroed[0]}: the cell is not defined and it is skipped by declaring it")

    if requested_class is not None:
        if requested_class not in CLASSES:
            raise ValueError(f"unknown class: {requested_class!r}, "
                             f"the three are {CLASSES}")
        if not any(index[n].has_class(requested_class) for n in split.test):
            return False, (f"no run of class {requested_class} in the test "
                           f"{split.test[0]}")
        if not any(index[n].has_class(requested_class) for n in split.validation):
            return False, (f"no run of class {requested_class} in validation: "
                           "the choice on that fold would be blind to the class")
    return True, ""


def check_class_coverage(bench: Bench, k: int | None = None) -> dict:
    """Counts the inner folds left without a class, over all the outer loops.

    It is the numerical check of the choice of k in section 3.1 of the campaign protocol. It is not a unit test: it is a measurement to redo if the data change, because the Slow Drift class sits on few boots and the margin is thin.
    """
    k = bench.k_inner() if k is None else k
    holes = {c: 0 for c in CLASSES}
    total = 0
    index = bench.per_name()
    for d in nested_splits(bench, k):
        total += 1
        for cls in CLASSES:
            if not any(index[n].has_class(cls) for n in d.validation):
                holes[cls] += 1
    return {"dataset": bench.dataset, "k": k, "checked_folds": total,
            "folds_without_class": holes}


# ----------------------------------------------------- seeds and aggregation
def statistic_across_seeds(values: dict[int, float], *,
                           deterministic: bool = False,
                           resolution_of_table: float | None = None) -> dict:
    """Minimum as primary, median and maximum next to it, and the band in the same row.

    `values` is seed -> score. For a deterministic model a single value is passed with `deterministic=True`, and the row carries the word "deterministic" instead of a statistic across seeds: eight copies of the same number inflate the count without measuring anything.

    It REFUSES a list of seeds that is not the frozen one, because choosing the seeds afterwards is selection just as changing the statistic afterwards is (00_AVVISO:80). The list [0,1,2,3,4] used has nothing to do with the eight declared ones, and passing it here stops.

    THE BAND IS NOT AN ORNAMENT. A model with a wide band is cited as UNSTABLE, not with its number: the number to cite is not "5 out of 5", it is "two out of eight". If the band across seeds exceeds the resolution of the table, the row comes out with `unstable=True` and the number is not cited.

    The exception messages are recorded by run_mechanisms in its output, so they stay as they are.
    """
    if deterministic:
        if len(values) != 1:
            raise ValueError(
                f"deterministic with {len(values)} seeds: a deterministic "
                "model runs only once, and if it runs more times either "
                "it is not deterministic or the seed is not imposed")
        single = next(iter(values.values()))
        return {"primary_statistic": "deterministic", "primary": single,
                "min": single, "median": single, "max": single,
                "band": 0.0, "seeds": tuple(values), "unstable": False,
                "riga": f"deterministico {single:.4f}"}

    seeds = tuple(sorted(values))
    if seeds != tuple(sorted(DECLARED_SEEDS)):
        raise ValueError(
            f"seeds {list(seeds)} against the eight declared "
            f"{list(DECLARED_SEEDS)}: the list is frozen in "
            "the pre-registration of the campaign, and changing it after seeing the "
            "results is selection")
    points = [float(values[s]) for s in seeds]
    minimum, maximum = min(points), max(points)
    median = float(statistics.median(points))
    band = maximum - minimum
    threshold = resolution_of_table
    unstable = bool(threshold is not None and band > threshold)
    return {
        "primary_statistic": PRIMARY_SEED_STATISTIC,
        "primary": minimum,
        "min": minimum, "median": median, "max": maximum,
        "band": band, "seeds": seeds, "unstable": unstable,
        "riga": (f"minimum {minimum:.4f} median {median:.4f} maximum "
                 f"{maximum:.4f} band {band:.4f}"
                 + (" INSTABILE" if unstable else "")),
    }


def aggregate(values_per_run: dict[str, float],
              fold_of_run: dict[str, str]) -> dict:
    """The TWO aggregation statistics, both or nothing.

    PRIMARY: mean of folds, because the declared statistical unit is the boot. It is computed in two stages and NOT weighted: one statistic per recording, then a simple mean per boot, then a simple mean across boots. Weighting by rows makes the block with more runs dominate, and the density is 72.6 rows per window on the robot against 11.9 in simulation, that is an implicit weight factor of six.

    DECLARED SECONDARY: median per recording, that is the median over all the runs without going through the boot.

    It FAILS if one of the two cannot be computed, instead of printing only one. The reason is measured: changing statistic flips the lead, pca_node_fusion 0.8738 with the per-run median against maha_node 0.7932 with the mean of folds. A row with a single statistic does not say who wins, it says who wins with that one.
    """
    if not values_per_run:
        raise ValueError("no value to aggregate: the row is not written "
                         "with zero runs, it is declared not measurable")
    unknown = sorted(r for r in values_per_run if r not in fold_of_run)
    if unknown:
        raise ValueError(
            f"runs without a boot in the map: {unknown}. The boot is "
            "read from folds.json and not guessed from the name of the block (M05)")
    per_fold: dict[str, list[float]] = {}
    for run, v in values_per_run.items():
        per_fold.setdefault(fold_of_run[run], []).append(float(v))
    means = {f: float(statistics.fmean(v)) for f, v in sorted(per_fold.items())}
    return {
        "primary_statistic": PRIMARY_AGGREGATION,
        "secondary_statistic": SECONDARY_AGGREGATION,
        "fold_mean": float(statistics.fmean(means.values())),
        "median_per_recording": float(
            statistics.median(float(v) for v in values_per_run.values())),
        "per_fold": means,
        "G": len(means),
        "n_run": len(values_per_run),
    }


def resolution(g: int) -> tuple[float, str]:
    """The minimum detectable difference at G boots, and how it was obtained.

    The three measured points are 0.0824 at G=4, 0.045 at G=8 and 0.0342 at G=12. Between two points it is interpolated linearly and the interpolation IS DECLARED, because it is a number of ours and not of the document. Below G=4 and above G=12 there is no extrapolation: the extreme point is used and written, because extrapolating a resolution downwards is the way to declare a winner that is not there.
    """
    if g < 1:
        raise ValueError(f"G={g}: a table without boots has no "
                         "resolution, and it is not a table")
    points = sorted(RESOLUTION_PER_G)
    if g in RESOLUTION_PER_G:
        return RESOLUTION_PER_G[g], f"measured at G={g}"
    if g < points[0]:
        return (RESOLUTION_PER_G[points[0]],
                f"G={g} is below the smallest measured G={points[0]}: the "
                "resolution of G=4, the widest of the three, is used")
    if g > points[-1]:
        return (RESOLUTION_PER_G[points[-1]],
                f"G={g} is above the largest measured G={points[-1]}: the "
                "resolution of G=12 is used, without extrapolating")
    low = max(p for p in points if p < g)
    high = min(p for p in points if p > g)
    share = (g - low) / (high - low)
    value = (RESOLUTION_PER_G[low]
             + share * (RESOLUTION_PER_G[high] - RESOLUTION_PER_G[low]))
    return (value, f"interpolated between G={low} and G={high}, declared")


def rank_models(values: dict[str, dict[str, float]],
                fold_of_run: dict[str, str], *,
                statistic: str = PRIMARY_AGGREGATION,
                ndc: float = MEASURED_NDC) -> dict:
    """Ranks the models and REFUSES to declare a winner below resolution.

    `values` is model -> run -> score. It aggregates with both statistics and ranks on the one declared primary, which is the mean of folds.

    TWO RULES, both written beforehand, and the first is the harder one.

    The first is the metrological verdict: "ndc >= 5 the ranking of the models is published; 2 <= ndc < 5 only above or below the floor; ndc < 2 no ranking, and the R&R itself becomes the result". The value measured on the bench is percent GRR about 100 and ndc about 1, that is "the instrument is NOT capable of ranking the models against each other". This is why the default of `ndc` is the measured value and not a convenient one: whoever wants a ranking must first remeasure the R&R on the new bench, and that measurement is itself a result.

    The second is the resolution: if the gap between the first and the second is below the minimum detectable difference at the table's G, the verdict is "indistinguishable" and the name of the first is not written as the winner. The number that makes it necessary: the winner won by 0.0027 against a resolution of 0.045 at G=8 and 0.0824 at G=4, that is thirty times below (ACCUSE.md E7).

    It also returns `riga`, which is the sentence to print: the rule asks for the refusal to be WRITTEN, with the gap and the resolution next to it, not only decided.
    """
    if statistic not in (PRIMARY_AGGREGATION, SECONDARY_AGGREGATION):
        raise ValueError(
            f"statistic {statistic!r} unknown: the two declared ones are "
            f"{PRIMARY_AGGREGATION} as primary and "
            f"{SECONDARY_AGGREGATION} as secondary")
    if not values:
        raise ValueError("no model to rank")

    rows = []
    for model in sorted(values):
        a = aggregate(values[model], fold_of_run)
        rows.append({"model": model, **a})
    # The ranking is by decreasing score, and for equal score by name: without the second criterion two identical
    # cells would swap places between two runs, and the page of the best ones would not be reproducible.
    rows.sort(key=lambda r: (-r[statistic], r["model"]))

    degrees = sorted({r["G"] for r in rows})
    g_table = min(degrees)
    resolution_value, how = resolution(g_table)
    gap = (rows[0][statistic] - rows[1][statistic]
           if len(rows) > 1 else None)

    if ndc < MIN_NDC_FOR_RANKING:
        verdict = VERDICT_INDISTINGUISHABLE
        reason = (f"ndc {ndc:.2f} under the minimum {MIN_NDC_FOR_RANKING}: "
                  "no ranking is published, and the R&R itself is the "
                  "result")
        publishable = False
    elif gap is None:
        verdict = rows[0]["model"]
        reason = "a single model: there is no ranking to declare"
        publishable = True
    elif gap < resolution_value:
        verdict = VERDICT_INDISTINGUISHABLE
        reason = (f"gap {gap:.4f} under the resolution "
                  f"{resolution_value:.4f} at G={g_table} ({how}): the "
                  "first name is not written as the winner")
        publishable = False
    else:
        verdict = rows[0]["model"]
        reason = (f"gap {gap:.4f} above the resolution "
                  f"{resolution_value:.4f} at G={g_table} ({how})")
        publishable = True

    if len(degrees) > 1:
        reason += (f"; WARNING: the models do not have the same G, {degrees}, "
                   "so the resolution used is that of the smallest G")

    return {
        "statistic_of_ordering": statistic,
        "ranking": rows,
        "G": g_table,
        "resolution": resolution_value,
        "as_resolution": how,
        "gap": gap,
        "ndc": ndc,
        "verdict": verdict,
        "reason": reason,
        "publishable_ranking": publishable,
        "riga": f"verdict: {verdict}. {reason}",
    }


# --------------------------------------------------------------------- view
def _summary(bench: Bench) -> None:
    """Prints the real numbers of the bench. It serves to check, not the scheduler."""
    with_runs, orphans = bench.with_run(), bench.orphans()
    print(f"=== {bench.dataset}: {len(bench.boots)} boots "
          f"({len(with_runs)} with runs, {len(orphans)} orphans), "
          f"{sum(len(a.run) for a in bench.boots)} runs")
    strata: dict[tuple[str, str], int] = {}
    for a in with_runs:
        strata[a.stratum] = strata.get(a.stratum, 0) + 1
    for s in sorted(strata):
        print(f"    stratum {s}: {strata[s]} boots")
    for cls in CLASSES:
        n_boots = sum(1 for a in with_runs if a.has_class(cls))
        n_runs = sum(1 for a in with_runs for _, c in a.run_classes if c == cls)
        print(f"    carrying {cls:20s} {n_boots:3d} boots  {n_runs:3d} runs")
    if orphans:
        print(f"    orphans, always in training: {[a.name for a in orphans]}")
    if bench.excluded:
        for label in (SEALED_SET, RESERVED_SET):
            out = [(n, b) for n, e, b in bench.excluded if e == label]
            if out:
                print(f"    OUT as {label}: "
                      + ", ".join(f"{n} (blocks {list(b)})" for n, b in out))
    if bench.inside_per_declaration:
        print("    IN by explicit declaration, exploratory cells: "
              f"{list(bench.inside_per_declaration)}")

    k = bench.k_inner()
    nested = nested_splits(bench, k)
    val = sorted({len(d.validation) for d in nested})
    print(f"  nested: {len(with_runs)} outer x k={k} = {len(nested)} splits, "
          f"validation folds from {val[0]} to {val[-1]} boots")
    print("  class coverage in the inner folds: "
          f"{check_class_coverage(bench, k)['folds_without_class']}")

    nn = non_nested_split(bench)
    print(f"  non nested: training {len(nn.training)}, "
          f"validation {len(nn.validation)}, test {len(nn.test)}")

    faults = sum(len(check_leak(d, bench)) for d in nested) + len(check_leak(nn, bench))
    not_runnable = [d for d in nested if not feasibility(d, bench)[0]]
    print(f"  leak checks violated: {faults}")
    print(f"  nested splits not runnable: {len(not_runnable)} out of {len(nested)}")
    for d in not_runnable[:3]:
        print(f"      {d.identifier}: {feasibility(d, bench)[1]}")

    # The embargo, on the first nested split: the real counts, not the rule.
    m = material(nested[0], bench)
    e = m.embargo
    print(f"  embargo: {e['windows_per_side']} windows per side, "
          f"{e['boundaries_inside_recording']} boundaries inside the "
          f"recording, {e['discarded_windows_inside_recording']} "
          f"windows discarded from the estimation, "
          f"{e['discarded_windows_between_boots']} discarded between boots")
    print(f"      windows still in sample after the cut: "
          f"{e['windows_in_sample']} (it is the declared defect T09, not an "
          "effect of the embargo)")


def main() -> int:
    print(f"declared seeds: {list(DECLARED_SEEDS)}, primary statistic "
          f"{PRIMARY_SEED_STATISTIC}, next to it "
          f"{list(SIDE_SEED_STATISTICS)}")
    print(f"aggregation: {PRIMARY_AGGREGATION} primary, "
          f"{SECONDARY_AGGREGATION} declared secondary")
    print(f"resolution: {RESOLUTION_PER_G}, measured ndc {MEASURED_NDC} "
          f"against the minimum {MIN_NDC_FOR_RANKING} for a ranking")
    print()
    for name in ("C1_sim", "C2_robot", "C3_sim_robot"):
        _summary(load_boots(DATASET_ROOT / name))
        print()
    return 0


# ---------------------------------------------------------------- the "launch" stage
# The five-fold lane of the orchestrator families. No function above changes: the old stages stay refused on the
# launch datasets (_old_stages_only). The unit is the fold of the assignment written by fold_assignment.py, read and
# anchored with perimeter.check_assignment; the runs are those of rule D1 of the launch meter (the same as
# measurement_bench.launch_runs): forbidden block out, boot outside the assignment out, block that is not among the
# development blocks of its boot out, fake runs out; a sealed block kept stops everything.
LAUNCH_MODES = ("adapted_on_run", "trained", "supervised")
LAUNCH_STAGE = "launch"


def launch_fold_sets(mode: str, k: int = 5) -> list:
    """The sets of training folds that a mode asks for.

    Fitted on the run: [None] (one file per dataset). Trained, not supervised: the "rings" of the bench (k outer ones of k-1 folds and C(k,2) of k-2: 15), so that the inner ring of the launch meter never judges a fold it has seen. Supervised: the 25 distinct sets of meter.supervised_trainings (5 + C(5,2) + C(5,3)), imported and not copied.
    """
    if mode == "adapted_on_run":
        return [None]
    t = set(range(k))
    if mode == "trained":
        out = [tuple(sorted(t - {e})) for e in range(k)]
        out += [tuple(sorted(t - {e, j})) for e in range(k) for j in range(e + 1, k)]
        return out
    if mode == "supervised":
        from ros2_anomaly.orchestration.launch import meter as ML  # noqa: PLC0415
        return [tuple(x) for x in ML.supervised_trainings(k)[1]]
    raise ValueError(f"launch mode {mode!r}: the only values are {LAUNCH_MODES}")


def launch_fold_tag(fold) -> str:
    return "run" if fold is None else "fa" + "-".join(str(int(x)) for x in fold)


def launch_development(path, assignment_file) -> dict:
    """The development runs of a launch dataset, from the anchored assignment, without opening a session.

    Returns dict(sha256_assignment, assignment_file, assignment_sha256_file, k, run={run: (boot, machine, fold)}, outside={run: reason}, boots={boot: (machine, fold)}). It stops if the dataset is not a launch dataset (perimeter.require_admitted), if the assignment is not anchored (perimeter.check_assignment), if a sealed block is among the kept runs or if the machine in the manifest is not that of the assignment.
    """
    import hashlib  # noqa: PLC0415
    from ros2_anomaly.orchestration.launch import fold_assignment as AF  # noqa: PLC0415
    from ros2_anomaly.orchestration.launch import meter as ML  # noqa: PLC0415
    path = Path(path)
    if perimeter.require_admitted(path, "launch_development") != "launch":
        raise SystemExit(f"launch_development: {path} is not a launch dataset (launch registry)")
    af = Path(assignment_file)
    text = af.read_bytes()
    doc = json.loads(text)
    idx, k = ML.build_index(doc)
    perimeter.check_assignment(doc)
    folds = json.loads((path / "folds.json").read_text())
    man = json.loads((path / "manifest.json").read_text())["runs"]
    belt = AF.safety_belt_sealed()
    kept, out = {}, {}
    for boot, runs in folds.items():
        for r in runs:
            m = re.search(r"block(\d+)", r)
            b = int(m.group(1)) if m else None
            if b is None:
                out[r] = "name of the run without block<number>"
            elif (man.get(r) or {}).get("sham"):
                out[r] = "sham"
            elif b in idx.forbidden:
                out[r] = f"block {b} among «{idx.forbidden[b]}» of the perimeter"
            elif boot not in idx:
                out[r] = f"boot {boot} outside the assignment"
            elif b not in idx.blocks[boot]:
                out[r] = f"block {b} is not among the development blocks of the boot {boot}"
            else:
                machine, f = idx[boot]
                if b in belt:
                    raise SystemExit(f"launch_development: {r}: sealed block inside the fold assignment")
                if (man.get(r) or {}).get("machine") not in (None, "", machine):
                    raise SystemExit(f"launch_development: {r}: machine {man[r]['machine']} in the manifest, {machine} "
                                     "in the assignment")
                kept[r] = (boot, machine, int(f))
    return dict(sha256_assignment=idx.sha, assignment_file=str(af),
                assignment_sha256_file=hashlib.sha256(text).hexdigest(), k=int(k),
                run=dict(sorted(kept.items())), outside=dict(sorted(out.items())),
                boots={a: (m, f) for a, m, f in sorted(kept.values())})


if __name__ == "__main__":
    raise SystemExit(main())
