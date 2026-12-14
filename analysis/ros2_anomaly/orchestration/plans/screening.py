#!/usr/bin/env python3
"""The screening plan: the wave `screening_20261021`.

WHY A SEPARATE GENERATOR AND NOT A STAGE OF plan.py
------------------------------------------------------------------------------
The screening has decisions of its own, declared: a split READ from a file and not recomputed (for C3 the protocol module would give a different one, while the screening wants the union of C1 and C2), the protocols per dataset, the per-fold threshold only, the Slow Drift judgments as subcells, the pools from the training boots only, no test cells. Putting them in plan.py as conditional branches would touch the generator of all the other stages. Here its functions are IMPORTED (signature, oat_combinations, _to_exclude, short_label, write, Counts) together with those of the scheduler (roots, normalize_cell, plan_signature), so that a screening cell has the same shape and the same fifteen-field signature as a cell of plan.py, and what changes is all in this file.

WHAT COMES OUT
---------
waves/screening_20261021/ under the runs folder, with plan.jsonl, plan_signature.txt (the SCHEDULER signature, the one that `auscult-scheduler run` compares), splits.json (exact copy of the screening split, configs/splits/screening_20261021.json), plan_header.json and plan_summary.txt with cells and hours per arm and dataset.

RUN WITH
---------
    python -m ros2_anomaly.orchestration.plans.screening
    python -m ros2_anomaly.orchestration.plans.screening --output <test folder>
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import shutil
import statistics
from pathlib import Path

import yaml

from ros2_anomaly.compat import new_script_module
from ros2_anomaly.config import REPO_ROOT, RUNS_DIR
from ros2_anomaly.orchestration import plan
from ros2_anomaly.orchestration import protocol
from ros2_anomaly.orchestration import scheduler

WAVE = "screening_20261021"
DATA_ROOT = scheduler.DATASETS
SPLIT_FILE = scheduler.SCREENING_SPLIT
VERSION = scheduler.SCHEDULER_VERSION
# The name of the fold in the row. It is NOT the protocol module's (scheme 'not_nested', inner fold -1): whoever rebuilt the split from the protocol module with split_from_id would get for C3 the split 16/5/5 and not the union 16/6/4, and the calibration would run on the wrong set with a plausible number. With this name the rebuild from the protocol module fails with KeyError, and the split is read only from the file (split_file).
FOLD = "screening_20261021/validation"
GATE_FOLD = "screening_20261021/training_and_validation"
DATASET_NAMES = ("C1_sim", "C2_robot", "C3_sim_robot")
# Decision 2 of the amendment: on the TIAGo only P0, because P1 and P3 do not pass the anti-leak gate on C2_robot. On C3 only P0 too: in the acceptance test the gate of C3_sim_robot P1 says LEAK («accuracy over three times chance»), so by decision 2 the P1 of C3 leaves the screening.
PROTOCOLS = {"C1_sim": ("P0", "P1"), "C2_robot": ("P0",),
             "C3_sim_robot": ("P0",)}
# Decision 1: per_run_quantile out. The plan declares it not comparable, and it takes about a quarter of the computation (measured on wave_10).
THRESHOLDS = ("per_fold",)
# M1 and M3 choose their runs by themselves (M1 --limit, M3 --only and reads the meta of all the P0 runs): with the validation runs of C1 the first nine in name order are four of 120, three of 122 of training and two of 123 of TEST (the run choice of each mechanism in run_mechanisms). The executor exits with 2 on them; the plan does not generate them.
EXCLUDED = {
    "name_free_canonical_variation": "M1 chooses its runs by itself and would read the test",
    "name_free_shared_conformal": "M3 chooses its runs by itself and would read the test",
}
# The Slow Drift judgments, i.e. the subcells of each supercell.
# accumulation {historical, mixture} and k_calibrator {0.15; 0.25; 0.40} are the real levers. calibration only historical: tied_still uses future windows of the run as anchor, and sometimes the fault. quantile leaves because it serves only the instantaneous mode; boot_threshold leaves because the worker ignores it and the per-series threshold stays 20, fixed a priori by Ville's inequality (model catalogue, notes of segment_accumulation_axes).
JUDGMENTS = tuple(
    {"mode": "accumulated", "accumulation": boot, "calibration": "historical",
     "threshold_per_series": 20.0, "k_calibrator": k}
    for boot in ("historical", "mixture") for k in (0.15, 0.25, 0.40))
# The measured durations, in the order they are looked up. Only the worker rows that succeeded or with the internal condition not satisfied (a cell that ran entirely) are read, never P3 and P4, where wave_10 had fake oks.
DURATION_WAVES = ("wave_10", "wave_09", "wave_08")
# The median ratio between measured duration and catalogue estimate, per arm: it serves only when an entry never ran and the catalogue has a fit time. Slow Drift does NOT use it: its 6.6 compares the measured cell with the cost of a JUDGMENT (0.538 s), not with a fit, and applied to the measured fits of the deep models it would give 1,983 s per cell for tcn_ae on C3. For Slow Drift SLOW_DRIFT_FIT_RATIO holds.
MEASURED_TO_ESTIMATE = {"name_free": 13.1, "broken_correlation": 8.3}
# MEASURED on lstm_autoencoder C1 in wave_10: 9.3 s per cell against 4.7 s of catalogue fit (idle machine) and 2.0 s of segment_null, i.e. the loading of the bench and one judgment: (9.3 - 2.0) / 4.7 = 1.55, the contention of the GPU lane.
SLOW_DRIFT_FIT_RATIO = 1.55
# The fit rows of the screening benches, to bring to C2 and C3 a Slow Drift model measured only on C1.
SLOW_DRIFT_FIT_ROWS = {"C1_sim": 8365, "C2_robot": 67118, "C3_sim_robot": 75483}
# The measured cost additions of two steps of the screening: the out-of-sample calibration of the Broken Correlation (measured on pca_whole_window) and that of the classic lane, which is redone in every cell.
BC_CALIBRATION_S = {"C1_sim": 12.0, "C2_robot": 33.0, "C3_sim_robot": 43.0}
CLASSIC_CALIBRATION_S = {"C1_sim": 20.0, "C2_robot": 127.0, "C3_sim_robot": 147.0}
# The declared fallbacks, where nothing was ever measured.
STEP_FALLBACK_S = {"median_mad_band": 63.0, "median_mad_band_k_series": 49.0,
                   "voting_ensemble": 121.0}
STEP_OTHER_FALLBACK_S = 63.0
FLOORS_FALLBACK_S = 600.0
GENERIC_FALLBACK_S = 300.0
GATE_MAX_TIME_S = 3600.0


def executor_exists(executor: str) -> bool:
    """The executor named by a catalogue entry exists: a script path of the frozen layout that maps to a package module, or a file of the repository."""
    return executor.endswith(".py") and (
        new_script_module(executor) is not None or (REPO_ROOT / executor).exists())


# ============================================================ the split
def load_split(name: str, bench: protocol.Bench, all_splits: dict) -> protocol.Split:
    """The screening split for a dataset, read and checked.

    It checks that every boot exists in the bench, that the three sets are disjoint and cover the bench (check_leak of the protocol module, on the validation role, which is the only one the screening judges), and that C3 really is the union of C1 and C2, set by set.
    """
    d = all_splits[name]
    split = protocol.Split(
        dataset=name, schema="not_nested", outer="screening_20261021",
        inner=-1,
        training=tuple(d["training"]),
        validation=tuple(d["validation"]), test=tuple(d["test"]),
        deviation=("C3 as the union of C1 and C2, a declared "
                     "decision" if name == "C3_sim_robot" else ""))
    protocol.runs_per_set(split, bench)          # raises if a name does not exist
    faults = protocol.check_leak(split, bench, role="validation")
    if faults:
        raise SystemExit(f"screening split of {name}: {faults}")
    if len(split.training) < protocol.MIN_CALIBRATION_BOOTS:
        raise SystemExit(f"{name}: {len(split.training)} training "
                         "boots, below the three the calibration needs")
    if name == "C3_sim_robot":
        for part in ("training", "validation", "test"):
            expected = set(all_splits["C1_sim"][part]) | set(all_splits["C2_robot"][part])
            if set(d[part]) != expected:
                raise SystemExit(f"C3 {part} is not the union of C1 and C2")
    return split


def runs_of(bench: protocol.Bench, boots) -> list[str]:
    per = bench.per_name()
    return sorted(r for a in boots for r in per[a].run)


def present_runs(name: str, protocol_name: str, runs: list[str]) -> list[str]:
    """The runs that have their folder in the protocol. ONLY the requested ones are looked at, i.e. training and validation: the protocol folder is not listed, because it also contains the test runs."""
    return [r for r in runs if (DATA_ROOT / name / protocol_name / r / "meta.json").is_file()]


def max_n_ref(name: str, protocol_name: str, runs: list[str], man: dict) -> int:
    """The maximum of the reference windows over the given runs, from the manifests.

    It is the n_ref of the canonical formula n_ref + 1 (models.yaml:234). The reference of a run is read from ITS meta in the protocol (baseline_session: the __pre on P0, the baseline of a training boot on P1 of the copy), and the windows from the manifest, which counts them per session: no data row is opened.
    """
    maximum = 0
    for r in runs:
        meta = json.loads((DATA_ROOT / name / protocol_name / r / "meta.json").read_text())
        s = Path(meta["baseline_session"]).name
        w = (man["sessions"].get(s) or {}).get("windows")
        if not w:
            raise SystemExit(f"{name}/{protocol_name}/{r}: the reference {s} has "
                             "no windows in the manifest")
        maximum = max(maximum, int(w))
    return maximum


def screening_md5(name: str, bench: protocol.Bench, split: protocol.Split) -> str:
    """The fingerprint of what the screening CAN read, and of nothing else.

    plan.tree_md5 reads every file of the dataset, test and sealed sessions included. The screening does not read the test, not even to fingerprint it: here enter manifest, folds, the folders of the training and validation runs in the screening protocols and the sessions of those boots. The path enters relative to the root, so two roots with the same files give the same fingerprint and moving a file changes it.
    """
    per = bench.per_name()
    admitted = list(split.training) + list(split.validation)
    files: list[Path] = [DATA_ROOT / name / "manifest.json", DATA_ROOT / name / "folds.json"]
    runs = runs_of(bench, admitted)
    for p in PROTOCOLS[name]:
        for r in runs:
            folder = DATA_ROOT / name / p / r
            if folder.is_dir():
                files += [f for f in folder.rglob("*") if f.is_file()]
    for a in admitted:
        for s in per[a].sessions():
            folder = DATA_ROOT / name / "sessions" / s
            if folder.is_dir():
                files += [f for f in folder.rglob("*") if f.is_file()]
    h = hashlib.md5()
    for f in sorted(set(files)):
        h.update(str(f.relative_to(DATA_ROOT)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


# ================================================================ the cost
class Durations:
    """The durations measured in the previous waves, median per key."""

    def __init__(self):
        self.d: dict[tuple, list[float]] = collections.defaultdict(list)
        for wave in DURATION_WAVES:
            for f in sorted(glob.glob(str(RUNS_DIR / "waves" / wave / "outcomes" / "worker_*.jsonl"))):
                for line in open(f, errors="replace"):
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if r.get("outcome") not in ("ok", "internal_condition_not_satisfied"):
                        continue
                    if r.get("protocol") in ("P3", "P4"):
                        continue
                    dur = r.get("cell_duration_s") or r.get("duration_s")
                    if not dur:
                        continue
                    self.d[(wave,) + self.key(r)].append(float(dur))

    @staticmethod
    def key(c: dict) -> tuple:
        arm = c.get("arm")
        detail = (c.get("metric_set") if arm == "broken_correlation"
                  else c.get("representation") if arm == "slow_drift" else "-")
        return (arm, c.get("model"), c.get("dataset"),
                c.get("protocol"), c.get("threshold") or "-", detail)

    def median(self, key: tuple) -> tuple[float | None, str]:
        for wave in DURATION_WAVES:
            v = self.d.get((wave,) + key)
            if v:
                return float(statistics.median(v)), f"median of {len(v)} cells of {wave}"
        return None, ""

    def broad_median(self, key: tuple) -> tuple[float | None, str]:
        """Same model, dataset and protocol, any threshold and metric set: the computation is the same, only the final decision changes."""
        for wave in DURATION_WAVES:
            v = [x for k, xs in self.d.items() if k[0] == wave and k[1:5] == key[:4]
                 for x in xs]
            if v:
                return (float(statistics.median(v)),
                        f"median of {len(v)} cells of {wave}, any threshold")
        return None, ""


def cost_of(cell: dict, entry: dict, durations: Durations, entries: dict) -> tuple[float, str]:
    """The estimated cost of the cell in seconds, never null, with its source.

    First the measured median of the same key; for C3, which never ran in wave_10 (its gates had no cost and stayed at the end of the queue), the sum of C1 and C2, because the data of C3 is their union; then the catalogue fit time times the measured/estimated ratio of the arm; then a declared fallback. The source is in the cell, and the whole text in the header.

    The source texts are written into the plan header, and their tags into the cells.
    """
    arm, ds = cell["arm"], cell["dataset"]
    key = Durations.key(cell)

    def measure(k):
        t, f = durations.median(k)
        if t is None and k[2] == "C3_sim_robot":
            t1, f1 = durations.median((k[0], k[1], "C1_sim") + k[3:])
            t2, f2 = durations.median((k[0], k[1], "C2_robot") + k[3:])
            if t1 is not None and t2 is not None:
                return t1 + t2, f"C3 as the sum of C1 and C2 ({f1}; {f2})"
        return t, f

    if cell["cell_type"] == "gate":
        t, f = measure(key)
        return (t, f) if t else (GENERIC_FALLBACK_S, "gate: declared fallback")
    if cell["cell_type"] == "floors":
        factor = 2.0 if ds == "C3_sim_robot" else 1.0
        return (FLOORS_FALLBACK_S * factor,
                "floors: never run; declared fallback of 600 s per set "
                "(the random floor over 400 seeds is the big part), double on C3")
    n_judgments = len(cell.get("subcells") or [])
    if arm == "slow_drift":
        g = plan.T_JUDGMENT_SLOW_DRIFT_S
        rep = key[5]

        def load(d):
            # the loading of the bench and one judgment: segment_null trains nothing
            t0, _ = durations.median(("slow_drift", "segment_null", d, "-", "-", rep))
            if t0 is None and d == "C3_sim_robot":
                t1, _ = durations.median(("slow_drift", "segment_null", "C1_sim", "-", "-", rep))
                t2, _ = durations.median(("slow_drift", "segment_null", "C2_robot", "-", "-", rep))
                t0 = (t1 or 0.0) + (t2 or 0.0) or None
            return t0 if t0 is not None else 10.0

        t, f = measure(key)
        if t is not None:
            return (t + (n_judgments - 1) * g,
                    f"{f}, one cell = loading, fit and one judgment, plus "
                    f"{n_judgments - 1} judgments of {g} s")
        fit = (entry.get("cost_fit_s") or {})
        tf = fit.get(ds)
        if tf is None and ds == "C3_sim_robot" and fit.get("C1_sim") is not None \
                and fit.get("C2_robot") is not None:
            tf = float(fit["C1_sim"]) + float(fit["C2_robot"])
        if tf is not None and float(tf) > 0:
            return (load(ds) + SLOW_DRIFT_FIT_RATIO * float(tf)
                    + (n_judgments - 1) * g,
                    "loading measured on segment_null plus the catalogue fit times "
                    f"{SLOW_DRIFT_FIT_RATIO} (measured on lstm_autoencoder C1), "
                    "plus the judgments")
        t1, f1 = durations.median(("slow_drift", cell["model"], "C1_sim", "-", "-", rep))
        if t1 is not None:
            scale = SLOW_DRIFT_FIT_ROWS[ds] / SLOW_DRIFT_FIT_ROWS["C1_sim"]
            return (load(ds) + max(t1 - load("C1_sim"), 0.0) * scale
                    + (n_judgments - 1) * g,
                    f"measured only on C1 ({f1}): the fit scales with the fit rows "
                    "of the screening benches, plus the loading measured on segment_null")
        return GENERIC_FALLBACK_S, "Slow Drift: declared fallback"
    if arm == "broken_correlation":
        def one(d):
            k = key[:2] + (d,) + key[3:]
            t, f = durations.median(k)
            if t is None:
                t, f = durations.broad_median(k)
            if t is None:
                # the judged runs of the dataset of the estimate, not those of the cell: for C3 as a sum, C1 and C2 judge 9 runs and not 18
                estimate, fs = plan.estimate_cost(
                    dict(cell, dataset=d), entry,
                    {"model_of_cost": _CAT["model_of_cost"]},
                    _VALIDATION_RUNS.get(d) or cell["judged_runs"] or 9)
                if estimate is not None:
                    t, f = (estimate * MEASURED_TO_ESTIMATE["broken_correlation"],
                            f"catalogue estimate ({fs}) times the ratio 8.3")
            return t, f

        t, f = one(ds)
        if t is None and ds == "C3_sim_robot":
            t1, f1 = one("C1_sim")
            t2, f2 = one("C2_robot")
            if t1 is not None and t2 is not None:
                t, f = t1 + t2, f"C3 as the sum of C1 and C2 ({f1}; {f2})"
        if t is None:
            t, f = GENERIC_FALLBACK_S, "Broken Correlation: declared fallback"
        return (t + BC_CALIBRATION_S[ds],
                f"{f}, plus the out-of-sample calibration "
                f"({BC_CALIBRATION_S[ds]} s on {ds})")
    if arm == "step":
        name = cell["model"]
        t = STEP_FALLBACK_S.get(name, STEP_OTHER_FALLBACK_S)
        if ds == "C3_sim_robot":
            t *= 2.0
        return (t, "Step: never started in wave_10 (no cost, at the end of the "
                   "queue); fallback from the measurements on C2, median_mad_band 19-63 s, "
                   "median_mad_band_k_series 26-49 s, voting_ensemble 110-121 s, taken at the "
                   "maximum and doubled on C3")
    # name-free: classic lane or mechanisms
    executor = str(entry.get("executor") or "")
    if scheduler.executor_module(executor) == scheduler.RUN_NAME_FREE_MODULE:
        t, f = measure(key)
        if t is None:
            t, f = GENERIC_FALLBACK_S, "classic lane: declared fallback"
        return (t + CLASSIC_CALIBRATION_S[ds],
                f"{f}, plus the calibration redone in every cell "
                f"({CLASSIC_CALIBRATION_S[ds]} s on {ds})")
    t, f = measure(key)
    if t is not None:
        return t, f
    mech = str(entry.get("mechanism") or "")
    if mech in ("M14", "M15", "M16"):
        t, f = measure(key[:1] + ("name_free_prototypical_network",) + key[2:])
        if t is not None:
            return t, (f"{mech} never run: the durations of name_free_prototypical_network, "
                       f"same adapter and a network of the same size ({f})")
    # the other mechanisms: M7b measured, times the ratio of the per-run times of the catalogue (cost_fit_s of each entry, measured on C2 by the executor)
    ref = entries.get("name_free_quantile_depth_share_outside") or {}
    t7, f7 = measure(key[:1] + ("name_free_quantile_depth_share_outside",) + key[2:])
    c_entry = (entry.get("cost_fit_s") or {}).get("C2_robot") \
        if isinstance(entry.get("cost_fit_s"), dict) else None
    c_ref = (ref.get("cost_fit_s") or {}).get("C2_robot")
    if t7 is not None and c_entry and c_ref:
        return (t7 * float(c_entry) / float(c_ref),
                f"M7b measured ({f7}) times the ratio of the per-run times of the "
                f"catalogue, {c_entry}/{c_ref}")
    if t7 is not None:
        return t7, f"M7b measured ({f7}), fallback for a mechanism without a measurement"
    return GENERIC_FALLBACK_S, "mechanism: declared fallback"


# ============================================================== the cells
_CAT: dict = {}
# the validation runs per dataset, for the cost estimates of C3 as a sum
_VALIDATION_RUNS: dict[str, int] = {}


def generate(counts: plan.Counts, durations: Durations, no_md5: bool) -> tuple[list[dict], dict]:
    cat = _CAT
    entries = {v["id"]: v for v in cat["models"]}
    all_splits = json.loads(SPLIT_FILE.read_text())["dataset"]
    declared_seeds = plan.check_seeds(cat)
    representations = list(cat["campaign_axes"]["representations_slow_drift"])
    metric_sets = list(cat["campaign_axes"]["metric_sets"])
    lane_axes = entries["name_free_lane_axes"]["grid"]
    code_fingerprint = "not_computed" if no_md5 else plan.code_md5()
    gpu = scheduler.gpu_models()
    # the registry of the mechanisms, for the protocols the executor accepts
    from ros2_anomaly.orchestration import run_mechanisms as EM                         # noqa: PLC0415
    cells: list[dict] = []
    info: dict = {"md5_dataset": {}, "n_ref_max": {}, "gate": {},
                  "judged_runs": {}}

    for name in DATASET_NAMES:
        bench = protocol.load_boots(DATA_ROOT / name)
        for boot, label, numbers in bench.excluded:
            counts.excluded.setdefault(name, []).append(
                {"boot": boot, "set": label, "blocks": list(numbers)})
        split = load_split(name, bench, all_splits)
        man = json.loads((DATA_ROOT / name / "manifest.json").read_text())
        md5 = "not_computed" if no_md5 else screening_md5(name, bench, split)
        info["md5_dataset"][name] = md5
        train_runs = runs_of(bench, split.training)
        val_runs = runs_of(bench, split.validation)
        _VALIDATION_RUNS[name] = len(val_runs)
        judged = list(split.validation)
        excluded = plan._to_exclude(bench, split, judged)
        counts.splits.setdefault(name, {})[FOLD.rsplit("/", 1)[0]] = {
            "schema": split.schema, "training": list(split.training),
            "validation": list(split.validation), "test": list(split.test)}
        common_base = dict(md5_dataset=md5, code_md5=code_fingerprint,
                           scheduler_version=VERSION, dataset=name)
        service = dict(
            schema=split.schema, harness=None,
            boots={"training": len(split.training),
                        "validation": len(split.validation),
                        "test": len(split.test)},
            judged_folds=judged, excluded_fold=excluded,
            training_folds=list(split.training),
            split_file=str(SPLIT_FILE), dataset_root=str(DATA_ROOT),
            exploratory=bool(bench.inside_per_declaration))
        n_ref = {}
        present = {}
        for p in PROTOCOLS[name]:
            pa, pv = present_runs(name, p, train_runs), present_runs(name, p, val_runs)
            if len(pv) != len(val_runs):
                raise SystemExit(f"{name}/{p}: {len(val_runs) - len(pv)} validation "
                                 "runs without a folder in the protocol")
            present[p] = pv
            n_ref[p] = max_n_ref(name, p, pa + pv, man)
            info["n_ref_max"][f"{name}/{p}"] = n_ref[p]
            info["judged_runs"][f"{name}/{p}"] = len(pv)

        # --- the gates, one per protocol ---------------------------------------
        gate_signatures = {}
        for p in PROTOCOLS[name]:
            # the gate judges the training and validation runs: the restriction is made by the worker from the split file (its gate adapter), here we count how many they are
            admitted = present_runs(name, p, train_runs + val_runs)
            info["gate"][f"{name}/{p}"] = len(admitted)
            c = dict(common_base, arm="cross_sectional", cell_type="gate",
                     protocol=p, fold=GATE_FOLD, set="per_run",
                     model="leak_gate", hyperparameters={}, representation="-",
                     threshold="-", metric_set="-", seed=None)
            c["signature"] = plan.signature(c)
            c.update(service, harness="per_run",
                     judged_runs=len(admitted), depends_from=None,
                     max_time_s=GATE_MAX_TIME_S,
                     seed_statistic="deterministic", primary_threshold=False,
                     not_comparable=False, runnable=True,
                     reason_not_runnable=None, executor="train_all.leak_gate")
            c["label"] = f"gate {name} {p}"
            gate_signatures[p] = c["signature"]
            cells.append(c)

        # --- the floors, one per (protocol, metric set) -------------------------
        for p in PROTOCOLS[name]:
            for ms in metric_sets:
                c = dict(common_base, arm="cross_sectional", cell_type="floors",
                         protocol=p, fold=FOLD, set="per_run",
                         model="floors",
                         hyperparameters={"list": list(plan.DECLARED_FLOORS)},
                         representation="-", threshold="-", metric_set=ms,
                         seed=None)
                c["signature"] = plan.signature(c)
                c.update(service, harness="per_run", judged_runs=len(present[p]),
                         depends_from=gate_signatures[p], max_time_s=3600.0,
                         seed_statistic="deterministic", primary_threshold=False,
                         not_comparable=False, runnable=True,
                         reason_not_runnable=None, executor="floors.py")
                c["label"] = f"floors {name} {p} {ms}"
                cells.append(c)

        # --- the model cells -------------------------------------------------
        for entry in cat["models"]:
            vid = entry["id"]
            arm = entry.get("arm")
            if arm not in ("broken_correlation", "slow_drift", "step", "name_free"):
                continue
            if entry.get("role") == "axes_not_model":
                continue
            if entry.get("excluded_from_campaign"):
                counts.prune(f"{vid} excluded from the campaign")
                continue
            if vid in plan.ALIAS:
                counts.prune("alias of another model: the grid is counted there")
                continue
            if vid in EXCLUDED:
                counts.prune(f"{vid}: {EXCLUDED[vid]}")
                continue
            executor = str(entry.get("executor") or "").split(",")[0].strip()
            if not executor_exists(executor):
                counts.prune(f"executor missing or still to be written: {vid}")
                continue
            combinations = plan.oat_combinations(entry)
            # THE DECLARED BASE MUST BE IN THE GRID. oat_combinations silently falls back on the first value (plan.py), and a base that is not the declared one is the defect of M13 in wave_10.
            for axis, values in (entry.get("grid") or {}).items():
                decl = (entry.get("signature") or {}).get(axis)
                if isinstance(decl, dict) and "default" in decl \
                        and decl["default"] not in values:
                    raise SystemExit(f"{vid}: the default of {axis} "
                                     f"({decl['default']}) is not in the grid {values}")
            declaration = entry.get("stochastic")
            stochastic = declaration is True
            seeds = list(entry.get("seeds") or ()) if stochastic else [None]
            if stochastic and sorted(seeds) != sorted(declared_seeds):
                raise SystemExit(f"{vid}: stochastic without the eight seeds")
            if not stochastic and len(entry.get("seeds") or ()) > 1:
                counts.prune("seeds on a deterministic model",
                            len(entry["seeds"]) - 1)
            # the protocols: those of the screening, those the entry declares and, for the mechanisms, those the executor really accepts
            protocols = list(PROTOCOLS[name]) if arm != "slow_drift" else ["-"]
            if entry.get("accepted_protocols"):
                removed = [p for p in protocols if p not in entry["accepted_protocols"]]
                if removed:
                    counts.prune(f"protocol not accepted by the entry ({vid})",
                                len(removed))
                protocols = [p for p in protocols if p in entry["accepted_protocols"]]
            mechanism = scheduler.executor_module(executor) == scheduler.RUN_MECHANISMS_MODULE
            if mechanism:
                reg_key = EM.resolve_name(scheduler.bare_name(vid))
                if reg_key is None:
                    raise SystemExit(f"{vid}: the name does not resolve in the registry")
                protocols = [p for p in protocols
                             if p in EM.REGISTRY[reg_key].protocols]
            # T36: on C3 a per-node model runs only in the canonical form
            if arm == "broken_correlation" and name == "C3_sim_robot" \
                    and "min_windows" in (entry.get("grid") or {}):
                canonical = [c for c in combinations if c.get("min_windows") == "canonical"]
                if len(canonical) != len(combinations):
                    counts.prune("T36: on C3 a per-node model only canonical",
                                len(combinations) - len(canonical))
                combinations = canonical
                if not combinations:
                    counts.refused[f"{vid}@C3"] = {"arm": arm,
                                                     "reason": "without a canonical form"}
                    continue
            # min_tied ONLY for the classic lane: for the mechanisms it is an inert lever and the executor exits with 2 if it receives it
            if scheduler.executor_module(executor) == scheduler.RUN_NAME_FREE_MODULE:
                lane_fixed = plan.fixed_to_pass(entries["name_free_lane_axes"])
                variants = [dict(lane_fixed, min_peers=m) for m in lane_axes["min_peers"]]
            else:
                variants = [{}]
            requirement = entry.get("requirements") or {}
            minimum = requirement.get("min_windows_sane") or requirement.get("min_windows")

            for p in protocols:
                broken = (isinstance(minimum, int) and p != "-" and minimum > n_ref[p])
                runnable = not broken
                reason = (None if runnable else
                          f"min_windows={minimum} against a reference of "
                          f"{n_ref[p]} windows at most on {p}")
                mss = metric_sets if arm == "broken_correlation" else ["-"]
                thresholds = list(THRESHOLDS) if arm == "broken_correlation" else ["-"]
                reps = representations if arm == "slow_drift" else ["-"]
                for ms in mss:
                    for rep in reps:
                        for th in thresholds:
                            for seed in seeds:
                                for var in variants:
                                    for hyp in combinations:
                                        hyperparameters = {**dict(hyp), **var}
                                        c = dict(common_base, arm=arm,
                                                 cell_type="model", protocol=p,
                                                 fold=FOLD,
                                                 set=plan._set_field(arm, "validation"),
                                                 model=vid, hyperparameters=hyperparameters,
                                                 representation=rep, threshold=th,
                                                 metric_set=ms, seed=seed)
                                        c["signature"] = plan.signature(c)
                                        c.update(service,
                                                 harness=plan.HARNESS_PER_ARM[arm],
                                                 depends_from=gate_signatures.get(p),
                                                 executor=entry.get("executor"),
                                                 runnable=runnable,
                                                 reason_not_runnable=reason,
                                                 seed_statistic=(protocol.PRIMARY_SEED_STATISTIC
                                                                  if stochastic else "deterministic"),
                                                 primary_threshold=(th == plan.PRIMARY_THRESHOLD),
                                                 not_comparable=False)
                                        if arm == "slow_drift":
                                            c["judged_runs"] = len(val_runs)
                                            c["subcells"] = subcells(c, hyperparameters)
                                        else:
                                            c["judged_runs"] = len(present[p])
                                        if arm == "broken_correlation":
                                            c["n_ref_max"] = n_ref[p]
                                        c["label"] = plan.short_label(c)
                                        if not runnable:
                                            counts.blocks(reason)
                                        cells.append(c)

    # --- the cost, afterwards: it needs the whole cell (subcells included) -------
    for c in cells:
        entry = entries.get(c["model"], {})
        if not c["runnable"]:
            c["estimated_cost_s"], source = 0.0, "not runnable: no cost"
        else:
            c["estimated_cost_s"], source = cost_of(c, entry, durations, entries)
            c["estimated_cost_s"] = round(float(c["estimated_cost_s"]), 1)
        c["source_cost"] = counts.source_code(source)
        c["reproducible"] = not (c["md5_dataset"] == "not_computed"
                                  or c["code_md5"] == "not_computed")
        counts.cells += 1
    info["gpu_lanes"] = sorted(gpu)
    return cells, info


def subcells(c: dict, hyperparameters: dict) -> list[dict]:
    """The judgments of a Slow Drift supercell, in the format of scheduler.FIELDS_CELL: {signature, label, fields, judgement}.

    The signature of a judgment is that of a `judgement` cell with the judgment in a sub-dictionary of the hyperparameters, as plan.py does: the sub-dictionary avoids the collision with the `calibration` parameter of attn_tail_incr. The supercell carries the hyperparameters WITHOUT the judgment, so the model is trained once and judged six times.
    """
    out = []
    for g in JUDGMENTS:
        s = {k: c[k] for k in plan.SIGNATURE_FIELDS}
        s["cell_type"] = "judgement"
        s["hyperparameters"] = {**hyperparameters, "judgement": dict(g)}
        out.append({"signature": plan.signature(s),
                    "label": (f"{plan.short_label(c)} "
                                  f"{g['accumulation']} k{g['k_calibrator']}"),
                    "fields": {"cell_type": "judgement",
                              "hyperparameters": s["hyperparameters"]},
                    "judgement": dict(g)})
    return out


# ======================================================= checks and writing
def call_fingerprint(c: dict) -> str:
    """The call the scheduler will build, without the paths that depend on the signature: two cells with the same fingerprint are the same computation."""
    n = scheduler.normalize_cell(dict(c))
    ch = dict(n.get("call") or {})
    ch.pop("out", None)
    ch.pop("perrun_csv", None)
    if "arguments" in ch:
        a = list(ch["arguments"])
        if "--out" in a:
            i = a.index("--out")
            del a[i:i + 2]
        ch["arguments"] = a
    ch["__judgements"] = [s.get("judgement") for s in (c.get("subcells") or [])]
    ch["__lane"] = n.get("lane")
    return json.dumps(ch, sort_keys=True, default=str)


def summary(cells: list[dict], cpu_slots: int, gpu_slots: int) -> str:
    """Cells and serial hours per (arm, dataset, lane).

    The text goes into plan_summary.txt, a file the plan writes on disk, before the summary of plan.py.
    """
    tot = collections.Counter()
    hours = collections.Counter()
    for c in cells:
        n = scheduler.normalize_cell(dict(c))
        k = (c["arm"], c["dataset"], n["lane"])
        tot[k] += 1
        if c["runnable"]:
            hours[k] += float(c["estimated_cost_s"] or 0.0)
    r = ["SCREENING SUMMARY", "",
         f"  {'arm':<20s} {'dataset':<14s} {'lane':<6s} {'cells':>7s} {'serial hours':>13s}"]
    for k in sorted(tot):
        r.append(f"  {k[0]:<20s} {k[1]:<14s} {k[2]:<6s} {tot[k]:>7d} {hours[k] / 3600:>13.2f}")
    cpu_hours = sum(v for k, v in hours.items() if k[2] == "cpu") / 3600
    gpu_hours = sum(v for k, v in hours.items() if k[2] == "gpu") / 3600
    r += ["", f"  TOTAL {sum(tot.values())} cells, {cpu_hours + gpu_hours:.1f} serial hours: "
              f"{cpu_hours:.1f} in the CPU lane and {gpu_hours:.1f} in the GPU lane",
          f"  at {cpu_slots} CPU slots and {gpu_slots} GPU, without contention: about "
          f"{max(cpu_hours / cpu_slots, gpu_hours / gpu_slots):.1f} wall-clock hours "
          f"(CPU {cpu_hours / cpu_slots:.1f}, GPU {gpu_hours / gpu_slots:.1f})",
          "  The measured contention took the same fit from 143 to 855 s:",
          "  the real wall-clock hours lie between this number and its double.", ""]
    return "\n".join(r) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, default=RUNS_DIR / "waves" / WAVE, dest="output")
    ap.add_argument("--without-md5", action="store_true", dest="no_md5",
                    help="for tests only: the fingerprints become not_computed")
    ap.add_argument("--cpu-slots", type=int, default=30, dest="cpu_slots")
    ap.add_argument("--gpu-slots", type=int, default=6, dest="gpu_slots")
    a = ap.parse_args(argv)

    _CAT.update(yaml.safe_load(plan.MODELS_YAML.read_text()))
    counts = plan.Counts.new()
    durations = Durations()
    cells, info = generate(counts, durations, a.no_md5)

    # NO DUPLICATES, neither by signature nor by computation
    signatures = collections.Counter(c["signature"] for c in cells)
    subs = collections.Counter(s["signature"] for c in cells for s in (c.get("subcells") or []))
    doubles = [f for f, n in (signatures + subs).items() if n > 1]
    if doubles:
        raise SystemExit(f"{len(doubles)} duplicated signatures, the first {doubles[0][:16]}")
    fingerprints = collections.defaultdict(list)
    for c in cells:
        fingerprints[call_fingerprint(c)].append(c["label"])
    same = [v for v in fingerprints.values() if len(v) > 1]
    if same:
        raise SystemExit(f"{len(same)} groups of cells with the same call, "
                         f"for example {same[0][:3]}")

    repo = plan.repo_state()
    header = {
        "stage": "screening_20261021", "mode": "oat", "dataset": list(DATASET_NAMES),
        "protocols": PROTOCOLS, "thresholds": list(THRESHOLDS),
        "root_of_data": str(DATA_ROOT), "benches": str(scheduler.BENCHES_DIR),
        "split_file": str(SPLIT_FILE),
        "split_md5": hashlib.md5(SPLIT_FILE.read_bytes()).hexdigest(),
        "fold": FOLD, "judgements_slow_drift": list(JUDGMENTS),
        "excluded": EXCLUDED, "md5_dataset": info["md5_dataset"],
        "code_md5": plan.code_md5() if not a.no_md5 else "not_computed",
        "md5_of_meter": plan.meter_fingerprints(),
        "commit": repo["commit"], "dirty_code": repo["dirty_code"],
        "scheduler_version": VERSION, "n_ref_max": info["n_ref_max"],
        "run_of_gate": info["gate"], "judged_runs": info["judged_runs"],
        "prunings": counts.pruned, "not_runnable": counts.not_runnable,
        "refused_entries": counts.refused, "excluded_boots": counts.excluded,
        "sources_of_cost": {s: t for t, s in counts.sources.items()},
        "declared_seeds": list(protocol.DECLARED_SEEDS),
        "seed_primary_statistic": protocol.PRIMARY_SEED_STATISTIC,
        "gpu_lanes": info["gpu_lanes"],
    }
    outcome = plan.write(cells, a.output, header, splits=counts.splits)
    # the split of the wave is the screening file, byte for byte
    shutil.copyfile(SPLIT_FILE, a.output / "splits.json")
    # the signature the scheduler compares is its own, on the file it reads
    read_back = [scheduler.normalize_cell(json.loads(r))
                 for r in (a.output / "plan.jsonl").read_text().splitlines() if r.strip()]
    (a.output / "plan_signature.txt").write_text(scheduler.plan_signature(read_back) + "\n")
    scheduler.CALIBRATION_CACHE.mkdir(parents=True, exist_ok=True)
    text = summary(cells, a.cpu_slots, a.gpu_slots)
    (a.output / "plan_summary.txt").write_text(text + "\n" + outcome["summary"])
    print(f"screening: {len(cells)} cells in {a.output / 'plan.jsonl'}")
    print(f"  scheduler signature {scheduler.plan_signature(read_back)[:16]}")
    print("  prunings:")
    for k, v in sorted(counts.pruned.items()):
        print(f"    {v:6d}  {k}")
    if counts.not_runnable:
        print("  not runnable:")
        for k, v in sorted(counts.not_runnable.items()):
            print(f"    {v:6d}  {k}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
