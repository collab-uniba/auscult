"""The reading of the pilot with a drawn target (its pre-registration, sections 5-7, 12 and 13).

Once only, with the final launch closed and the models frozen. The model judged is the specialist of the
class; the other candidates stand alongside and do not decide. The measure is that of the attribution rule
(evaluation.attribution, imported and not touched here): success of a run = catch attributed at K=5 per
process AND rise, that is the culprit process NOT among the first 5 in the median of the clean part of the
same run, with ties the culprit FIRST (13.1); culprit without a score in the clean part = failure (13.2).

The choices written in 13, applied here:
- threshold (13.3): calibrated on the pool of the development boots only (the npz of the same model,
  --npz-development, which can be the same file as the cell of the pilot if the dataset of the pilot carries the
  development boots of the TIAGo, 13.9), with the formulas of E12 (attribution.Cell.calibrations), and injected
  into the cell of the pilot; the clean part of the pilot runs never enters the threshold (section 5);
- shams (13.4): if the dataset of the pilot has the sessions written by pilot_sham_sessions.py and the npz
  scores them, the sham catch attributed on the 3 shams is reported alongside; it does not decide;
- BC (13.5): only the twin is judged (real-node arm, folder *_corr_link_stack_node); the probe alongside;
- target (13.5): manifest, target.node_name and the target node of the protocol in the anomaly_log, seed table and
  position_plan.tsv must coincide, otherwise the run is not read and it is reported;
- missing run (13.6), not recorded or discarded by the build: failure, it stays in the denominator.

Review rules (binding decisions):
D1 the registry of the reading is in a fixed place, READINGS_DIR/<class>_<md5 of the manifest rows of the
   pilot>.json, independent of --out; a second reading needs --reread --reason and is appended to the same
   registry. evaluation.attribution refuses the runs of the pilot blocks to anybody else (Cell, pilot_reading).
D2 the inventory problems (missing or unreadable files, blocks not found, runs absent from the npz) stop
   everything BEFORE the registry, with the list; only a true divergence of the target counts as a failure
   (the five sources readable, different values). A block of the table never recorded is declared with
   --not-recorded (failure, 13.6), otherwise it stops.
D3 a row of the table of the pre-registration absent from the TSV passed stops everything; the criterion
   accepts N = 9 or 15 for the Step and N = 4 or 6 for the BC.
D4 the pool stops if one of its runs belongs to a block of the pilot (by number or by seed), not only by label.
D5 the pool is of the TIAGo only (POOL_MACHINE): the meter of the launch calibrates per machine.
D7 --rule and --point must be those of the specialist of the class in fixed_selection.json
   (--selection), and model and protocol of the npz those chosen; without the file only with
   --without-selection --reason.

Criteria: Step section 7 (on N runs, >= ceil(2N/3) generalises, < N/4 does not generalise, in between
uncertain: 6 and 2 on 9, 10 and 3 on 15 for the extension on the Pro); BC section 12 (on 4: >= 3, <= 1, 2
uncertain; on 6: >= 4, <= 1).

The verdict file, the CSV files and the registry carry the verdicts (generalizes, does not generalize, uncertain), the
states, the notes and the reasons: they are outputs.

Usage:
  python -m ros2_anomaly.orchestration.launch.pilot_reader --fault-class step --dataset <dataset of the pilot> \
      --npz-specialist S.npz [--npz-alongside A.npz ...] --npz-development S_dev.npz [--npz-development A_dev.npz ...] \
      --selection fixed_selection.json --rule S --point 0.3333333333 \
      --pilot-boots boot_... boot_... boot_... --out <folder>
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.config import CAMPAIGN_DIR, RAW_ARCHIVE_DIR
from ros2_anomaly.evaluation import attribution as A
from ros2_anomaly.evaluation import event_metrics

PILOT_K = (1, 5)
DEVELOPMENT_CONSTANT_NODE = "/move_group"     # the target of the training: in the pilot the floor is 0
CALIBRATION_POOL_MACHINE = "tiago"             # D5: the pool of the threshold is of the TIAGo
READINGS_DIR = CAMPAIGN_DIR / "reads_pilot"   # D1: the registry, outside --out

# The seed tables of the pre-registration, written before recording: section 9 and section 12. (class, block of
# the registry, block seed, type = folder of the run without the number, target)
SEED_TABLE = (
    ("step", "P1", 2001, "freeze_stack_node", "/hri_face_body_matcher"),
    ("step", "P1", 2001, "cpu_impulse_stack_node", "/led_manager_node"),
    ("step", "P1", 2001, "cpu_step_stack_node", "/hri_engagement"),
    ("step", "P1", 2001, "sham_stack_node", "/hri_engagement"),
    ("step", "P2", 2003, "freeze_stack_node", "/hri_face_detect"),
    ("step", "P2", 2003, "cpu_impulse_stack_node", "/led_manager_node"),
    ("step", "P2", 2003, "cpu_step_stack_node", "/hri_face_detect"),
    ("step", "P2", 2003, "sham_stack_node", "/hri_person_manager"),
    ("step", "P3", 2027, "freeze_stack_node", "/led_manager_node"),
    ("step", "P3", 2027, "cpu_impulse_stack_node", "/hri_engagement"),
    ("step", "P3", 2027, "cpu_step_stack_node", "/hri_face_detect"),
    ("step", "P3", 2027, "sham_stack_node", "/led_manager_node"),
    ("broken_correlation", "BC1", 3001, "corr_link_stack_node", "/hri_face_body_matcher"),
    ("broken_correlation", "BC2", 3003, "corr_link_stack_node", "/led_manager_node"),
    ("broken_correlation", "BC3", 3004, "corr_link_stack_node", "/hri_engagement"),
    ("broken_correlation", "BC4", 3005, "corr_link_stack_node", "/hri_person_manager"),
)
# the seeds of the table must be among those that evaluation.attribution refuses (single source, D1)
if not {s for _, _, s, _, _ in SEED_TABLE} <= A.PILOT_SEEDS:
    raise ImportError("SEED_TABLE has seeds that attribution.PILOT_SEEDS does not know")
TABLE_COLUMNS = ("fault_class", "block", "seed", "type", "target_name")
JUDGED_TYPES = {"step": ("freeze_stack_node", "cpu_impulse_stack_node", "cpu_step_stack_node"),
                "broken_correlation": ("corr_link_stack_node",)}
SHAM_TYPES = {"step": ("sham_stack_node",), "broken_correlation": ()}
ALONGSIDE_TYPES = {"step": (), "broken_correlation": ("corr_broken_link",)}        # the probe of the BC, printed and never counted
MECHANISM = {"freeze_stack_node": "freeze", "cpu_impulse_stack_node": "CPU starvation",
             "cpu_step_stack_node": "CPU starvation", "corr_link_stack_node": "UDP delay (twin)",
             "sham_stack_node": "sham", "corr_broken_link": "dummy_node"}
# the keys of the info that must coincide between the npz of the pilot and the development one (same frozen model)
TWIN_KEYS = ("arm", "model", "protocol", "seed", "levers", "rule", "meter", "scalar",
             "node_score", "attribution", "holdout")
ALLOWED_N = {"step": (9, 15), "broken_correlation": (4, 6)}                        # D3
SELECTION_CLASS = {"step": "Step", "broken_correlation": "Broken Correlation"}     # the keys of fixed_selection.json
WHAT_TO_DO = {
    ("step", "generalizes"): "the paper writes «which node» with the pilot as evidence; no other blocks",
    ("step", "does not generalize"): "the title does not promise «which node» beyond the target seen; to be decided: "
                                 "narrow the promise or train with different targets",
    ("step", "uncertain"): "extended with 2 blocks on the TIAGo Pro (same design and seed rule) and the total is read again "
                         "with the thresholds scaled in proportion",
    ("broken_correlation", "generalizes"): "the attribution of the BC generalizes to nodes never seen",
    ("broken_correlation", "does not generalize"): "in the paper the BC on the real node stays declared with a fixed target",
    ("broken_correlation", "uncertain"): "extended with 2 blocks of the same design (next seeds) and read again on 6",
}


# ---------------------------------------------------------------- the criterion (sections 7 and 12), a pure function
def verdict(successes, n, fault_class):
    """The reading of the criterion. Step, N = 9 or 15: >= ceil(2N/3) generalises, < N/4 does not generalise,
    otherwise uncertain (6 and 2 on 9; 10 and 3 on the total with the Pro). BC: on 4 >= 3 and <= 1, on 6 >= 4
    and <= 1. Other N: error. The words returned are written to the outputs as they are."""
    fault_class = fault_class.lower()
    if fault_class not in ALLOWED_N:
        raise ValueError(f"class {fault_class}")
    if n not in ALLOWED_N[fault_class]:
        raise ValueError(f"{fault_class}: the criterion is written for N in {ALLOWED_N[fault_class]}, not {n}")
    if not 0 <= successes <= n:
        raise ValueError(f"successes {successes} out of {n}")
    if fault_class == "step":
        if successes >= math.ceil(2 * n / 3):
            return "generalizes"
        return "does not generalize" if successes < n / 4 else "uncertain"
    high, low = {4: (3, 1), 6: (4, 1)}[n]
    return "generalizes" if successes >= high else "does not generalize" if successes <= low else "uncertain"


# ---------------------------------------------------------------- seed table
def seed_table(path=None):
    """(DataFrame, notes). Without a file: the constants of the pre-registration. With a TSV file (fault_class,
    block, seed, type, target): every row of the pre-registration must be there with the same target,
    otherwise it stops (D3); the extra rows (extensions) are written in the notes."""
    base = pd.DataFrame(SEED_TABLE, columns=TABLE_COLUMNS)
    if path is None:
        return base, []
    t = pd.read_csv(path, sep="\t", dtype={"seed": int})
    if list(t.columns[:5]) != list(TABLE_COLUMNS):
        raise SystemExit(f"{path}: columns {list(t.columns)}, expected {TABLE_COLUMNS}")
    t["fault_class"] = t["fault_class"].str.lower()
    key = ["fault_class", "seed", "type"]
    m = base.merge(t, on=key, how="outer", suffixes=("_pre", "_file"), indicator=True)
    different = m[(m._merge == "both") & (m.target_pre != m.target_file)]
    if len(different):
        raise SystemExit("the seed table passed diverges from the pre-registration (sections 9 and 12):\n"
                         + different[key + ["target_pre", "target_file"]].to_string(index=False))
    removed = m[m._merge == "left_only"]
    if len(removed):
        raise SystemExit("the seed table passed lacks rows of the pre-registration (D3):\n"
                         + removed[key + ["block_pre"]].to_string(index=False))
    # the notes go into the verdict file as they are
    notes = [f"row in excess of the pre-registration: {r.fault_class} {r.block_file} seed {r.seed} {r.type} "
             f"{r.target_file}" for r in m[m._merge == "right_only"].itertuples()]
    return t[list(TABLE_COLUMNS)].copy(), notes


# ---------------------------------------------------------------- raw data: folders, plan, anomaly_log
def run_type(run):
    """The type from the folder: <date>_block222__03_cpu_step_stack_node -> cpu_step_stack_node."""
    return re.sub(r"^\d+_", "", run.partition("__")[2])


def _root(dataset):
    return Path(A._manifest(dataset).get("source", str(RAW_ARCHIVE_DIR)))


def block_folder(name, dataset, origins=()):
    """The folder of the block: from the origin of one of its sessions in the manifest, then under the archive
    (as attribution.logical_cores, blocks moved from _staging included)."""
    for o in origins:
        p = Path(o)
        if p.parent.name == name and p.parent.is_dir():
            return p.parent
    r = _root(dataset)
    cand = sorted(r.glob(f"*/*/{name}")) + sorted((r / "_staging").glob(name))
    cand = [c for c in cand if c.is_dir()]
    return cand[0] if cand else None


def block_plan(folder):
    """(block_master_seed, rows of position_plan.tsv as a list of dicts, in the order of the runs)."""
    f = folder / "position_plan.tsv"
    if not f.is_file():
        return None, []
    text = f.read_text().splitlines()
    m = re.search(r"block_master_seed=(\d+)", text[0]) if text else None
    rows = [x for x in text if x and not x.startswith("#")]
    if not rows:
        return (int(m.group(1)) if m else None), []
    heads = rows[0].split("\t")
    return (int(m.group(1)) if m else None), [dict(zip(heads, x.split("\t"))) for x in rows[1:]]


def plan_target(plan, kind):
    b = [r.get("target_name") for r in plan if r.get("type") == kind]
    b = [x for x in b if x and x != "-"]
    return b[0] if len(set(b)) == 1 else (None if not b else "|".join(sorted(set(b))))


def run_log(run_folder):
    """The first fault of anomaly_log.json, or None if it is missing or unreadable."""
    al = Path(run_folder) / "anomaly_log.json"
    if not al.is_file():
        return None
    try:
        return json.loads(al.read_text())["anomalies"][0]
    except Exception:  # noqa: BLE001
        return None


def _slash(x):
    return None if x in (None, "", "-") else "/" + str(x).lstrip("/")


# ---------------------------------------------------------------- inventory and checks (before the numbers)
def inventory(dataset, pilot_boots, fault_class, table, not_recorded=()):
    """(expected, notes, runs of the pilot, problems). The runs expected from the table, each with its state and
    the checks of the target; `problems` (D2) stop everything before the registry. No score read. The states,
    the reasons and the notes are written to the outputs as they are; the problems only stop the reading."""
    man = A._manifest(dataset)
    boots = A.boots(dataset)
    folds = json.loads((A._folder(dataset) / "folds.json").read_text())
    problems, notes = [], []
    absent = [a for a in pilot_boots if a not in folds]
    if absent:
        problems.append(f"boots of the pilot absent from folds.json of {A._folder(dataset)}: {absent}")
    pilot_runs = sorted(r for r, a in boots.items() if a in set(pilot_boots))
    sealed = [r for r in pilot_runs if A.is_sealed(r)]
    if sealed:
        problems.append(f"runs of the pilot among the sealed ones of the module (13.7, they must not be there): {sealed}")
    # the blocks of the boots of the pilot, also those with runs discarded by the build
    block_names = {r.partition("__")[0] for r in pilot_runs}
    discarded = {k.split("::")[-1]: v for k, v in man.get("discarded", {}).items()}
    origins = {}
    for r in pilot_runs:
        s = man["sessions"].get(man["runs"].get(r, {}).get("test_session", ""), {})
        if s.get("origin"):
            origins.setdefault(r.partition("__")[0], []).append(s["origin"])
    blocks = {}
    for nb in sorted(block_names):
        c = block_folder(nb, dataset, origins.get(nb, ()))
        seed, plan = block_plan(c) if c is not None else (None, [])
        blocks[nb] = dict(folder=c, seed=seed, plan=plan)
        if c is None:
            problems.append(f"block {nb}: folder of the raw data not found")
        elif seed is None:
            problems.append(f"block {nb}: position_plan.tsv absent or without block_master_seed")
    tab = table[table.fault_class == fault_class]
    by_seed = {b["seed"]: nb for nb, b in blocks.items() if b["seed"] is not None}
    # a block redone with the same seed (section 4.3) cannot be twice among the boots read
    doubles = {s: sorted(nb for nb, b in blocks.items() if b["seed"] == s) for s in by_seed}
    doubles = {s: v for s, v in doubles.items() if len(v) > 1}
    if doubles:
        problems.append(f"more blocks with the same seed among the boots of the pilot: {doubles}")
    for nb, b in blocks.items():
        if b["seed"] is not None and b["seed"] not in set(tab.seed):
            notes.append(f"block {nb} (seed {b['seed']}) in the boots of the pilot but not in the table "
                         f"of the class {fault_class}: it is not read")
    declared = set(not_recorded)
    unknown = declared - set(tab.block)
    if unknown:
        problems.append(f"--not-recorded names blocks that the table does not have: {sorted(unknown)}")
    expected = []
    kinds = JUDGED_TYPES[fault_class] + SHAM_TYPES[fault_class]
    for t in tab[tab.type.isin(kinds)].itertuples():
        nb = by_seed.get(t.seed)
        sham = t.type in SHAM_TYPES[fault_class]
        x = dict(fault_class=fault_class, registry_block=t.block, seed=int(t.seed), type=t.type, mechanism=MECHANISM.get(
            t.type, t.type), table_target=t.target_name, block=nb, run=None,
            counted=t.type in JUDGED_TYPES[fault_class], sham=sham)
        if nb is None:
            if t.block in declared:
                expected.append(dict(x, state="missing", reason="block declared and not recorded (13.6)"))
            else:
                problems.append(f"{t.block} {t.type}: no block with seed {t.seed} among the boots passed "
                                f"(if it was never recorded: --not-recorded {t.block})")
                expected.append(dict(x, state="problem", reason="block not found"))
            continue
        if t.block in declared:
            problems.append(f"{t.block}: declared not recorded but block {nb} is there")
        cand = [r for r in pilot_runs if r.partition("__")[0] == nb and run_type(r) == t.type]
        cand_disc = [k for k in discarded if k.partition("__")[0] == nb and run_type(k) == t.type]
        if len(cand) > 1:
            problems.append(f"{t.block} {t.type}: more runs of the same type in block {nb}: {cand}")
            continue
        if not cand:
            reason = (f"discarded by the build: {discarded[cand_disc[0]]}" if cand_disc
                      else "not in the dataset (not recorded or not decoded)")
            # 13.6: a fault run that the build did not write is a failure; an absent sham is a note
            expected.append(dict(x, state="missing", reason=reason, run=cand_disc[0] if cand_disc else None))
            continue
        y = check_target(cand[0], dataset, blocks[nb], t.target_name, fault_class)
        if y["state"] == "problem":
            (notes if sham else problems).append(f"{t.block} {t.type} {cand[0]}: {y['reason']}")
        expected.append(dict(x, **y))
    # alongside: the probe of the BC, in the blocks of the table
    for nb in by_seed.values():
        for r in pilot_runs:
            if r.partition("__")[0] == nb and run_type(r) in ALONGSIDE_TYPES[fault_class]:
                row = tab[tab.seed == blocks[nb]["seed"]].iloc[0]
                expected.append(dict(fault_class=fault_class, registry_block=row.block, seed=int(row.seed),
                                     type=run_type(r), mechanism=MECHANISM.get(run_type(r)),
                                     table_target=None, block=nb, run=r, counted=False, sham=False,
                                     state="read", reason="probe: alongside, it does not enter the criterion"))
    return expected, notes, pilot_runs, problems


def check_target(run, dataset, block, expected, fault_class):
    """13.5: manifest == target.node_name == target node of the protocol == table == position_plan.tsv.
    state: «read»; «divergent» only with the five sources readable and different values (failure);
    «problem» with a missing or unreadable source, or an inconsistent manifest (D2: it stops everything
    before the registry)."""
    mr = A._manifest_row(run, dataset)
    s = A._manifest(dataset)["sessions"].get(mr.get("test_session", ""), {})
    cr = Path(s["origin"]) if s.get("origin") and Path(s["origin"]).is_dir() else (
        block["folder"] / run.partition("__")[2] if block["folder"] is not None else None)
    a = run_log(cr) if cr is not None else None
    values = dict(man=_slash(mr.get("target_name")),
                  log_target=_slash(((a or {}).get("target") or {}).get("node_name")),
                  log_protocol=_slash(((a or {}).get("protocol") or {}).get("target_node")),
                  table=_slash(expected), plan=_slash(plan_target(block["plan"], run_type(run))))
    out = dict(run=run, **{f"target_{k}": v for k, v in values.items()})
    unreadable = [k for k, v in values.items() if v is None]
    if a is None:
        unreadable.append(f"anomaly_log.json missing or unreadable in {cr}")
    inconsistencies = []
    if not mr.get("target_is_stack_node"):
        inconsistencies.append("target_is_stack_node false in the manifest")
    if run_type(run) in JUDGED_TYPES[fault_class] and mr.get("sham"):
        inconsistencies.append("fault run marked as sham")
    if run_type(run) in SHAM_TYPES[fault_class] and not mr.get("sham"):
        inconsistencies.append("sham without sham: true in the manifest")
    if unreadable or inconsistencies:
        return dict(out, state="problem", reason="sources of the target: " + "; ".join(
            [f"manca {k}" for k in unreadable] + inconsistencies) + " " + json.dumps(values))
    if len(set(values.values())) > 1:
        return dict(out, state="divergent", reason="target: different values " + json.dumps(values))
    return dict(out, state="read", reason="")


# ---------------------------------------------------------------- the fixed selection (D7)
def check_selection(path, fault_class, rule, point_value, info):
    """Rule and point of the specialist of the class in fixed_selection.json (orchestration.launch.selection:
    the choice is «configuration|rule», the point and the protocol at the top), and the model of the npz the one
    chosen."""
    doc = json.loads(Path(path).read_text())
    s = (doc.get("whole_data") or {}).get(SELECTION_CLASS[fault_class]) or {}
    if not s.get("choice"):
        raise SystemExit(f"{path}: the class {SELECTION_CLASS[fault_class]} has no specialist ({s.get('outcome')})")
    rule_sel = str(s["choice"]).rsplit("|", 1)[-1]
    errors = []
    if str(rule) != rule_sel:
        errors.append(f"--rule {rule} against {rule_sel} of the selection")
    if not np.isclose(float(point_value), float(doc.get("point_value", np.nan))):
        errors.append(f"--point-value {point_value} against {doc.get('point_value')} of the selection")
    if s.get("model") and str(info.get("model")) != str(s["model"]):
        errors.append(f"model of the npz {info.get('model')} against {s['model']} of the selection")
    if doc.get("protocol") and str(info.get("protocol")) != str(doc["protocol"]):
        errors.append(f"protocol of the npz {info.get('protocol')} against {doc['protocol']} of the selection")
    if errors:
        raise SystemExit(f"{path}: the specialist is not the one of the fixed selection: " + "; ".join(errors))
    return dict(choice=s["choice"], model=s.get("model"), point_value=doc.get("point_value"),
                protocol=doc.get("protocol"), content_sha256=doc.get("content_sha256"))


# ---------------------------------------------------------------- the threshold from the development pool (13.3)
def npz_info(f):
    with np.load(f, allow_pickle=False) as z:
        return json.loads(str(z["info"]))


def npz_runs(f):
    with np.load(f, allow_pickle=False) as z:
        return set(map(str, np.unique(z["run"])))


def development_twin(f, candidates):
    """The development npz of the same model: the TWIN_KEYS of the info equal (where they are)."""
    ip = npz_info(f)
    good = []
    for g in candidates:
        ig = npz_info(g)
        if all(json.dumps(ip.get(c), sort_keys=True) == json.dumps(ig.get(c), sort_keys=True)
               for c in TWIN_KEYS):
            good.append(g)
    if len(good) != 1:
        raise SystemExit(f"{f}: {len(good)} development npz with the same keys {TWIN_KEYS} "
                         f"({ip.get('model')}, {ip.get('protocol')}): exactly one is needed")
    return good[0]


def threshold_from_calibration_pool(cell_dev, rule, point_value, excluded, machine=CALIBRATION_POOL_MACHINE):
    """theta, k, lam and duration as in Cell.calibrations (E12), with the pool = the development runs of the file
    with a clean part, of the `machine` only (D5), without the `excluded` boots (the pilot) and the sealed ones.
    If after that a run of a block of the pilot is left (by number or by seed, D4) it stops: the clean part of
    the pilot never enters. The keys of the dict returned are written to the registry as they are."""
    boots = A.boots(cell_dev.dataset)
    test = [r for r in cell_dev.segs if not r["base"]]
    removed = sorted({r["run"] for r in test if boots.get(r["run"]) in set(excluded) or A.is_sealed(r["run"])})
    other = sorted({r["run"] for r in test if r["run"] not in removed and machine is not None
                    and cell_dev.man.get(r["run"], {}).get("machine") != machine})
    kept = [r for r in test if r["run"] not in removed and r["run"] not in other]
    escaped = sorted({r["run"] for r in kept if A.pilot(r["run"], cell_dev.dataset)})
    if escaped:
        raise SystemExit(f"{cell_dev.f}: {len(escaped)} runs of blocks of the pilot in the pool, not covered by the "
                         f"boots passed (D4): {escaped[:5]}")
    calibration_pool = [r for r in kept if r["clean"].any()]
    if not calibration_pool:
        raise SystemExit(f"{cell_dev.f}: empty development pool (machine {machine})")
    duration = float(np.median([r["b"] - r["a"] for r in kept]))
    v = np.concatenate([r["s"][r["clean"]] for r in calibration_pool])
    v = v[np.isfinite(v)]
    k = float(np.quantile(np.log1p(np.maximum(v, 0)), event_metrics.QUANTILE_K_CU)) if v.size else 0.0
    th = event_metrics.calibrate(calibration_pool, rule, k, point_value)
    lam = event_metrics.false_alarms_per_hour(calibration_pool, rule, th, k) if np.isfinite(th) else 0.0
    lam = lam if np.isfinite(lam) else 0.0
    return dict(theta=th, k=k, lam=lam, duration=duration, calibration_pool=[r["run"] for r in calibration_pool], removed=removed,
                other_machine=other, machine=machine,
                calibration_pool_boots=sorted({boots.get(r["run"]) for r in calibration_pool}, key=str),
                clean_hours=sum(r["clean"].sum() * r["row_duration_s"] for r in calibration_pool) / 3600.0)


def inject_threshold(cell, rule, point_value, s):
    """The development threshold in the calibration cache of the cell of the pilot: Cell.evaluate runs as it is."""
    test = [r for r in cell.segs if not r["base"]]
    judged = {r["run"]: (r, s["theta"], s["k"], s["lam"]) for r in test}
    shams = {r["run"]: [(r, s["theta"], s["k"])] for r in test if r["clean"].any()}
    cell._calibrations[(rule, point_value)] = (judged, shams, s["duration"])


# ---------------------------------------------------------------- one run
RUN_COLUMNS = ("catch", "delay_s", "alarm_window", "window_csv", "n_alive", "arm", "target_name",
               "present_target", "pid_culprit", "culprits_proc", "rank_proc", "name_rank", "att_proc_K1",
               "att_proc_K5", "att_name_K5", "top5", "clean_rank_proc", "clean_rank_proc_after",
               "name_rank_clean", "judged_culprit_clean", "top5_clean", "row_clean", "clean_from",
               "rise", "rise_after", "pilot_success", "constant_node", "pav_constant_proc", "pav_chance_proc_K5",
               "pav_cpu_proc_K5", "chance", "chance_att_proc_K5", "threshold")


def pilot_row(cell, run, rule, point_value, constant_node=DEVELOPMENT_CONSTANT_NODE):
    """The row of evaluation.attribution for a fault run of the pilot, with the threshold already injected."""
    x = cell.evaluate(run, rule, point_value, PILOT_K, constant_node=constant_node)
    out = {c: x.get(c, np.nan) for c in RUN_COLUMNS}
    att = bool(x.get("catch")) and bool(x.get("att_proc_K5"))
    out["success"] = bool(att and x.get("rise", False))
    if out["success"] != bool(x.get("pilot_success")):
        raise AssertionError(f"{run}: success different from pilot_success of the module")
    return out


def sham_culprit(run, dataset):
    """The culprit of the sham target, built as attribution.culprits builds it for the real node (which on the
    sham gives None): the process of the target, by pid in the same window."""
    mr = A._manifest_row(run, dataset)
    b = _slash(mr["target_name"])
    d = A.run_csv(run, dataset)
    keys = d.loc[d["node_name"] == b, ["window_id", "pid"]].dropna().drop_duplicates()
    same = d.merge(keys, on=["window_id", "pid"])
    return dict(target_name=b, names=frozenset({b}), process=frozenset(set(same["node_name"]) | {b}),
                pid=tuple(sorted(int(p) for p in keys["pid"].unique())), present=b in set(d["node_name"]))


def sham_segment(cell, run):
    """The segment of a sham as event_metrics.segments would build it, which skips the shams."""
    man2 = dict(cell.man)
    man2[run] = dict(cell.man[run], sham=False)
    segs = [r for r in event_metrics.segments(cell.d, cell.info, man2) if r["run"] == run and not r["base"]]
    return segs[0] if segs else None


def pilot_sham_row(cell, run, rule, point_value, s):
    """The sham catch attributed on a sham of the pilot (section 6, alongside): the sham fault is the declared
    interval of the sham, caught with the same rule and the same threshold; the «culprit» is the sham target."""
    r = sham_segment(cell, run)
    if r is None:
        return dict(state="missing", reason="the sham is not in the npz")
    i = A.alarm_row(r, rule, s["theta"], s["k"])
    cul = sham_culprit(run, cell.dataset)
    M = cell.M[cell.rows(r)]
    chance = 1.0 - np.exp(-s["lam"] * (r["b"] - r["a"] + event_metrics.CATCH_TOLERANCE) / 3600.0)
    out = dict(state="read", reason="", catch=i is not None, delay_s=(r["t1"][i] - r["a"]) if i is not None
               else np.nan, target_name=cul["target_name"], present_target=cul["present"],
               culprits_proc=" ".join(sorted(cul["process"])), chance=chance, threshold=s["theta"])
    if i is not None:
        v = M[i]
        rp, n = A.rank(v, cell.nodes, cul["process"])
        rn, _ = A.rank(v, cell.nodes, cul["names"])
        f = int(sum(np.isfinite(x) and nn in cul["process"] for nn, x in zip(cell.nodes, v)))
        out.update(alarm_window=A.window_id_of(r, i), n_alive=n, rank_proc=rp, name_rank=rn,
                   att_proc_K1=bool(np.isfinite(rp) and rp <= 1), att_proc_K5=bool(np.isfinite(rp) and rp <= 5),
                   expected_chance_proc_K5=A.chance_expectation(n, f, 5))
    else:
        out.update(att_proc_K1=False, att_proc_K5=False)
    out.update({k: v for k, v in cell.rise(r, M, cul).items()
                if k in ("clean_rank_proc", "clean_rank_proc_after", "rise")})
    return out


# ---------------------------------------------------------------- one model
def read_model(npz, npz_dev, dataset, dataset_dev, rule, point_value, pilot_boots, expected, role):
    cell_dev = A.Cell(npz_dev, dataset_dev, "E12", pilot_reading=True)
    s = threshold_from_calibration_pool(cell_dev, rule, point_value, pilot_boots)
    cell = A.Cell(npz, dataset, "E12", pilot_reading=True)
    if cell.M is None:
        raise SystemExit(f"{npz}: the model does not attribute (no node_score)")
    inject_threshold(cell, rule, point_value, s)
    in_npz = set(map(str, np.unique(cell.d["run"])))
    rows, shams = [], []
    for x in expected:
        base = dict(role=role, file=str(npz), model=cell.info.get("model"), **{
            k: x.get(k) for k in ("fault_class", "registry_block", "seed", "block", "run", "type", "mechanism",
                                  "table_target", "counted", "state", "reason")})
        if x["sham"]:
            if base["state"] == "read" and x["run"] not in in_npz:
                base.update(state="missing", reason="the sham is not in the npz of the model")
            shams.append(dict(base, **(pilot_sham_row(cell, x["run"], rule, point_value, s)
                                       if base["state"] == "read" else {})))
            continue
        if base["state"] == "read":
            if x["run"] not in in_npz:             # the checks before the registry already exclude it (D2)
                raise SystemExit(f"{npz}: run {x['run']} absent from the npz")
            base.update(pilot_row(cell, x["run"], rule, point_value))
            if x["counted"] and base.get("arm") != "stack_node":
                raise SystemExit(f"{x['run']}: arm {base.get('arm')} instead of stack_node")
        else:
            base["success"] = False                       # 13.6: missing or divergent, failure
        rows.append(base)
    return rows, shams, s, cell.info


# ---------------------------------------------------------------- the registry of the reading (D1)
def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def pilot_rows_md5(dataset, pilot_runs):
    """The fingerprint of the pilot: md5 of the manifest rows of its runs, sorted keys."""
    man = A._manifest(dataset)["runs"]
    rows = {r: man.get(r) for r in sorted(pilot_runs)}
    return hashlib.md5(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()


def input_registry(a, expected, dataset, dataset_dev, table):
    # The keys keep the names of the frozen launch (they are written to the registry); the md5 values of the
    # code files are those of the English modules.
    inputs = {"read_pilot.py": md5(__file__), "attribution.py": md5(A.__file__),
              "meter.py": md5(event_metrics.__file__),
              "pilot_manifest": md5(A._folder(dataset) / "manifest.json"),
              "pilot_folds": md5(A._folder(dataset) / "folds.json"),
              "seed_table": (md5(a.seed_table) if a.seed_table else hashlib.md5(
                  table.to_csv(index=False).encode()).hexdigest() + " (constants of the file)")}
    if a.selection:
        inputs[f"selezione {a.selection}"] = md5(a.selection)
    for f in [a.npz_specialist] + (a.npz_alongside or []) + a.npz_development:
        inputs[f"npz {f}"] = md5(f)
    for d in sorted(set(map(str, dataset_dev))):
        inputs[f"development_manifest {d}"] = md5(A._folder(d) / "manifest.json")
    for x in expected:
        if x.get("run") and x.get("block"):
            s = A._manifest(dataset)["sessions"].get(A._manifest(dataset)["runs"].get(x["run"], {}).get(
                "test_session", ""), {})
            al = Path(s["origin"]) / "anomaly_log.json" if s.get("origin") else None
            if al is not None and al.is_file():
                inputs[f"anomaly_log {x['run']}"] = md5(al)
    return inputs


def _write_atomic(p, doc):
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=p.name + ".")
    with os.fdopen(fd, "w") as h:
        json.dump(doc, h, indent=1, default=str)
    os.replace(tmp, p)


def open_reading(fault_class, fingerprint, reread, reason, entry):
    """The fixed registry of the pilot (D1): READINGS_DIR/<class>_<fingerprint>.json, created exclusively at the
    first reading. If it exists, a new reading needs --reread --reason and is appended to the same file.
    Returns (path, index of the reading)."""
    READINGS_DIR.mkdir(parents=True, exist_ok=True)
    p = READINGS_DIR / f"{fault_class}_{fingerprint}.json"
    if p.exists():
        doc = json.loads(p.read_text())
        if not reread:
            done = [f"{x.get('when')} -> {x.get('out')} ({x.get('state')})" for x in doc.get("reads", [])]
            raise SystemExit(f"READING ALREADY DONE ({p}): the pre-registration says «they are read once» "
                             f"(section 5). To read again: --reread --reason. Readings: {done}")
        if not reason:
            raise SystemExit("--reread needs --reason")
        doc["reads"].append(dict(entry, rereading=True, reason=reason))
        _write_atomic(p, doc)
        return p, len(doc["reads"]) - 1
    doc = dict(fault_class=fault_class, fingerprint_rows_manifest=fingerprint,
               reads=[dict(entry, rereading=False, reason=reason)])
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w") as h:
        json.dump(doc, h, indent=1, default=str)
    return p, 0


def close_reading(p, i, **fields):
    doc = json.loads(p.read_text())
    doc["reads"][i].update(fields)
    _write_atomic(p, doc)


# ---------------------------------------------------------------- outputs
def _true(s):
    """The true/false columns with the holes of the runs not read: NaN counts as false."""
    return s.map(lambda v: False if pd.isna(v) else bool(v)).astype(bool)


def write_verdict(f, fault_class, rows, shams, thresholds, infos, notes, a, selection=None):
    """The verdict file. Its text is an output and keeps the words of the frozen launch."""
    df = pd.DataFrame(rows)
    text_rows = [f"Pilot with a drawn target, class {fault_class}, reading of {time.strftime('%Y-%m-%d %H:%M')}",
                 f"rule {a.rule}, point {a.point_value} false alarms/hour, K = 5 per process, on a tie in the clean part the "
                 f"culprit FIRST (13.1)",
                 (f"selezione fissata: {selection['choice']} ({selection['model']}, {selection['protocol']}, "
                  f"sha256 {selection['content_sha256']})" if selection else
                  f"WITHOUT a fixed selection: {a.reason}"), ""]
    for role, g in df.groupby("role", sort=False):
        for fi, gf in g.groupby("file", sort=False):
            s = thresholds[fi]
            c = gf[gf.counted == True]                                          # noqa: E712
            n, k = len(c), int(_true(c.success).sum())
            v = verdict(k, n, fault_class)
            after = int((_true(c.catch) & _true(c.att_proc_K5)
                         & _true(c.rise_after)).sum()) if "rise_after" in c else 0
            title = "JUDGED MODEL (specialist)" if role == "specialist" else "alongside, it does NOT decide"
            text_rows += [f"== {title}: {Path(fi).name} ({infos[fi].get('model')}, {infos[fi].get('protocol')})",
                          f"threshold {s['theta']:.6g} (k {s['k']:.4g}, false alarms/hour on the pool {s['lam']:.3g}), pool "
                          f"{len(s['calibration_pool'])} runs of {len(s['calibration_pool_boots'])} development boots of "
                          f"{s['machine']}, {s['clean_hours']:.2f} clean hours; removed from the pool {len(s['removed'])} "
                          f"(pilot and sealed), {len(s['other_machine'])} of other machines",
                          f"successes {k} out of {n}: {v.upper()}" + (" (section 7)" if fault_class == "step" else
                                                                 " (section 12)"),
                          f"  what to do: {WHAT_TO_DO[(fault_class, v)]}" if role == "specialist" else
                          "  (alongside: the verdict does not count)",
                          f"  alongside, with the culprit AFTER on a tie in the clean part: {after} out of {n} "
                          f"({verdict(after, n, fault_class)})"]
            for m, gm in c.groupby("mechanism", sort=False):
                text_rows.append(f"  per mechanism, {m}: {int(_true(gm.success).sum())} out of {len(gm)}")
            for b, gb in c.groupby("table_target", sort=False):
                text_rows.append(f"  per target, {b}: {int(_true(gb.success).sum())} out of {len(gb)}")
            nl = c[c.state != "read"]
            text_rows.append(f"  runs not read (failure, 13.5 and 13.6): {len(nl)}")
            for r in nl.itertuples():
                text_rows.append(f"    {r.registry_block} {r.type} {r.run}: {r.state}, {r.reason}")
            read_ = c[c.state == "read"]
            text_rows.append(f"  catches {int(_true(read_.catch).sum())}, att_proc_K5 "
                             f"{int(_true(read_.att_proc_K5).sum())}, rises "
                             f"{int(_true(read_.rise).sum())}; floors: constant "
                             f"{DEVELOPMENT_CONSTANT_NODE} {int(_true(read_.pav_constant_proc).sum())}"
                             f", random node K5 {read_.pav_chance_proc_K5.fillna(0).sum():.3f}, highest CPU K5 "
                             f"{int(_true(read_.pav_cpu_proc_K5).sum())}, attributed chance K5 "
                             f"{read_.chance_att_proc_K5.fillna(0).sum():.3f}")
            alongside = gf[(gf.counted == False) & (gf.state == "read")]       # noqa: E712
            if len(alongside):
                text_rows.append(f"  probes alongside (they do not count): attributed catch K5 "
                                 f"{int(_true(alongside.att_proc_K5).sum())} out of {len(alongside)}")
            ff = [x for x in shams if x["file"] == fi]
            if ff:
                lt = [x for x in ff if x.get("state") == "read"]
                text_rows.append(f"  shams (alongside): {len(lt)} read out of {len(ff)}, sham catches "
                                 f"{sum(bool(x.get('catch')) for x in lt)}, attributed K5 "
                                 f"{sum(bool(x.get('att_proc_K5')) for x in lt)}, expected by chance K5 on the catches "
                                 f"{sum(x.get('expected_chance_proc_K5', 0) or 0 for x in lt):.3f}")
            text_rows.append("")
    text_rows += ["note:"] + [f"  {x}" for x in notes or ["-"]]
    Path(f).write_text("\n".join(text_rows) + "\n")
    return text_rows


def main(argv=None):
    # The parsed attributes keep the names of the flags: vars(a) is written to the registry of the reading.
    ap = argparse.ArgumentParser()
    ap.add_argument("--fault-class", required=True, type=str.lower, choices=("step", "broken_correlation"))
    ap.add_argument("--dataset", required=True, help="dataset of the pilot (with the shams if written)")
    ap.add_argument("--npz-specialist", required=True)
    ap.add_argument("--npz-alongside", action="append", default=[])
    ap.add_argument("--npz-development", action="append", required=True,
                    help="the npz of the same model with the development runs, one per model (repeatable)")
    ap.add_argument("--dataset-development", help="if different from the one written in the info of the development npz")
    ap.add_argument("--rule", required=True)
    ap.add_argument("--point-value", required=True, type=float)
    ap.add_argument("--selection", help="fixed_selection.json of the final launch (D7)")
    ap.add_argument("--without-selection", action="store_true", help="only with --reason")
    ap.add_argument("--pilot-boots", nargs="+", required=True)
    ap.add_argument("--not-recorded", nargs="*", default=[], help="blocks of the registry never recorded (13.6)")
    ap.add_argument("--seed-table", help="TSV fault_class, block, seed, type, target (default: the pre-registration)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reread", action="store_true")
    ap.add_argument("--reason")
    a = ap.parse_args(argv)
    fault_class = a.fault_class

    # ---- checks, before any number and before the registry
    table, notes = seed_table(a.seed_table)
    selection = None
    if a.selection:
        if not Path(a.selection).is_file():
            raise SystemExit(f"{a.selection}: the fixed selection is not there")
        selection = check_selection(a.selection, fault_class, a.rule, a.point_value, npz_info(a.npz_specialist))
    elif not (a.without_selection and a.reason):
        raise SystemExit("rule and point come from fixed_selection.json (--selection); without it: "
                         "--without-selection --reason")
    expected, inv_notes, pilot_runs, problems = inventory(a.dataset, a.pilot_boots, fault_class, table,
                                                          a.not_recorded)
    notes += inv_notes
    models = [("specialist", a.npz_specialist)] + [("alongside", f) for f in a.npz_alongside]
    pairs = []
    for role, f in models:
        g = development_twin(f, a.npz_development)
        pairs.append((role, f, g, a.dataset_development or npz_info(g)["dataset"]))
        inside = npz_runs(f)
        missing = [x["run"] for x in expected if x["state"] == "read" and not x["sham"]
                   and x["run"] not in inside]
        if missing:
            problems.append(f"{f}: runs of the pilot absent from the npz: {missing}")
        missing_s = [x["run"] for x in expected if x["sham"] and x["state"] == "read" and x["run"] not in inside]
        if missing_s:
            notes.append(f"{Path(f).name}: shams missing from the npz (they do not decide): {missing_s}")
    if problems:
        raise SystemExit("INVENTORY NOT CLEAN, no reading (D2):\n  " + "\n  ".join(problems))
    out = Path(a.out)
    already = [p.name for p in (out / f"pilot_{fault_class}_per_run.csv", out / f"pilot_{fault_class}_verdict.txt")
               if p.exists()]
    if already:
        raise SystemExit(f"{out} already contains {already}: a new reading goes into a new folder")
    print(f"checks: {sum(x['state'] == 'read' for x in expected)} runs read, "
          f"{sum(x['state'] == 'missing' for x in expected)} missing, "
          f"{sum(x['state'] == 'divergent' for x in expected)} divergent; {len(pairs)} models", flush=True)
    for x in expected:
        if x["state"] != "read":
            print(f"  {x['registry_block']} {x['type']}: {x['state']}, {x['reason']}")

    # ---- the fixed registry: from here on the reading is done
    entry = dict(when=time.strftime("%Y-%m-%dT%H:%M:%S"), out=str(out.resolve()), arguments=vars(a),
                 state="in corso", inputs=input_registry(a, expected, a.dataset, [c[3] for c in pairs], table))
    reg, i_reading = open_reading(fault_class, pilot_rows_md5(a.dataset, pilot_runs), a.reread, a.reason, entry)
    out.mkdir(parents=True, exist_ok=True)

    rows, shams, thresholds, infos = [], [], {}, {}
    for role, f, g, dd in pairs:
        r, fi, s, info = read_model(f, g, a.dataset, dd, a.rule, a.point_value, a.pilot_boots, expected, role)
        rows += r
        shams += fi
        thresholds[str(f)] = s
        infos[str(f)] = info
    f_run = out / f"pilot_{fault_class}_per_run.csv"
    f_shams = out / f"pilot_{fault_class}_shams.csv"
    f_ver = out / f"pilot_{fault_class}_verdict.txt"
    pd.DataFrame(rows).to_csv(f_run, index=False)
    pd.DataFrame(shams).to_csv(f_shams, index=False)
    text = write_verdict(f_ver, fault_class, rows, shams, thresholds, infos, notes, a, selection)
    print("\n".join(text))
    print(f"registry of the reading: {reg} (reading {i_reading})")
    close_reading(reg, i_reading, state="completed", finished=time.strftime("%Y-%m-%dT%H:%M:%S"),
                  outputs={p.name: md5(p) for p in (f_run, f_shams, f_ver)},
                  thresholds={k: {kk: vv for kk, vv in v.items() if kk != "calibration_pool"} for k, v in thresholds.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
