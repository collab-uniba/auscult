#!/usr/bin/env python3
"""The downstream check of a cell's trace, for the screening.

WHY A DOWNSTREAM CHECK, AND WHY IN A SEPARATE FILE.
Every arm already has its upstream guards: fold_thresholds.py refuses a run that fits outside its boot, run_mechanisms.py reads under a white-list watch, the Slow Drift bench builder stops on a test session. But the upstream guards are written by whoever writes the arm, and the verification of the screening found the same class of defect in four arms out of five: a Slow Drift bench that put validation boot 120 and test boot 123 into training, a P1 of C1 that fitted on the baseline of 164 (test), a gate that read the sealed boots. Here what the arm declares it read is reread AFTERWARDS, with code the arm does not import, against the split of the call and the boots recomputed by the protocol. It lives in a file of its own because it must be testable alone (`--trial`), with fake good and bad traces, without running a model.

WHITE LIST, NOT BLACK LIST. A name passes only if the protocol assigns it to a boot that the split puts in the right set. A name the protocol does not know (a pool, a sealed boot, the reserved, a typo) does not pass: sealed and reserved boots are not in the bench by default (protocol.load_boots), and their block number is checked a second time on the name, as build_campaign_bench.plan_from_split does.

THE RULES (a declared decision of the screening):
  1. the judged runs are inside the boots of judged_fold, and judged_fold is inside the validation set of the split;
  2. the fitting sessions are in the training boots, except the own reference of the judged run according to the protocol (P0: its __pre; P1 in simulation: a baseline of a training boot, which the general rule already covers; P1 on the robot: the baseline of the same boot);
  3. the calibration sessions are in the training boots and nowhere else: the threshold is set on clean stretches of training, "never on the judged boots" (decision 3). The own reference does NOT hold here: the __pre of a judged run is used only as the reference of that run, "never to calibrate anything" (CONTRACT T19). If an arm must admit it, OWN_REFERENCE_IN_CALIBRATION is changed and written down, it is not widened here;
  4. never a sealed block, a reserved block or a block of a test boot;
  5. for the cross-cutting cells (gate, floors) the runs and sessions read are only in training and validation.

A missing trace, a missing mandatory key or a violated rule give the state `failed`: the worker then writes the outcome `trace_failed` with the reason, and the scheduler must treat it as terminal.

The state and the keys of the verdict stay as they are, and the reasons and violations are prose: the worker writes the verdict into the outcome rows. The exceptions raised while reading the split are caught by `check` and written into the verdict too.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from ros2_anomaly.config import CAMPAIGN_DATASETS_DIR, CAMPAIGN_DIR, CONFIGS_DIR

CHECK_VERSION = 1
OUTCOME_REJECTED = "trace_failed"
PASSED, REJECTED = "passed", "failed"
# See rule 3 of the docstring: off, and changing it is a decision.
OWN_REFERENCE_IN_CALIBRATION = False
# The reason that goes into the row is read at a glance: the first violations and the count, all the others are in
# the list (up to this ceiling).
MAX_VIOLATIONS = 25

GENERIC_FORMAT = "outcome_json"            # classic lane, mechanisms, Step
SLOW_DRIFT_FORMAT = "slow_drift"         # trace of the bench pkl
BROKEN_FORMAT = "broken_correlation"     # trace of fold_thresholds.py
CROSS_CUTTING_FORMAT = "cross_sectional"     # gate and floors

# The keys without which the trace does not say what the cell read.
MANDATORY = {
    GENERIC_FORMAT: ("judged_runs", "adaptation_sessions",
                     "calibration_sessions"),
    SLOW_DRIFT_FORMAT: ("evaluated_runs", "training_sessions",
                        "calibration_sessions", "judged_sessions",
                        "evaluated_baselines", "split"),
    BROKEN_FORMAT: ("judged_runs", "judged_adaptation_sessions",
                    "calibration_pool_adaptation_sessions", "calibration_sessions",
                    "read_sessions"),
    CROSS_CUTTING_FORMAT: ("read_runs", "read_sessions"),
}
# The extra keys that reports C and D declare, and those of the bench and of fold_thresholds.py: they are accepted and,
# where they name sessions or runs read, checked. A key that is not here is accepted and listed in the verdict:
# refusing it would block an arm for a diagnostic field.
KNOWN = {
    GENERIC_FORMAT: ("judged_sessions", "read_sessions",
                     "map_time_boot_on_all_sessions"),
    SLOW_DRIFT_FORMAT: ("mode", "dataset", "boot_of", "counters",
                        "scale_windows", "segments", "metrics",
                        "removed_metrics", "metrics_without_reference",
                        "scale_reference_windows", "n_metrics_without_reference",
                        "removed_keys_from_row"),
    BROKEN_FORMAT: ("judged", "judgement_sessions", "calibration_pool_per_machine",
                    "calibration_pool_adapted_runs", "runs_excluded_from_calibration_pool",
                    "calibration_pool_failed_runs", "run_with_empty_stretch"),
    CROSS_CUTTING_FORMAT: ("judged_runs", "admitted_boots",
                           "filtered_view", "removed_runs_by_reason",
                           "runs_removed_for_reference"),
}


# ------------------------------------------------------------- the split

def read_split(splits_file: str | Path, dataset: str) -> dict:
    """The split of a dataset from the call's file, checked.

    The same check as build_campaign_bench.plan_from_split: three non-empty sets, without repetitions, disjoint. The split is read from the FILE and not recomputed by the protocol: for C3 the protocol gives a different one (C3 is not the union of C1 and C2 in splits.json), and the declared decision is the union.
    """
    p = Path(splits_file)
    raw = p.read_bytes()
    entry = (json.loads(raw).get("dataset") or {}).get(dataset)
    if entry is None:
        raise ValueError(f"{p}: no split for {dataset}")
    out = {"file": str(p), "sha256": hashlib.sha256(raw).hexdigest()}
    for k in ("training", "validation", "test"):
        v = list(entry.get(k) or ())
        if not v or len(set(v)) != len(v):
            raise ValueError(f"{dataset}: the {k} set of the split is "
                             f"empty or repeats a boot: {v}")
        out[k] = tuple(v)
    a, v, t = (set(out[k]) for k in ("training", "validation", "test"))
    if (a & v) or (a & t) or (v & t):
        raise ValueError(f"{dataset}: sets of the split not disjoint: "
                         f"{sorted((a & v) | (a & t) | (v & t))}")
    return out


def protocol_split(bench, div: dict):
    """The split of the file as a protocol.Split, for whoever wants it typed.

    fold_thresholds.evaluate_per_fold wants a Split object. The scheme stays 'not_nested' with inner fold -1, which is the `fold` field of the cells, and the deviation says where the lists come from: whoever reads the diagnostics must know they are not the ones the protocol would have recomputed.
    """
    from ros2_anomaly.orchestration import protocol                                              # noqa: PLC0415
    return protocol.Split(
        dataset=bench.dataset, schema="not_nested", outer="fixed_block",
        inner=-1, training=tuple(div["training"]),
        validation=tuple(div["validation"]), test=tuple(div["test"]),
        deviation=(f"screening: lists from the file {div['file']} "
                     f"(sha256 {div['sha256'][:12]}), not recomputed by the protocol"))


@dataclass
class Context:
    """What is needed to judge a name: which boot it belongs to and in which set.

    `bench`, `training`, `validation`, `set_of()` and `where()` keep their names: the worker reads them.
    """

    dataset: str
    path: Path
    split: dict
    bench: object
    boot_of_session: dict = field(default_factory=dict)
    boot_of_run: dict = field(default_factory=dict)
    by_name: dict = field(default_factory=dict)
    test_blocks: frozenset = frozenset()

    @property
    def training(self) -> set:
        return set(self.split["training"])

    @property
    def validation(self) -> set:
        return set(self.split["validation"])

    @property
    def test(self) -> set:
        return set(self.split["test"])

    def set_of(self, boot: str) -> str:
        """The set of the split a boot belongs to."""
        for k in ("training", "validation", "test"):
            if boot in self.split[k]:
                return k
        return "outside the split"

    def where(self, name, *, run: bool = False) -> tuple[str | None, str]:
        """(boot, '') if the name is admissible, (None, why) if not.

        The block number is looked at BEFORE the map and independently of it, on the name: it is the second reading of the same boundary, and a sealed block with a name the protocol happened to assign to a development boot stays out all the same.
        """
        from ros2_anomaly.orchestration import protocol                                          # noqa: PLC0415
        n = Path(str(name)).name
        numbers = set(protocol.blocks_in_name(n))
        # The sealed numbers come from the perimeter (protocol.SEALED_BLOCKS is their reading
        # by name) and a sealed block passes ONLY with the verified seal of the test (perimeter.verified_seal:
        # SEAL_LAUNCH with the sha256 of fixed_selection and of the perimeter).
        if numbers & set(protocol.SEALED_BLOCKS) and not protocol.perimeter.verified_seal():
            return None, f"sealed block {sorted(numbers & set(protocol.SEALED_BLOCKS))}"
        if numbers & set(protocol.RESERVED_BLOCKS):
            return None, f"reserved block {sorted(numbers & set(protocol.RESERVED_BLOCKS))}"
        if numbers & self.test_blocks:
            return None, f"block of a test boot {sorted(numbers & self.test_blocks)}"
        boot = (self.boot_of_run if run else self.boot_of_session).get(n)
        if boot is None:
            return None, ("name that the protocol assigns to no boot of the "
                          "bench (pool, sealed, reserved or unknown)")
        if boot in self.split["test"]:
            return None, f"test boot {boot}"
        return boot, ""


_CONTEXTS: dict[tuple, Context] = {}


def context(dataset_root: str | Path, dataset: str,
            splits_file: str | Path) -> Context:
    """Boots from the protocol on dataset_root, split from the file. Cached.

    The key carries the modification times of the manifest and of the split file: a rebuilt dataset or a rewritten split invalidates the entry. The protocol's bench already has its own cache, this one only avoids redoing the maps at every subcell.
    """
    from ros2_anomaly.orchestration import protocol                                              # noqa: PLC0415
    path = Path(dataset_root) / dataset
    fd = Path(splits_file)
    key = (str(path), str(fd), fd.stat().st_mtime_ns,
           (path / "manifest.json").stat().st_mtime_ns)
    if key in _CONTEXTS:
        return _CONTEXTS[key]
    div = read_split(fd, dataset)
    bench = protocol.load_boots(path)
    names = {a.name for a in bench.boots}
    everything = set(div["training"]) | set(div["validation"]) | set(div["test"])
    if names != everything:
        raise ValueError(
            f"{dataset}: the boots of the protocol on {path} do not match "
            f"the split of {fd}. Only in the dataset: {sorted(names - everything)}; "
            f"only in the split: {sorted(everything - names)}")
    ctx = Context(
        dataset=dataset, path=path, split=div, bench=bench,
        boot_of_session={s: a.name for a in bench.boots for s in a.sessions()},
        boot_of_run={r: a.name for a in bench.boots for r in a.run},
        by_name=bench.per_name(),
        test_blocks=frozenset(n for a in bench.boots
                              if a.name in set(div["test"]) for n in a.blocks))
    _CONTEXTS[key] = ctx
    return ctx


# ------------------------------------------------------------ normalisation

def cell_format(cell: dict) -> str:
    """Where the trace comes from, from the arm and the type of the cell."""
    fields = cell.get("fields") or {}
    kind = cell.get("cell_type") or fields.get("cell_type")
    arm = cell.get("arm") or fields.get("arm")
    if arm == "reserved":
        arm = (cell.get("model_arm") or fields.get("model_arm")
               or arm)
    if kind in ("gate", "floors") or arm == "cross_sectional":
        return CROSS_CUTTING_FORMAT
    if arm == "slow_drift":
        return SLOW_DRIFT_FORMAT
    if arm == "broken_correlation":
        return BROKEN_FORMAT
    return GENERIC_FORMAT


def _names(value) -> list[str] | None:
    """A list of names, or a dictionary of lists (read_sessions of the classic lane: {"csv": [...], "graph": [...]}),
    flattened. None if the type is another one: the caller declares it a violation, it does not guess it."""
    if value is None:
        return []
    if isinstance(value, dict):
        out = []
        for v in value.values():
            # Pool_sessions of the Slow Drift with the meter is {run: session}
            if isinstance(v, str):
                out.append(v)
                continue
            sub = _names(v)
            if sub is None:
                return None
            out.extend(sub)
        return out
    if isinstance(value, (list, tuple, set)):
        if not all(isinstance(x, str) for x in value):
            return None
        return [Path(x).name for x in value if x]
    return None


def normalise(fmt: str, t: dict) -> tuple[dict, list[str], list[str]]:
    """An arm's trace in the seven lists the check knows.

    Returns (lists, problems, extra_keys). The problems are mandatory keys that are missing or of the wrong type: for the check they are violations, because a trace that does not say what it read cannot be told from one that read the test set.
    """
    problems: list[str] = []
    for k in MANDATORY[fmt]:
        if k not in t:
            problems.append(f"the trace does not carry the mandatory key {k!r}")
    known = set(MANDATORY[fmt]) | set(KNOWN[fmt])
    extra = sorted(k for k in t if k not in known)

    def listed(k: str) -> list[str]:
        v = _names(t.get(k))
        if v is None:
            problems.append(f"the key {k!r} of the trace is not a list of names")
            return []
        return v

    N = {k: [] for k in ("judged_runs", "adaptation_sessions",
                         "calibration_sessions", "judged_sessions",
                         "read_sessions", "adapted_runs", "read_runs",
                         "admitted_boots")}
    N["map_time_on_all"] = False
    N["declared_boots"] = {}
    if fmt == GENERIC_FORMAT:
        N["judged_runs"] = listed("judged_runs")
        N["adaptation_sessions"] = listed("adaptation_sessions")
        N["calibration_sessions"] = listed("calibration_sessions")
        N["judged_sessions"] = listed("judged_sessions")
        N["read_sessions"] = listed("read_sessions")
        N["map_time_on_all"] = bool(
            t.get("map_time_boot_on_all_sessions"))
    elif fmt == SLOW_DRIFT_FORMAT:
        N["judged_runs"] = listed("evaluated_runs")
        N["adaptation_sessions"] = listed("training_sessions")
        N["calibration_sessions"] = listed("calibration_sessions")
        sg = t.get("judged_sessions")
        N["judged_sessions"] = (listed("judged_sessions") if not isinstance(sg, dict)
                                   else (_names(list(sg.values())) or []))
        N["judged_sessions"] += listed("evaluated_baselines")
        # the scale windows are per session read: if they are there, their keys are another reading of the same set
        if isinstance(t.get("scale_windows"), dict):
            N["read_sessions"] = [Path(k).name for k in t["scale_windows"]]
    elif fmt == BROKEN_FORMAT:
        N["judged_runs"] = listed("judged_runs")
        N["adaptation_sessions"] = (listed("judged_adaptation_sessions")
                                     + listed("calibration_pool_adaptation_sessions"))
        N["calibration_sessions"] = listed("calibration_sessions")
        N["judged_sessions"] = listed("judgement_sessions")
        N["read_sessions"] = listed("read_sessions")
        fitted = listed("calibration_pool_adapted_runs") + listed("run_with_empty_stretch")
        if isinstance(t.get("calibration_pool_failed_runs"), dict):
            fitted += [Path(k).name for k in t["calibration_pool_failed_runs"]]
        for entries in (t.get("calibration_pool_per_machine") or {}).values():
            for v in entries or ():
                if isinstance(v, dict) and v.get("run"):
                    fitted.append(Path(str(v["run"])).name)
                    for k in ("adaptation_session", "calibration_session"):
                        if v.get(k):
                            N["adaptation_sessions" if k == "adaptation_session"
                              else "calibration_sessions"].append(Path(str(v[k])).name)
        N["adapted_runs"] = fitted
        for run, info in (t.get("judged") or {}).items():
            if isinstance(info, dict) and info.get("boot"):
                N["declared_boots"][Path(str(run)).name] = str(info["boot"])
    else:
        N["read_runs"] = listed("read_runs")
        N["read_sessions"] = listed("read_sessions")
        N["judged_runs"] = listed("judged_runs")
        N["admitted_boots"] = [str(x) for x in (t.get("admitted_boots") or ())]
    # The extra keys that name sessions are checked as reads: a list of sessions in a trace is a list of things
    # opened.
    for k in extra:
        if k.startswith("sessions_"):
            v = _names(t.get(k))
            if v is None:
                problems.append(f"the extra key {k!r} is not a list of names")
            else:
                N["read_sessions"] += v
    return N, problems, extra


# ---------------------------------------------------------------- the check

def _dataset_read(call: dict) -> str | None:
    """The dataset the cell read: `dataset` of the call or --dataset."""
    if call.get("dataset"):
        return str(call["dataset"])
    argv = [str(x) for x in (call.get("arguments") or ())]
    for i, a in enumerate(argv):
        if a == "--dataset" and i + 1 < len(argv):
            return argv[i + 1]
    return None


def own_references(ctx: Context, protocols, judged_runs) -> set[str]:
    """The sessions the protocol assigns as reference to a judged run.

    P0: the __pre of the run. P1 on the robot: the baselines of the same boot. P1 in simulation: a baseline of a training boot, which the general rule already admits (after the rewriting of the P1 metas on the screening copy, never its own). The other protocols have no admitted own reference: P3 and P4 are out.
    """
    own: set[str] = set()
    for r in judged_runs:
        boot = ctx.boot_of_run.get(r)
        if boot is None:
            continue
        if "P0" in protocols:
            own.add(f"{r}__pre")
        if "P1" in protocols:
            a = ctx.by_name[boot]
            if not str(a.machine).startswith("simulation"):
                own |= set(a.baseline)
    return own


def _verdict(state: str, violations: list[str], **other) -> dict:
    n = len(violations)
    if state == PASSED:
        reason = ""
    else:
        reason = (f"{n} violation{'' if n == 1 else 's'} of the trace: "
                  + "; ".join(violations[:3]) + (" ..." if n > 3 else ""))
    return {"state": state, "version": CHECK_VERSION, "reason": reason,
            "n_violations": n, "violations": violations[:MAX_VIOLATIONS],
            **other}


def check(*, cell: dict, call: dict, result: dict) -> dict:
    """The verdict on the trace of ONE row. It never raises: a check that cannot be done is a rejection with its
    reason, not an exception that would take the row away.

    The keyword names stay as they are: the worker passes them.
    """
    t0 = time.time()
    fmt = cell_format(cell)
    try:
        return _check(cell, call, result, fmt, t0)
    except Exception as e:                                     # noqa: BLE001
        return _verdict(REJECTED, [f"downstream check not runnable: "
                                   f"{type(e).__name__}: {str(e)[:300]}"],
                        format=fmt, seconds=round(time.time() - t0, 3))


def _check(cell, call, result, fmt, t0) -> dict:
    fields = cell.get("fields") or {}

    def field_of(k):
        return cell.get(k) if cell.get(k) is not None else fields.get(k)

    trace = result.get("trace")
    if not isinstance(trace, dict) or not trace:
        return _verdict(REJECTED, [
            "trace missing from the result: the cell does not say what it read, "
            "and a cell that does not say it cannot be told apart from one that read the "
            "test"], format=fmt)
    missing = [k for k in ("split_file", "dataset_root") if not call.get(k)]
    if missing:
        return _verdict(REJECTED, [
            f"the call does not carry {', '.join(missing)}: without the split and "
            "the root of the datasets the downstream check is not done"], format=fmt)
    ds = str(field_of("dataset") or "")
    ctx = context(call["dataset_root"], ds, call["split_file"])
    A, V = ctx.training, ctx.validation
    violations: list[str] = []
    no = violations.append

    # the dataset the cell really read must be the one checked
    read = _dataset_read(call)
    if read and Path(read).resolve() != ctx.path.resolve():
        no(f"the cell reads {read}, the check is on the boots of "
           f"{ctx.path}: they are two different datasets")

    kind = field_of("cell_type")
    G: set[str] = set(str(x) for x in (field_of("judged_folds") or ()))
    judges = fmt != CROSS_CUTTING_FORMAT or kind == "floors"
    if judges:
        if not G:
            no("the cell does not declare judged_folds: what it judges is not known")
        for a in sorted(G - V):
            no(f"judged_folds contains {a} ({ctx.set_of(a)}): the screening "
               "judges only the validation")

    N, problems, extra = normalise(fmt, trace)
    for p in problems:
        no(p)
    protocols = {str(field_of("protocol") or "")}
    protocols |= {str(p) for p in (result.get("run_protocols") or ())}
    counts = {"judged_runs": len(N["judged_runs"]),
              "adaptation_sessions": len(set(N["adaptation_sessions"])),
              "calibration_sessions": len(set(N["calibration_sessions"])),
              "judged_sessions": len(set(N["judged_sessions"])),
              "read_sessions": len(set(N["read_sessions"])),
              "adapted_runs": len(set(N["adapted_runs"])),
              "read_runs": len(set(N["read_runs"]))}

    # rule 1: the judged runs
    judged_boots: set[str] = set()
    if judges and not N["judged_runs"]:
        no("the trace lists no judged run")
    for r in sorted(set(N["judged_runs"])):
        boot, why = ctx.where(r, run=True)
        if boot is None:
            no(f"judged run {r}: {why}")
        elif boot not in G:
            no(f"judged run {r} of {boot} ({ctx.set_of(boot)}): outside "
               "judged_folds")
        else:
            judged_boots.add(boot)
        declared = N["declared_boots"].get(r)
        if declared and boot and declared != boot:
            no(f"judged run {r}: the trace says {declared}, the protocol says {boot}")
    good = [r for r in N["judged_runs"] if ctx.boot_of_run.get(r) in G]
    own = own_references(ctx, protocols, good)

    # rule 2: fitting
    n_own = 0
    for s in sorted(set(N["adaptation_sessions"])):
        boot, why = ctx.where(s)
        if boot is None:
            no(f"adaptation on {s}: {why}")
        elif boot in A:
            continue
        elif s in own:
            n_own += 1
        else:
            no(f"adaptation on {s} of {boot} ({ctx.set_of(boot)}): it is neither "
               "training nor the own reference of a judged run "
               f"according to {sorted(p for p in protocols if p)}")
    # rule 3: calibration
    for s in sorted(set(N["calibration_sessions"])):
        boot, why = ctx.where(s)
        if boot is None:
            no(f"calibration on {s}: {why}")
        elif boot in A or (OWN_REFERENCE_IN_CALIBRATION and s in own):
            continue
        else:
            no(f"calibration on {s} of {boot} ({ctx.set_of(boot)}): the threshold is "
               "set only on training boots (amendment, "
               "decision 3)")
    # the pool runs (Broken Correlation): models fitted to calibrate
    for r in sorted(set(N["adapted_runs"])):
        boot, why = ctx.where(r, run=True)
        if boot is None:
            no(f"run of the calibration pool {r}: {why}")
        elif boot not in A:
            no(f"run of the calibration pool {r} of {boot} ({ctx.set_of(boot)}): "
               "the pool is training only")
    # rule 4 on the reads: judged and read in training or judged (the cross-cutting ones in training and validation,
    # rule 5)
    admitted = (A | V) if fmt == CROSS_CUTTING_FORMAT else (A | G)
    for key in ("judged_sessions", "read_sessions"):
        for s in sorted(set(N[key])):
            boot, why = ctx.where(s)
            if boot is None:
                no(f"{key}: {s}: {why}")
            elif boot not in admitted:
                no(f"{key}: {s} of {boot} ({ctx.set_of(boot)}): outside the "
                   "boots that the cell may read")
    for r in sorted(set(N["read_runs"])):
        boot, why = ctx.where(r, run=True)
        if boot is None:
            no(f"read run {r}: {why}")
        elif boot not in (A | V):
            no(f"read run {r} of {boot} ({ctx.set_of(boot)}): a cross-cutting "
               "cell reads only training and validation")
    for a in sorted(set(N["admitted_boots"]) - (A | V)):
        no(f"admitted boot {a} ({ctx.set_of(a)}): outside "
           "training and validation")
    if N["map_time_on_all"]:
        no("the time->boot map was built on ALL the sessions "
           "of the dataset, test and sealed included")

    # the Slow Drift bench: the split it was built with
    if fmt == SLOW_DRIFT_FORMAT:
        tdiv = trace.get("split") or {}
        for k in ("training", "validation", "test"):
            if set(tdiv.get(k) or ()) != set(ctx.split[k]):
                no(f"the bench is built with another split: set {k} "
                   f"{sorted(tdiv.get(k) or ())} against {sorted(ctx.split[k])}")
        if trace.get("dataset") and Path(str(trace["dataset"])).name != ds:
            no(f"the bench is of the dataset {trace['dataset']}, the cell of {ds}")

    counts["used_own_references"] = n_own
    other = dict(format=fmt, counts=counts,
                 judged_boots_without_run=sorted(G - judged_boots)
                 if judges else [],
                 extra_keys=extra,
                 split_sha256=ctx.split["sha256"],
                 protocols=sorted(p for p in protocols if p),
                 seconds=round(time.time() - t0, 3))
    return _verdict(REJECTED if violations else PASSED, violations, **other)


# ------------------------------------------------------------------- the self-test

def self_test(dataset_root: str, splits_file: str) -> int:
    """Fake traces, good and bad, on the real names of C1_sim and C2_robot.

    It reads only the metadata the protocol reads anyway (manifest, folds, provenance of the baselines): no session, no model. Every case declares the expected outcome, and the test fails if a single one diverges.
    """
    from ros2_anomaly.orchestration import protocol                                              # noqa: PLC0415
    cases: list[tuple[str, str, dict, dict, dict]] = []
    ctx = context(dataset_root, "C1_sim", splits_file)
    A, V, T = (sorted(ctx.split[k]) for k in ("training", "validation", "test"))
    pn = ctx.by_name
    run_val = [r for a in V for r in pn[a].run]
    run_train = [r for a in A for r in pn[a].run]
    run_test = [r for a in T for r in pn[a].run]
    base_train = [b for a in A for b in pn[a].baseline]
    base_val = [b for a in V for b in pn[a].baseline]
    base_test = [b for a in T for b in pn[a].baseline]
    pre_train = [f"{r}__pre" for r in run_train]
    call = {"split_file": splits_file, "dataset_root": dataset_root,
            "dataset": str(Path(dataset_root) / "C1_sim")}
    cell = {"dataset": "C1_sim", "protocol": "P0", "arm": "name_free",
            "cell_type": "model", "judged_folds": V}
    good = {"judged_runs": run_val,
            "adaptation_sessions": pre_train + [f"{r}__pre" for r in run_val],
            "calibration_sessions": base_train + pre_train,
            "judged_sessions": [f"{r}__test" for r in run_val] + base_val,
            "read_sessions": {"csv": pre_train[:3], "graph": []},
            "map_time_boot_on_all_sessions": False,
            "one_new_key": 3}
    cases.append(("generic good P0", PASSED, cell, call, good))
    cases.append(("missing trace", REJECTED, cell, call, {}))
    cases.append(("missing mandatory key", REJECTED, cell, call,
                  {k: v for k, v in good.items() if k != "calibration_sessions"}))
    cases.append(("judged run of the test set", REJECTED, cell, call,
                  dict(good, judged_runs=run_val + run_test[:1])))
    cases.append(("judged run of the training set", REJECTED, cell, call,
                  dict(good, judged_runs=run_val + run_train[:1])))
    cases.append(("fitting on a test __pre", REJECTED, cell, call,
                  dict(good, adaptation_sessions=good["adaptation_sessions"]
                       + [f"{run_test[0]}__pre"])))
    cases.append(("fitting on a validation baseline in P0", REJECTED, cell,
                  call, dict(good, adaptation_sessions=good["adaptation_sessions"]
                             + base_val[:1])))
    cases.append(("calibration on the __pre of a judged run", REJECTED, cell, call,
                  dict(good, calibration_sessions=good["calibration_sessions"]
                       + [f"{run_val[0]}__pre"])))
    cases.append(("calibration on a test baseline", REJECTED, cell, call,
                  dict(good, calibration_sessions=good["calibration_sessions"] + base_test[:1])))
    cases.append(("sealed session 128", REJECTED, cell, call,
                  dict(good, judged_sessions=good["judged_sessions"]
                       + ["2026-09-29_block128__baseline"])))
    cases.append(("pool_sim among the reads", REJECTED, cell, call,
                  dict(good, read_sessions={"csv": ["pool_sim"], "graph": []})))
    cases.append(("time map on all sessions", REJECTED, cell, call,
                  dict(good, map_time_boot_on_all_sessions=True)))
    cases.append(("judged_folds with a test boot", REJECTED,
                  dict(cell, judged_folds=V + T[:1]), call, good))
    cases.append(("call without split_file", REJECTED, cell,
                  {k: v for k, v in call.items() if k != "split_file"}, good))
    cases.append(("different dataset read", REJECTED, cell,
                  dict(call, dataset=str(CAMPAIGN_DATASETS_DIR / "C2_robot")), good))
    # P1 in simulation: the reference is a training baseline
    cell_p1 = dict(cell, protocol="P1")
    cases.append(("P1 sim, reference a training baseline", PASSED,
                  cell_p1, call, dict(good, adaptation_sessions=base_train)))
    cases.append(("P1 sim, reference the baseline of the same boot", REJECTED,
                  cell_p1, call, dict(good, adaptation_sessions=base_train + base_val)))
    # P1 on the robot: the baseline of the same boot is the own reference
    ctx2 = context(dataset_root, "C2_robot", splits_file)
    V2 = sorted(ctx2.split["validation"])
    A2 = sorted(ctx2.split["training"])
    rv2 = [r for a in V2 for r in ctx2.by_name[a].run]
    bv2 = [b for a in V2 for b in ctx2.by_name[a].baseline]
    ba2 = [b for a in A2 for b in ctx2.by_name[a].baseline]
    call2 = dict(call, dataset=str(Path(dataset_root) / "C2_robot"))
    cell2 = dict(cell, dataset="C2_robot", protocol="P1", judged_folds=V2)
    t2 = {"judged_runs": rv2, "adaptation_sessions": bv2,
          "calibration_sessions": ba2}
    cases.append(("P1 robot, baseline of the same boot", PASSED, cell2, call2, t2))
    cases.append(("P0 robot, baseline of the same boot", REJECTED,
                  dict(cell2, protocol="P0"), call2, t2))
    # Broken Correlation, in the shape of fold_thresholds.py
    cbc = dict(cell, arm="broken_correlation")
    tbc = {"judged_runs": run_val,
           "judged": {r: {"boot": ctx.boot_of_run[r]} for r in run_val},
           "judged_adaptation_sessions": [f"{r}__pre" for r in run_val],
           "judgement_sessions": [f"{r}__test" for r in run_val],
           "calibration_pool_per_machine": {"simulation": [
               {"run": r, "adaptation_session": f"{r}__pre",
                "calibration_session": ctx.by_name[ctx.boot_of_run[r]].baseline[0]}
               for r in run_train]},
           "calibration_pool_adapted_runs": run_train, "calibration_pool_adaptation_sessions": pre_train,
           "calibration_sessions": base_train, "read_sessions": pre_train + base_train,
           "runs_excluded_from_calibration_pool": [], "calibration_pool_failed_runs": {},
           "run_with_empty_stretch": []}
    cases.append(("Broken Correlation good", PASSED, cbc, call, tbc))
    cases.append(("Broken Correlation, pool with a validation run", REJECTED, cbc, call,
                  dict(tbc, calibration_pool_adapted_runs=run_train + run_val[:1])))
    cases.append(("Broken Correlation, wrong declared boot", REJECTED,
                  cbc, call, dict(tbc, judged={run_val[0]: {"boot": A[0]}})))
    # Slow Drift, in the shape of the bench
    csd = dict(cell, arm="slow_drift", cell_type="judgement", protocol="-")
    tsd = {"split": {k: list(ctx.split[k]) for k in
                         ("training", "validation", "test")},
           "dataset": str(CAMPAIGN_DATASETS_DIR / "C1_sim"),
           "training_sessions": pre_train, "calibration_sessions": base_train,
           "evaluated_runs": run_val, "evaluated_baselines": base_val,
           "judged_sessions": {**{r: f"{r}__test" for r in run_val},
                                  **{b: b for b in base_val}}}
    cases.append(("Slow Drift good", PASSED, csd, call, tsd))
    other_split = {k: list(ctx.split[k]) for k in ("training", "validation", "test")}
    other_split["training"] = other_split["training"] + other_split["test"][:1]
    cases.append(("Slow Drift with another split", REJECTED, csd, call,
                  dict(tsd, split=other_split)))
    cases.append(("Slow Drift with a judged test baseline", REJECTED, csd, call,
                  dict(tsd, evaluated_baselines=base_val + base_test[:1])))
    # cross-cutting
    cc = {"dataset": "C1_sim", "protocol": "P0", "arm": "cross_sectional",
          "cell_type": "gate", "fold": "all"}
    tc = {"read_runs": run_train + run_val,
          "read_sessions": pre_train + [f"{r}__test" for r in run_train + run_val],
          "admitted_boots": A + V}
    cases.append(("gate on training and validation", PASSED, cc, call, tc))
    cases.append(("gate reading a test run", REJECTED, cc, call,
                  dict(tc, read_runs=tc["read_runs"] + run_test[:1])))
    cases.append(("floors with an admitted test boot", REJECTED,
                  dict(cc, cell_type="floors", judged_folds=V), call,
                  dict(tc, judged_runs=run_val, admitted_boots=A + V + T[:1])))
    wrong = 0
    for name, expected, c, ch, t in cases:
        v = check(cell=c, call=ch, result={"trace": t} if t else {})
        ok = v["state"] == expected
        wrong += not ok
        print(f"{'ok ' if ok else 'NO '} {name:58s} expected {expected:8s} "
              f"got {v['state']:8s} {v['reason'][:150]}")
    print(f"\n{len(cases) - wrong} cases out of {len(cases)} as expected; "
          f"sealed blocks {protocol.SEALED_BLOCKS}, reserved "
          f"{protocol.RESERVED_BLOCKS}")
    return 1 if wrong else 0


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true",
                    help="fake good and bad traces on the real names")
    ap.add_argument("--dataset-root",
                    default=str(CAMPAIGN_DIR / "datasets_screening_20261021"))
    ap.add_argument("--splits", default=str(CONFIGS_DIR / "splits" / "screening_20261021.json"))
    a = ap.parse_args()
    if not a.self_test:
        ap.error("the only command-line use is --self-test")
    sys.exit(self_test(a.dataset_root, a.splits))


if __name__ == "__main__":
    main()
