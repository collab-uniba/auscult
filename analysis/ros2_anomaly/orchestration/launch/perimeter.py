#!/usr/bin/env python3
"""The boot perimeter of the launch: the ONLY reader of boot_perimeter.json.

The key is ALWAYS the pair (machine, block), with machine = the name of the environment in the archive, that is the
`machine` field of the manifests (simulation, tiago, tiago_pro). Never the number alone: blocks 15-28 exist both in
simulation and on the TIAGo Pro.

Roles: development, sealed, division_test (test of the split), reserved, pilot, outside_launch (out of the
launch), never_in_paper (never in the paper: 130 and 131). A sealed stratum waiting for its extraction is
{"state": "to_extract", "candidates": [...]}: while there is one, the reads for the launch refuse, except with the
explicit flag of the dry runs.

ANCHORING. The perimeter in use must have the sha256 written in the launch registry, in every process that reads it
(children included, because they reread the file). BOOT_PERIMETER and LAUNCH_REGISTRY move the files only
together with PERIMETER_TEST_MODE=1 (tests); otherwise they are an error.

SEAL. fixed_selection.json has its sha256 in the registry (fixed_selection_sha256, written once with
`registry --fix-selection`, never rewritten). SEAL.json carries the sha256 of the selection and of the
perimeter, which are compared with the REGISTRY (not with the files that the seal names). Every opening writes a
line in the openings file of the wave; a second opening is refused.

DATASETS. classify_dataset: «launch» (in the registry, valid, or equal to a launch dataset rebuilt from the deposit),
«historical» (no block of the TIAGo Pro and no block that exists only in the launch), «refused» (everything else). No
guard on the name.

REBUILT FROM THE DEPOSIT. The registry pins the md5 of the manifest and of folds.json of the datasets of the launch,
which carry the places and times of their build and the names of the launch. A dataset that someone rebuilds from the
development blocks of the published deposit (REPRODUCE.md) has other md5s and the same content: it is accepted as the
launch dataset of its name when dataset_fingerprint() of its folder (every file by relative path and sha256, the
manifest without the places and times of the build) equals the fingerprint written for that name in
configs/launch/deposit_datasets.json, wherever the folder is.

Further rules:
  ROOT. The registry lists the active root of the launch datasets («launch_root»: active and superseded);
    `registry --create/--redo --root FOLDER` records the five datasets of any folder. The entries of a previous
    root stay in the registry as superseded, with the key «<root>/<name>»; the bare names (simulation, ...) always
    belong to the active root. LAUNCH_ROOT is the active root at import time (the default launch datasets folder
    if the registry names none); the functions use launch_root().
  ASSIGNMENT. The fold assignment carries perimeter_sha256 (= sha256() of the perimeter in use, the bytes of the
    file); `fold --out FILE` writes the input and makes the assignment; `registry --fix-assignment FILE` writes
    assignment_sha256 ONCE (= content_sha256 of the assignment) into the registry; check_assignment() is the
    comparison that bench and meter make (an error if either does not match).
  DECLARED. A development block declared before being recorded (230 of the TIAGo, long clean recording) has
    «state»: «declared_not_recorded» and a null boot: role «development», out of the fold assignment until the
    builder finds it in a dataset; a recorded dataset that contains it stops the registry.
  FINGERPRINT. code_fingerprint() is the reference fingerprint of the code (recursive sha256, *.prima_* copies
    excluded); code_fingerprint_mlflow() exposes it in the form of the MLflow fields, once per process.

  ... state
  ... p1 [--dataset FOLDER ...]
  ... seeds                    (development runs with the seed and the type of a sealed one)
  ... fingerprint [--write]
  ... dataset FOLDER [FOLDER ...]  (launch dataset? the registry, or the fingerprint of the rebuild from the deposit)
  ... registry --create | --redo BACKUP_SUFFIX [--root FOLDER] [--superseded ...]
  ... registry --fix-selection fixed_selection.json
  ... registry --fix-assignment launch_fold_registry.json
  ... fold --out launch_fold_registry.json [--input FILE]
  ... sealed-json --write
  ... verify-seal SEAL.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from ros2_anomaly.config import (BOOT_PERIMETER_FILE, CAMPAIGN_DATASETS_DIR, CAMPAIGN_DIR, CONFIGS_DIR,
                                 LAUNCH_REGISTRY_FILE, REPO_ROOT, RUNS_DIR)
from ros2_anomaly.data import name_order

CAMPAIGN = CAMPAIGN_DIR
PERIMETER_FILE = BOOT_PERIMETER_FILE
REGISTRY_FILE = LAUNCH_REGISTRY_FILE
SEALED_JSON_FILE = RUNS_DIR / "sealed.json"
LAUNCH_ROOT_20261102 = CAMPAIGN / "datasets_launch_20261102"   # the first root: the default when the registry is silent
LAUNCH_DATASETS = ("simulation", "tiago", "tiago_pro", "two_robots", "all_three")
# the campaign datasets from which sealed.json (derived) takes the historical configurations; their blocks are the
# only ones that a dataset outside the registry may contain
HISTORICAL_DATASETS = {"C1_sim": CAMPAIGN_DATASETS_DIR / "C1_sim",
                       "C2_robot": CAMPAIGN_DATASETS_DIR / "C2_robot",
                       "C3_sim_robot": CAMPAIGN_DATASETS_DIR / "C3_sim_robot"}
OPENINGS = "TEST_OPENINGS.txt"

SCHEMA = "boot_perimeter/2"
REGISTRY_SCHEMA = "launch_registry/1"
MACHINES = ("simulation", "tiago", "tiago_pro")
# The order of the launch code, which sorted machines, datasets, configurations, rules, schemes and calibration
# sources by the names it wrote for them: where an order decides rows, sums or ties, the code sorts by the ranks of
# those names and not by the public names, which sort otherwise. A name the launch did not have sorts after the names
# it had, by its own name. MACHINE_ORDER is the order of the evaluation core (evaluation.area.MACHINES).
MACHINE_ORDER = ("tiago", "tiago_pro", "simulation")
DATASET_SORT_ORDER = ("tiago", "two_robots", "tiago_pro", "simulation", "all_three")
SCHEME_ORDER = ("outer", "inner")                                  # the judgement schemes of the meter
CALIBRATION_SOURCE_ORDER = ("target", "target_fcal", "source")  # where the transfer takes its threshold from
# the hyperparameters of each model in the order of the launch code (one public name can stand for names that
# sorted in different places, so the order is per model)
HYPERPARAMETER_ORDER_FILE = CONFIGS_DIR / "launch" / "hyperparameter_order.tsv"


def _rank(order, name) -> tuple:
    name = str(name)
    return (0, order.index(name)) if name in order else (1, name)


def _listed(list_name: str, name) -> tuple:
    ranks = name_order.ranks(list_name)
    name = str(name)
    return (0, ranks[name]) if name in ranks else (1, name)


def machine_key(name) -> tuple:
    """Sort key of a machine, or of a set of machines joined by +, in the order of the launch code."""
    return tuple(_rank(MACHINE_ORDER, m) for m in str(name).split("+"))


def dataset_key(name) -> tuple:
    """Sort key of a launch dataset in the order of the launch code."""
    return _rank(DATASET_SORT_ORDER, name)


def scheme_key(name) -> tuple:
    """Sort key of a judgement scheme of the meter (outer, inner) in the order of the launch code."""
    return _rank(SCHEME_ORDER, name)


def calibration_source_key(name) -> tuple:
    """Sort key of the place a transfer arm takes its threshold from, in the order of the launch code."""
    return _rank(CALIBRATION_SOURCE_ORDER, name)


@lru_cache(maxsize=None)
def hyperparameter_ranks() -> dict:
    """{model: {hyperparameter: rank}} from HYPERPARAMETER_ORDER_FILE; a hyperparameter listed twice for one model, or
    ranks with a gap, stop."""
    out: dict = {}
    for line in HYPERPARAMETER_ORDER_FILE.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or line == "model\trank\tname":
            continue
        model, rank, name = line.split("\t")
        ranks = out.setdefault(model, {})
        if name in ranks:
            raise ValueError(f"{HYPERPARAMETER_ORDER_FILE.name}: {model} lists {name!r} twice")
        ranks[name] = int(rank)
    for model, ranks in out.items():
        if sorted(ranks.values()) != list(range(len(ranks))):
            raise ValueError(f"{HYPERPARAMETER_ORDER_FILE.name}: the ranks of {model} are not 0 .. {len(ranks) - 1}")
    return out


def hyperparameter_key(model):
    """A key for sorted() over the hyperparameter names of one model (its catalogue id, or the bare name that the
    executors receive), in the order of the launch code. A placeholder of the plan (a name that starts with an
    underscore, such as __meter) sorts where the launch sorted it: after the listed names that start with a capital
    letter or a digit and before the others (the first character of every listed name is on the same side of the
    underscore in the names of the launch), placeholders among themselves by name. Any other name the model did not
    list sorts after the listed ones, by its own name."""
    table = hyperparameter_ranks()
    ranks = table.get(str(model))
    if ranks is None:
        from ros2_anomaly.orchestration.scheduler import CATALOGUE_PREFIXES
        found = [table[p + str(model)] for p in CATALOGUE_PREFIXES if p + str(model) in table]
        ranks = found[0] if len(found) == 1 else {}
    before_underscore = sum(1 for n in ranks if n[:1] < "_")

    def key(name) -> tuple:
        name = str(name)
        if name in ranks:
            return (2 * ranks[name] + 1, "")
        if name.startswith("_"):
            return (2 * before_underscore, name)
        return (2 * len(ranks) + 2, name)
    return key


def hyperparameter_items(model, hyper: dict) -> list:
    """The items of a dictionary of hyperparameters of one model, in the order of the launch code."""
    key = hyperparameter_key(model)
    return sorted(hyper.items(), key=lambda item: key(item[0]))


def configuration_key(name) -> tuple:
    """Sort key of a configuration (or of a model name) in the order of the launch code."""
    return _listed("configurations", name)


def rule_key(name) -> tuple:
    """Sort key of a persistence rule in the order of the launch code."""
    return _listed("rules", name)


def configuration_rule_key(key) -> tuple:
    """Sort key of a key configuration|rule of the selection. The launch sorted these keys as strings, so a
    configuration whose name is the start of another one comes after it: the ranks of order_configurations_joined
    keep that order. A key of a configuration or a rule the launch did not have sorts after them, by the key."""
    configuration, _, rule = str(key).partition("|")
    ranks = name_order.ranks("configurations_joined")
    if configuration in ranks and rule in name_order.ranks("rules"):
        return (0, ranks[configuration], rule_key(rule)[1])
    return (1, str(key))


def score_file_key(name) -> tuple:
    """Sort key of the score files of one model, <model>__<dataset>[__<rest>], in the order of the launch code: the
    dataset, then the rest of the name."""
    model, sep, rest = str(name).partition("__")
    if not sep:
        return ((1, str(name)),)
    dataset, _, rest = rest.partition("__")
    return (configuration_key(model), dataset_key(dataset.removesuffix(".npz")), rest)


def launch_order_groups(groups, keys) -> list:
    """The (key, frame) pairs of a pandas groupby, in the order of the launch code: `keys` gives one sort key per
    grouping column (None for a column whose values sort the same in both namings)."""
    def key(item):
        k = item[0] if isinstance(item[0], tuple) else (item[0],)
        return tuple(f(v) if f is not None else v for f, v in zip(keys, k))
    return sorted(groups, key=key)


PRO = "tiago_pro"
ROLES = ("development", "sealed", "division_test", "reserved", "pilot", "outside_launch", "never_in_paper")
FORBIDDEN = ROLES[1:]
EXCLUDED = ("outside_launch", "never_in_paper")          # for fold_assignment they are its list of the excluded
STRATA = ("step", "broken_correlation", "slow_drift", "long_clean")
TO_EXTRACT = "to_extract"
DECLARED = "declared_not_recorded"     # development entry declared before being recorded (null boot)
UNKNOWN = "unknown"
ALL = "outside_launch_all_machines"
# precedence when the machine is unknown (read by number): the most closed role wins
PRECEDENCE = ("sealed", TO_EXTRACT, "division_test", "reserved", "pilot", "never_in_paper",
              "outside_launch", "development")

ENV_PERIMETER = "BOOT_PERIMETER"
ENV_REGISTRY = "LAUNCH_REGISTRY"            # the same variable that mlflow_tracking reads for the registry
ENV_TEST_MODE = "PERIMETER_TEST_MODE"
ENV_SEAL = "SEAL_LAUNCH"
ENV_ALLOW = "PERIMETER_ALLOW_TO_EXTRACT"


class PerimeterIncomplete(SystemExit):
    """A sealed stratum is still to be extracted and the read does not carry the explicit flag."""


class PerimeterNotAnchored(SystemExit):
    """The perimeter in use does not have the sha256 of the launch registry."""


# ---------------------------------------------------------------- files and fingerprints
def in_test_mode() -> bool:
    return os.environ.get(ENV_TEST_MODE, "") == "1"


def _file_from_env(var: str, default: Path) -> Path:
    v = os.environ.get(var, "")
    if v and Path(v).resolve() != default.resolve() and not in_test_mode():
        raise SystemExit(f"{var}={v}: moving the file is allowed only with {ENV_TEST_MODE}=1 (tests)")
    return Path(v) if v else default


def perimeter_file() -> Path:
    return _file_from_env(ENV_PERIMETER, PERIMETER_FILE)


def registry_file() -> Path:
    return _file_from_env(ENV_REGISTRY, REGISTRY_FILE)


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def md5_file(p) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def sha256(path=None) -> str:
    """sha256 of the bytes of the perimeter file: the fingerprint that goes into the registry, the plan and the seal."""
    return sha256_file(path or perimeter_file())


def _file_key(p: Path):
    try:
        st = p.stat()
        return (str(p.resolve()), st.st_mtime_ns, st.st_size)
    except FileNotFoundError:
        return (str(p), None, None)


_CACHE: dict = {}


def read(path=None, *, anchored: bool = True) -> dict:
    """The perimeter, validated, and (anchored=True) with the sha256 equal to the one of the launch registry.
    anchored=False only for whoever builds the perimeter or the registry (the builder, registry --redo)."""
    p = Path(path or perimeter_file())
    if not p.is_file():
        raise SystemExit(f"perimeter missing: {p}")
    r = registry_file()
    k = (_file_key(p), _file_key(r) if anchored else None)
    if k not in _CACHE:
        doc = json.loads(p.read_text())
        _validate(doc)
        if anchored:
            _check_anchoring(p)
        _CACHE.clear()
        _CACHE[k] = doc
    return _CACHE[k]


def _check_anchoring(p: Path) -> None:
    reg = read_registry()
    if reg is None:
        if in_test_mode():
            return
        raise PerimeterNotAnchored(f"launch registry missing ({registry_file()}): the perimeter is not anchored")
    expected = (reg.get("perimeter") or {}).get("sha256")
    if expected != sha256(p):
        raise PerimeterNotAnchored(f"perimeter {p} with sha256 {sha256(p)} different from the one of the launch "
                                   f"registry {expected}: rebuild the registry (perimeter.py registry --redo) or "
                                   "put the file back")


def _int(b) -> int:
    if isinstance(b, bool) or not isinstance(b, (int, str)) or not str(b).isdigit():
        raise SystemExit(f"perimeter: block {b!r} is not an integer")
    return int(b)


def _sealed_groups(md: dict) -> list:
    g = md.get("sealed") or []
    if not isinstance(g, list):
        raise SystemExit("perimeter: «sealed» must be a list of groups")
    return g


def _entries_of(md: dict, role: str) -> list:
    """Entries {"block", "boot", ...} of a role for one machine; for the sealed ones only the fixed groups."""
    if role == "sealed":
        out = []
        for g in _sealed_groups(md):
            if g.get("state") == TO_EXTRACT:
                continue
            out += [dict(v, group=g.get("group", "")) for v in g.get("blocks") or []]
        return out
    return list(md.get(role) or [])


def _numbers_all(doc) -> set:
    return {_int(x["block"] if isinstance(x, dict) else x) for x in doc.get(ALL) or []}


def _validate(doc: dict) -> None:
    if doc.get("schema") != SCHEMA:
        raise SystemExit(f"perimeter: schema {doc.get('schema')!r}, expected {SCHEMA!r}")
    mac = doc.get("machines")
    if not isinstance(mac, dict) or not mac:
        raise SystemExit("perimeter: «macchine» is missing")
    errors = []
    unknown = sorted(set(mac) - set(MACHINES))
    if unknown:
        errors.append(f"machines not in the archive: {unknown} (allowed {MACHINES})")
    development_blocks = set()
    for m, md in mac.items():
        extraneous = sorted(set(md) - set(ROLES) - {"dataset_of_origin"})
        if extraneous:
            errors.append(f"{m}: unknown keys {extraneous}")
        seen = {}
        for r in ROLES:
            for v in _entries_of(md, r):
                b = _int(v["block"])
                if b in seen:
                    errors.append(f"{m}/{b} in two roles: {seen[b]} and {r}")
                seen[b] = r
                if r == "development":
                    development_blocks.add(b)
                    if v.get("stratum") not in STRATA:
                        errors.append(f"{m}/{b}: stratum {v.get('stratum')!r} not in {STRATA}")
                    if v.get("state") == DECLARED:
                        if v.get("boot"):
                            errors.append(f"{m}/{b}: «{DECLARED}» but with the boot {v['boot']!r}")
                    elif v.get("state") is not None:
                        errors.append(f"{m}/{b}: unknown development state {v.get('state')!r}")
                    elif not v.get("boot"):
                        errors.append(f"{m}/{b}: development entry without a boot and not «{DECLARED}»")
        for g in _sealed_groups(md):
            if g.get("state") == TO_EXTRACT:
                if not g.get("candidates"):
                    errors.append(f"{m}: group {g.get('group')} to extract without candidates")
                for b in g.get("candidates") or []:
                    if _int(b) in seen:
                        errors.append(f"{m}/{b}: candidate to extract but also among «{seen[_int(b)]}»")
            elif not g.get("blocks"):
                errors.append(f"{m}: sealed group {g.get('group')} without blocks and not to extract")
    for b in sorted(_numbers_all(doc) & development_blocks):
        errors.append(f"block {b} in {ALL} but development on a machine")
    for run, v in (doc.get("removed_runs") or {}).items():
        if v.get("machine") not in MACHINES:
            errors.append(f"removed run {run}: machine {v.get('machine')!r}")
    if errors:
        raise SystemExit("perimeter not valid:\n  " + "\n  ".join(errors))


# ---------------------------------------------------------------- strata to extract and the flag
def strata_to_extract(doc=None) -> list:
    """[(machine, group, candidates)] of the sealed strata not yet extracted."""
    doc = doc or read()
    return [(m, g.get("group", ""), sorted(_int(b) for b in g.get("candidates") or []))
            for m, md in sorted(doc["machines"].items(), key=lambda kv: machine_key(kv[0])) for g in _sealed_groups(md)
            if g.get("state") == TO_EXTRACT]


def allowed_from_env() -> bool:
    return os.environ.get(ENV_ALLOW, "") == "1"


def require_complete(allow_to_extract: bool = False, why: str = "", doc=None) -> None:
    """Refuses while a sealed stratum is to be extracted, except with the explicit flag (build, dry plans)."""
    still_open = strata_to_extract(doc)
    if still_open and not (allow_to_extract or allowed_from_env()):
        listing = "; ".join(f"{m} {g}: candidates {c}" for m, g, c in still_open)
        raise PerimeterIncomplete(
            f"perimeter incomplete{' (' + why + ')' if why else ''}: sealed strata still to extract "
            f"({listing}). To build or for a dry run: allow_to_extract=True or {ENV_ALLOW}=1")


# ---------------------------------------------------------------- roles
def table(doc=None) -> dict:
    """{(machine, block): role}; the candidates of the strata to extract count as «to_extract»."""
    doc = doc or read()
    t = {}
    for m, md in doc["machines"].items():
        for r in ROLES:
            for v in _entries_of(md, r):
                t[(m, _int(v["block"]))] = r
        for g in _sealed_groups(md):
            if g.get("state") == TO_EXTRACT:
                for b in g.get("candidates") or []:
                    t[(m, _int(b))] = TO_EXTRACT
    return t


def role(machine, block, doc=None) -> str:
    """The role of the pair (machine, block). Unknown machine (None or outside the perimeter): the most closed role
    among the machines that list that number wins, then the numbers forbidden on all machines.
    A pair not listed is «ignoto»: for a launch dataset it is an error of the caller, never development."""
    doc = doc or read()
    t = table(doc)
    b = int(block)
    if machine in doc["machines"]:
        r = t.get((machine, b))
        if r is not None:
            return r
    else:
        found = {r for (m, n), r in t.items() if n == b}
        for r in PRECEDENCE:
            if r in found:
                return r
    if b in _numbers_all(doc):
        return "outside_launch"
    return UNKNOWN


def blocks(role_name: str, machine=None, *, allow_to_extract: bool = False, doc=None) -> set:
    """{(machine, block)} of a role. For «sealed» with strata to extract: refused without the flag, with the flag
    the candidates are included (prudent). «outside_launch» includes the numbers forbidden on all machines, with
    machine None."""
    doc = doc or read()
    if role_name not in ROLES:
        raise ValueError(f"role {role_name!r} not in {ROLES}")
    if role_name in ("sealed", "development"):
        require_complete(allow_to_extract, f"read of «{role_name}»", doc)
    out = {k for k, r in table(doc).items() if r == role_name or (role_name == "sealed" and r == TO_EXTRACT)}
    if role_name == "outside_launch" and machine is None:
        out |= {(None, b) for b in _numbers_all(doc)}
    return {k for k in out if machine is None or k[0] == machine}


def numbers(roles, *, allow_to_extract: bool = False, doc=None) -> frozenset:
    """Union of the block numbers of the given roles, over all machines: ONLY for the readers by name that do not
    have the machine (trace_check, attribution, plan). Whoever has the machine uses role()."""
    roles = (roles,) if isinstance(roles, str) else tuple(roles)
    return frozenset(b for r in roles for _, b in blocks(r, allow_to_extract=allow_to_extract, doc=doc))


def sealed(machine=None, *, allow_to_extract=False, doc=None) -> set:
    return blocks("sealed", machine, allow_to_extract=allow_to_extract, doc=doc)


def split_test(machine=None, doc=None) -> set:
    return blocks("division_test", machine, doc=doc)


def reserved(machine=None, doc=None) -> set:
    return blocks("reserved", machine, doc=doc)


def pilot(machine=None, doc=None) -> set:
    return blocks("pilot", machine, doc=doc)


def out_of_launch(machine=None, doc=None) -> set:
    return blocks("outside_launch", machine, doc=doc) | blocks("never_in_paper", machine, doc=doc)


def development(machine=None, *, allow_to_extract=False, doc=None) -> list:
    """Development entries [{"machine", "block", "boot", "stratum"}], sorted."""
    doc = doc or read()
    require_complete(allow_to_extract, "read of the development", doc)
    return [dict(v, machine=m, block=_int(v["block"])) for m, md in sorted(doc["machines"].items(), key=lambda kv: machine_key(kv[0]))
            if machine in (None, m) for v in sorted(md.get("development") or [], key=lambda x: _int(x["block"]))]


def forbidden_to_development(machine=None, *, allow_to_extract=False, doc=None) -> set:
    return set().union(*(blocks(r, machine, allow_to_extract=allow_to_extract, doc=doc) for r in FORBIDDEN))


def removed_runs(doc=None) -> dict:
    """{run_id: {"machine", "reason", "source"}}: runs removed from the launch (not by a boot role)."""
    return dict((doc or read()).get("removed_runs") or {})


def boot_of(machine, block, doc=None):
    doc = doc or read()
    md = doc["machines"].get(machine) or {}
    for r in ROLES:
        for v in _entries_of(md, r):
            if _int(v["block"]) == int(block):
                return v.get("boot")
    return None


def blocks_of_name(name: str) -> tuple:
    """Block numbers written in a session or run name (`block` followed by digits, never a substring)."""
    return tuple(int(n) for n in re.findall(r"block(\d+)", str(name)))


def declared_not_recorded(doc=None) -> list:
    """[{"machine", "block", "stratum"}] of the development entries declared before being recorded."""
    doc = doc or read()
    return [{"machine": m, "block": _int(v["block"]), "stratum": v["stratum"]}
            for m, md in sorted(doc["machines"].items(), key=lambda kv: machine_key(kv[0]))
            for v in sorted(md.get("development") or [], key=lambda x: _int(x["block"])) if v.get("state") == DECLARED]


# ---------------------------------------------------------------- conversion for fold_assignment
def for_fold_assignment(*, allow_to_extract: bool = False, doc=None) -> dict:
    """The perimeter in the format of fold_assignment.read_perimeter (which is not touched): outside_launch and
    never_in_paper go into its list of the excluded. Without the flag, with a stratum to extract, it refuses."""
    doc = doc or read()
    require_complete(allow_to_extract, "conversion for fold_assignment", doc)

    def entry(v):
        d = {"block": _int(v["block"])}
        if v.get("boot"):
            d["boot"] = str(v["boot"])
        return d

    out = {"machines": {}, "pool": dict(doc.get("pool") or {}),
           "mai": [{"block": b} for b in sorted(_numbers_all(doc))],
           # The development blocks declared and not yet recorded have no boot, so they do not enter
           # the folds; they are listed here (fold_assignment ignores the key) and reported
           "pending": declared_not_recorded(doc)}
    for m, md in sorted(doc["machines"].items(), key=lambda kv: machine_key(kv[0])):
        e = {"development": [{"block": _int(v["block"]), "boot": str(v["boot"]), "stratum": v["stratum"]}
                          for v in sorted(md.get("development") or [], key=lambda x: _int(x["block"]))
                          if v.get("state") != DECLARED]}
        for r in ("sealed", "division_test", "reserved", "pilot"):
            e[r] = [entry(v) for v in _entries_of(md, r)]
        e["mai"] = [entry(v) for r in EXCLUDED for v in _entries_of(md, r)]
        for g in _sealed_groups(md):
            if g.get("state") == TO_EXTRACT:
                e["sealed"] += [{"block": _int(b)} for b in g.get("candidates") or []]
        out["machines"][m] = e
    return out


# ---------------------------------------------------------------- launch registry and datasets
def read_registry(path=None):
    p = Path(path or registry_file())
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def location(s) -> Path:
    """A location written in the public launch configuration: «campaign:<relative>» is under the configured campaign
    folder (campaign_dir), «repo:<relative>» is under the checkout of the repository, anything else is a path given
    by whoever runs the code."""
    s = str(s)
    if s.startswith("campaign:"):
        return CAMPAIGN_DIR / s[len("campaign:"):]
    if s.startswith("repo:"):
        return REPO_ROOT / s[len("repo:"):]
    return Path(s)


def as_location(path) -> str:
    """The form of a path that the launch configuration writes: relative to the repository or to the campaign folder
    when it is under one of them, otherwise the path itself."""
    p = Path(path)
    for prefix, base in (("repo:", REPO_ROOT), ("campaign:", CAMPAIGN_DIR)):
        try:
            return prefix + str(p.resolve().relative_to(Path(base).resolve()))
        except (ValueError, OSError):
            continue
    return str(p)


def launch_root(registry=None) -> Path:
    """The ACTIVE root of the launch datasets: «launch_root.active» of the registry, otherwise the default launch
    datasets folder. registry: the document, or None to read the one in use."""
    reg = read_registry() if registry is None else registry
    r = ((reg or {}).get("launch_root") or {}).get("active")
    return location(r) if r else LAUNCH_ROOT_20261102


def launch_roots(registry=None) -> list:
    """All the known launch roots (the active one, the superseded ones, the first one): a folder under one of them
    that is not in the registry is refused."""
    reg = read_registry() if registry is None else registry
    rl = (reg or {}).get("launch_root") or {}
    out = []
    for r in [launch_root(reg)] + [location(x) for x in rl.get("superseded") or []] + [LAUNCH_ROOT_20261102]:
        if r not in out:
            out.append(r)
    return out


def _root_at_import() -> Path:
    """LAUNCH_ROOT for the readers of the constant (perimeter_names, plan): the active root at import time. An
    unreadable registry does not stop the import here (whoever really reads it will stop): the first root is used."""
    try:
        return launch_root()
    except (SystemExit, OSError, ValueError):
        return LAUNCH_ROOT_20261102


_MAN: dict = {}


def _manifest(folder: Path) -> dict:
    f = Path(folder) / "manifest.json"
    k = _file_key(f)
    if k not in _MAN:
        _MAN[k] = json.loads(f.read_text())
    return _MAN[k]


def pilot_seeds(doc=None) -> frozenset:
    return frozenset(int(x) for x in ((doc or read()).get("pilot_seeds") or {}).get("seeds") or [])


def manifest_roles(man: dict, doc=None) -> dict:
    """{(machine, block): role} of the pairs of the manifest. A pair not listed whose block has a block_master_seed
    of the pilot (position_plan.tsv reached from the origin of the sessions) is «pilota»: so the blocks of the
    pilot are recognised by seed even before they have a number in the perimeter."""
    doc = doc or read()
    out, origins = {}, {}
    for k, s in (man.get("sessions") or {}).items():
        nb = blocks_of_name(k)
        if nb and s.get("origin"):
            origins.setdefault((s.get("machine"), nb[0]), Path(s["origin"]).parent)
    seeds = pilot_seeds(doc)
    for (m, b) in manifest_pairs(man):
        r = role(m, b, doc)
        if r == UNKNOWN and (m, b) in origins:
            seed = _position_plan(origins[(m, b)])[0]
            if seed is not None and int(seed) in seeds:
                r = "pilot"
        out[(m, b)] = r
    return out


def manifest_pairs(man: dict) -> set:
    """{(machine, block)} of all the runs (discarded ones too, with the machine of the run if there is one) and of
    all the sessions."""
    out = set()
    for k, r in (man.get("runs") or {}).items():
        for b in blocks_of_name(k):
            out.add((r.get("machine"), b))
    for k, s in (man.get("sessions") or {}).items():
        for b in blocks_of_name(k):
            out.add((s.get("machine"), b))
    return out


_HISTORICAL: dict = {}


def historical_pairs() -> set:
    """The (machine, block) pairs of the campaign datasets C1-C3: the only ones allowed outside the registry."""
    if "c" not in _HISTORICAL:
        s = set()
        for c in HISTORICAL_DATASETS.values():
            s |= manifest_pairs(_manifest(c))
        _HISTORICAL["c"] = s
    return _HISTORICAL["c"]


def launch_pairs(doc=None) -> set:
    """The pairs of the perimeter that are not in the campaign datasets (TIAGo Pro, saturations, pilot, ...)."""
    return set(table(doc)) - historical_pairs()


DEPOSIT_DATASETS_FILE = CONFIGS_DIR / "launch" / "deposit_datasets.json"
# The keys of a dataset manifest that say where, when and by which copy of the code a dataset was built, not what it
# holds: left out of dataset_fingerprint. (path of the key: "" for the top level, "sessions/*" for every session.)
MANIFEST_BUILD_KEYS = {"": ("generated", "source"), "machines/*": ("blocks_folder",), "sessions/*": ("origin",),
                       "launch": ("builder", "wrapper", "builder_md5", "wrapper_md5", "command_line")}


def _manifest_without_build(man: dict) -> dict:
    """The manifest of a dataset without the keys of MANIFEST_BUILD_KEYS."""
    m = {k: v for k, v in man.items() if k not in MANIFEST_BUILD_KEYS[""]}
    if isinstance(m.get("machines"), list):
        m["machines"] = [{k: v for k, v in x.items() if k not in MANIFEST_BUILD_KEYS["machines/*"]}
                         if isinstance(x, dict) else x for x in m["machines"]]
    if isinstance(m.get("sessions"), dict):
        m["sessions"] = {s: ({k: v for k, v in x.items() if k not in MANIFEST_BUILD_KEYS["sessions/*"]}
                             if isinstance(x, dict) else x) for s, x in m["sessions"].items()}
    if isinstance(m.get("launch"), dict):
        m["launch"] = {k: v for k, v in m["launch"].items() if k not in MANIFEST_BUILD_KEYS["launch"]}
    return m


def dataset_fingerprint(folder) -> tuple[str, int]:
    """(fingerprint, number of files) of the content of a dataset folder: the sha256 of the lines «<sha256> <relative
    path>» of every file of the folder in path order, where the sha256 of manifest.json is taken on the manifest without
    the places, times and code of the build (MANIFEST_BUILD_KEYS), written as JSON with sorted keys. Two builds of the
    same blocks with the same options give the same fingerprint wherever they are."""
    folder = Path(folder)
    lines = []
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        for f in sorted(files):
            p = Path(root) / f
            rel = p.relative_to(folder).as_posix()
            if rel == "manifest.json":
                text = json.dumps(_manifest_without_build(json.loads(p.read_text())), sort_keys=True,
                                  ensure_ascii=False, separators=(",", ":"))
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            else:
                digest = sha256_file(p)
            lines.append(f"{digest} {rel}")
    lines.sort(key=lambda x: x.split(" ", 1)[1])
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(), len(lines)


def read_deposit_datasets(path=None) -> dict:
    """configs/launch/deposit_datasets.json: the fingerprints of the launch datasets rebuilt from the deposit."""
    p = Path(path or DEPOSIT_DATASETS_FILE)
    return json.loads(p.read_text()) if p.is_file() else {}


_FINGERPRINTS: dict = {}


def deposit_dataset(path, name=None, doc=None):
    """(True, reason) if the folder is the launch dataset `name` (its folder name by default) rebuilt from the
    development blocks of the deposit: its fingerprint is the one of deposit_datasets.json and it holds no run removed
    by the perimeter; (False, reason) if `name` is one of those datasets and the content differs; None if the folder
    has no manifest or `name` is not among them."""
    p = Path(path)
    entry = ((doc if doc is not None else read_deposit_datasets()).get("datasets") or {}).get(name or p.name)
    if entry is None or not (p / "manifest.json").is_file():
        return None
    k = (_file_key(p / "manifest.json"), _file_key(p / "folds.json"))
    if k not in _FINGERPRINTS:
        _FINGERPRINTS[k] = dataset_fingerprint(p)
    fp, n = _FINGERPRINTS[k]
    if fp != entry["fingerprint"]:
        return False, (f"dataset {name or p.name}: its content ({n} files, fingerprint {fp[:12]}) is not the one of "
                       f"the launch dataset rebuilt from the development blocks of the deposit ({entry['files']} files, "
                       f"fingerprint {entry['fingerprint'][:12]}, {DEPOSIT_DATASETS_FILE.name}); REPRODUCE.md says "
                       "which blocks to unpack and the command")
    inside = sorted(set(_manifest(p).get("runs") or {}) & set(removed_runs()))
    if inside:
        return False, f"dataset {name or p.name}: contains runs removed by the perimeter {inside}"
    return True, f"launch dataset {name or p.name} rebuilt from the deposit ({DEPOSIT_DATASETS_FILE.name})"


def registry_dataset(path, registry=None):
    """(state, reason) for a dataset folder:
       True  if the folder is in the registry, not superseded, with the manifest of the recorded md5 and without
             removed runs, or if it is a launch dataset rebuilt from the deposit (deposit_dataset), wherever it is;
       False if it is in the registry but superseded, changed or with removed runs, or if it is under the launch
             root without being in the registry;
       None  if the registry does not concern it (then classify_dataset decides)."""
    p = Path(path)
    reg = read_registry() if registry is None else registry
    try:
        rp = p.resolve()
    except OSError:
        rp = p
    for name, v in ((reg or {}).get("dataset") or {}).items():
        ds_dir = location(v["folder"])
        if rp == ds_dir.resolve():
            if v.get("state") == "superseded":
                return False, f"dataset {name} superseded in the launch registry: {v.get('reason', '')}"
            man = ds_dir / "manifest.json"
            if not man.is_file():
                return False, f"registry dataset {name} without a manifest in {ds_dir}"
            md5 = md5_file(man)
            if md5 != v.get("md5_manifest"):
                rebuilt = deposit_dataset(ds_dir, name)
                if rebuilt is not None and rebuilt[0]:
                    return rebuilt
                return False, (f"dataset {name}: md5 of the manifest {md5} different from the one of the launch "
                               f"registry {v.get('md5_manifest')}" + (f"; {rebuilt[1]}" if rebuilt else ""))
            if v.get("md5_folds") is not None:                  # After the review: folds.json too
                fo = ds_dir / "folds.json"
                md5f = md5_file(fo) if fo.is_file() else None
                if md5f != v["md5_folds"]:
                    return False, (f"dataset {name}: md5 of folds.json {md5f} different from the one of the launch "
                                   f"registry {v['md5_folds']}")
            inside = sorted(set(_manifest(ds_dir).get("runs") or {}) & set(removed_runs()))
            if inside:
                return False, f"dataset {name}: contains runs removed by the perimeter {inside}"
            return True, f"launch dataset {name} (launch_registry.json)"
    rebuilt = deposit_dataset(p)
    if rebuilt is not None and rebuilt[0]:
        return rebuilt
    for root in launch_roots(reg):
        try:
            below = rp.is_relative_to(root.resolve())
        except (OSError, ValueError):
            below = False
        if below:
            return False, f"{p} is under the launch root {root} but not in the launch registry {registry_file()}"
    return None, ""


_CLASSES: dict = {}


def classify_dataset(path) -> tuple:
    """(«launch» | «historical» | «refused», reason). No guard on the name. A dataset outside the registry that
    contains the machine of the TIAGo Pro or a pair that exists only in the launch is refused.
    Cached per (folder, manifest, registry, perimeter)."""
    p = Path(path)
    k = (str(p), _file_key(p / "manifest.json"), _file_key(registry_file()), _file_key(perimeter_file()))
    if k not in _CLASSES:
        _CLASSES[k] = _classify(p)
    return _CLASSES[k]


def registry_entry(path, registry=None):
    """(name, entry) of the registry for the folder, or (None, None)."""
    reg = read_registry() if registry is None else registry
    rp = Path(path).resolve()
    for name, v in ((reg or {}).get("dataset") or {}).items():
        if location(v["folder"]).resolve() == rp:
            return name, v
    return None, None


def _classify(path) -> tuple:
    state, reason = registry_dataset(path)
    if state is True:
        # a dataset recorded with "uso": "pilot" has its own mode (the pilot split of the protocol module)
        if (registry_entry(path)[1] or {}).get("uso") == "pilot":
            return "pilot", reason.replace("launch dataset", "pilot dataset")
        return "launch", reason
    if state is False:
        return "refused", reason
    p = Path(path)
    if not (p / "manifest.json").is_file():
        return "refused", f"{p}: no manifest.json"
    pairs = manifest_pairs(_manifest(p))
    rebuilt = deposit_dataset(p)
    hint = f"; {rebuilt[1]}" if rebuilt else ""
    if rebuilt is not None and rebuilt[0] is False:
        # Named like a launch dataset rebuilt from the deposit, with another content: say whether sessions outside
        # development entered it (a build from the whole deposit instead of the development blocks), and stop here.
        outside = sorted(f"{m} block {b} ({r})" for m, b in pairs if (r := role(m, b)) != "development")
        return "refused", (f"{p}: not a launch dataset{hint}"
                           + (f"; it holds {len(outside)} blocks outside the development sessions, which must never "
                              f"enter its folds: {', '.join(outside[:6])}{' ...' if len(outside) > 6 else ''}"
                              if outside else ""))
    if any(m == PRO for m, _ in pairs):
        return "refused", f"{p}: contains the machine {PRO} and is not in the launch registry{hint}"
    # Outside the registry ONLY the pairs of the campaign datasets (C1-C3) are allowed: a new block,
    # even one not yet in the perimeter (for example a pilot recognised only by its seed), is refused
    try:
        historical = historical_pairs()
    except OSError as exc:
        return "refused", (f"{p}: not a launch dataset, and the campaign datasets that admit other datasets (C1-C3, "
                           f"campaign_datasets of the paths file) cannot be read: {exc}{hint}")
    new_pairs = sorted(pairs - historical, key=lambda x: (str(x[0]), x[1]))
    if new_pairs:
        return "refused", (f"{p}: contains blocks outside the campaign datasets {new_pairs[:6]} and is not in "
                             f"the launch registry{hint}")
    return "historical", ""


def require_admitted(path, who: str) -> str:
    """SystemExit if the dataset is refused; otherwise «launch» or «historical»."""
    c, reason = classify_dataset(path)
    if c == "refused":
        raise SystemExit(f"{who}: dataset refused: {reason}")
    return c


def write_json_exclusive(path: Path, doc: dict, *, overwrite: bool = False) -> None:
    """Atomic write (never an instant without the file); without overwrite it refuses if the file exists."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise SystemExit(f"{path} already exists: it is not rewritten")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + ".")
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(doc, indent=1, ensure_ascii=False, sort_keys=False) + "\n")
    os.replace(tmp, path)


def backup_copy(path: Path, suffix: str) -> Path:
    dest = Path(str(path) + suffix)
    if dest.exists():
        raise SystemExit(f"copy {dest} already exists: choose another suffix")
    shutil.copy2(path, dest)
    return dest


ASSIGNMENT_FIELDS = ("assignment_sha256", "assignment_sha256_file", "assignment_file",
                     "assignment_perimeter_sha256", "written_assignment")


def _registry_body(superseded, previous=None, root=None) -> dict:
    """The registry for the five datasets of the root (default: the active root of the previous registry).
    The entries of the previous registry of another root stay, superseded, with the key «<root>/<name>»; the pilot
    datasets are carried forward; the fold assignment is carried forward only if the perimeter is the same
    (assignment_sha256 is bound to perimeter_sha256), otherwise it is reset and noted."""
    doc_per = read(anchored=False)
    require_complete(False, "launch registry", doc_per)
    prev = previous or {}
    old_root = launch_root(prev)
    root = Path(root).absolute() if root else old_root
    missing = [n for n in LAUNCH_DATASETS for f in ("manifest.json", "folds.json") if not (root / n / f).is_file()]
    if missing:
        raise SystemExit(f"registry: the root {root} does not have the five launch datasets complete "
                         f"(missing manifest or folds: {sorted(set(missing))})")
    ds = {}
    for n in LAUNCH_DATASETS:
        c = root / n
        ds[n] = {"folder": as_location(c), "md5_manifest": md5_file(c / "manifest.json"),
                 "md5_folds": md5_file(c / "folds.json")}
        if superseded and n in superseded:
            ds[n].update(state="superseded", reason=superseded[n])
        else:
            # After the review: a «superato» state of the same folder is carried forward (never
            # reactivated silently); only the automatic superseding of a root change is reactivated, with an
            # explicit --root
            for v in (prev.get("dataset") or {}).values():
                if (v.get("state") == "superseded" and not v.get("superseded_from_root")
                        and location(v["folder"]).resolve() == c.resolve()):
                    ds[n].update(state="superseded", reason=v.get("reason", ""))
    superseded_roots = [as_location(location(x)) for x in ((prev.get("launch_root") or {}).get("superseded") or [])]
    if previous is not None and old_root.resolve() != root.resolve() and as_location(old_root) not in superseded_roots:
        superseded_roots.append(as_location(old_root))
    superseded_roots = [x for x in superseded_roots if location(x).resolve() != root.resolve()]
    sha_per = sha256()
    # the string values below are written into the registry
    reg = {"schema": REGISTRY_SCHEMA,
           "created": datetime.now().isoformat(timespec="seconds"),
           "source": "rules of the launch registry, with the root and the assignment; "
                    "method register 3.21",
           "rule": "a launch dataset opens only if its folder is here, not superseded, with the manifest of "
                     "this md5 and without removed runs; the perimeter in use must have perimeter.sha256; the "
                     "fold assignment in use must have perimeter_sha256 = perimeter.sha256 and content_sha256 = "
                     "assignment_sha256",
           "launch_root": {"active": as_location(root), "superseded": sorted(superseded_roots),
                             "note": "the bare names of the datasets belong to the active root; the entries «<root>/<name>» "
                                     "belong to superseded roots"},
           "dataset": ds,
           "perimeter": {"file": as_location(perimeter_file()), "sha256": sha_per,
                         "strata_to_extract": [{"machine": m, "group": g, "candidates": c}
                                                for m, g, c in strata_to_extract(doc_per)],
                         "declared_not_recorded": declared_not_recorded(doc_per)},
           "fixed_selection_sha256": prev.get("fixed_selection_sha256"),
           "fixed_selection_file": prev.get("fixed_selection_file"),
           "code_fingerprint": prev.get("code_fingerprint") or {
               "state": "not_frozen",
               "note": "written with `perimeter.py fingerprint --write` when the code is still"}}
    if prev.get("assignment_sha256") and prev.get("assignment_perimeter_sha256") == sha_per:
        reg.update({k: prev.get(k) for k in ASSIGNMENT_FIELDS})
    else:
        reg.update({k: None for k in ASSIGNMENT_FIELDS})
        if prev.get("assignment_sha256"):
            reg["zeroed_assignment"] = {
                "assignment_sha256": prev["assignment_sha256"],
                "assignment_perimeter_sha256": prev.get("assignment_perimeter_sha256"),
                "reason": "perimeter changed: the assignment is redone (perimeter.py fold) and fixed again"}
    for name, v in (prev.get("dataset") or {}).items():
        ds_dir = location(v["folder"])
        if v.get("uso") == "pilot":
            if name not in ds:                                  # the pilot datasets are carried forward
                _check_pilot(ds_dir, doc_per)
                ds[name] = v
            continue
        if ds_dir.parent.resolve() == root.resolve():
            continue                                            # same root: the new entry replaces it
        key = name if "/" in name else f"{ds_dir.parent.name}/{ds_dir.name}"
        v = dict(v)
        if v.get("state") != "superseded":
            v.update(state="superseded", superseded_from_root=True,
                     reason=f"launch root replaced by {root} (registry --root)")
        if key in ds:
            raise SystemExit(f"registry: key {key} already present")
        ds[key] = v
    _check_root(root, doc_per, {n for n in LAUNCH_DATASETS if ds[n].get("state") != "superseded"})
    expected = {(x["machine"], x["block"]) for x in declared_not_recorded(doc_per)}
    for n in LAUNCH_DATASETS:
        if ds[n].get("state") != "superseded":
            man = _manifest(root / n)
            inside = sorted(set(man.get("runs") or {}) & set(removed_runs(doc_per)))
            if inside:
                raise SystemExit(f"registry: {n} contains removed runs {inside}: it must be declared superseded or "
                                 "rebuilt")
            present = sorted(expected & manifest_pairs(man))
            if present:
                raise SystemExit(f"registry: {n} contains {present}, declared in the perimeter but without a boot: "
                                 f"rebuild the perimeter first (build_perimeter --root {root})")
            discordant = discordant_boots(root / n, doc_per)
            if discordant:
                raise SystemExit(f"registry: {n}: {len(discordant)} development runs or baselines with a boot "
                                 f"different from the one of the perimeter, for example {discordant[:3]}: the "
                                 f"perimeter must be rebuilt on the same root (build_perimeter --root "
                                 f"{root})")
    return reg


def _check_root(root: Path, doc, open_datasets) -> None:
    """After the review of the anchoring, the registry stops if: the perimeter declares a
    dataset_of_origin (the builder writes it per machine) that is not in the root to record; a development block
    with a boot appears in none of the five datasets of the root (it would stay in a fold without runs); an open
    dataset of the root contains a pair of role «ignoto» (the bench would discard it silently)."""
    outside = sorted(f"{m}: {md['dataset_of_origin']}" for m, md in doc["machines"].items()
                     if md.get("dataset_of_origin")
                     and Path(md["dataset_of_origin"]).parent.resolve() != Path(root).resolve())
    if outside:
        raise SystemExit(f"registry: the perimeter is built on another root ({outside}); rebuild it with "
                         f"build_perimeter --root {root}")
    every_pair, unknown = set(), set()
    for n in LAUNCH_DATASETS:
        man = _manifest(Path(root) / n)
        every_pair |= manifest_pairs(man)
        if n in open_datasets:
            unknown |= {k for k, r in manifest_roles(man, doc).items() if r == UNKNOWN}
    missing = sorted((m, _int(v["block"])) for m, md in doc["machines"].items() for v in md.get("development") or []
                     if v.get("state") != DECLARED and (m, _int(v["block"])) not in every_pair)
    if missing:
        raise SystemExit(f"registry: development blocks of the perimeter missing from the root {root}: {missing[:8]}")
    if unknown:
        raise SystemExit(f"registry: the root {root} contains blocks outside the perimeter (role ignoto): "
                         f"{sorted(unknown, key=lambda x: (str(x[0]), x[1]))[:8]}")


def _baseline_boots(folder: Path) -> dict:
    """{__baseline session: boot} with build_campaign_bench.boot_map (the same as the perimeter builder: manifest
    and provenance of the baseline, no CSV). {} if the manifest has no baseline."""
    man = _manifest(folder)
    if not any(k.endswith("__baseline") for k in man.get("sessions") or {}):
        return {}
    from ros2_anomaly.data import build_campaign_bench as bcb  # noqa: PLC0415
    return bcb.boot_map(Path(folder))[1]


def discordant_boots(folder, doc=None) -> list:
    """[(run or baseline, boot of the dataset, boot of the perimeter)] for the development blocks of a dataset.
    The name of the boot comes from the first run of the block: removing a run moves it (in the dress rehearsal:
    184 and 194 of the TIAGo Pro), and a perimeter built on another root would leave those runs out of the folds
    silently. The runs from folds.json; the baselines (also of the blocks without runs, the long clean ones) from
    build_campaign_bench.boot_map, as the builder reads them."""
    doc = doc or read()
    ds_dir = Path(folder)
    whole_manifest = _manifest(ds_dir)
    man = whole_manifest.get("runs") or {}
    folds = json.loads((ds_dir / "folds.json").read_text())
    out = []
    for boot, runs in sorted(folds.items()):
        for r in runs:
            nb = blocks_of_name(r)
            m = (man.get(r) or {}).get("machine")
            if not nb or role(m, nb[0], doc) != "development":
                continue
            ap = boot_of(m, nb[0], doc)
            if ap != boot:
                out.append((r, boot, ap))
    sess = whole_manifest.get("sessions") or {}
    for s, boot in sorted(_baseline_boots(ds_dir).items()):
        nb = blocks_of_name(s)
        m = (sess.get(s) or {}).get("machine")
        if not nb or role(m, nb[0], doc) != "development":
            continue
        ap = boot_of(m, nb[0], doc)
        if ap != boot:
            out.append((s, boot, ap))
    return out


def _check_pilot(folder: Path, doc) -> None:
    """A pilot dataset contains only development and pilot boots (at least one of the pilot), and no removed run."""
    roles = manifest_roles(_manifest(folder), doc)
    bad = sorted((str(m), b, r) for (m, b), r in roles.items() if r not in ("development", "pilot"))
    if bad:
        raise SystemExit(f"pilot dataset {folder}: boots not admitted (only development and pilot): {bad[:6]}")
    if "pilot" not in roles.values():
        raise SystemExit(f"{folder}: no pilot boot, it is not a pilot dataset")
    removed = sorted(set(_manifest(folder).get("runs") or {}) & set(removed_runs(doc)))
    if removed:
        raise SystemExit(f"pilot dataset {folder}: contains removed runs {removed[:4]}")


def register_pilot(folder, path=None) -> dict:
    """`registry --register-pilot FOLDER`: adds the pilot dataset to the registry with "uso": "pilot" and the md5
    of the manifest, with the perimeter anchored and complete; a copy of the registry first, then an atomic write."""
    folder = Path(folder).resolve()
    p = Path(path or registry_file())
    reg = read_registry(p)
    if reg is None:
        raise SystemExit(f"registry missing: {p}")
    doc = read()
    require_complete(False, "registration of the pilot", doc)
    if registry_entry(folder, reg)[0] or folder.name in (reg.get("dataset") or {}):
        raise SystemExit(f"{folder} (or the name {folder.name}) is already in the registry")
    _check_pilot(folder, doc)
    backup_copy(p, ".before_pilot_" + datetime.now().strftime("%Y%m%d%H%M%S"))
    reg.setdefault("dataset", {})[folder.name] = {
        "folder": as_location(folder), "md5_manifest": md5_file(folder / "manifest.json"),
        "md5_folds": md5_file(folder / "folds.json") if (folder / "folds.json").is_file() else None,
        "uso": "pilot", "recorded": datetime.now().isoformat(timespec="seconds"),
        "rule": "pilot mode: training and calibration only on the development of the perimeter, judged only the "
                  "boots of the pilot; sealed, test of the split and outside the launch refused"}
    write_json_exclusive(p, reg, overwrite=True)
    return reg["dataset"][folder.name]


def create_registry(path=None, *, superseded=None, root=None) -> dict:
    """First registry: refuses if the file exists."""
    reg = _registry_body(superseded, None, root)
    write_json_exclusive(Path(path or registry_file()), reg)
    return reg


def redo_registry(backup_suffix: str, *, superseded=None, path=None, root=None) -> dict:
    """Replaces the registry after a change of the perimeter or of the root: copies the old one with the suffix,
    carries forward fixed_selection_sha256 and the code fingerprint as they were (never rewritten here)."""
    p = Path(path or registry_file())
    prev = read_registry(p)
    if prev is None:
        raise SystemExit(f"registry missing: {p}; use --create")
    reg = _registry_body(superseded, prev, root)                # the checks first, then the copy
    backup_copy(p, backup_suffix)
    write_json_exclusive(p, reg, overwrite=True)
    return reg


# ---------------------------------------------------------------- the fold assignment
def assignment_input(doc=None) -> dict:
    """The input of fold_assignment: for_fold_assignment() of the perimeter in use (anchored and complete) with
    perimeter_sha256 (the bytes of the file, as in the registry) and the file."""
    doc = doc or read()
    out = for_fold_assignment(doc=doc)
    out["perimeter_sha256"] = sha256()
    out["perimeter_file"] = as_location(perimeter_file())
    return out


def check_assignment(assignment, registry=None) -> dict:
    """The comparison of bench and meter: fingerprint of the assignment consistent with its content,
    perimeter_sha256 of the assignment = sha256 of the perimeter in use = perimetro.sha256 of the registry,
    content_sha256 of the assignment = assignment_sha256 of the registry. SystemExit if one does not match or
    is missing."""
    from ros2_anomaly.orchestration.launch import fold_assignment as AF  # noqa: PLC0415
    AF.verify(assignment)
    sp = assignment.get("perimeter_sha256")
    if not sp:
        raise SystemExit("fold assignment without perimeter_sha256: redo it with `perimeter.py fold --out FILE`")
    in_use = sha256()
    if sp != in_use:
        raise SystemExit(f"fold assignment made on the perimeter {sp}, in use {in_use} ({perimeter_file()})")
    reg = read_registry() if registry is None else registry
    if reg is None:
        raise SystemExit(f"launch registry missing ({registry_file()}): the assignment is not anchored")
    per_reg = (reg.get("perimeter") or {}).get("sha256")
    if per_reg != in_use:
        raise SystemExit(f"perimeter in use {in_use} different from the one of the launch registry {per_reg}")
    ra = reg.get("assignment_sha256")
    if not ra:
        raise SystemExit("launch registry without assignment_sha256: `perimeter.py registry --fix-assignment "
                         "FILE`")
    if ra != assignment.get("content_sha256"):
        raise SystemExit(f"fold assignment {assignment.get('content_sha256')} different from the one of the "
                         f"launch registry {ra}")
    return {"perimeter_sha256": sp, "assignment_sha256": ra}


def write_assignment(out, input_file=None) -> dict:
    """`fold --out FILE`: writes the input (FILE with .ingresso.json, or the given path; it refuses if it exists
    with a different content) and the assignment with fold_assignment (exclusive write). Returns the assignment."""
    from ros2_anomaly.orchestration.launch import fold_assignment as AF  # noqa: PLC0415
    out = Path(out)
    inp = Path(input_file) if input_file else out.with_name(out.name + ".input.json")
    data = assignment_input()
    if inp.exists():
        if json.loads(inp.read_text()) != json.loads(json.dumps(data)):
            raise SystemExit(f"{inp} exists with another content: it is not rewritten")
    else:
        write_json_exclusive(inp, data)
    AF.verify_input(json.loads(inp.read_text()))
    doc = AF.build(json.loads(inp.read_text()), str(inp))
    AF.write(doc, out)
    return doc


def fix_assignment(assignment, path=None) -> str:
    """`registry --fix-assignment FILE`: writes assignment_sha256 (content_sha256) into the registry ONCE,
    after checking the fingerprint, perimeter_sha256 (= perimeter in use = registry) and that folds and forbidden
    lists are the ones that the rule gives on the perimeter in use. Never rewritten (a registry rebuilt on a new
    perimeter resets it)."""
    from ros2_anomaly.orchestration.launch import fold_assignment as AF  # noqa: PLC0415
    p = Path(path or registry_file())
    reg = read_registry(p)
    if reg is None:
        raise SystemExit(f"registry missing: {p}")
    if reg.get("assignment_sha256"):
        raise SystemExit(f"assignment already fixed in the registry ({reg['assignment_sha256']}): it is not "
                         "rewritten")
    fa = Path(assignment)
    doc = AF.verify(json.loads(fa.read_text()))
    read()                                                  # perimeter anchored to the registry
    require_complete(False, "fixing the fold assignment")
    sp = doc.get("perimeter_sha256")
    if sp != sha256() or sp != (reg.get("perimeter") or {}).get("sha256"):
        raise SystemExit(f"assignment on the perimeter {sp}: in use {sha256()}, in the registry "
                         f"{(reg.get('perimeter') or {}).get('sha256')}")
    AF.require_rule(doc.get("k"), doc.get("seed"))       # the written rule: 5 folds, random.Random(42)
    redone = AF.build(assignment_input(), "", k=doc["k"], seed=doc["seed"])
    for key in ("machines", "pool", "pool_composition", "forbidden", "perimeter_sha256"):
        if redone.get(key) != doc.get(key):
            raise SystemExit(f"assignment {fa}: «{key}» is not the one that the rule gives on the perimeter in use")
    reg.update(assignment_sha256=doc["content_sha256"], assignment_sha256_file=sha256_file(fa),
               assignment_file=as_location(fa), assignment_perimeter_sha256=sp,
               written_assignment=datetime.now().isoformat(timespec="seconds"))
    write_json_exclusive(p, reg, overwrite=True)
    return doc["content_sha256"]


def fix_selection(selection, path=None) -> str:
    """Writes the sha256 of fixed_selection.json into the registry ONCE. Never rewritten. Refuses a selection
    without «trial» or with «trial» different from false (made under PERIMETER_TEST_MODE)."""
    p = Path(path or registry_file())
    reg = read_registry(p)
    if reg is None:
        raise SystemExit(f"registry missing: {p}")
    if reg.get("fixed_selection_sha256"):
        raise SystemExit(f"selection already fixed in the registry ({reg['fixed_selection_sha256']}): it is not "
                         "rewritten")
    try:
        sel = json.loads(Path(selection).read_text())
    except ValueError as e:
        raise SystemExit(f"selection {selection} is not JSON: {e}") from None
    if not isinstance(sel, dict) or "test_mode" not in sel or sel["test_mode"] is not False:
        raise SystemExit(f"selection {selection}: field «test_mode» {'missing' if not isinstance(sel, dict) or 'test_mode' not in sel else repr(sel['test_mode'])}: "
                         "only a selection made outside PERIMETER_TEST_MODE (\"test_mode\": false) is fixed")
    if str(sel.get("protocol") or "P0") != "P0":          # P0 only
        raise SystemExit(f"selection {selection}: protocol {sel.get('protocol')}: the specialist is chosen on P0, "
                         "the P1 table stays alongside and is not fixed")
    read()                                                  # perimeter anchored and complete before fixing
    require_complete(False, "fixing the selection")
    sha = sha256_file(selection)
    reg["fixed_selection_sha256"] = sha
    reg["fixed_selection_file"] = str(Path(selection).resolve())
    reg["written_fixed_selection"] = datetime.now().isoformat(timespec="seconds")
    write_json_exclusive(p, reg, overwrite=True)
    return sha


# ---------------------------------------------------------------- the P1 rule
def p1_forbidden(dataset, doc=None) -> list:
    """The runs of the manifest whose p1_reference is the baseline of a boot that is NOT development (sealed, test
    of the split, pilot, reserved, out of the launch, candidate to extract or unknown)."""
    doc = doc or read()
    man = dataset if isinstance(dataset, dict) else json.loads((Path(dataset) / "manifest.json").read_text())
    sess = man.get("sessions") or {}
    out = []
    for run, r in sorted((man.get("runs") or {}).items()):
        ref = r.get("p1_reference")
        if not ref:
            continue
        m_ref = (sess.get(ref) or {}).get("machine") or r.get("machine")
        nb = blocks_of_name(ref)
        roles = sorted({role(m_ref, b, doc) for b in nb}) or [UNKNOWN]
        bad = [x for x in roles if x != "development"]
        if bad:
            nr = blocks_of_name(run)
            out.append({"run": run, "p1_reference": ref, "machine": m_ref, "reference_blocks": list(nb),
                        "reference_role": bad[0] if len(bad) == 1 else bad,
                        "run_role": role(r.get("machine"), nr[0], doc) if nr else UNKNOWN})
    return out


def check_p1(dataset, run=None, doc=None) -> None:
    """SystemExit if one of the runs (all of them if None) has its P1 on a forbidden baseline."""
    bad = p1_forbidden(dataset, doc)
    if run is not None:
        run = set(run)
        bad = [c for c in bad if c["run"] in run]
    if bad:
        ex = ", ".join(f"{c['run']} -> {c['p1_reference']} ({c['reference_role']})" for c in bad[:4])
        raise SystemExit(f"P1 forbidden: {len(bad)} runs with the reference on a baseline that is not development, "
                         f"for example {ex}")


# ---------------------------------------------------------------- shared seeds
def _position_plan(block_folder: Path):
    f = Path(block_folder) / "position_plan.tsv"
    if not f.is_file():
        return None, {}
    lines = f.read_text().splitlines()
    m = re.search(r"block_master_seed=(\d+)", lines[0]) if lines else None
    per_type = {}
    for r in lines[1:]:
        c = r.split("\t")
        if len(c) < 2 or c[0] in ("type", "") or c[0].startswith("#"):
            continue
        per_type.setdefault(c[0], []).append(c[1])
    return (m.group(1) if m else None), per_type


def shared_seeds(folders=None, doc=None) -> list:
    """Development runs (not removed) with the same (type, run_seed) as a sealed run of the same machine, from the
    position_plan.tsv of the blocks reached from the manifest (origin of the sessions). No CSV.
    The type is the one of the run name (after __NN_), as in position_plan.tsv. It is an end-of-build check (perimeter
    and datasets): if the list is not empty, the build stops."""
    doc = doc or read()
    removed = set(removed_runs(doc))
    folders = folders or [launch_root() / n for n in ("simulation", "tiago", "tiago_pro")]
    blocks_, runs_per_block = {}, {}
    for c in folders:
        man = _manifest(Path(c))
        for k, s in (man.get("sessions") or {}).items():
            nb = blocks_of_name(k)
            if nb and s.get("origin") and s.get("machine"):
                blocks_.setdefault((s["machine"], nb[0]), Path(s["origin"]).parent)
        for k, r in (man.get("runs") or {}).items():
            nb, mt = blocks_of_name(k), re.search(r"__\d+_(.+)$", k)
            if nb and mt:
                runs_per_block.setdefault((r.get("machine"), nb[0]), set()).add((k, mt.group(1)))
    seeds = {k: _position_plan(v) for k, v in blocks_.items()}
    out = []
    for (m, bs), (_, types_s) in sorted(seeds.items(), key=lambda kv: (machine_key(kv[0][0]), kv[0][1:])):
        if role(m, bs, doc) != "sealed":
            continue
        for (m2, bd), (_, types_d) in sorted(seeds.items(), key=lambda kv: (machine_key(kv[0][0]), kv[0][1:])):
            if m2 != m or role(m2, bd, doc) != "development":
                continue
            for t, ss in types_s.items():
                for s in sorted(set(ss) & set(types_d.get(t, []))):
                    for run, tr in sorted(runs_per_block.get((m, bd), ())):
                        if tr == t and run not in removed:
                            out.append({"machine": m, "development": bd, "sealed": bs, "type": t, "run_seed": s,
                                        "run": run})
    return out


# ---------------------------------------------------------------- the seal of the test
SEAL_KEYS = ("fixed_selection_sha256", "boot_perimeter_sha256")


def verify_seal(seal, doc=None) -> dict:
    """Checks SEAL.json against the REGISTRY: the sha256 of the selection of the seal = fixed_selection_sha256
    of the registry; the sha256 of the perimeter of the seal = the one of the registry = the one of the perimeter in
    use; no stratum to extract (no flag allowed). If the seal names the selection file, the file must also have
    that sha256. SystemExit if not."""
    sp = Path(seal)
    if not sp.is_file():
        raise SystemExit(f"seal missing: {sp}")
    try:
        s = json.loads(sp.read_text())
    except ValueError as e:
        raise SystemExit(f"seal {sp} is not JSON: {e}") from None
    missing = [k for k in SEAL_KEYS if not s.get(k)]
    if missing:
        raise SystemExit(f"seal {sp}: missing {missing}")
    doc = doc or read()                                     # anchored: perimeter in use = registry
    still_open = strata_to_extract(doc)
    if still_open:
        raise PerimeterIncomplete(f"seal refused: sealed strata still to extract {still_open}")
    reg = read_registry()
    if reg is None:
        raise SystemExit("seal refused: launch registry missing")
    sel_reg = reg.get("fixed_selection_sha256")
    if not sel_reg:
        raise SystemExit("seal refused: the fixed selection is not written in the registry "
                         "(perimeter.py registry --fix-selection)")
    if s["fixed_selection_sha256"] != sel_reg:
        raise SystemExit(f"seal refused: selection {s['fixed_selection_sha256']} different from the one of the "
                         f"registry {sel_reg}")
    per_reg = (reg.get("perimeter") or {}).get("sha256")
    if s["boot_perimeter_sha256"] != per_reg or per_reg != sha256():
        raise SystemExit(f"seal refused: perimeter of the seal {s['boot_perimeter_sha256']}, of the registry "
                         f"{per_reg}, in use {sha256()}")
    sel_file = s.get("fixed_selection") or reg.get("fixed_selection_file")
    if sel_file and Path(sel_file).is_file() and sha256_file(sel_file) != sel_reg:
        raise SystemExit(f"seal refused: the file {sel_file} does not have the sha256 of the selection of the "
                         "registry")
    return {"seal": str(sp.resolve()), "seal_sha256": sha256_file(sp), "perimeter": per_reg,
            "fixed_selection_sha256": sel_reg, "fixed_selection": sel_file}


def verified_seal() -> bool:
    """True only if SEAL_LAUNCH points to a seal that passes verify_seal. A seal that is given but wrong stops
    the process (SystemExit)."""
    s = os.environ.get(ENV_SEAL, "")
    if not s:
        return False
    verify_seal(s)
    return True


def require_seal(what: str) -> dict:
    """For the executors: a sealed boot is read only with the verified seal."""
    s = os.environ.get(ENV_SEAL, "")
    if not s:
        raise SystemExit(f"{what}: sealed boot and no seal ({ENV_SEAL} not set)")
    return verify_seal(s)


def selection_configurations(sel: dict) -> set:
    """The names of the configurations chosen in fixed_selection.json (whole_data, per class)."""
    out = set()
    for v in (sel.get("whole_data") or {}).values():
        if isinstance(v, dict) and v.get("choice"):
            out.add(str(v["choice"]))
    return out


def open_test(wave_folder, wave_name: str, cells: list, seal) -> dict:
    """The opening of the test of a wave (scheduler --open-test): seal verified against the registry, EVERY cell
    of the wave in the fixed selection («configuration» field), no previous opening of this wave; then a line in
    the openings file of the wave (created if missing). SystemExit if not."""
    info = verify_seal(seal)
    sel_file = info.get("fixed_selection")
    if not sel_file or not Path(sel_file).is_file():
        raise SystemExit("opening refused: the file of the fixed selection cannot be found (seal or registry)")
    chosen = selection_configurations(json.loads(Path(sel_file).read_text()))
    outside = [str(c.get("label") or c.get("signature"))[:80] for c in cells
               if str(c.get("configuration") or (c.get("fields") or {}).get("configuration") or "") not in chosen]
    if outside:
        raise SystemExit(f"opening refused: {len(outside)} cells outside the fixed selection, for example "
                         f"{outside[:3]}")
    ap = Path(wave_folder) / OPENINGS
    if ap.is_file() and ap.read_text().strip():
        raise SystemExit(f"opening refused: the wave {wave_name} has already been opened ({ap})")
    with open(ap, "a") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')} wave={wave_name} seal={info['seal_sha256']} "
                f"selection={info['fixed_selection_sha256']} perimeter={info['perimeter']} cells={len(cells)}\n")
        f.flush()
        os.fsync(f.fileno())
    return info


# ---------------------------------------------------------------- code fingerprint
def _code_roots() -> dict:
    # The labels are the root names written in the launch registry (code_fingerprint.per_root, .roots) and in the
    # sha256_<label> MLflow fields; each one is mapped to a package folder. orchestrator -> the whole package
    # (orchestration/, evaluation/, tracking/ and cli.py, with the other roots nested inside it); bench -> bench/;
    # name_free_N -> detectors/name_free/mechanisms/; code -> data/ (build_campaign_bench and
    # build_launch_dataset); ros2_l3_evidence -> detectors/slow_drift/.
    # The reference fingerprint frozen in the registry (code_fingerprint.sha256) belongs to the code it was
    # computed on: any change to these files changes it, and the registry is frozen again with `perimeter
    # fingerprint --write`.
    return {"orchestrator": REPO_ROOT / "ros2_anomaly",
            "bench": REPO_ROOT / "ros2_anomaly" / "bench",
            "name_free_N": REPO_ROOT / "ros2_anomaly" / "detectors" / "name_free" / "mechanisms",
            "code": REPO_ROOT / "ros2_anomaly" / "data",
            "ros2_l3_evidence": REPO_ROOT / "ros2_anomaly" / "detectors" / "slow_drift"}


def excluded_from_fingerprint(rel) -> bool:
    """A file outside the code fingerprint (path relative to the root): __pycache__, tests folders, *.prima_*
    copies and every name that contains «before_2026»."""
    parts = Path(rel).parts
    return ("__pycache__" in parts or "tests" in parts[:-1] or any(".before_" in p for p in parts)
            or "before_2026" in parts[-1])


def _recursive_py(roots) -> dict:
    """{root: [*.py files under the root, sorted as sorted(root.rglob("*.py"))]}, with a single descent per tree:
    a root inside another one (the bench under the orchestrator) takes its files from the descent of the outer
    one. Only the __pycache__ folders are pruned (their files are excluded anyway, and no root is under a
    __pycache__). Same files as rglob, in about a third of the time on virtiofs."""
    roots = [Path(r) for r in roots]
    outer = [r for r in roots if not any(r != o and r.is_relative_to(o) for o in roots)]
    found = {}
    for r in outer:
        listing = []
        for d, below, files in os.walk(r):
            below[:] = [x for x in below if x != "__pycache__"]
            listing += [Path(d) / f for f in files if f.endswith(".py")]
        found[r] = listing
    out = {}
    for r in roots:
        outside = next(o for o in outer if r == o or r.is_relative_to(o))
        out[r] = sorted(f for f in found[outside] if f.is_relative_to(r))
    return out


def code_fingerprint() -> dict:
    """THE REFERENCE FINGERPRINT of the code: sha256 of every *.py (recursive) under the roots of _code_roots
    (orchestrator, bench, name_free_N, code and ros2_l3_evidence), excluding the files of
    excluded_from_fingerprint (*.prima_* copies and «before_2026», __pycache__, tests/); the total fingerprint is
    the sha256 of the lines «root/path sha256» in order. For MLflow: code_fingerprint_mlflow() (the same
    fingerprint, once)."""
    lines, per_root, n = [], {}, 0
    roots = _code_roots()
    listings = _recursive_py(roots.values())
    for name, rad in roots.items():
        h = hashlib.sha256()
        for f in listings[Path(rad)]:
            rel = f.relative_to(rad)
            if excluded_from_fingerprint(rel):
                continue
            s = sha256_file(f)
            h.update(f"{rel} {s}\n".encode())
            lines.append(f"{name}/{rel} {s}")
            n += 1
        per_root[name] = h.hexdigest()
    tot = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    return {"sha256": tot, "per_root": per_root, "n_file": n,
            "roots": {k: as_location(v) for k, v in _code_roots().items()},
            "computed": datetime.now().isoformat(timespec="seconds")}


_PROCESS_FINGERPRINT: dict = {}
# MLflow value (as_code_fingerprint)
CODE_FINGERPRINT_HOW = ("sha256 of every *.py, recursive, under orchestrator, bench, name_free_N, code and "
                        "ros2_l3_evidence (copies *.prima_* and "
                        "«before_2026», __pycache__ and tests/ excluded), sha256 of the lines «root/path sha256» in "
                        "order (perimeter.code_fingerprint)")


def code_fingerprint_mlflow() -> dict:
    """The reference fingerprint in the form of the MLflow fields, computed once per process: code_fingerprint (the
    total sha256), as_code_fingerprint, orchestrator_sha256, bench_sha256, name_free_sha256, n_code_file and
    fingerprint_code_equal_to_registry (see code_fingerprint_matches_registry)."""
    if not _PROCESS_FINGERPRINT:
        imp = code_fingerprint()
        pr = imp["per_root"]
        _PROCESS_FINGERPRINT.update(
            code_fingerprint=imp["sha256"], as_code_fingerprint=CODE_FINGERPRINT_HOW,
            orchestrator_sha256=pr["orchestrator"], bench_sha256=pr["bench"], name_free_sha256=pr["name_free_N"],
            code_sha256=pr.get("code", ""), sha256_ros2_l3_evidence=pr.get("ros2_l3_evidence", ""),
            n_code_file=imp["n_file"], **code_fingerprint_matches_registry(imp["sha256"]))
    return dict(_PROCESS_FINGERPRINT)


def code_fingerprint_matches_registry(fingerprint=None, registry=None) -> dict:
    """THE comparison of the code fingerprint with the launch registry, a single key:
    {"fingerprint_code_equal_to_registry": "True" | "False" | ""}; «» if the registry has no frozen fingerprint
    (or cannot be read). fingerprint: the sha256 already computed, otherwise code_fingerprint()."""
    try:
        reg = read_registry() if registry is None else registry
    except (SystemExit, OSError, ValueError):
        reg = None
    frozen = ((reg or {}).get("code_fingerprint") or {}) if isinstance(reg, dict) else {}
    if frozen.get("state") != "frozen" or not frozen.get("sha256"):
        return {"fingerprint_code_equal_to_registry": ""}
    fingerprint = fingerprint or code_fingerprint()["sha256"]
    return {"fingerprint_code_equal_to_registry": str(frozen["sha256"] == fingerprint)}


def write_fingerprint_to_registry(path=None) -> dict:
    """On request: writes the current fingerprint into the launch registry (overwrites only that key)."""
    p = Path(path or registry_file())
    reg = read_registry(p)
    if reg is None:
        raise SystemExit(f"launch registry missing: {p}")
    imp = code_fingerprint()
    reg["code_fingerprint"] = dict(imp, state="frozen")
    write_json_exclusive(p, reg, overwrite=True)
    return imp


# ---------------------------------------------------------------- sealed.json, a derived file
def sealed_json(datasets=None, *, allow_to_extract=False, doc=None) -> dict:
    """The content of sealed.json DERIVED from the perimeter: per dataset, the runs of the manifest whose pair
    (machine, block) is sealed. The historical configurations C1-C3 come out identical to those of the screening."""
    doc = doc or read(anchored=False)
    sig = sealed(allow_to_extract=allow_to_extract, doc=doc)
    if datasets is None:
        datasets = dict(HISTORICAL_DATASETS)
        datasets.update({n: launch_root() / n for n in LAUNCH_DATASETS})
    conf, tot = {}, 0
    for name, ds_dir in datasets.items():
        man = json.loads((Path(ds_dir) / "manifest.json").read_text())
        run = []
        for k in sorted(man["runs"]):
            r = man["runs"][k]
            nb = blocks_of_name(k)
            if nb and (r.get("machine"), nb[0]) in sig:
                run.append({"run_id": k, "fold": man["fold_of_run"].get(k), "type": r.get("anomaly_type")})
        blocks_ = sorted({f"block{blocks_of_name(r['run_id'])[0]}" for r in run})
        c = {"blocks": blocks_, "run": run}
        if name == "C3_sim_robot":
            c["note"] = "C3 is the union of the two: it contains all the 19 sealed runs"
        c["fold"] = sorted({r["fold"] for r in run})
        c["n_run"] = len(run)
        conf[name] = c
        tot += len(run)
    return {"generated": datetime.now().strftime("%Y-%m-%d"),
            "source": f"DERIVED from {perimeter_file().name} (sha256 {sha256()}) with perimeter.sealed_json; "
                     "it replaces the sealed list of the screening",
            "rule": "excluded from training, validation and threshold calibration; they are the confirmation",
            "strata_to_extract": [{"machine": m, "group": g, "candidates": c}
                                   for m, g, c in strata_to_extract(doc)],
            "sealed_as_counted_candidates": bool(strata_to_extract(doc)),
            "n_total_runs": tot, "configurations": conf}


# ---------------------------------------------------------------- command line
def _status() -> int:
    doc = read()
    print(f"perimeter {perimeter_file()} sha256 {sha256()} (anchored to the registry)")
    for m, md in sorted(doc["machines"].items(), key=lambda kv: machine_key(kv[0])):
        print(f"  {m}:")
        for r in ROLES:
            v = sorted(_int(x["block"]) for x in _entries_of(md, r))
            print(f"    {r:15s} {len(v):3d}  {v}")
        for g in _sealed_groups(md):
            if g.get("state") == TO_EXTRACT:
                print(f"    TO EXTRACT      {g.get('group')}: candidates {g.get('candidates')}")
    print(f"  out of the launch on all machines: {sorted(_numbers_all(doc))}")
    print(f"  removed runs: {len(removed_runs(doc))}")
    for x in declared_not_recorded(doc):
        print(f"  declared, not yet recorded: {x['machine']}/{x['block']} ({x['stratum']}): out of the folds")
    reg = read_registry() or {}
    print(f"  active launch root: {launch_root(reg)}; superseded: {(reg.get('launch_root') or {}).get('superseded', [])}")
    print(f"  fold assignment in the registry: {reg.get('assignment_sha256') or 'not fixed'}")
    still_open = strata_to_extract(doc)
    print("  COMPLETE" if not still_open else f"  INCOMPLETE: {len(still_open)} strata to extract (the launch refuses)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("state")
    p = sub.add_parser("p1")
    p.add_argument("--dataset", nargs="*", default=None)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("seeds")
    p.add_argument("--dataset", nargs="*", default=None,
                   help="dataset folders to check (default simulation, tiago, tiago_pro); exits with 1 if it finds duplicates")
    p = sub.add_parser("fingerprint")
    p.add_argument("--write", dest="write", action="store_true")
    p = sub.add_parser("dataset", help="is a dataset folder a launch dataset (registry, or rebuilt from the deposit)?")
    p.add_argument("folders", nargs="+", help="dataset folders, named as the launch datasets (tiago, tiago_pro, ...)")
    p = sub.add_parser("registry")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--create", dest="create", action="store_true")
    g.add_argument("--redo", dest="redo", metavar="BACKUP_SUFFIX")
    g.add_argument("--fix-selection", dest="fix_selection", metavar="SELECTION")
    g.add_argument("--register-pilot", dest="register_pilot", metavar="FOLDER")
    g.add_argument("--fix-assignment", dest="fix_assignment", metavar="ASSIGNMENT")
    p.add_argument("--root", dest="root", default=None,
                   help="with --create or --redo: the folder of the five launch datasets (default: the active root "
                        "of the registry); the entries of another root stay superseded")
    p.add_argument("--superseded", dest="superseded", nargs="*", default=[])
    p.add_argument("--superseded-reason", dest="superseded_reason", default="")
    p = sub.add_parser("fold")
    p.add_argument("--out", required=True, help="the assignment file (exclusive write)")
    p.add_argument("--input", dest="input_file", default=None,
                   help="the input file (default: OUT.ingresso.json)")
    p = sub.add_parser("sealed-json")
    p.add_argument("--write", dest="write", action="store_true")
    p.add_argument("--allow-to-extract", dest="allow_to_extract", action="store_true")
    p = sub.add_parser("verify-seal")
    p.add_argument("seal")
    a = ap.parse_args(argv)
    if a.cmd == "state":
        return _status()
    if a.cmd == "p1":
        folders = [Path(x) for x in a.dataset] if a.dataset else [launch_root() / n for n in LAUNCH_DATASETS]
        everything = {}
        for c in folders:
            v = p1_forbidden(c)
            everything[c.name] = v
            if not a.json:
                print(f"{c.name}: {len(v)} runs with the P1 on a baseline that is not development")
                for x in v:
                    print(f"  {x['run']}  ->  {x['p1_reference']}  ({x['reference_role']}; run {x['run_role']})")
        if a.json:
            print(json.dumps(everything, indent=1))
        return 0
    if a.cmd == "seeds":
        v = shared_seeds([Path(x) for x in a.dataset] if a.dataset else None)
        for x in v:
            print(f"{x['machine']}: {x['run']} run_seed {x['run_seed']} = sealed {x['sealed']}")
        print(f"{len(v)} development runs with the type and the seed of a sealed one"
              + (": THE BUILD STOPS" if v else ""))
        return 1 if v else 0
    if a.cmd == "fingerprint":
        imp = write_fingerprint_to_registry() if a.write else code_fingerprint()
        print(json.dumps(imp, indent=1))
        return 0
    if a.cmd == "dataset":
        bad = 0
        for c in a.folders:
            kind, reason = classify_dataset(Path(c))
            fp, n = dataset_fingerprint(Path(c)) if (Path(c) / "manifest.json").is_file() else ("", 0)
            print(f"{Path(c).name}: {kind}; {n} files, fingerprint {fp}" + (f"; {reason}" if reason else ""))
            bad += kind != "launch"
        return 1 if bad else 0
    if a.cmd == "fold":
        doc = write_assignment(a.out, a.input_file)
        for m, d in doc["machines"].items():
            print(m, "boots per fold:", [len(x) for x in d["per_fold"]], "per stratum:", d["counts"])
        for x in declared_not_recorded():
            print(f"NOTE: {x['machine']}/{x['block']} declared and not recorded: out of this assignment")
        print(f"perimeter_sha256 {doc['perimeter_sha256']}\nsha256_content {doc['content_sha256']}\n"
              f"then: perimeter.py registry --fix-assignment {a.out}")
        return 0
    if a.cmd == "registry":
        sup = {n: a.superseded_reason for n in a.superseded}
        if a.root and not (a.create or a.redo):
            raise SystemExit("--root is valid only with --create or --redo")
        if a.create:
            reg = create_registry(superseded=sup, root=a.root)
        elif a.redo:
            reg = redo_registry(a.redo, superseded=sup, root=a.root)
        elif a.fix_assignment:
            print(f"assignment fixed in the registry: {fix_assignment(a.fix_assignment)}")
            return 0
        elif a.register_pilot:
            v = register_pilot(a.register_pilot)
            print(f"recorded the pilot dataset {a.register_pilot}: md5 of the manifest {v['md5_manifest']}")
            return 0
        elif a.fix_selection:
            print(f"selection fixed in the registry: {fix_selection(a.fix_selection)}")
            return 0
        else:
            print(json.dumps(read_registry(), indent=1))
            return 0
        print(f"written {registry_file()}: active root {reg['launch_root']['active']}, "
              f"perimeter {reg['perimeter']['sha256'][:16]}, superseded "
              f"{sorted(n for n, v in reg['dataset'].items() if v.get('state') == 'superseded')}")
        return 0
    if a.cmd == "sealed-json":
        d = sealed_json(allow_to_extract=a.allow_to_extract)
        if a.write:
            write_json_exclusive(SEALED_JSON_FILE, d, overwrite=True)
            print(f"written {SEALED_JSON_FILE}: {d['n_total_runs']} runs")
        else:
            print(json.dumps(d, indent=1)[:4000])
        return 0
    if a.cmd == "verify-seal":
        print(json.dumps(verify_seal(a.seal), indent=1))
        return 0
    return 2


# the active root at import time, for the readers of the constant (perimeter_names.DATASET_ROOTS, plan)
LAUNCH_ROOT = _root_at_import()


if __name__ == "__main__":
    sys.exit(main())
