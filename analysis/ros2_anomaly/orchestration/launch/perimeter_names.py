#!/usr/bin/env python3
"""The perimeter for whoever has only the NAME of a run or of a session.

It replaces the hand-written lists of sealed, reserved and test blocks in the mechanisms of the name-free lane
(name_free_N) and in the bench. The only reader of boot_perimeter.json remains perimeter.py; here there is
only the step from the name to the pair (machine, block), because the number alone is not enough (blocks 15-28
exist both in simulation and on the TIAGo Pro, 222 is development in simulation and pilot on the TIAGo).

The machine is the one that the manifest of the dataset writes for the run or the session (field `machine`). If
the caller does not pass the dataset, or the name is not in its manifest, the name is looked up in the manifests of
the known datasets (datasets/, the screening datasets, the active launch root); a dataset of a single machine
lends it to every one of its names. If the machine stays unknown, perimeter.role decides, taking the most closed
role among the machines that list that number.

Groups of roles (a name is forbidden if ONE of its blocks has a role of the group):
  SEALED       sealed, candidates of the strata to extract (prudent read), pilot, the excluded roles, unknown
  RESERVED   reserved
  TEST         division_test
  FORBIDDEN    all the roles except development
On the historical configurations C1_sim, C2_robot, C3_sim_robot SEALED is exactly 128, 129 (simulation), 149, 150,
163, 166 (TIAGo), RESERVED 173, 174, 175 and TEST 123, 164, 140, 168: the hand-written lists that it replaces.

The module never refuses because of the strata to extract: whoever excludes must be able to exclude even before the
extraction, and the candidates count as sealed.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ros2_anomaly.config import CAMPAIGN_DATASETS_DIR, SCREENING_DATASETS_DIR
from ros2_anomaly.orchestration.launch import perimeter as P

# Schema 2 of the perimeter has the excluded roles (outside_launch, never_in_paper) in
# place of a single «never»
# role
SEALED = ("sealed", P.TO_EXTRACT, "pilot") + tuple(P.EXCLUDED) + (P.UNKNOWN,)
RESERVED = ("reserved",)
TEST = ("division_test",)
FORBIDDEN = SEALED + RESERVED + TEST
DATASET_ROOTS = (CAMPAIGN_DATASETS_DIR, SCREENING_DATASETS_DIR, P.LAUNCH_ROOT)


def folder(dataset):
    """The folder of the dataset (a path, or a name looked up under DATASET_ROOTS); None if it is not found."""
    if dataset is None:
        return None
    p = Path(str(dataset))
    if (p / "manifest.json").is_file():
        return p.resolve()
    for r in DATASET_ROOTS:
        if (r / p.name / "manifest.json").is_file():
            return (r / p.name).resolve()
    return None


@lru_cache(maxsize=None)
def _index(ds_dir: str):
    """({run or session name: machine}, machines of the dataset) from the manifest."""
    man = json.loads((Path(ds_dir) / "manifest.json").read_text())
    idx = {}
    for section in ("run", "sessions"):
        for k, v in (man.get(section) or {}).items():
            if isinstance(v, dict) and v.get("machine"):
                idx[str(k)] = str(v["machine"])
    return idx, frozenset(idx.values())


@lru_cache(maxsize=None)
def _global_index():
    out = {}
    for r in DATASET_ROOTS:
        if not r.is_dir():
            continue
        for man in sorted(r.glob("*/manifest.json")):
            for k, m in _index(str(man.parent.resolve()))[0].items():
                out[k] = m if out.get(k, m) == m else None      # ambiguous: None
    return out


def machine(name, dataset=None):
    """The machine of the name according to the manifest of the dataset, then according to the known datasets; None
    if unknown."""
    s = str(name)
    keys = (s, Path(s).name)
    ds_dir = folder(dataset)
    if ds_dir is not None:
        idx, machines = _index(str(ds_dir))
        for k in keys:
            if k in idx:
                return idx[k]
        if len(machines) == 1:
            return next(iter(machines))
    g = _global_index()
    for k in keys:
        if g.get(k):
            return g[k]
    return None


@lru_cache(maxsize=None)
def role(machine_, block) -> str:
    return P.role(machine_, int(block))


def roles(name, dataset=None, machine_=None) -> list:
    """The roles of the blocks written in the name (empty if the name has no `block<N>`)."""
    m = machine_ or machine(name, dataset)
    return [role(m, b) for b in P.blocks_of_name(name)]


def is_forbidden(name, group=FORBIDDEN, dataset=None, machine_=None) -> bool:
    return any(r in group for r in roles(name, dataset, machine_))


def is_sealed(name, dataset=None, machine_=None) -> bool:
    return is_forbidden(name, SEALED, dataset, machine_)


def is_reserved(name, dataset=None, machine_=None) -> bool:
    return is_forbidden(name, RESERVED, dataset, machine_)


def forbidden_blocks(dataset, group=FORBIDDEN) -> tuple:
    """Numbers of the blocks PRESENT in the manifest of the dataset whose role (with their machine) is in the group,
    sorted. For printing and for whoever indexes per dataset."""
    ds_dir = folder(dataset)
    if ds_dir is None:
        raise SystemExit(f"perimeter_names: dataset {dataset!r} without manifest.json")
    out = set()
    for k, m in _index(str(ds_dir))[0].items():
        out |= {b for b in P.blocks_of_name(k) if role(m, b) in group}
    return tuple(sorted(out))


def numbers(group) -> frozenset:
    """Union over all machines of the numbers whose role is in the group, as strings: ONLY for whoever imports a
    constant of blocks without a machine (M12, M14, M6_*). Wider than needed where the numbers repeat across
    machines (it excludes more, never less, except for the «ignoto» blocks)."""
    t = P.table(P.read())
    out = {str(b) for (_, b), r in t.items() if r in group}
    if "outside_launch" in group:       # Also the numbers forbidden on all machines (schema 2)
        out |= {str(b) for _, b in P.blocks("outside_launch")}
    return frozenset(out)
