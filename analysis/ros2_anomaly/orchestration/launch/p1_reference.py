"""The P1 reference per cell. The datasets are not rewritten.

The P1 meta fixes a reference per run. On the robots it is the baseline of the same boot and never changes. In
simulation it is the baseline of ANOTHER boot, chosen by date, and for some cells it falls outside the training boots
of the cell: rule 1 stops those cells. Here, at run time, the reference of a run in a cell (set of training folds fa)
is:
- the one of the meta, if its boot is admitted;
- otherwise the admitted development baseline with the date closest to the run; on a tie, the closest block, then
  the name.
Admitted: a development boot of the same machine, different from the one of the run, with its fold among the
training folds of the cell. Adapted on the run (fa None): no real training; the folds are those of the pool of the
cell (worker launch split, 1..k-1) minus the fold of the run. No sealed boots, tests or thresholds: only the
baselines of the development boots. No admitted baseline: STOP, never a fallback. The guards of rule 1 all stay on
and read the reference resolved here.

Other modules find this module in sys.modules under its full name (ros2_anomaly.orchestration.launch.p1_reference)
to apply the reference of the active cell.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path

_TABLES: dict = {}
ACTIVE: dict = {}


def _block(s: str) -> int:
    m = re.search(r"block(\d+)", s)
    return int(m.group(1)) if m else 0


def _day(s: str) -> date:
    return date.fromisoformat(s[:10])


def table(ds, assignment) -> dict:
    """Development boots, admissible baselines and the reference of the meta of every run with the P1 leg."""
    ds = Path(ds).resolve()
    k = (str(ds), str(assignment))
    if k in _TABLES:
        return _TABLES[k]
    from ros2_anomaly.orchestration import protocol             # noqa: PLC0415
    sv = protocol.launch_development(ds, assignment)
    full = protocol.load_boots(ds)
    blocks: dict = {}
    for r, (a, _m, _f) in sv["run"].items():
        blocks.setdefault(a, set()).update(protocol.blocks_in_name(r))
    bases, boot_of = {}, {}
    for a in full.boots:
        if a.name in sv["boots"]:
            for b in a.baseline:
                boot_of[b] = a.name
                if set(protocol.blocks_in_name(b)) and set(protocol.blocks_in_name(b)) <= blocks.get(a.name, set()):
                    bases[b] = a.name
    ref = {}
    for r in sv["run"]:
        f = ds / "P1" / r / "meta.json"
        if f.is_file():
            ref[r] = Path(json.loads(f.read_text())["baseline_session"]).name
    # the keys of this table are read by other modules (thinning reads "boot_of")
    _TABLES[k] = dict(sv=sv, bases=bases, boot_of=boot_of, ref=ref, k=sv["k"])
    return _TABLES[k]


def admitted(t: dict, r: str, fa) -> list:
    """The admitted baselines for the run r in the cell fa, in simulation only."""
    a_r, m_r, f_r = t["sv"]["run"][r]
    fold = set(fa) if fa is not None else set(range(1, t["k"])) - {f_r}
    boot = t["sv"]["boots"]
    return [b for b, a in t["bases"].items() if a != a_r and boot[a][0] == m_r and boot[a][1] in fold]


def choose(r: str, cand: list) -> str | None:
    if not cand:
        return None
    return min(cand, key=lambda b: (abs((_day(b) - _day(r)).days), abs(_block(b) - _block(r)), b))


def mapping(ds, assignment, fa) -> tuple[dict, list]:
    """({run: baseline} for the runs that change reference in this cell, [runs without an admitted baseline])."""
    t = table(ds, assignment)
    fa = None if fa is None else tuple(int(x) for x in fa)
    change, without = {}, []
    for r, b in t["ref"].items():
        a_r, m_r, f_r = t["sv"]["run"][r]
        if not str(m_r).startswith("simulation"):
            continue                                           # robot: the baseline of the same boot
        c = admitted(t, r, fa)
        a_b = t["boot_of"].get(b)
        fold = set(fa) if fa is not None else set(range(1, t["k"])) - {f_r}
        if a_b is not None and a_b != a_r and t["sv"]["boots"][a_b][1] in fold:
            continue                                           # the meta is already fine: it does not change
        n = choose(r, c)
        if n is None:
            without.append(r)
        else:
            change[r] = n
    return change, without


def fingerprint(change: dict) -> str:
    """'' if the cell changes nothing (cache and files as before), otherwise 10 hexadecimal digits."""
    if not change:
        return ""
    return hashlib.sha256(json.dumps(change, sort_keys=True).encode()).hexdigest()[:10]


def is_active(ds, assignment, fa) -> dict:
    """To be called at the start of a P1 cell: it activates the reference of this cell, which the process reads
    from here on. Returns {run: baseline} of the runs that change reference."""
    change, without = mapping(ds, assignment, fa)
    if without:
        raise SystemExit(f"STOP: P1 reference per cell: {len(without)} runs without an admitted baseline in the cell "
                         f"fold {fa}: {sorted(without)[:5]}")
    ACTIVE.clear()
    ACTIVE.update(ds=str(Path(ds).resolve()), cambia=change)
    return change


def apply(meta: dict, ds, protocol: str, run: str) -> dict:
    """The meta of the run with the reference of the active cell; the same meta if the cell does not change it."""
    if protocol != "P1" or not ACTIVE or str(Path(ds).resolve()) != ACTIVE["ds"] or run not in ACTIVE["cambia"]:
        return meta
    return dict(meta, baseline_session=f"sessions/{ACTIVE['cambia'][run]}")


def read(ds, protocol: str, run: str) -> dict:
    return apply(json.loads((Path(ds) / protocol / run / "meta.json").read_text()), ds, protocol, run)


def run_folder(ds, protocol: str, run: str, tmp) -> Path:
    """The folder of the run for whoever reads meta.json by itself (eval_harness): the real one, or a copy in tmp."""
    real = Path(ds) / protocol / run
    m = json.loads((real / "meta.json").read_text())
    n = apply(m, ds, protocol, run)
    if n is m:
        return real
    d = Path(tmp) / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(n))
    return d


def counts(ds, assignment) -> dict:
    """For the report: cell-run pairs, how many change, how many have no admitted baseline, distinct references."""
    import itertools                                           # noqa: PLC0415
    t = table(ds, assignment)
    k = t["k"]
    every = set(range(k))
    rings = [tuple(sorted(every - {e})) for e in range(k)]
    rings += [tuple(sorted(every - {e, j})) for e, j in itertools.combinations(range(k), 2)]
    sup = sorted({tuple(sorted(x)) for n in (1, 2, 3) for x in itertools.combinations(range(k), k - n)})
    out = {}
    distinct: dict = {}
    for name, cells in (("adapted", [None]), ("rings", rings), ("supervised", sup)):
        pairs = changed = empty = 0
        for fa in cells:
            change, without = mapping(ds, assignment, fa)
            pairs += len([r for r in t["ref"] if str(t["sv"]["run"][r][1]).startswith("simulation")])
            changed += len(change)
            empty += len(without)
            for r, b in change.items():
                distinct.setdefault(r, set()).add(b)
        out[name] = dict(cells=len(cells), pairs=pairs, changed=changed, without_baseline=empty)
    out["run_with_ref_changed"] = len(distinct)
    out["max_new_references_per_run"] = max((len(v) for v in distinct.values()), default=0)
    out["rings_distinct_maps"] = len({fingerprint(mapping(ds, assignment, fa)[0]) for fa in rings})
    return out
