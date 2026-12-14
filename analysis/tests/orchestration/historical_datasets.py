"""The three historical campaign datasets (C1_sim, C2_robot, C3_sim_robot) as the tests read them, without opening any
file of a closed block.

Loading a historical bench (protocol.load_boots) reads manifest.json, folds.json and the provenance of every baseline
the manifest lists, closed blocks included: the boot instant of a baseline groups it with the runs of its boot. No test
may open a file of a closed block (the sealed boots, the division test, the reserved and the pilot blocks of the
perimeter). The tests read a copy of the manifests and folds of the three datasets with the public names, outside the
repository, in the folder given by AUSCULT_TEST_HISTORICAL_DATA (without it the tests are skipped). This module builds
a stand-in root from that copy, in which the provenance of every baseline of a closed block is replaced by a synthetic
file whose boot instant is the one the manifest already gives for the runs of that block, or, for a baseline without
runs, the boot that the perimeter records for the block. No file under a closed block is opened; a test that tried
would be stopped by the guard of the parity runs. The provenance of a baseline of a development block is read from the
copy when the copy has it (_provenance/<block folder>/00_baseline/provenance_pre.json: the raw archive keeps every block
as a compressed file), otherwise from the folder named in the manifest.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

DATASETS = ("C1_sim", "C2_robot", "C3_sim_robot")
CLOSED_ROLES = ("sealed", "division_test", "reserved", "pilot")
# a reserved block of the TIAGo outside the launch perimeter: closed like the three reserved blocks of the launch
EXTRA_CLOSED_BLOCKS = frozenset({172})
ENV = "AUSCULT_CAMPAIGN_DATASETS"
SOURCE_ENV = "AUSCULT_TEST_HISTORICAL_DATA"


def source_root() -> Path | None:
    """The folder of the public copy of the three datasets, or None when it is not configured."""
    value = os.environ.get(SOURCE_ENV, "")
    return Path(value) if value else None
BLOCK_RE = re.compile(r"block(\d+)")


def real_perimeter() -> dict:
    """The perimeter of the launch as configured (not a test perimeter set through the environment)."""
    from ros2_anomaly.orchestration.launch import perimeter as P
    return json.loads(Path(P.PERIMETER_FILE).read_text())


def closed_blocks(doc: dict | None = None) -> frozenset:
    """Every block whose files no test may open: the closed roles of the perimeter on every machine, plus 172."""
    from ros2_anomaly.orchestration.launch import perimeter as P
    doc = real_perimeter() if doc is None else doc
    return frozenset({block for (_, block), role in P.table(doc).items() if role in CLOSED_ROLES} | EXTRA_CLOSED_BLOCKS)


def _perimeter_boot(block: int, doc: dict) -> float | None:
    """Boot instant of a block as the perimeter records it (`boot_<unix second>`), or None."""
    def walk(o):
        if isinstance(o, dict):
            if o.get("block") == block and str(o.get("boot", "")).startswith("boot_"):
                return float(str(o["boot"])[len("boot_"):])
            for v in o.values():
                r = walk(v)
                if r is not None:
                    return r
        elif isinstance(o, list):
            for v in o:
                r = walk(v)
                if r is not None:
                    return r
        return None
    return walk(doc)


def build(source: Path, out: Path) -> Path:
    """Write the stand-in root under `out` from the copy in `source` and return it."""
    doc = real_perimeter()
    closed = closed_blocks(doc)
    out = Path(out)
    for name in DATASETS:
        src, dst = Path(source) / name, out / name
        dst.mkdir(parents=True, exist_ok=True)
        manifest = json.loads((src / "manifest.json").read_text())
        (dst / "folds.json").write_bytes((src / "folds.json").read_bytes())
        for entry in ("P0", "P1", "P3", "sessions"):
            if (src / entry).exists() and not (dst / entry).exists():
                os.symlink(src / entry, dst / entry)
        instants = manifest.get("boot_instants") or {}
        stand_ins = 0
        for session, row in manifest["sessions"].items():
            if not session.endswith("__baseline"):
                continue
            m = BLOCK_RE.search(session)
            if not m or int(m.group(1)) not in closed:
                local = Path(source) / "_provenance" / Path(row.get("origin") or "").parent.name / "00_baseline"
                if row.get("origin") and (local / "provenance_pre.json").is_file():
                    row["origin"] = str(local)
                continue
            block_name = session[: -len("__baseline")]
            runs = [t for k, t in instants.items() if k.startswith(block_name + "__")]
            t = min(runs) if runs else _perimeter_boot(int(m.group(1)), doc)
            if t is None:
                raise SystemExit(f"no boot instant for the closed baseline {session} in the manifest or the perimeter")
            # the folder name carries no block word, so that no path of the stand-in names a closed block
            stand_ins += 1
            folder = out / "_stand_in_provenance" / name / f"baseline_{stand_ins:03d}" / "00_baseline"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "provenance_pre.json").write_text(json.dumps(
                {"captured_ns": int(round(t * 1e9)), "uptime_s": 0.0,
                 "note": "stand-in: boot instant from the manifest or the perimeter, no file of the block opened"}))
            row["origin"] = str(folder)
        (dst / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    return out


def install(root: Path, monkeypatch) -> None:
    """Point the modules that name the historical datasets to the stand-in root, reset their caches, and export the
    root to the child processes the tests start. Modules not imported yet are left alone: importing them here would
    change what the other tests of the session see (some modules of the launch patch others when imported)."""
    import sys
    import ros2_anomaly.config as C
    from ros2_anomaly.orchestration import protocol
    from ros2_anomaly.orchestration.launch import perimeter as P
    root = Path(root)
    monkeypatch.setenv(ENV, str(root))
    monkeypatch.setattr(C, "CAMPAIGN_DATASETS_DIR", root)
    monkeypatch.setattr(protocol, "DATASET_ROOT", root)
    for name, attr in (("ros2_anomaly.orchestration.floors", "DATASET_ROOT"),
                       ("ros2_anomaly.orchestration.scheduler", "ORIGINAL_DATASETS"),
                       ("ros2_anomaly.orchestration.trace_check", "CAMPAIGN_DATASETS_DIR")):
        if name in sys.modules:
            monkeypatch.setattr(sys.modules[name], attr, root)
    monkeypatch.setattr(P, "HISTORICAL_DATASETS", {k: root / k for k in DATASETS})
    for cache in ("_CACHE", "_MAN", "_HISTORICAL", "_CLASSES"):
        monkeypatch.setattr(P, cache, {})
    monkeypatch.setattr(protocol, "_BENCHES", {})
    scheduler = sys.modules.get("ros2_anomaly.orchestration.scheduler")
    for cache in ("_DATASET_CLASSES", "_DATASET_FOLDERS"):
        if scheduler is not None and hasattr(scheduler, cache):
            monkeypatch.setattr(scheduler, cache, {})
