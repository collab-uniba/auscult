"""Reader of the Zenodo deposit of the Auscult data (DOI 10.5281/zenodo.25203650, version 2.0.0).

The deposit holds one folder per machine (`tiago`, `tiago_pro`, `simulation`), one folder per block inside it
(`<date>_block<N>`), and inside a block one folder per run (`NN_<run type>`) next to the files of the block
(`index.tsv`, `position_plan.tsv` or `twin_plan.json`, `stack_state_baseline.json`, `creation_session/`). A run folder
holds `traces/session_<stamp>/aggregated_000.csv` and `session_info.json`, the injection log `anomaly_log.json` of a
fault run, the background `activity.json`, the provenance and the guard readings. At the root: `README.md`,
`blocks.tsv`, `runs.tsv`, `attribution_source_map.json`, `remapping.json`, `MANIFEST.sha256`.

Every name is a public name of `configs/schema/public_names.tsv`. The functions of this module are the point where data
enters the code: a machine, block, run folder, file, column, attribution token or JSON key that is not public stops the
reading (`names.UnknownName`). With the local table of legacy names (`names.LEGACY_ENV`) the same readers translate the
names inside the files, so the raw archive can be read too, through `archive_view`.

Long recordings that are not blocks, if a deposit carries them, sit in `<machine>/long_sessions/<name>/`, with the
aggregate at the top of the folder or under `traces/session_<stamp>/`. The graph snapshot of a run sits in
`graphs/<path of the run>/graph.json`, outside the run folder.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path

import pandas as pd

from ros2_anomaly.data import names

#: The JSON files whose keys are checked in full when they are read: the ones the dataset builder reads.
CHECKED_JSON = frozenset({"anomaly_log.json", "activity.json"})
LONG_SESSIONS = "long_sessions"
GRAPHS = "graphs"
ATTRIBUTION = "attribution_source"


def machines() -> list[str]:
    """The machines of the deposit, in the order of the table."""
    return [r["name"] for r in names.public_rows() if r["kind"] == "machine"]


def machine_class(machine: str) -> str:
    """`robot` or `simulation`: the note of the machine in the table."""
    cls = names.note("machine", names.public("machine", machine))
    if cls not in names.public_names("machine_class"):
        raise names.UnknownName(f"machine {machine!r} has class {cls!r}, not a public machine class")
    return cls


def is_block_folder(p: Path) -> bool:
    return p.is_dir() and names.BLOCK_FOLDER_RE.fullmatch(p.name) is not None


def blocks(folder: Path) -> list[Path]:
    """The block folders inside a machine folder (or a folder of links to blocks), sorted by name. Any other entry
    that looks like a block in another spelling stops the reading."""
    out = []
    for p in sorted(Path(folder).iterdir()):
        if not p.is_dir() or p.name == LONG_SESSIONS:
            continue
        names.block_folder(p.name)          # UnknownName if it is not <date>_block<N>
        out.append(p)
    return out


def run_folders(block: Path) -> list[Path]:
    """The run folders of a block (`NN_<run type>`, the baseline included), sorted by name; the creation session is
    not a run. A folder with another name stops the reading."""
    out = []
    for p in sorted(Path(block).iterdir()):
        if not p.is_dir():
            continue
        if p.name in names.public_names("folder"):
            continue
        names.run_folder(p.name)            # UnknownName if the run type is not public
        out.append(p)
    return out


def long_sessions(machine_folder: Path) -> list[Path]:
    """The long recordings of a machine folder that are not blocks (none in a deposit that does not carry them)."""
    root = Path(machine_folder) / LONG_SESSIONS
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def graph_folder(root: Path, run: Path) -> Path | None:
    """The folder of `graphs/` that mirrors a run folder (or a long session) of the deposit, followed through the links
    of a block list; None when the deposit has none for it, as in a raw archive, where the graph stays inside the run
    folder."""
    root = Path(root).resolve()
    try:
        rel = Path(run).resolve().relative_to(root)
    except ValueError:
        return None
    p = root / GRAPHS / rel
    return p if p.is_dir() else None


def aggregates(run: Path) -> list[Path]:
    """The aggregated CSV of a run folder: traces/session_<stamp>/aggregated_000.csv, sorted."""
    return sorted(Path(run).glob("traces/*/aggregated_000.csv"))


# ---------------------------------------------------------------- readers: the point where data enters the code
def read_json(path: Path):
    """A JSON file of the deposit. With the local legacy table its keys and values are translated as the export
    translates them; the keys of the files the builder reads (CHECKED_JSON) must then all be public."""
    path = Path(path)
    obj = json.loads(path.read_text())
    fname = names.legacy("file", path.name) if names.has_legacy_names() else path.name
    obj = names.translate_json(obj, fname)
    if path.name in CHECKED_JSON:
        names.check_json_keys(obj, str(path.name))
    return obj


def read_aggregate(path: Path) -> pd.DataFrame:
    """An aggregated CSV: every column must be public, and so must every token of `attribution_source`. With the local
    legacy table the legacy columns, tokens and node names are translated first. Without it, an aggregate written by the
    collector (it has a column of `configs/schema/collector_names.tsv`) gets the public names of that table, and every
    other name is kept as it is: the aggregates of the deposit have only public names and are read unchanged."""
    df = pd.read_csv(path)
    if not names.has_legacy_names() and any(c in names.collector_map("column") for c in df.columns):
        return _collector_aggregate(df)
    if names.has_legacy_names():
        df = df.rename(columns={c: names.public("column", c, strict=False) for c in df.columns})
        if ATTRIBUTION in df.columns:
            att = df[ATTRIBUTION]
            df[ATTRIBUTION] = att.where(att.isna(), att.map(lambda v: names.attribution_source(v)
                                                           if isinstance(v, str) else v))
        if "node_name" in df.columns:
            nn = df["node_name"]
            df["node_name"] = nn.where(nn.isna(), nn.map(lambda v: names.node_name(v) if isinstance(v, str) else v))
    names.columns(df.columns)
    if ATTRIBUTION in df.columns:
        for v in df[ATTRIBUTION].dropna().unique():
            names.check_attribution_source(v)
    return df


def _collector_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """The aggregate of a session recorded by the collector, with the public names of configs/schema/collector_names.tsv:
    the two page-fault columns renamed and the tokens of `attribution_source` translated; node names and values as
    written. Then the same checks as every aggregate."""
    cmap = names.collector_map("column")
    df = df.rename(columns={c: cmap.get(c, c) for c in df.columns})
    if ATTRIBUTION in df.columns:
        att = df[ATTRIBUTION]
        df[ATTRIBUTION] = att.where(att.isna(), att.map(lambda v: names.collector_attribution_source(v)
                                                       if isinstance(v, str) else v))
    names.columns(df.columns)
    return df


def read_tsv(path: Path) -> list[dict]:
    """A TSV file of the deposit (blocks.tsv, runs.tsv, index.tsv, position_plan.tsv): comment lines skipped, every
    header public."""
    text = Path(path).read_text(encoding="utf-8")
    lines = [line for line in io.StringIO(text) if not line.startswith("#") and line.strip()]
    rows = [dict(r) for r in csv.DictReader(lines, delimiter="\t")]
    header = next(csv.reader(lines[:1], delimiter="\t"), [])
    for h in header:
        names.public("tsv_header", h)
    return rows


def blocks_table(root: Path) -> list[dict]:
    """blocks.tsv of the deposit, with machine, role and stratum checked."""
    rows = read_tsv(Path(root) / "blocks.tsv")
    for r in rows:
        names.public("machine", r["machine"])
        names.public("role", r["role"])
        names.public("stratum", r["stratum"])
    return rows


def runs_table(root: Path) -> list[dict]:
    """runs.tsv of the deposit, with machine, role, run type, family and outcome checked."""
    rows = read_tsv(Path(root) / "runs.tsv")
    for r in rows:
        names.public("machine", r["machine"])
        names.public("role", r["role"])
        names.run_folder(r["run"])
        names.public("run_type", r["type"])
        names.public("run_family", r["family"])
        names.public("run_outcome", r["outcome"])
    return rows


#: The reason_not_kept of runs.tsv for a run whose trace was never decoded: its aggregate is empty in every row, and
#: the deposit leaves it out.
EMPTY_AGGREGATE_REASON = ("the trace of this run was never decoded into its aggregate: the callback, publication and "
                          "take columns are empty in every row, so the aggregate is not deposited")


def empty_aggregate_runs(root: Path) -> frozenset:
    """(machine, block number, run folder) of the runs whose aggregate the deposit leaves out because it is empty in
    every row, as runs.tsv says; none without runs.tsv."""
    if not (Path(root) / "runs.tsv").is_file():
        return frozenset()
    return frozenset((r["machine"], int(r["block"]), r["run"]) for r in runs_table(root)
                     if r.get("reason_not_kept") == EMPTY_AGGREGATE_REASON)


def check_manifest(root: Path, only: list[str] | None = None) -> int:
    """Checks the sha256 of the files listed in MANIFEST.sha256 (all, or the ones under the given relative folders).
    Returns how many were checked; raises ValueError on the first mismatch."""
    root = Path(root)
    n = 0
    for line in (root / "MANIFEST.sha256").read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        rel = rel.strip().lstrip("*")
        if only is not None and not any(rel == o or rel.startswith(o.rstrip("/") + "/") for o in only):
            continue
        h = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        if h != digest:
            raise ValueError(f"{rel}: sha256 {h} differs from MANIFEST.sha256 {digest}")
        n += 1
    return n


def block_list(root: Path, out: Path, blocks_by_machine: dict[str, list[int]],
               extra: dict[str, list[Path]] | None = None) -> Path:
    """A folder of links to a selection of blocks, `out/<machine>/<block>`, to pass as --machines
    <machine>:<out>/<machine> to the dataset builders. The blocks are looked up in the machine folder of the deposit
    and in the extra folders given for that machine. A block that is not found, or found in two folders, stops."""
    root, out = Path(root), Path(out)
    for machine, numbers in blocks_by_machine.items():
        names.public("machine", machine)
        found: dict[int, list[Path]] = {}
        for folder in [root / machine] + [Path(x) for x in (extra or {}).get(machine, [])]:
            for b in blocks(folder):
                found.setdefault(names.block_number(b.name), []).append(b)
        for n in numbers:
            hits = found.get(int(n), [])
            if len(hits) != 1:
                raise FileNotFoundError(f"block {n} of {machine}: {len(hits)} folders ({[str(h) for h in hits]})")
            link = out / machine / hits[0].name
            link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(hits[0].resolve(), link)
    return out


# ---------------------------------------------------------------- the raw archive through the deposit layout
def archive_view(archive_root: Path, out: Path, blocks_by_machine: dict[str, list[int]]) -> Path:
    """A folder with the layout and the public names of the deposit whose files are links to the raw archive, for
    the given block numbers of each machine. It needs the local legacy table: the machine folders, the block and
    run folder names and the file names come from it. Only links are written, under `out`."""
    if not names.has_legacy_names():
        raise names.UnknownName(f"the raw archive can be read only with the local legacy table ({names.LEGACY_ENV})")
    archive_root, out = Path(archive_root), Path(out)
    folders = {}
    for old, new in names.legacy_map("machine_folder").items():
        folders[new] = archive_root / old
    for machine, numbers in blocks_by_machine.items():
        src_root = folders.get(machine)
        if src_root is None:
            raise names.UnknownName(f"no archive folder for machine {machine!r} in the local legacy table")
        dst_root = out / machine
        wanted = set(numbers)
        found = set()
        for b in sorted(src_root.iterdir()):
            public_block = names.block_folder(b.name, strict=False)
            n = names.block_number(public_block)
            if n is None or n not in wanted or not b.is_dir():
                continue
            found.add(n)
            _link_tree(b, dst_root / public_block, top=True)
        missing = wanted - found
        if missing:
            raise FileNotFoundError(f"blocks {sorted(missing)} of {machine} not found in {src_root}")
    return out


def _link_tree(src: Path, dst: Path, top: bool = False) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        name = p.name
        if p.is_dir():
            if top and names.RUN_FOLDER_RE.fullmatch(name):
                name = names.run_folder(name)
            elif top:
                name = names.public("folder", name, strict=False)
            _link_tree(p, dst / name)
        else:
            os.symlink(p, dst / names.public("file", name, strict=False))
