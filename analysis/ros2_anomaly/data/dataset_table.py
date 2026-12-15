"""Table III of the paper and the dataset counts of its text, from the block and run tables of the data deposit.

    python -m ros2_anomaly.data.dataset_table DEPOSIT
    python -m ros2_anomaly.data.dataset_table DEPOSIT --two-nodes

DEPOSIT is the folder of the deposit (it needs only `blocks.tsv` and `runs.tsv`; `--two-nodes` also reads the
aggregates of the development sessions of the TIAGo, unpacked as REPRODUCE.md says). The module uses the standard
library only.

- Sessions: the distinct sessions (`boot` in `blocks.tsv`) whose role is `development` or `held_out`; the sessions with
  randomly drawn targets (`pilot`) are not part of the dataset of Table III.
- Runs: the runs of those sessions that the analysis keeps (`kept_by_analysis` in `runs.tsv`), by family; the family
  `sham` is the fault-free run and `clean` the two-hour clean recording.
- Usable hours: the usable hours of the blocks (`hours_usable` in `blocks.tsv`); the hours recorded are
  `hours_recorded`.
- Injected faults: the kept runs of the four fault families (abrupt, creep, correlation, saturation).
- `--two-nodes`: the share of the rows of `/controller_manager` and `/laser` among the rows of the development
  sessions of the TIAGo (the threat to validity on the process columns of two nodes).
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

MACHINES = ("tiago", "tiago_pro", "simulation")
HEADER = ("TIAGo", "TIAGo Pro", "Simulation")
ROLES = ("development", "held_out")
FAMILIES = (("abrupt", "Abrupt runs"), ("creep", "Creep runs"), ("correlation", "Correlation runs"),
            ("saturation", "Saturation runs"), ("sham", "Fault-free runs"), ("clean", "Two-hour clean recordings"))
FAULT_FAMILIES = ("abrupt", "creep", "correlation", "saturation")
TWO_NODES = ("/controller_manager", "/laser")


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def table_iii(deposit: Path) -> dict:
    blocks = [b for b in read_tsv(deposit / "blocks.tsv") if b["role"] in ROLES]
    runs = [r for r in read_tsv(deposit / "runs.tsv") if r["role"] in ROLES and r["kept_by_analysis"] == "yes"]
    sessions, held_out, hours = defaultdict(set), defaultdict(set), Counter()
    for b in blocks:
        sessions[b["machine"]].add(b["boot"])
        if b["role"] == "held_out":
            held_out[b["machine"]].add(b["boot"])
        hours[b["machine"]] += float(b["hours_usable"])
    families = Counter((r["machine"], r["family"]) for r in runs)
    return dict(sessions={m: len(sessions[m]) for m in MACHINES}, held_out={m: len(held_out[m]) for m in MACHINES},
                families=families, hours=hours)


def two_nodes_share(deposit: Path) -> tuple[int, int]:
    """Rows of the two nodes and all rows of the aggregates of the development sessions of the TIAGo."""
    folders = [b["folder"] for b in read_tsv(deposit / "blocks.tsv") if b["machine"] == "tiago" and b["role"] == "development"]
    rows = two = 0
    for folder in folders:
        files = sorted((deposit / folder).glob("*/traces/session_*/aggregated_000.csv"))
        if not files:
            sys.exit(f"no aggregate under {deposit / folder}: unpack the development blocks first (REPRODUCE.md)")
        for f in files:
            with f.open(newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    rows += 1
                    two += row["node_name"] in TWO_NODES
    return two, rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("deposit", type=Path, help="folder of the data deposit")
    ap.add_argument("--two-nodes", action="store_true", help="also the share of the rows of the two nodes of the TIAGo")
    a = ap.parse_args(argv)
    missing = [f for f in ("blocks.tsv", "runs.tsv") if not (a.deposit / f).is_file()]
    if missing:
        print(f"{a.deposit}: no {' and no '.join(missing)}. DEPOSIT must be the folder of the deposit with blocks.tsv "
              "and runs.tsv at its root (REPRODUCE.md, What you need).", file=sys.stderr)
        return 2
    t = table_iii(a.deposit)
    width = 28
    print(f"{'':{width}}" + "".join(f"{h:>12}" for h in HEADER))
    print(f"{'Sessions':{width}}" + "".join(f"{t['sessions'][m]:>12}" for m in MACHINES))
    print(f"{'Held-out sessions':{width}}" + "".join(f"{t['held_out'][m]:>12}" for m in MACHINES))
    for family, label in FAMILIES:
        print(f"{label:{width}}" + "".join(f"{t['families'][(m, family)]:>12}" for m in MACHINES))
    print(f"{'Usable hours':{width}}" + "".join(f"{t['hours'][m]:>12.1f}" for m in MACHINES))
    faults = sum(t["families"][(m, f)] for m in MACHINES for f in FAULT_FAMILIES)
    print()
    print(f"sessions {sum(t['sessions'].values())}, usable hours {sum(t['hours'].values()):.1f}, "
          f"injected faults {faults}, held-out sessions {sum(t['held_out'].values())}")
    if a.two_nodes:
        two, rows = two_nodes_share(a.deposit)
        print(f"rows of {' and '.join(TWO_NODES)} in the development sessions of the TIAGo: {two} of {rows}, "
              f"{100 * two / rows:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
