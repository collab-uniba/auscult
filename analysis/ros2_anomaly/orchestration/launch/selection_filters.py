"""The filter declared before the numbers for the selection of the launch: the pretrained family A out of the race.

The configurations of family A (Chronos 2, Toto and MOMENT: names that start with A1 to A7, also with the suffix of the
pools) leave every selection of the specialists. The filter reads the per-run and per-judgement tables of the meter,
writes filtered copies into a new folder and, next to them, a derived input of the meter, so that selection.py runs
unchanged on the copies: its check W3 wants every table among the outputs of a meter input, and the derived input
carries the sha256 of the filtered copies with those of the source tables and of filter.json.

No silent cuts. The filter must remove rows from both tables, otherwise it exits 1 without writing anything: a filter
that does not bite is not used as if it had bitten. filter.json lists every configuration removed and the rows removed
per table and per file.

Usage:
  python -m ros2_anomaly.orchestration.launch.selection_filters --without-family-a --per-run <csv...>
      --per-judgement <csv...> --meter-inputs <input_launch_meter.json...> --out <new folder>
  then selection.py on <folder>/per_run_filtered.csv, per_judgement_filtered.csv and input_launch_meter_filtered.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from ros2_anomaly.orchestration.launch.meter_tables import read_table

WRITTEN_BY = "ros2_anomaly/orchestration/launch/selection_filters.py"
FAMILY_A_PREFIXES = ("a1", "a2", "a3", "a4", "a5", "a6", "a7")
JUDGEMENT_KEYS = ["dataset", "configuration", "rule", "repetition", "machine", "schema", "outer_fold", "inner_fold",
                  "point_value", "protocol"]
RUN_KEYS = JUDGEMENT_KEYS + ["run", "role"]


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(files) -> pd.DataFrame:
    """The tables one after the other, with the service column _file (the source file), dropped before writing."""
    return pd.concat([read_table(f, low_memory=False).assign(_file=str(f)) for f in files], ignore_index=True)


def check_source(per_run, per_judgement, inputs) -> list:
    """The tables must be outputs of the meter (the check W3 of selection.py) and the inputs must carry the same
    assignment. Returns the documents of the inputs."""
    docs, outputs = [], {}
    for f in inputs:
        d = json.loads(Path(f).read_text())
        if "outputs" not in d:
            raise SystemExit(f"{f}: meter inputs without outputs")
        docs.append((f, d))
        for sha in d["outputs"].values():
            outputs[sha] = f
    for t in list(per_run) + list(per_judgement):
        if sha256(t) not in outputs:
            raise SystemExit(f"{t}: sha256 {sha256(t)} among the outputs of no given meter input: only tables written "
                             "by the meter are filtered")
    assignments = {(d.get("assignment") or {}).get("content_sha256") for _, d in docs}
    if len(assignments) != 1 or None in assignments:
        raise SystemExit(f"meter inputs with different or missing assignments: {sorted(map(str, assignments))}")
    return docs


def duplicates(d: pd.DataFrame, keys, name) -> None:
    k = [c for c in keys if c in d.columns]
    n = int(d.duplicated(k).sum())
    if n:
        raise SystemExit(f"{name}: {n} duplicate rows on the keys {k} (the same table given twice?)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The family A filter on the tables of the meter, before the selection")
    ap.add_argument("--per-run", nargs="+", required=True)
    ap.add_argument("--per-judgement", nargs="+", required=True)
    ap.add_argument("--meter-inputs", nargs="+", required=True, help="the input_launch_meter.json of the tables")
    ap.add_argument("--out", required=True, type=Path, help="new folder")
    ap.add_argument("--without-family-a", action="store_true", help="the configurations of family A out")
    ap.add_argument("--family-a-prefixes", nargs="+", default=list(FAMILY_A_PREFIXES))
    a = ap.parse_args(argv)

    if not a.without_family_a:
        print("no filter asked: --without-family-a", file=sys.stderr)
        return 2
    if a.out.exists() and any(a.out.iterdir()):
        print(f"{a.out} exists and is not empty: a new folder is needed", file=sys.stderr)
        return 2
    docs = check_source(a.per_run, a.per_judgement, a.meter_inputs)
    pr, pg = read(a.per_run), read(a.per_judgement)
    duplicates(pr, RUN_KEYS, "per run")
    duplicates(pg, JUDGEMENT_KEYS, "per judgement")
    report = {"written_by": WRITTEN_BY, "code_sha256": sha256(__file__),
              "filters": {"family_a": True},
              "input": {"per_run": {f: sha256(f) for f in a.per_run},
                        "per_judgement": {f: sha256(f) for f in a.per_judgement},
                        "meter_inputs": {f: sha256(f) for f in a.meter_inputs}},
              "family_a": {}}
    errors = []
    pref = tuple(p.lower() for p in a.family_a_prefixes)
    for name, d in (("per_run", pr), ("per_judgement", pg)):
        if "configuration" not in d.columns:
            raise SystemExit(f"{name} without the column configuration: the filter does not know what to remove")
        conf = d["configuration"].astype(str)
        hit = conf.str.lower().str.startswith(pref)
        removed = sorted(set(conf[hit]))
        per_file = {f: int(hit[d["_file"] == f].sum()) for f in sorted(set(d["_file"]))}
        report["family_a"][name] = {"prefixes": list(pref), "rows_before": int(len(d)), "rows_removed": int(hit.sum()),
                                    "configurations_removed": removed, "n_configurations_removed": len(removed),
                                    "rows_removed_per_file": per_file}
        print(f"family A {name}: removed {int(hit.sum())} rows out of {len(d)}, {len(removed)} configurations")
        for f, n in per_file.items():
            if not n:
                print(f"   WARNING: the filter removes nothing from {f}: check that family A is really absent there",
                      file=sys.stderr)
        if not hit.any():
            errors.append(f"the family A filter removes nothing from the table {name}: wrong prefixes?")
    pr = pr[~pr["configuration"].astype(str).str.lower().str.startswith(pref)].copy()
    pg = pg[~pg["configuration"].astype(str).str.lower().str.startswith(pref)].copy()
    if errors:
        for e in errors:
            print("ERROR: " + e, file=sys.stderr)
        print("No file written: a filter that does not bite is not used as if it had bitten.", file=sys.stderr)
        return 1

    a.out.mkdir(parents=True, exist_ok=True)
    f_run, f_jud = a.out / "per_run_filtered.csv", a.out / "per_judgement_filtered.csv"
    pr.drop(columns=["_file"]).to_csv(f_run, index=False)
    pg.drop(columns=["_file"]).to_csv(f_jud, index=False)
    report["output"] = {"per_run_filtered.csv": sha256(f_run), "per_judgement_filtered.csv": sha256(f_jud),
                        "per_run_rows": int(len(pr)), "per_judgement_rows": int(len(pg))}
    f_filter = a.out / "filter.json"
    f_filter.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    first = docs[0][1]
    derived = {
        "derived": True,
        "written_by": WRITTEN_BY,
        "test_mode": any(bool(d.get("test_mode") or (d.get("anchors") or {}).get("test_mode")) for _, d in docs),
        "assignment": first.get("assignment"),
        "outputs": {"per_run_filtered.csv": sha256(f_run), "per_judgement_filtered.csv": sha256(f_jud)},
        "filter_json_sha256": sha256(f_filter),
        "filters": report["filters"],
        "source_tables": dict(report["input"]["per_run"], **report["input"]["per_judgement"]),
        "source_inputs": [{"file": f, "sha256": sha256(f), "outputs": d.get("outputs"),
                           "attribution_mode": d.get("attribution_mode"), "anchors": d.get("anchors")}
                          for f, d in docs],
    }
    f_in = a.out / "input_launch_meter_filtered.json"
    f_in.write_text(json.dumps(derived, indent=1, sort_keys=True, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"written {f_run} ({len(pr)} rows), {f_jud} ({len(pg)} rows), {f_filter}, {f_in}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
