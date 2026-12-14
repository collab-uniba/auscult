"""The simple detector on the test road: the comparison rows of the tables of the held-out sessions.

The simple detector of every class is the Mahalanobis distance per node with the plain covariance: for the Step and the
Broken Correlation on the scores with the moving reference of 24 windows and the persistence rule K36, for the Slow
Drift on the scores of the protocol of the launch (P0) with the rule S. Each row is judged with the fixed thresholds of
the launch, learned per machine on the clean windows of every development recording of the row (the union of the
views of the development folds, in the order of their keys as text), and then applied to every recording of the road
one window at a time; the node is right when the culprit process is within the culprit rank limit
(configs/alarms/culprit_rank.yaml). To try the code, a development fold can play the road: the thresholds are then
learned on the training recordings of that fold.

The road is the bench folder of reproduce/test_boots.py (scores/<entry key>.pkl with the recordings, their groups and
their regime changes); the rows of the Step and of the Broken Correlation read the same bench file. Writes, in a new
folder: per_recording.csv.gz (columns of evaluation/episodes.recording_rows, with procedure and group), thresholds.json
and summary.json.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.alarms.bench import BenchData, Entry, FixedThresholds, apply, make_recording, read_bench_file
from ros2_anomaly.evaluation import culprit_rank
from ros2_anomaly.evaluation.episodes import judge_recording, recording_rows

PROCEDURE = "fixed_thresholds"
CONFIGURATION = "mahalanobis_node_plain"


@dataclass(frozen=True)
class SimpleRow:
    """A row of the simple detector: the unit id of the held-out tables and its entry of the bench."""
    unit: str
    fault_class: str
    rule: str
    reference: str

    @property
    def entry(self) -> Entry:
        return Entry(name=f"{CONFIGURATION}@{self.reference}.{self.rule}.{self.fault_class}", fault_class=self.fault_class,
                     configuration=CONFIGURATION, rule=self.rule, reference=self.reference)


ROWS = (SimpleRow("simple_step", "step", "K36", "moving24"),
        SimpleRow("simple_correlation", "broken_correlation", "K36", "moving24"),
        SimpleRow("simple_drift", "slow_drift", "S", "P0"))


def calibration_recordings(dev: BenchData, repetition, fold: int | None) -> list:
    """The development recordings the thresholds learn on: with fold None every recording of the views of the five
    folds once, in the order of the keys as text; otherwise the training recordings of that fold."""
    if fold is not None:
        return dev.view(repetition, fold)[0]
    every = {}
    for k in range(5):
        tr, ju = dev.view(repetition, k)
        for r in (ju if dev.supervised else tr + ju):
            every[r.key] = r
    return [every[i] for i in sorted(every, key=str)]


def road_order(doc: dict) -> list:
    """The keys of the recordings of the road in the order of the run names of the launch when every run is in its
    table, otherwise in the order of the names (as reproduce/test_boots.road_keys)."""
    from ros2_anomaly.reproduce.test_boots import road_keys
    return road_keys(doc["recordings"])[0]


def judge_row(row: SimpleRow, road: Path, development: Path, fold: int | None = None) -> tuple[pd.DataFrame, dict]:
    """One simple row on the road: the per-recording table and the thresholds per repetition and machine (the four
    thresholds of the nominal rates and the parameter of the rule)."""
    entry = row.entry
    dev = BenchData(entry, Path(development))
    ctx = dev.context()
    doc = read_bench_file(Path(road) / "scores" / f"{entry.key}.pkl")
    groups = doc.get("groups") or {}
    keys = road_order(doc)
    slow_drift = row.fault_class == "slow_drift"
    out, thresholds = [], {}
    for rep in dev.repetitions:
        m = FixedThresholds()
        m.fit([r.clean_view(bool(m.uses_nodes), bool(m.uses_reference)) for r in calibration_recordings(dev, rep, fold)], ctx)
        thresholds[str(rep)] = {mac: [float(v) for v in np.asarray(m.thresholds[mac][0], float)] + [float(m.thresholds[mac][1])]
                                for mac in ctx.machines}
        regs = [make_recording(("road", doc["recordings"][k]["run"]), doc["recordings"][k], entry, dev.attribution,
                               {doc["recordings"][k]["boot"]: doc["recordings"][k]["boot"]}) for k in keys]
        trigger = m.alarm_kind == "trigger"
        judged = [judge_recording(r.judged, apply(m, r), trigger, slow_drift) for r in regs]
        for y in recording_rows(entry.name, entry.fault_class, entry.reference, rep, -1 if fold is None else fold,
                                [r.judged for r in regs], judged):
            y.update(unit=row.unit, procedure=PROCEDURE, group=groups.get(y["run"]))
            out.append(y)
    return pd.DataFrame(out), thresholds


def judge(road: Path, development: Path, out: Path, fold: int | None = None, rows=ROWS,
          development_drift: Path | None = None) -> dict:
    """The simple rows of every class on the road; writes per_recording.csv.gz, thresholds.json and summary.json in a
    new folder out. development_drift: the development bench data of the Slow Drift when they are in another folder."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    tables, th = [], {}
    for row in rows:
        dev = development_drift if (row.fault_class == "slow_drift" and development_drift) else development
        R, t = judge_row(row, road, dev, fold)
        tables.append(R)
        th[row.unit] = t
    R = pd.concat(tables, ignore_index=True)
    R.to_csv(out / "per_recording.csv.gz", index=False)
    (out / "thresholds.json").write_text(json.dumps(th, indent=1) + "\n")
    summary = dict(mode="all_development" if fold is None else f"development_fold_{fold}", culprit_rank_limit=culprit_rank.limit(),
                   rows={r.unit: dict(entry=r.entry.name, bench_file=f"{r.entry.key}.pkl", recordings=int((R.unit == r.unit).sum()),
                                      faults=int(R[(R.unit == r.unit) & R.event.astype(bool)].shape[0])) for r in rows})
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reproduce.simple_rows", description=__doc__.split("\n")[0])
    ap.add_argument("--road", required=True, help="the bench folder of the road (scores/)")
    ap.add_argument("--development", required=True, help="the development bench data folder")
    ap.add_argument("--development-drift", default=None, help="the development bench data of the Slow Drift, if elsewhere")
    ap.add_argument("--fold", type=int, default=None, help="a development fold as the road, thresholds learned on the others")
    ap.add_argument("--out", required=True, help="a new folder")
    a = ap.parse_args(argv)
    print(json.dumps(judge(Path(a.road), Path(a.development), Path(a.out), a.fold,
                                  development_drift=Path(a.development_drift) if a.development_drift else None), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
