"""THE METRICS IN THE MLFLOW RUNS: after the meter and the attribution, every npz goes back to its run.

The runs are created by mlflow_tracking.py when the cell writes the file (worker or bench), with params, tags and artifacts but no measurements; here we measure and write. The run is found again from the cell signature (tag `signature`): for Slow Drift the subcell signature, which the ledger row carries, then that of the file (mlflow_tracking.find_run, strict: see below).

What is written, for every rule and point of the meter (keys `<rule>.<point>.<...>`, with the name of the point of mlflow_tracking.point_name: p1over6, p1over3, p1, p6 for 1/6, 1/3, 1 and 6 false alarms per hour; a key written as `p0.333333` is translated by mlflow_tracking.new_key / old_key / read_metric):
  from the meter       catches, chance, beyond chance, false alarms per hour, sham catch, delay per class
                       (E12 mode: s_E12_single_meter.evaluate_one, one boot left out at a time; metro mode:
                       event_metrics.evaluate_cell), with the same columns as the E12 or the meter table
  from the attribution per class (`.<class>.`) and overall (`.all.`), from the summary of attribution.py:
                       attributed catches at K=1 and K=5 by process and by name, their chance and the beyond
                       chance, the floors, the attributed sham catch; and from the table the rank of the
                       culprit (medians of the rank and of the normalised rank over the caught runs)
  saturation           (`.saturation.`) the outcome of the attributor: judged alarms, right answers, out of
                       the graph, process, no growth, attributed catch at K per node and per process
and as artifacts, in `metrics/`, the attribution table of the file, its summary and the meter rows. Nothing of attribution.py or event_metrics.py is touched: table, summary and boots are imported.

The tag `attribution_mode` says how the threshold of the attribution was calibrated: `boot` (one boot left out at a time, the E12 mode) or `five_folds` (threshold from the clean part of the other four folds, once the launch meter and the attribution have it); with the metro mode the tag is written only if given with --attribution-mode.

Launch mode: `--mode launch --meter <folders of the launch meter ...>` reads the outputs of the launch meter (orchestration/launch/meter.py: launch_meter_per_judgement.csv, launch_meter_per_run.csv, input_launch_meter.json) instead of redoing the meter, and pours every score file into the run of its cell. The run is found from the signature of the npz (mlflow_tracking.find_run) and is accepted only if repeat, seed and fold of the run match those of the npz and the repeat matches that of the configuration in the meter list; the npz must still have the sha256 written in the meter inputs. Otherwise the outcome row says why and nothing is written in the run. The tag attribution_mode comes from the meter inputs (key attribution_mode; for meter outputs without that key, from the attribution columns present in the rows), never from the environment. Metrics (outer scheme, sums over the five outer folds, per machine and in all):
  launch.<conf>.<rule>.<point>.<machine>.judgement.<measure>         false alarms per hour, sham catch, hours, runs, errors
  launch.<conf>.<rule>.<point>.<machine>.<class>.<measure>           runs, catches, chance, beyond chance, A(10),
                                                                     attributed catch at K=5, median VUS-PR
and among the artifacts, in metrics/, the rows of the file (outer and inner) of the two tables of the meter.

The run is looked up with the strict mlflow_tracking.find_run (only FINISHED; signature, file, seed, repeat and fold; none or more than one = error, never the most recent); the E12/metro mode refuses the npz files of the launch (with sha256_assignment or training_folds); outputs of the meter in test mode (inputs trial) and an environment outside test mode do not mix, in either direction; with PERIMETER_TEST_MODE=1 every tag written carries trial=1 and the outcome rows the column trial; in the launch the code fingerprint must be the frozen one (mlflow_tracking.require_fingerprint) before any work. The mode without attribution is written «none», as in the meter inputs.

The MLflow metric, tag and artifact names, the columns and status words of the outcome table and the texts of its disagreements are the interface that the readers of the launch use.

Usage:
  MLFLOW_TRACKING_URI=... python -m ros2_anomaly.tracking.mlflow_metrics --mode launch --meter <folders> [--dry] [--out d]
  MLFLOW_TRACKING_URI=... python -m ros2_anomaly.tracking.mlflow_metrics --npz <folders or file.npz ...>
      [--dataset C1_sim] [--mode E12|metro] [--attribution-mode five_folds|boot] [--out folder]
      [--dry]
A folder is read entirely (all the *.npz also in the subfolders). --dry computes and says which run would receive what, without writing to MLflow.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation import attribution as A
from ros2_anomaly.evaluation import event_metrics as meter
from ros2_anomaly.tracking import mlflow_tracking as TM

# The root of the code files whose md5 or sha256 goes into the tags attribution_md5, md5_meter_measure and
# launch_meter_sha256 (mlflow_tracking.CODE_FILES, by their old names): code, never data; the reference values
# belong to the English code.
_PACKAGE_DIR = Path(__file__).resolve().parents[1]

VERSION = "metrics_mlflow_20261103 v3"
SHORT_CLASS = TM.SHORT_CLASS
ATTRIBUTION_MODE_OF_MODE = {"E12": "boot", "meter": None}
# the meter columns that identify the row and are not measurements
NON_MEASURES = {"point_value", "seed", "file", "group", "model", "dataset", "rule", "signature", "subcell",
                "arm", "protocol"}


def short(x) -> str:
    x = str(x)
    return SHORT_CLASS.get(x, re.sub(r"[^a-z0-9]+", "_", x.lower()).strip("_") or "without_class")


def prefix(rule, point_value) -> str:
    """S.p1over3 for 1/3; mlflow_tracking.old_key gives the numeric form S.p0.333333."""
    return TM.key_base(rule, point_value)


def number(v):
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ------------------------------------------------------------------ the meter, in the two modes

_E12 = None


def meter_rows(f: Path, ds: str, mode: str) -> list:
    """The meter rows of a file, one per rule and point."""
    global _E12
    if mode == "meter":
        cells, _ = meter.evaluate_cell(f, {})
        return [c for c in cells if "rule" in c]
    if _E12 is None:
        from ros2_anomaly.bench import s_E12_single_meter as E                       # noqa: PLC0415
        _E12 = E
    # the boots from folds.json, the same source as measurement_bench.load that E12 uses (attribution.boots)
    if ds not in _E12.BOOT:
        _E12.BOOT[ds] = A.boots(ds)
    return _E12.evaluate_one((str(f), "riga:" + f.stem))


# ------------------------------------------------------------------ the metrics of a file

def file_metrics(m_rows: list, tab: pd.DataFrame, summ: pd.DataFrame) -> dict:
    out = {}
    for r in m_rows:
        b = prefix(r["rule"], r["point_value"])
        for k, v in r.items():
            if k in NON_MEASURES:
                continue
            x = number(v)
            if x is None:
                continue
            # the names of the E12 and meter tables, with the classes shortened (the same as the history runs)
            out[f"{b}.meter.{TM.meter_measure_name(k)}"] = x
    if summ is not None and len(summ):
        num = [c for c in summ.columns if c not in ("file", "model", "rule", "point_value", "fault_class")]
        for (rule, point_value), g in summ.groupby(["rule", "point_value"]):
            b = prefix(rule, point_value)
            for _, r in g.iterrows():
                for c in num:
                    x = number(r[c])
                    if x is not None:
                        out[f"{b}.{short(r['fault_class'])}.{c}"] = x
            for c in num:
                x = number(pd.to_numeric(g[c], errors="coerce").sum(min_count=1))
                if x is not None:
                    out[f"{b}.all.{c}"] = x
            for kk in A.KAPPA:
                if f"att_name_K{kk}" in g and f"chance_att_name_K{kk}" in g:
                    for _, r in g.iterrows():
                        x = number(r[f"att_name_K{kk}"] - r[f"chance_att_name_K{kk}"])
                        if x is not None:
                            out[f"{b}.{short(r['fault_class'])}.att_name_K{kk}_beyond_chance"] = x
    if tab is not None and len(tab):
        real = tab[tab.arm != "sham"] if "arm" in tab else tab
        for (rule, point_value), g in real.groupby(["rule", "point_value"]):
            b = prefix(rule, point_value)
            for cl, gc in list(g.groupby("fault_class")) + [("all", g)]:
                caught = gc[gc.catch == True]                     # noqa: E712
                for c in ("rank_proc", "name_rank", "rank_norm_proc", "name_norm_rank"):
                    if c in caught:
                        v = pd.to_numeric(caught[c], errors="coerce").dropna()
                        if len(v):
                            out[f"{b}.{short(cl)}.{c}_median"] = float(v.median())
                            out[f"{b}.{short(cl)}.{c}_n"] = float(len(v))
                if "delay_s" in caught:
                    v = pd.to_numeric(caught["delay_s"], errors="coerce").dropna()
                    if len(v):
                        out[f"{b}.{short(cl)}.median_delay_s"] = float(v.median())
            if "response_sat" in g:
                s = g[g.response_sat.notna()]
                if len(s):
                    p = f"{b}.saturation"
                    out[f"{p}.alarms"] = float(len(s))
                    for answer in (A.OUT_OF_GRAPH, "process", A.NO_GROWTH, "insufficient_data"):
                        out[f"{p}.response_{answer}"] = float((s.response_sat == answer).sum())
                    if "sat_correct" in s:
                        out[f"{p}.correct"] = float(pd.to_numeric(s.sat_correct, errors="coerce").fillna(0).sum())
                    for kk in A.KAPPA:
                        for c in (f"sat_att_proc_K{kk}", f"sat_att_node_K{kk}"):
                            if c in s:
                                out[f"{p}.{c[4:]}"] = float(
                                    pd.to_numeric(s[c], errors="coerce").fillna(0).sum())
                    for arm, gt in s.groupby("arm"):
                        out[f"{p}.{short(arm)}.alarms"] = float(len(gt))
                        if "sat_correct" in gt:
                            out[f"{p}.{short(arm)}.correct"] = float(
                                pd.to_numeric(gt.sat_correct, errors="coerce").fillna(0).sum())
    return out


# ------------------------------------------------------------------ launch mode: the outputs of the launch meter

def _as_bool(s):
    return s.astype(str).str.lower().isin(("true", "1", "1.0"))          # NaN -> "nan" -> false


def meter_attribution_mode(inputs: dict, per_run: pd.DataFrame):
    """(mode, source): from the meter inputs (A2 of the launch meter); for meter outputs without that key,
    from the columns: with att_proc_K5 the meter ran with --attribution, that is five_folds. The source texts go
    into the tag source_attribution_mode."""
    m = inputs.get("attribution_mode")
    if m:
        return (None if m == "none" else str(m)), "input_launch_meter.json"
    if "att_proc_K5" in per_run and per_run["att_proc_K5"].notna().any():
        return "five_folds", "attribution columns in the meter rows (output without the key)"
    return None, "no attribution in the meter rows"


def _fold_list(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            return v.strip()
    if isinstance(v, (list, tuple, np.ndarray)):
        return sorted(str(x) for x in v)
    return str(v)


def _same(a, b) -> bool:
    return str(a).strip() == str(b).strip()


def check_run(run, info: dict, repeats: set) -> list:
    """The disagreements between the run found by signature and the npz (and the repeat of the configuration). The
    texts go into the column state of the outcome table."""
    t = run.data.tags
    out = []
    npz_repeat = info.get("repetition", 0)
    if "repetition" in t and t["repetition"] != "" and not _same(t["repetition"], npz_repeat):
        out.append(f"repetition of the run {t['repetition']} against {npz_repeat} of the npz")
    if repeats and {str(int(r)) for r in repeats} != {str(npz_repeat)}:
        out.append(f"repetition {sorted(repeats)} in the list of the meter against {npz_repeat} of the npz")
    if "seed" in t and t["seed"] != "" and info.get("seed") is not None and not _same(t["seed"], info["seed"]):
        out.append(f"seed of the run {t['seed']} against {info['seed']} of the npz")
    npz_fold = _fold_list(info.get("training_folds", info.get("judged_folds")))
    if "fold" in t and t["fold"] != "" and npz_fold is not None and _fold_list(t["fold"]) != npz_fold:
        # the cell writes fold from the first field it finds among fold and judged_fold: both are accepted
        alt = _fold_list(info.get("judged_folds"))
        if _fold_list(t["fold"]) != alt:
            out.append(f"fold of the run {t['fold']} against {npz_fold} of the npz")
    return out


def _machine_name(m) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(m))


def launch_metrics(conf: str, gg: pd.DataFrame, rr: pd.DataFrame) -> dict:
    """The metrics of ONE configuration and ONE file from the outer rows of the launch meter."""
    out = {}
    g_ext = gg[gg.schema == "outer"]
    r_ext = rr[rr.schema == "outer"] if len(rr) else rr
    pre = f"launch.{conf}"
    for (rule, point_value), g in g_ext.groupby(["rule", "point_value"]):
        b = f"{pre}.{prefix(rule, point_value)}"
        for m, gm in list(g.groupby("machine")) + [("all", g)]:
            k = f"{b}.{_machine_name(m)}.judgement"
            hours = pd.to_numeric(gm.ore, errors="coerce").fillna(0).sum()
            ep = pd.to_numeric(gm.ep, errors="coerce").fillna(0).sum()
            stretches = pd.to_numeric(gm.stretches, errors="coerce").fillna(0).sum()
            shams = pd.to_numeric(gm.shams, errors="coerce").fillna(0).sum()
            err = gm.error.notna() & (gm.error.astype(str) != "") if "error" in gm else pd.Series(False, index=gm.index)
            for name, v in (("ore", hours), ("ep", ep), ("false_alarms_per_hour", ep / hours if hours else None),
                            ("sham_catch", shams / stretches if stretches else None), ("judgements", len(gm)),
                            ("errors", int(err.sum())), ("n_run", pd.to_numeric(gm.n_run, errors="coerce").fillna(0).sum()),
                            ("calibration_hours_min", pd.to_numeric(gm.get("calibration_hours"), errors="coerce").min()
                             if "calibration_hours" in gm else None)):
                x = number(v)
                if x is not None:
                    out[f"{k}.{name}"] = x
    if len(r_ext):
        for (rule, point_value), g in r_ext.groupby(["rule", "point_value"]):
            b = f"{pre}.{prefix(rule, point_value)}"
            for m, gm in list(g.groupby("machine")) + [("all", g)]:
                for cl, gc in list(gm.groupby("fault_class")) + [("all", gm)]:
                    k = f"{b}.{_machine_name(m)}.{short(cl)}"
                    caught = _as_bool(gc.catch)
                    chance = pd.to_numeric(gc.chance, errors="coerce").fillna(0)
                    v = {"run": len(gc), "catches": caught.sum(), "chance": chance.sum(),
                         "catches_beyond_chance": caught.sum() - chance.sum()}
                    if "A10" in gc:
                        a10 = _as_bool(gc.A10)
                        ca = pd.to_numeric(gc.get("chance_A10"), errors="coerce").fillna(0)
                        v.update(A10=a10.sum(), A10_beyond_chance=a10.sum() - ca.sum())
                    if "att_proc_K5" in gc and gc.att_proc_K5.notna().any():
                        att = _as_bool(gc.att_proc_K5)
                        catt = pd.to_numeric(gc.get("chance_att_proc_K5"), errors="coerce").fillna(0)
                        v.update(att_proc_K5=att.sum(), att_proc_K5_beyond_chance=att.sum() - catt.sum())
                    if "sat_correct" in gc and gc.sat_correct.notna().any():
                        v["n_sat_correct"] = _as_bool(gc.sat_correct).sum()
                    if "vus_pr" in gc:
                        vv = pd.to_numeric(gc.vus_pr, errors="coerce").dropna()
                        if len(vv):
                            v["vus_pr_median"] = vv.median()
                    delays = pd.to_numeric(gc.loc[caught, "delay_s"], errors="coerce").dropna() if "delay_s" in gc else []
                    if len(delays):
                        v["median_delay_s"] = float(np.median(delays))
                    for name, x in v.items():
                        x = number(x)
                        if x is not None:
                            out[f"{k}.{name}"] = x
    return out


# About 1,600 metrics per file, one 4 KB file each on the file store (6.4 MB for 86 KB of real data, 180 million files
# in the launch). In MLflow only the summary at the point 1/3 over the machines together, rule by rule; the whole
# detail, no number lost, in one table per run (artifact metrics/detail_metrics_<conf>.csv.gz). No downstream step
# reads the metrics of the runs (mlflow_tracking.read_metric has no callers): the test checks it.
SUMMARY_SUFFIXES = (".p1over3.all.judgement.false_alarms_per_hour", ".p1over3.all.judgement.errors",
                    ".p1over3.all.step.catches_beyond_chance", ".p1over3.all.step.att_proc_K5_beyond_chance",
                    ".p1over3.all.broken_correlation.catches_beyond_chance",
                    ".p1over3.all.broken_correlation.att_proc_K5_beyond_chance",
                    ".p1over3.all.slow_drift.A10_beyond_chance")


def launch_summary(met: dict) -> dict:
    """The summary metrics: at most 7 per rule, plus the inner judgements."""
    return {k: v for k, v in met.items() if k.endswith(SUMMARY_SUFFIXES) or k.endswith(".inner_judgements")}


def meter_in_test_mode(inputs: dict) -> bool:
    return bool(inputs.get("test_mode") or (inputs.get("anchors") or {}).get("test_mode"))


def main_launch(a) -> int:
    outcomes, failed = [], 0
    index = TM.run_index()                # One read of the store, not one per file
    out_dir = Path(a.out) if a.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    for folder in a.meter_dirs:
        folder = Path(folder)
        f_inp, f_judg, f_run = (folder / "input_launch_meter.json", folder / "launch_meter_per_judgement.csv",
                                folder / "launch_meter_per_run.csv")
        for f in (f_inp, f_judg, f_run):
            if not f.is_file():
                raise SystemExit(f"{folder}: {f.name} is missing, it is not an output of the launch meter")
        inp = json.loads(f_inp.read_text())
        if meter_in_test_mode(inp) != TM.in_test_mode():
            raise SystemExit(f"{folder}: meter output {'in' if meter_in_test_mode(inp) else 'outside'} test mode, "
                             f"environment {'in' if TM.in_test_mode() else 'outside'} test mode (PERIMETER_TEST_MODE): "
                             "they do not mix")
        from ros2_anomaly.orchestration.launch.meter import read_table      # noqa: PLC0415
        pg = read_table(f_judg, low_memory=False)
        pr = read_table(f_run, low_memory=False)
        att_mode, mode_source = meter_attribution_mode(inp, pr)
        inp_sha = TM.sha256_file(f_inp)
        print(f"{folder}: {len(pg)} judgements, {len(pr)} rows per run, attribution mode {att_mode} ({mode_source})",
              flush=True)
        for (conf, fg), gg in pg[pg.judgement_file.notna()].groupby(["configuration", "judgement_file"]):
            f = Path(str(fg))
            rr = pr[(pr.configuration == conf) & (pr.judgement_file == fg)] if len(pr) else pr
            row = dict(meter=str(folder), configuration=conf, file=str(f), attribution_mode=att_mode or "none",
                       test_mode=int(TM.in_test_mode()))
            try:
                expected = (inp.get("scores") or {}).get(str(f))
                current = TM.sha256_file(f)
                if expected is None or current != expected:
                    raise ValueError(f"the npz has sha256 {current}, the meter inputs {expected}: it is not the judged "
                                     "file")
                _, info = meter.read(f)
                signatures = TM.npz_signatures(info)
                row["signatures"] = " ".join(signatures)
                fold_alt = tuple(x for x in (info.get("training_folds"), info.get("judged_folds"))
                                 if x is not None) or None
                try:
                    run = TM.find_run(signatures, f, seed=info.get("seed"), repeat=info.get("repetition", 0),
                                      fold=fold_alt, index=index)
                except TM.RunNotFound as e:
                    row["state"] = f"run not found: {e}"[:300]
                    failed += 1
                    outcomes.append(row)
                    print(f"  RUN NOT FOUND  {conf} {f.name[:60]}: {e}", flush=True)
                    continue
                row["run_id"] = run.info.run_id
                dis = check_run(run, info, set(pd.to_numeric(gg.repetition, errors="coerce").dropna()))
                if dis:
                    row["state"] = "different run: " + "; ".join(dis)
                    failed += 1
                    outcomes.append(row)
                    print(f"  RUN MISMATCH  {conf} {f.name[:60]}: {'; '.join(dis)}", flush=True)
                    continue
                met = launch_metrics(conf, gg, rr)
                met[f"launch.{conf}.inner_judgements"] = float((gg.schema == "inner").sum())
                row["n_metrics"] = len(met)
                tag = {"mode_metrics": "launch", "version_metrics": VERSION,
                       "when_metrics": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "folder_launch_meter": str(folder.resolve()), "launch_meter_inputs_sha256": inp_sha,
                       "assignment_sha256_launch_meter": (inp.get("assignment") or {}).get("content_sha256", ""),
                       f"launch.{conf}.configuration": conf,
                       "attribution_mode": att_mode or "none", "source_attribution_mode": mode_source,
                       "attribution_md5": str(TM.md5_file(_PACKAGE_DIR / TM.CODE_FILES["attribution.py"])),
                       "launch_meter_sha256": str(TM.sha256_file(_PACKAGE_DIR / TM.CODE_FILES["launch_meter.py"]))}
                if a.dry_run:
                    row["state"] = "dry"
                    outcomes.append(row)
                    print(f"  dry run: {len(met)} metrics -> run {run.info.run_id[:12]}  {conf}", flush=True)
                    continue
                summary = launch_summary(met)
                summary.update(TM.plain_metrics(summary))      # The same columns for all the models
                tag["metrics_n_detail"] = len(met)
                tag["metrics_n_synthesis"] = len(summary)
                if not TM.log_metrics(run.info.run_id, summary, tag, force=True):
                    raise RuntimeError("log_metrics did not write (MLflow unreachable?)")
                from mlflow.entities import RunTag  # noqa: F401,PLC0415
                c = TM.client()
                with tempfile.TemporaryDirectory() as tmp:
                    name = re.sub(r"[^A-Za-z0-9_\-.@]+", "_", conf)
                    q = Path(tmp) / f"detail_metrics_{name}.csv.gz"
                    pd.DataFrame({"key": list(met), "value": list(met.values())}).to_csv(q, index=False)
                    c.log_artifact(run.info.run_id, str(q), artifact_path="metrics")
                    for suffix, d in (("per_judgement", gg), ("per_run", rr)):
                        q = Path(tmp) / f"launch_meter_{name}_{suffix}.csv.gz"   # Compressed, 2.8 MB per file
                        d.to_csv(q, index=False)
                        c.log_artifact(run.info.run_id, str(q), artifact_path="metrics")
                row["state"] = "written"
                print(f"  {len(met):5d} metrics -> run {run.info.run_id[:12]}  {conf}  {f.name[:50]}", flush=True)
            except Exception as e:                                  # noqa: BLE001
                row["state"] = f"error {type(e).__name__}: {e}"[:300]
                failed += 1
                print(f"  ERROR {conf} {f.name}: {e}", file=sys.stderr, flush=True)
            outcomes.append(row)
    if out_dir:
        pd.DataFrame(outcomes).to_csv(out_dir / "metrics_mlflow_outcomes.csv", index=False)
    print(f"{sum(1 for e in outcomes if e.get('state') == 'written')} files written, "
          f"{sum(1 for e in outcomes if e.get('state') == 'dry')} dry run, {failed} without a run, mismatched or in error",
          flush=True)
    return 1 if failed else 0


# ------------------------------------------------------------------ main

def files_from(arguments) -> list:
    result = []
    for x in arguments:
        p = Path(x)
        result += sorted(p.rglob("*.npz")) if p.is_dir() else [p]
    return [p.resolve() for p in result]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npz", nargs="+", default=None, help="folders or .npz files (modes E12 and metro)")
    ap.add_argument("--meter", nargs="+", default=None, dest="meter_dirs",
                    help="output folders of the launch meter (--mode launch)")
    ap.add_argument("--dataset", default=None, help="default: the one written in the info of each file")
    ap.add_argument("--mode", default="E12", choices=("E12", "meter", "launch"), dest="mode",
                    help="threshold calibration mode, or launch for the outputs of the launch meter")
    ap.add_argument("--attribution-mode", default=None, choices=TM.ATTRIBUTION_MODES, dest="attribution_mode",
                    help="default: boot with the E12 mode, no tag with the metro mode")
    ap.add_argument("--out", default=None, help="folder where the tables are also left (optional)")
    ap.add_argument("--dry", action="store_true", dest="dry_run", help="dry run: compute without writing to MLflow")
    a = ap.parse_args(argv)
    TM.require_fingerprint()                      # in the launch: frozen fingerprint, before any work
    if a.mode == "launch":
        if not a.meter_dirs or a.npz:
            ap.error("--mode launch needs --meter <folders of the launch meter> and not --npz")
        if a.attribution_mode:
            ap.error("--mode launch: the attribution mode comes from the outputs of the meter, not from the command line")
        return main_launch(a)
    if not a.npz:
        ap.error("--npz is required in the modes E12 and metro")

    att_mode = a.attribution_mode or ATTRIBUTION_MODE_OF_MODE.get(a.mode)
    files = files_from(a.npz)
    print(f"{len(files)} files, mode {a.mode}, MLflow {TM.uri()}", flush=True)
    per_ds: dict = {}
    launch = []
    for f in files:
        _, info = meter.read(f)
        if info.get("sha256_assignment") or info.get("training_folds") is not None:
            launch.append(f.name)
            continue
        ds = a.dataset or Path(str(info["dataset"])).name
        per_ds.setdefault(ds, []).append((f, info))

    if launch:
        raise SystemExit(f"mode {a.mode}: {len(launch)} launch npz files (sha256_assignment or training_folds), "
                         f"for example {launch[:3]}: they are poured in with --mode launch from the outputs of the launch meter")
    outcomes, failed = [], 0
    out_dir = Path(a.out) if a.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    for ds, items in per_ds.items():
        tab = A.table([f for f, _ in items], ds, mode=a.mode)
        summ = A.summary(tab) if len(tab) else pd.DataFrame()
        if out_dir:
            tab.to_csv(out_dir / f"attribution_{ds}.csv", index=False)
            summ.to_csv(out_dir / f"attribution_{ds}_per_cell.csv", index=False)
        for f, info in items:
            row = dict(file=str(f), dataset=ds, signatures=" ".join(TM.npz_signatures(info)))
            try:
                m_rows = meter_rows(f, ds, a.mode)
                t_f = tab[tab.file == str(f)] if len(tab) else tab
                r_f = summ[summ.file == str(f)] if len(summ) else summ
                met = file_metrics(m_rows, t_f, r_f)
                met["attributes"] = float(bool(len(t_f)) and str(t_f.attribution.iloc[0]) != A.NOT_ATTRIBUTED)
                try:
                    run = TM.find_run(TM.npz_signatures(info), f)
                except TM.RunNotFound as e:
                    row.update(n_metrics=len(met), state=f"run not found: {e}"[:300])
                    failed += 1
                    outcomes.append(row)
                    print(f"  RUN NOT FOUND  {f.name[:70]}: {e}", flush=True)
                    continue
                row.update(n_metrics=len(met), run_id=run.info.run_id)
                # several files in the same run (the Step on several protocols): the file name in front
                nf = [x for x in (run.data.tags.get("score_file") or "").split(";") if x]
                pref = "" if len(nf) <= 1 else f.stem + "."
                met = {pref + k: v for k, v in met.items()}
                row.update(signature_run=run.data.tags.get("signature"), experiment=run.info.experiment_id,
                           prefix=pref)
                if a.dry_run:
                    row["state"] = "dry"
                    outcomes.append(row)
                    continue
                from mlflow.entities import Metric, RunTag     # noqa: PLC0415
                c = TM.client()
                now = int(time.time() * 1000)
                mm = [Metric(TM._key(k), v, now, 0) for k, v in sorted(met.items())]
                for i in range(0, len(mm), TM.METRICS_BATCH):
                    c.log_batch(run.info.run_id, metrics=mm[i:i + TM.METRICS_BATCH])
                c.log_batch(run.info.run_id, tags=[
                    RunTag(pref + "mode_metrics", a.mode), RunTag(pref + "version_metrics", VERSION),
                    RunTag(pref + "when_metrics", time.strftime("%Y-%m-%d %H:%M:%S")),
                    RunTag(pref + "attribution_md5", str(TM.md5_file(_PACKAGE_DIR / TM.CODE_FILES["attribution.py"]))),
                    RunTag(pref + "md5_meter_measure", str(TM.md5_file(_PACKAGE_DIR / TM.CODE_FILES["meter.py"]))),
                    RunTag(pref + "attribution", str(t_f.attribution.iloc[0]) if len(t_f) else ""),
                    RunTag(pref + "point_keys", "p1over6 p1over3 p1 p6")]
                    + ([RunTag(pref + "attribution_mode", att_mode)] if att_mode else [])
                    + ([RunTag("test_mode", "1")] if TM.in_test_mode() else []))
                with tempfile.TemporaryDirectory() as tmp:
                    for name, d in ((f"{pref}table_attribution.csv", t_f),
                                    (f"{pref}attribution_per_cell.csv", r_f),
                                    (f"{pref}meter_{a.mode}.csv", pd.DataFrame(m_rows))):
                        p = Path(tmp) / name
                        d.to_csv(p, index=False)
                        c.log_artifact(run.info.run_id, str(p), artifact_path="metrics")
                row["state"] = "written"
                print(f"  {len(met):4d} metrics -> run {run.info.run_id[:12]} ({row['signature_run'][:16]})  "
                      f"{f.name[:60]}", flush=True)
            except Exception as e:                                  # noqa: BLE001
                row["state"] = f"error {type(e).__name__}: {e}"[:300]
                failed += 1
                print(f"  ERROR {f.name}: {e}\n{traceback.format_exc(limit=5)}", file=sys.stderr, flush=True)
            outcomes.append(row)
    if out_dir:
        pd.DataFrame(outcomes).to_csv(out_dir / "metrics_mlflow_outcomes.csv", index=False)
    print(f"{sum(1 for e in outcomes if e.get('state') == 'written')} files written, {failed} without a run or "
          f"in error", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
