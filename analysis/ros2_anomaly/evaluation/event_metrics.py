"""The meter of the launch, downstream of all the cells.

Every cell with the `__meter` placeholder writes the scalar per-window score of the runs of the calibration pool (the training boots) and of the judged runs, and on P0 also of the baselines of their blocks. Here, the same for everyone:
- clean data are only out of sample and without fault, in the same session: the `__pre` ends where the injection starts, so on P0 the reference is the first 60% of the `__pre` (the hold-out) and the rest is the clean data; on P1, and for the judged runs of Slow Drift, the whole part of the `__test` before the fault; for the Slow Drift pool, adapted on the __pre, the baselines with the ECDF that leaves the session out. The tail after the fault (more than 60 s after its end) and the false alarms on another session (the P0 baselines) are kept apart, never in the calibration;
- fault: the rows covered at least half by the declared interval; grey zone the rest;
- for every rule (S, K23, K36, CU; G for Slow Drift, the e-process firings with reset on a grid of thresholds) the threshold is calibrated on the clean data of the pool at 1 and 6 false episodes per clean hour. An episode is a maximal sequence of rows in alarm (with CU and G every firing), false if it starts in the clean data. Separately, the share of clean time spent in alarm;
- on the validation: catch per run (an episode starting in a row that ends after the fault start and starting within 30 s of its end), delay from the end of that row to the fault start, false alarms measured on the clean data, false alarms in the tail, and the sham catch: a fake fault of median duration placed at the start of each clean stretch, caught with the same rule. A model that catches the fake faults as often as the real ones does not see the fault, it sees the departure from the reference.

Usage:
  python -m ros2_anomaly.evaluation.event_metrics --wave <name>          # all the cells of the wave with the placeholder
  python -m ros2_anomaly.evaluation.event_metrics --file a.npz b.npz ...  # loose files
Output: meter_per_run.csv and meter_per_cell.csv in the tables folder of the wave (or --out).

The keys of the segment dicts built by ``segments`` ("run", "role", "base", "row_duration_s", "grid_thresholds", "a", "b", "fault_class", "type", "fault", "clean", "tail", "s", "t0", "t1", "G") are read by other modules (attribution, the bench scripts), and the keys of the per-cell and per-run rows are CSV columns: they keep their names.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.config import CAMPAIGN_DIR, RUNS_DIR, SCREENING_DATASETS_DIR

WAVES_ROOT = RUNS_DIR / "waves"
DATASET_ROOT = SCREENING_DATASETS_DIR
STEP_OUTPUTS = CAMPAIGN_DIR / "step_outputs"
NAME_FREE_OUTPUTS = CAMPAIGN_DIR / "name_free_outputs"

WINDOW_S = 10.0
MARGIN_AFTER = 60.0
CATCH_TOLERANCE = 30.0
FAULT_COVERAGE = 0.5
OPERATING_POINTS = (1.0, 6.0)
RULES = ("S", "K23", "K36", "CU")
QUANTILE_K_CU = 0.9

# The three classes (misura_fold.py:16, plus the Pro type corr_link_nodo_vero)
CORRELATION = {"callback_correlation", "corr_publish_ratio", "corr_cpu_per_message",
               "corr_thread_leak", "corr_broken_link", "corr_link_stack_node"}


# Machine saturation (PROGETTO_SATURAZIONE_20261023.md) is Slow Drift: a ramp of 25-35 minutes
SATURATION = {"saturate_cpu", "saturate_mem", "saturate_cpu_shadow", "saturate_mem_shadow"}


def fault_class(fault_type):
    if fault_type == "cpu_creep" or fault_type in SATURATION:
        return "Slow Drift"
    return "Broken Correlation" if fault_type in CORRELATION else "Step"


# ---------------------------------------------------------------- reading
def read(f):
    with np.load(f, allow_pickle=False) as z:
        d = {k: z[k] for k in ("run", "role", "window_id", "score")}
        if "grid_alarms" in z.files:
            d["G"] = z["grid_alarms"].astype(bool)
            d["grid_thresholds"] = z["grid_thresholds"].astype(float)
        info = json.loads(str(z["info"]))
    info["file"] = str(f)
    return d, info


def dataset_dir(dataset):
    """Slow Drift writes the dataset name, the other arms the path."""
    p = Path(dataset)
    return p if p.is_absolute() else DATASET_ROOT / p


def manifest(dataset):
    return json.loads((dataset_dir(dataset) / "manifest.json").read_text())["runs"]


P0_REFERENCE_SHARE = 0.6


def in_sample_windows(info, role, n_pre):
    """How many windows of the __test (from 0) are in sample. On P0 with the hold-out the reference is the
    first 60% of the __pre and the rest of the __pre is the out-of-sample clean data; in Slow Drift the pool
    is in sample for the whole __pre (the __pre of the training boots are the adaptation); on P1 the
    reference is the baseline and nothing of the __test is in sample."""
    p = str(info.get("protocol"))
    if p == "P0" and info.get("holdout", True):
        return int(np.ceil(P0_REFERENCE_SHARE * n_pre))
    if p == "P0":
        return n_pre
    if info.get("arm") == "slow_drift" and role == "calibration_pool":
        return n_pre
    return 0


def segments(d, info, man):
    """One stretch per run and per kind of rows: the __test of the run, and on P0 the baseline of its block."""
    stride = int(info["stride"] if info.get("arm") == "slow_drift" else info.get("stride", 1))
    out = []
    for r in np.unique(d["run"]):
        for role in np.unique(d["role"][d["run"] == r]):
            m = (d["run"] == r) & (d["role"] == role)
            base = role.endswith("_baseline")
            run_role = role.removesuffix("_baseline") if base else role
            mr = man.get(r)
            if mr is None and not base:
                raise SystemExit(f"{info['file']}: run {r} not in the manifest")
            if mr is not None and mr.get("sham"):
                continue
            w = d["window_id"][m].astype(int)
            o = np.argsort(w)
            w, s = w[o], d["score"][m].astype(float)[o]
            G = d["G"][m][o] if "G" in d else None
            t0 = (w - stride + 1) * WINDOW_S
            t1 = (w + 1) * WINDOW_S
            seg = {"run": r, "role": run_role, "base": base, "row_duration_s": stride * WINDOW_S,
                   "grid_thresholds": d.get("grid_thresholds")}
            if base:
                keep = np.ones(len(w), bool)
                seg.update(a=None, b=None, fault_class=None, type=None, fault=np.zeros(len(w), bool),
                           clean=np.ones(len(w), bool), tail=np.zeros(len(w), bool))
            else:
                a, b = float(mr["start_seconds"]), float(mr["end_seconds"])
                n_pre = int(mr["n_pre_windows"])
                keep = w >= in_sample_windows(info, run_role, n_pre)
                cov = np.clip(np.minimum(t1, b) - np.maximum(t0, a), 0, None) / (t1 - t0)
                seg.update(a=a, b=b, fault_class=fault_class(mr["anomaly_type"]), type=mr["anomaly_type"],
                           fault=cov >= FAULT_COVERAGE, clean=(cov == 0) & (t1 <= a),
                           tail=(cov == 0) & (t0 >= b + MARGIN_AFTER))
            for k in ("fault", "clean", "tail"):
                seg[k] = seg[k][keep]
            seg.update(s=s[keep], t0=t0[keep], t1=t1[keep], G=None if G is None else G[keep])
            if len(seg["s"]):
                out.append(seg)
    return out


# ---------------------------------------------------------------- rules
def alarms(r, rule, theta, k):
    if rule == "G":
        # theta is the index in the grid: higher, higher threshold
        if not np.isfinite(theta):
            return np.zeros(len(r["s"]), bool)
        return r["G"][:, int(theta)]
    x = np.where(np.isfinite(r["s"]), r["s"], -np.inf)
    above = x > theta
    if rule == "S":
        return above
    if rule in ("K23", "K36"):
        kk, n = (2, 3) if rule == "K23" else (3, 6)
        c = np.convolve(above.astype(int), np.ones(n, int))[:len(x)]
        return c >= kk
    # Page's CUSUM with reset at firing: without it, the statistic stays above threshold after the fault
    # and a stuck alarm would count a single episode
    s, out = 0.0, np.zeros(len(x), bool)
    v = np.log1p(np.maximum(np.where(np.isfinite(x), x, 0.0), 0.0))
    for i, vi in enumerate(v):
        s = max(0.0, s + vi - k)
        if s > theta:
            out[i] = True
            s = 0.0
    return out


def onsets(al, rule):
    """Episodes: the start of every sequence of rows in alarm; with CU and G, which reset, every firing."""
    if rule in ("CU", "G"):
        return np.where(al)[0]
    return np.where(al & ~np.r_[False, al[:-1]])[0]


def false_alarms_per_hour(segs, rule, theta, k, which="clean"):
    ep = hours = 0.0
    for r in segs:
        st = onsets(alarms(r, rule, theta, k), rule)
        ep += r[which][st].sum()
        hours += r[which].sum() * r["row_duration_s"] / 3600.0
    return ep / hours if hours > 0 else np.nan


def alarm_share(segs, rule, theta, k):
    n = d = 0
    for r in segs:
        al = alarms(r, rule, theta, k)
        n += (al & r["clean"]).sum()
        d += r["clean"].sum()
    return n / d if d else np.nan


def calibrate(segs, rule, k, point_value):
    """The lowest threshold that on the clean data of the pool gives at most `point_value` false episodes per clean hour."""
    if rule == "G":
        # with the reset the false alarms do not always decrease as the threshold grows: walk the whole grid
        for i in range(segs[0]["G"].shape[1]):
            if false_alarms_per_hour(segs, rule, i, k) <= point_value:
                return float(i)
        return np.inf
    if rule == "CU":
        cand = np.unique(np.r_[0.0, np.geomspace(1e-3, 1e5, 600)])
    else:
        v = np.concatenate([r["s"][r["clean"]] for r in segs])
        cand = np.unique(v[np.isfinite(v)])
    if cand.size == 0:
        return np.nan
    lo, hi = 0, len(cand) - 1
    if false_alarms_per_hour(segs, rule, cand[hi], k) > point_value:
        return np.inf
    while lo < hi:
        mid = (lo + hi) // 2
        if false_alarms_per_hour(segs, rule, cand[mid], k) <= point_value:
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo])


def judge(r, rule, theta, k):
    if not np.isfinite(theta):
        return False, np.nan
    st = onsets(alarms(r, rule, theta, k), rule)
    inside = [i for i in st if r["t1"][i] > r["a"] and r["t0"][i] <= r["b"] + CATCH_TOLERANCE]
    return bool(inside), (r["t1"][inside[0]] - r["a"]) if inside else np.nan


def sham_catch(clean_segs, rule, theta, k, duration):
    """Share of the clean stretches where a fake fault, placed at the start of the stretch, would be caught."""
    if not np.isfinite(theta) or not clean_segs:
        return np.nan
    caught = 0
    for r in clean_segs:
        st = onsets(alarms(r, rule, theta, k), rule)
        a = r["t0"][r["clean"]].min()
        caught += any(r["clean"][i] and r["t0"][i] <= a + duration + CATCH_TOLERANCE for i in st)
    return caught / len(clean_segs)


# ---------------------------------------------------------------- one cell
def evaluate_cell(f, manifest_cache):
    d, info = read(f)
    ds = info["dataset"]
    if ds not in manifest_cache:
        manifest_cache[ds] = manifest(ds)
    segs = segments(d, info, manifest_cache[ds])
    def pick(role):
        everything = [r for r in segs if r["role"] == role]
        bases = [r for r in everything if r["base"]]
        test = [r for r in everything if not r["base"]]
        # the clean data: the out-of-sample part of the __test before the fault (P0 with the hold-out, P1,
        # judged runs of Slow Drift); if there is none (Slow Drift pool) the baselines. The P0 baselines
        # stay a separate measurement, the false alarms on another session.
        pre = [r for r in test if r["clean"].any()]
        return test, (pre if pre else bases), (bases if pre else [])
    pool_test, pool_clean, _ = pick("calibration_pool")
    judged_test, judged_clean, judged_other = pick("judged")
    pool_all = pool_test + [r for r in pool_clean if r["base"]]
    judged_all = judged_test + [r for r in judged_clean if r["base"]]
    hours = lambda S: sum(r["clean"].sum() * r["row_duration_s"] for r in S) / 3600.0
    base = {k: info.get(k) for k in ("signature", "arm", "model", "protocol", "seed", "scalar")}
    # M12, M13, M16 with alpha: the pool is partly in the training, the threshold is not out of sample
    base["calibration_pool_in_sample"] = bool(info.get("calibration_pool_in_sample", False))
    base.update(dataset=dataset_dir(ds).name, subcell=info.get("subcell"), file=info["file"],
                clean_from=("baseline" if any(r["base"] for r in pool_clean) else "test prima del guasto")
                + (" / " + ("baseline" if any(r["base"] for r in judged_clean) else "test prima del guasto")),
                calibration_pool_clean_hours=hours(pool_all), clean_hours_val=hours(judged_all),
                tail_hours_val=sum(r["tail"].sum() * r["row_duration_s"] for r in judged_test) / 3600.0,
                n_calibration_pool=len(pool_test), n_judged=len(judged_test))
    if not pool_clean or not judged_test:
        return [dict(base, error="pulito del pozzo o giudicate vuoti")], []
    v = np.concatenate([r["s"][r["clean"]] for r in pool_all])
    v = v[np.isfinite(v)]
    k = float(np.quantile(np.log1p(np.maximum(v, 0)), QUANTILE_K_CU)) if v.size else 0.0
    duration = float(np.median([r["b"] - r["a"] for r in pool_test + judged_test]))
    cells, rows = [], []
    rules = ("G",) if pool_test[0]["G"] is not None else RULES
    for rule in rules:
        for point_value in OPERATING_POINTS:
            theta = calibrate(pool_all, rule, k, point_value)
            outcomes = [(r, *judge(r, rule, theta, k)) for r in judged_test]
            threshold = (float(pool_test[0]["grid_thresholds"][int(theta)]) if rule == "G" and np.isfinite(theta)
                         else theta)
            c = dict(base, rule=rule, point_value=point_value, threshold=threshold,
                     calibration_pool_false_alarms=false_alarms_per_hour(pool_all, rule, theta, k),
                     false_alarms_val=false_alarms_per_hour(judged_all, rule, theta, k),
                     false_alarms_tail_val=false_alarms_per_hour(judged_test, rule, theta, k, "tail"),
                     false_alarms_other_session_val=(false_alarms_per_hour(judged_other, rule, theta, k)
                                               if judged_other else np.nan),
                     calibration_pool_alarm_share=alarm_share(pool_all, rule, theta, k),
                     share_alarm_val=alarm_share(judged_all, rule, theta, k),
                     catch_sham_val=sham_catch(judged_clean, rule, theta, k, duration),
                     catches=sum(p for _, p, _ in outcomes),
                     median_delay_s=(np.nanmedian([x for _, p, x in outcomes if p])
                                        if any(p for _, p, _ in outcomes) else np.nan))
            # the catches expected by chance: a false alarm falls in the catch interval (fault duration + 30 s)
            # with probability 1 - exp(-lambda * duration), lambda the false alarms per hour measured on the
            # clean data of the pool. The yardstick does not know which node the alarm comes from: for long
            # faults (creep, 1,000-1,400 s) at one false alarm per hour chance is worth about 0.3 per run.
            lam = c["calibration_pool_false_alarms"] if np.isfinite(c["calibration_pool_false_alarms"]) else 0.0
            chance = {r["run"]: 1.0 - np.exp(-lam * (r["b"] - r["a"] + CATCH_TOLERANCE) / 3600.0)
                      for r in judged_test}
            c["expected_catches_per_chance"] = float(sum(chance.values()))
            c["catches_beyond_chance"] = c["catches"] - c["expected_catches_per_chance"]
            for cl in ("Step", "Broken Correlation", "Slow Drift"):
                sel = [p for r, p, _ in outcomes if r["fault_class"] == cl]
                c[f"catches_{cl}"] = sum(sel)
                c[f"run_{cl}"] = len(sel)
                c[f"chance_{cl}"] = float(sum(chance[r["run"]] for r, _, _ in outcomes if r["fault_class"] == cl))
            cells.append(c)
            for r, p, x in outcomes:
                rows.append(dict(signature=base["signature"], subcell=base["subcell"], rule=rule,
                                 point_value=point_value, run=r["run"], fault_class=r["fault_class"], type=r["type"],
                                 catch=p, delay_s=x))
    return cells, rows


def wave_files(wave):
    od = WAVES_ROOT / wave
    out = sorted((od / "outcomes" / "scores").glob("*.npz"))
    for line in (od / "plan.jsonl").read_text().splitlines():
        c = json.loads(line)
        if not (c.get("hyperparameters") or {}).get("__meter"):
            continue
        for root in (STEP_OUTPUTS, NAME_FREE_OUTPUTS):
            out += sorted((root / str(c.get("signature"))).glob("meter_scores*.npz"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", help="wave name")
    ap.add_argument("--file", nargs="*", help="loose score files")
    ap.add_argument("--out", help="output folder")
    a = ap.parse_args(argv)
    files = [Path(x) for x in (a.file or [])] or wave_files(a.wave)
    if not files:
        raise SystemExit("no score files")
    out = Path(a.out) if a.out else WAVES_ROOT / a.wave / "tables"
    out.mkdir(parents=True, exist_ok=True)
    cache, cells, rows = {}, [], []
    for i, f in enumerate(files):
        c, r = evaluate_cell(f, cache)
        cells += c
        rows += r
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(files)}", flush=True)
    pd.DataFrame(cells).to_csv(out / "meter_per_cell.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "meter_per_run.csv", index=False)
    print(f"{len(files)} files, {len(cells)} per-cell rows, in {out}")


if __name__ == "__main__":
    sys.exit(main())
