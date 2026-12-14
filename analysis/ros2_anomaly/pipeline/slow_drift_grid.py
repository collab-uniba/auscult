#!/usr/bin/env python3
"""Grid of the Slow Drift arm on an already built bench.

WHY A DRIVER AND NOT NINE COMMAND-LINE LAUNCHES.
ros2_anomaly/pipeline/evaluate_slow_drift.py takes ONE calibration, ONE accumulation and ONE mode
per launch. The requested grid has nine combinations of them, and the command line
would redo the training of every model nine times. But training and scoring
depend only on (representation, model, seed): they look neither at the
calibration nor at the accumulation nor at the mode. Here training happens ONCE
and the result is passed to evaluate() with scores=..., which is exactly the
path already used inside curva() in the same file. Nine times fewer trainings,
same functions, no line of the repository touched.

Everything that matters is imported from evaluate_slow_drift:
load_models, train_and_score, evaluate, _accepts_seed. Nothing is copied.
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import time
import traceback
from pathlib import Path

from ros2_anomaly.compat import load_pickle
from ros2_anomaly.pipeline import evaluate_slow_drift as V  # noqa: E402


# THE NINE COMBINATIONS, as (mode, accumulation, calibration).
# The instantaneous mode does not run the accumulation stage, so the
# accumulation stays "historical": it is the same rule the command line of
# evaluate_slow_drift enforces with an explicit error, and here it is respected
# instead of writing a false label. For the same reason, with the instantaneous
# mode --threshold-per-series is not passed: it is an ACCUMULATION threshold and
# would be silently ignored.
def build_configurations(modes, accumulations, calibrations):
    conf = []
    for mode in modes:
        for boot in accumulations:
            if mode != "accumulated" and boot != "historical":
                continue
            for cal in calibrations:
                conf.append((mode, boot, cal))
    return conf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True, help="output CSV, written row by row")
    ap.add_argument("--failed", required=True, help="JSON of the failed cells")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--representations", nargs="*", default=["raw", "peer_relative"])
    ap.add_argument("--calibrations", nargs="*",
                    default=["historical", "peer_relative_anchor", "peer_relative_anchor_two_sided"])
    ap.add_argument("--accumulations", nargs="*", default=["historical", "mixture", "infinite"])
    ap.add_argument("--modes", nargs="*", default=["accumulated", "instantaneous"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 7, 42, 101])
    ap.add_argument("--quantile", type=float, default=0.999)
    ap.add_argument("--threshold-per-series", type=float, default=20.0)
    a = ap.parse_args()

    conf = build_configurations(a.modes, a.accumulations, a.calibrations)
    t_start = time.time()
    bench = load_pickle(open(a.bench, "rb"))
    man = json.load(open(Path(a.dataset) / "manifest.json"))["runs"]
    reg = V.load_models(a.models)
    print(f"bench loaded in {time.time() - t_start:.1f} s", flush=True)
    print(f"models: {list(reg)}", flush=True)
    print(f"configurations ({len(conf)}): {conf}", flush=True)
    print(f"seeds: {a.seeds}", flush=True)

    writer = None
    f_out = open(a.out, "w", newline="")
    failed: list[dict] = []
    n_ok = 0

    for rep in a.representations:
        data = bench[rep]
        for name, Base in reg.items():
            if V._accepts_seed(Base):
                variants = [(s, functools.partial(Base, seed=s)) for s in a.seeds]
            else:
                variants = [(None, Base)]
            for seed, Cls in variants:
                label = name if seed is None else f"{name}#{seed}"
                # ONE training only per (representation, model, seed)
                try:
                    tp = time.time()
                    scores = V.train_and_score(Cls, data)
                    dt_scores = time.time() - tp
                except Exception as e:  # noqa: BLE001
                    msg = f"{type(e).__name__}: {e}"
                    print(f"  {rep:7s} {label:26s} SCORING FAILED: {msg}", flush=True)
                    traceback.print_exc(limit=3)
                    for (mode, boot, cal) in conf:
                        failed.append(dict(representation=rep, model=name,
                                           seed=seed, mode=mode, accumulation=boot,
                                           calibration=cal, phase="score",
                                           error=msg))
                    continue
                print(f"  {rep:7s} {label:26s} scoring {dt_scores:7.1f}s "
                      f"(fit {scores['t_fit']:7.1f}s)", flush=True)
                # the nine combinations reuse the same scores
                for (mode, boot, cal) in conf:
                    sps = a.threshold_per_series if mode == "accumulated" else None
                    try:
                        tg = time.time()
                        r = V.evaluate(name, Cls, data, man, a.quantile, mode,
                                       20.0, cal, scores, threshold_per_series=sps,
                                       accumulation=boot)
                        dt_g = time.time() - tg
                    except Exception as e:  # noqa: BLE001
                        msg = f"{type(e).__name__}: {e}"
                        print(f"    {mode:11s} {boot:8s} {cal:24s} FAILED: {msg}",
                              flush=True)
                        failed.append(dict(representation=rep, model=name,
                                           seed=seed, mode=mode, accumulation=boot,
                                           calibration=cal, phase="judgement",
                                           error=msg))
                        continue
                    r["representation"] = rep
                    r["mode"] = mode
                    r["declared_accumulation"] = boot
                    r["calibration"] = cal
                    r["seed"] = seed
                    r["t_score_s"] = round(dt_scores, 1)
                    r["t_judgement_s"] = round(dt_g, 1)
                    if writer is None:
                        # the columns are fixed on the first successful row; the
                        # keys that only appear with the mixture are added here
                        # once and for all, so they are not lost later
                        fields = list(r) + [c for c in
                                            ("accumulation", "K_mixture", "restarts",
                                             "infinite_accumulation_stride", "weights",
                                             "threshold_per_series")
                                            if c not in r]
                        writer = csv.DictWriter(f_out, fieldnames=fields,
                                                extrasaction="ignore")
                        writer.writeheader()
                    writer.writerow(r)
                    f_out.flush()
                    n_ok += 1
                    print(f"    {mode:11s} {boot:8s} {cal:24s} "
                          f"creep {r['detected_creep']:>7s} "
                          f"AUC {str(r['auc_culprit']):>6s} "
                          f"pos {str(r['culprit_percentile']):>6s} "
                          f"lat {str(r['median_latency_s']):>7s} "
                          f"before {r['run_with_alarms_before']:>6s} "
                          f"({dt_g:.1f}s)", flush=True)
    f_out.close()
    json.dump(failed, open(a.failed, "w"), indent=1)
    print(f"\ncells succeeded {n_ok}, failed {len(failed)}, "
          f"total time {time.time() - t_start:.0f} s", flush=True)
    print(f"wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
