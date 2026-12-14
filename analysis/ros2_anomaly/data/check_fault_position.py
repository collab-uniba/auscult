#!/usr/bin/env python3
"""
Check of the anti-position protocol on a set of runs.

The anti-oracle protocol randomises WHEN the fault starts relative to the boot, and that defends against a detector
that looks at the wall clock: check_protocol.py checks that. It does not randomise WHERE the fault falls inside the
recording, and that is what matters for a metric that ranks the windows of ONE recording. A random delay moves the
onset and the end of the recording by the same amount when the tail after the fault is fixed: the two shifts cancel
out and the position stays almost constant. On runs recorded that way the segment always lasts 31 windows and always
ends 12 or 13 windows from the end: the stopwatch (the window index as score) reaches a VUS-PR of 0.70 and the
leave-one-fold-out positional oracle 1.00, without ever opening a metric matrix.

FOUR ACCEPTANCE CRITERIA of the recording protocol, to be run BEFORE analysing anything:

  (1) POSITION    standard deviation of the start fraction >= 0.15.
  (2) TAIL        the windows after the end of the segment must take at least 10 distinct values.
  (3) STOPWATCH   the stopwatch must stay within 0.05 of the constant null.
  (4) ORACLES     the two leave-one-FOLD-out positional oracles, the one on the fraction and the one on the distance
                  from the end, must stay below the declared threshold.

The threshold of criterion (4) is 0.60, and the recommended recipe does NOT reach it on the fraction: the choice is
between raising the threshold to 0.65 and paying for 47-minute recordings. --oracle-threshold raises it, and the value
used is printed at the head of the verdict, flagged as RAISED above 0.60: raising it is a decision, not a command-line
detail, and it must stay written next to the result. The floors are IMPORTED from positional_oracle.py and
positional_oracle_loo.py, not copied.

MODES.

  --dataset <ds>     judges the runs of a dataset built by build_dataset.py. On data recorded without the
                     anti-position protocol it must FAIL, exactly as check_protocol.py fails the data recorded without
                     the anti-oracle protocol: if it passes them, it is broken.
  --dry-run          records nothing and reads nothing: it draws N runs with the recipe of the fault catalogue, builds
                     their labels and applies the same four criteria. It tells how much a campaign costs BEFORE buying
                     it. The draws are made by `anomaly_injector.py`, imported: it is the only way for the dry run to
                     test the real recipe and not a paraphrase.
  --guarantees       checks the guarantees of the protocol (birth of the d30_* columns, death of the dummy node, clean
                     windows, survival) over the WHOLE draw interval and not only in the average case.
  --geometry <csv>   judges the measured geometry of a set of runs (posizione_segmenti.csv of the positional-oracle
                     lane), without rebuilding a dataset.

The injector and the fault catalogue keep the names of the recording schema: the plan keys, the position modes and
the sham key are written to disk, and this check reads them through the private name table (AUSCULT_LEGACY_NAMES), so
the dry run and the guarantees need it. The labels attesa, durata and coda enter the seed string of the injector and
are fixed names. The keys that only the catalogue has, and the keyword seme_master, keep the names the injector reads.

Usage:
    python -m ros2_anomaly.data.check_fault_position --dataset <dataset>
    python -m ros2_anomaly.data.check_fault_position --dry-run --n-runs 42 --targets configs/faults/tiago_pro.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.config import CONFIGS_DIR
from ros2_anomaly.data import names
from ros2_anomaly.evaluation import positional_oracle as op          # noqa: E402  safe_vus
from ros2_anomaly.evaluation import positional_oracle_loo as ol      # noqa: E402  fraction_template/tail_template

# ── The thresholds, declared here and not scattered in the code ─────────────
#
# Next to each, in parentheses, the value measured on runs recorded without the
# anti-position protocol: it is the number each of these thresholds must fail.
START_FRACTION_SD_THRESHOLD = 0.15   # 0.0172
MIN_TAIL_VALUES = 10                 # 2 (12 or 13 windows, always)
STOPWATCH_THRESHOLD = 0.05           # the stopwatch is 0.3262 above the null
ORACLE_THRESHOLD = 0.60              # 0.9997 (fraction) and 1.0000 (tail)

WINDOW_S = 10.0

# The position modes of the injector, by their public names.
POSITION_MODES = ("complete", "economical", "fixed")
# The three dimensions of a draw: the label that enters the seed string of the injector (a fixed name) and the option
# of this check that replaces its interval.
DIMENSIONS = (("attesa", "wait"), ("durata", "duration"), ("coda", "tail"))


# =====================================================================
# The names of the injector
# =====================================================================
def schema2(kind: str, public_name: str) -> str:
    """The name of the recording schema for a public name, from the private table: the injector and the fault
    catalogue write and read those. Without the table, or with a table that does not have it, the check stops."""
    for old, new in names.legacy_map(kind).items():
        if new == public_name:
            return old
    raise names.UnknownName(f"{kind} {public_name!r}: the injector uses the names of the recording schema"
                            + ("" if names.has_legacy_names() else f"; set {names.LEGACY_ENV} to read them"))


def plan_of(injector, cfg: dict) -> dict:
    """The plan the injector draws for one type, reduced to the three keys this check reads, by their public names."""
    raw = injector._probe_plan(cfg)
    return {k: raw[schema2("json_key", k)] for k in ("wait_s", "degradation_duration_s", "tail_s")}


def catalogue_type(run_type: str) -> str:
    """The name of a public run type in the fault catalogue (the same name when the two coincide)."""
    return names.legacy("run_type", run_type)


def public_type(name: str) -> str:
    """The public run type of a catalogue entry; an entry that no recording of the deposit has keeps the catalogue's
    name."""
    return names.public("run_type", name, strict=False)


# =====================================================================
# The four criteria, on a set of ready-made labels
# =====================================================================
def _floors(labels: dict) -> dict:
    """Stopwatch, null and the two LOO oracles, mean per fold then over folds.

    `labels` is {key: (0/1 vector, fold)}. The aggregation is that of the
    GENERAL TABLE and of the positional-oracle lane: mean inside the fold, then
    mean across the folds. The two oracles are leave-one-FOLD-out, that is no
    label of the same boot enters the template that judges a run: it is the
    most severe case and the only honest one.
    """
    per_fold: dict = defaultdict(lambda: defaultdict(list))
    for key, (y, fold) in labels.items():
        n = len(y)
        others = [yy for k, (yy, f) in labels.items() if f != fold]
        if not others:
            # A single fold: the template "of the other boots" does not exist
            # and making it up from the run itself would give an inflated oracle.
            others = [yy for k, (yy, f) in labels.items() if k != key]
        per_fold["stopwatch"][fold].append(
            op.safe_vus(np.arange(n, dtype=float), y))
        per_fold["null"][fold].append(op.safe_vus(np.ones(n), y))
        per_fold["fraction_oracle_loo"][fold].append(
            op.safe_vus(ol.fraction_template(others, n), y))
        per_fold["tail_oracle_loo"][fold].append(
            op.safe_vus(ol.tail_template(others, n), y))
    out = {}
    for name, folds in per_fold.items():
        means = [float(np.nanmean(v)) for v in folds.values()]
        out[name] = float(np.nanmean(means))
    out["n_folds"] = len(per_fold["stopwatch"])
    return out


def _geometry(labels: dict) -> pd.DataFrame:
    rows = []
    for key, (y, fold) in labels.items():
        pos = np.where(np.asarray(y) == 1)[0]
        if not len(pos):
            continue
        n = len(y)
        a, b = int(pos[0]), int(pos[-1])
        rows.append(dict(
            key=key, fold=fold, n_windows=n,
            onset=a, end=b, segment_windows=b - a + 1,
            start_fraction=a / (n - 1) if n > 1 else 0.0,
            windows_after_end=n - 1 - b,
            prevalence=(b - a + 1) / n))
    return pd.DataFrame(rows)


def judge(labels: dict, oracle_threshold: float) -> dict:
    """The four criteria on a set of runs. Returns outcome + numbers."""
    geo = _geometry(labels)
    floors = _floors(labels)
    sd = float(np.std(geo["start_fraction"], ddof=0))
    n_tail_values = int(geo["windows_after_end"].nunique())
    stopwatch_gap = float(floors["stopwatch"] - floors["null"])
    # Criterion (2) asks for 10 distinct values, but a terrain of 7 runs
    # cannot have more than 7 even with perfect randomisation: with fewer than
    # 10 runs the threshold becomes "all different", and the substitution is
    # written out next to the number instead of being made silently. On creeps
    # recorded without the protocol the criterion fails anyway (2 values over
    # 6 runs).
    tail_threshold = min(MIN_TAIL_VALUES, len(geo))
    tail_note = ("" if tail_threshold == MIN_TAIL_VALUES else
                 f", lowered from {MIN_TAIL_VALUES} because there are "
                 f"{len(geo)} runs: no more is possible")
    criteria = [
        dict(name="(1) position",
             measure=f"sd of the start fraction {sd:.4f}",
             threshold=f">= {START_FRACTION_SD_THRESHOLD:.2f}",
             passed=sd >= START_FRACTION_SD_THRESHOLD),
        dict(name="(2) tail",
             measure=f"{n_tail_values} distinct values of windows after the end",
             threshold=f">= {tail_threshold}{tail_note}",
             passed=n_tail_values >= tail_threshold),
        dict(name="(3) stopwatch",
             measure=f"stopwatch {floors['stopwatch']:.4f} against null "
                     f"{floors['null']:.4f} (gap {stopwatch_gap:+.4f})",
             threshold=f"|gap| <= {STOPWATCH_THRESHOLD:.2f}",
             passed=abs(stopwatch_gap) <= STOPWATCH_THRESHOLD),
        dict(name="(4) fraction oracle",
             measure=f"leave-one-fold-out fraction oracle "
                     f"{floors['fraction_oracle_loo']:.4f}",
             threshold=f"< {oracle_threshold:.2f}",
             passed=floors["fraction_oracle_loo"] < oracle_threshold),
        dict(name="(4) tail oracle",
             measure=f"leave-one-fold-out distance-from-end oracle "
                     f"{floors['tail_oracle_loo']:.4f}",
             threshold=f"< {oracle_threshold:.2f}",
             passed=floors["tail_oracle_loo"] < oracle_threshold),
    ]
    return dict(geometry=geo, floors=floors, criteria=criteria,
                passed=all(c["passed"] for c in criteria))


def print_verdict(title: str, outcome: dict, oracle_threshold: float) -> None:
    geo, floors = outcome["geometry"], outcome["floors"]
    print()
    print(f"== {title}")
    print(f"   {len(geo)} runs over {floors['n_folds']} folds")
    print(f"   oracle threshold used: {oracle_threshold:.2f}"
          + ("  <-- RAISED above 0.60, the threshold of the check: the "
             "decision must be written next to the result"
             if oracle_threshold > ORACLE_THRESHOLD + 1e-9 else ""))
    print()
    print("   " + "measured distribution".upper())
    for col, label in (("start_fraction", "start fraction"),
                       ("windows_after_end", "windows after the end"),
                       ("segment_windows", "segment length (win.)"),
                       ("n_windows", "total length (windows)"),
                       ("prevalence", "prevalence")):
        v = geo[col].astype(float)
        print(f"     {label:28s} mean {v.mean():8.4f}  sd {v.std(ddof=0):7.4f}"
              f"  min {v.min():8.2f}  max {v.max():8.2f}  distinct {v.nunique():3d}")
    print()
    print("   " + "acceptance criteria".upper())
    for c in outcome["criteria"]:
        state = "PASS" if c["passed"] else "FAIL"
        print(f"     [{state}] {c['name']:22s} {c['measure']}  (needs {c['threshold']})")
    print()
    print(f"   VERDICT: {'PASSED' if outcome['passed'] else 'FAILED'}")


# =====================================================================
# Mode 1: an already built dataset
# =====================================================================
def labels_from_dataset(dataset: Path, anti_oracle_only: bool) -> dict:
    """{terrain: {run: (labels, fold)}} for the corr runs and for the creeps.

    The two terrains are judged SEPARATELY and not in a single heap, because
    they are separate in the evaluation too: the Broken Correlation table
    evaluates on the corr runs and the Step and Slow Drift ones on the creeps,
    and a positional oracle measured on a union nobody evaluates is the floor
    of no number. The creeps also have a geometry of their own (segment of 121
    windows over 225-238) that, mixed with the corr, moves the floor in both
    directions.

    The selection and the labels come from the pipeline readers
    (remeasure_broken_correlation, evaluate_step) through
    positional_oracle_loo: the same path as the positional-oracle lane, so the
    numbers are comparable with those of that lane.
    """
    from ros2_anomaly.pipeline import remeasure_broken_correlation as rl                 # noqa: E402
    from ros2_anomaly.pipeline import evaluate_step as L1                   # noqa: E402
    from ros2_anomaly.pipeline import evaluate_broken_correlation_regimes as vlr           # noqa: E402

    et: dict = {}
    if anti_oracle_only:
        sel = rl.select_runs(dataset)
    else:
        sel = vlr.select_runs_r2(dataset)
    corr = ol.terrain_labels(dataset, sel)
    if corr:
        et["corr"] = corr
    _, creep = L1.select(dataset, anti_oracle_only)
    creep = [c for c in creep if c.get("tipo") == "cpu_creep"]
    if creep:
        e = ol.terrain_labels(dataset, creep)
        if e:
            et["creep"] = e
    return et


def read_manifest(dataset: Path) -> dict:
    """manifest.json of a dataset with public keys at the top level. With the private table loaded the legacy keys are
    translated; a key that is not a public dataset key stops the reading."""
    man = json.loads((dataset / "manifest.json").read_text())
    return {names.public("dataset_key", k): v for k, v in man.items()}


def negative_control(dataset: Path) -> str:
    """The recordings WITHOUT a fault, the negative control of the protocol.

    It is not a criterion that fails: it is a count, because without a label
    there is no VUS-PR to measure. It tells whether the campaign has the
    material for the negative control, and says so before and not after. The
    baselines are a FIXED 15 minutes long: they satisfy "without a fault" but
    not "with a length drawn from the same distribution", which is half of the
    criterion.
    """
    if not (dataset / "manifest.json").is_file():
        return "manifest missing: negative control cannot be checked"
    sess = read_manifest(dataset).get("sessions", {})
    baseline = [n for n in sess if "baseline" in n and not n.endswith("__pre")]
    total = len(baseline)
    tail = f" ({len(baseline)} fixed-length baselines)"
    if total >= 6:
        return (f"{total} recordings without a fault available{tail}: the "
                f"negative control can be done, but NONE has its length "
                f"drawn from the same distribution as the positives, so "
                f"the comparison also includes the recording length")
    return (f"only {total} recordings without a fault{tail}: the protocol "
            f"asks for at least 6 with a length drawn from the same "
            f"distribution")


# =====================================================================
# Mode 2: the dry run of the recipe
# =====================================================================
# The 0-200 s jitter of the wait. In the real collection every run is a
# different injector process, while in the dry run all the drawn runs live in
# the same process: `init_position` seeds the jitter from the master seed of
# the run, with a name of its own, at every call. Repeatability is a property
# of the real collection, and the dry run inherits it.


def twins_from_catalog(targets: dict) -> dict:
    """{dummy node type: [twins on a stack node]}, from the fault catalogue, by the catalogue's names.

    The table is not written here: it is in the catalogue, key `gemella_di` of
    each entry, and it is the same one run_block.sh reads. Two places that
    declare the same pair are two places that one day will say different
    things.
    """
    out: dict = {}
    for name, v in targets.items():
        if not isinstance(v, dict):
            continue
        probe = v.get("gemella_di")
        if probe:
            out.setdefault(str(probe), []).append(str(name))
    return out


def overt_faults_from_catalog(targets: dict) -> list[str]:
    """The overt faults on a stack node, from the fault catalogue, by the catalogue's names.

    As for the twins, the list is not written here: it is read from the key
    `famiglia: franco_nodo_vero`, which is the same one run_block.sh reads.

    THE SHAM RECORDING STAYS OUT, on purpose. The sham is in the same family
    because it is recorded with the same protocol and the same duration
    distribution, but it has no SEGMENT: it is the negative control. Giving it
    a geometry here would mean making up a label that will not exist in the
    data, and since its "segment" would fall where that of the overt faults
    falls, it would lower the positional floors for the wrong reason, that is
    it would inflate the verdict this file exists to give. The criterion that
    concerns it is another one and is already here: negative_control.
    """
    sham = schema2("json_key", "sham")
    return sorted(name for name, v in targets.items()
                  if isinstance(v, dict)
                  and v.get("famiglia") == "franco_nodo_vero"
                  and not v.get(sham))


def drawn_labels(targets: dict, types: list[str], n_run: int,
                 mode: str, seed: int,
                 runs_per_block: int, lead_s: float = 240.0,
                 with_twins: bool = False,
                 with_overt: bool = False) -> dict:
    """N runs drawn with the real recipe of the injector.

    The values are NOT regenerated here: `anomaly_injector` is called with the
    same master seed run_block.sh would use, so the dry run tests the recipe
    that would really be collected and not a paraphrase of it. The fold is the
    BLOCK, that is the boot, as in the real campaign.

    with_twins: a block is not made of dummy nodes only. Next to cpu_creep
    and corr_broken_link a twin on a stack node is recorded, which inherits
    from the dummy node the SAME THREE DRAWS with the same run seed: same wait,
    same duration, same tail to the tenth of a second, and hence the SAME
    GEOMETRY. For a judgement on position the two rows are therefore
    identical, and both must be counted, because the campaign contains both.

    The types are public run types; the keys of the labels carry the public
    type of every recording.
    """
    from ros2_anomaly.injection import anomaly_injector as injector      # noqa: E402

    # As run_block.sh passes it: the minutes of clean data that enter the
    # warm-up of the dummy node. In complete mode it changes nothing (the
    # drawn wait IS the total), in economical and fixed modes it is half of
    # the warm-up and forgetting it would shorten the recordings by 20 per
    # cent.
    injector._LEAD["s"] = float(lead_s)
    recording_mode = schema2("value", mode)

    twins = twins_from_catalog(targets) if with_twins else {}

    et: dict = {}
    for i in range(n_run):
        kind = types[i % len(types)]
        entry = catalogue_type(kind)
        block = i // runs_per_block
        # init_position also seeds the 0-200 jitter, deriving it from the
        # master: see the comment above. One drawn run, one master, one jitter.
        injector.init_position(recording_mode, targets, entry, seme_master=seed + i + 1)
        injector._LEAD["s"] = float(lead_s)
        plan = plan_of(injector, targets.get(entry, {}) or {})
        wait = float(plan["wait_s"])
        duration = float(plan["degradation_duration_s"])
        tail = plan["tail_s"]
        tail = float(tail) if tail is not None else 120.0
        # The same arithmetic as the collector: 10 s windows, the onset falls
        # in the window where the degradation starts, the end in the one where
        # it finishes. Validated on the true geometry of recorded runs (see
        # --geometry).
        n = int(round((wait + duration + tail) / WINDOW_S))
        i0 = int(wait // WINDOW_S)
        i1 = int((wait + duration) // WINDOW_S)
        i1 = min(i1, n - 1)
        if i0 >= i1 or n < 3:
            continue
        y = np.zeros(n, dtype=int)
        y[i0:i1 + 1] = 1
        et[f"{block:02d}__{i:03d}_{kind}"] = (y, f"block{block:02d}")
        # The twin on a stack node, IN THE SAME BLOCK: run_block.sh puts it
        # right after its dummy node, in the same invocation and hence in the
        # same boot, which here is the fold. Same label because same three
        # draws: it is what makes the comparison paired.
        for g in twins.get(entry, []):
            et[f"{block:02d}__{i:03d}_{public_type(g)}"] = (y.copy(), f"block{block:02d}")

    # ── THE OVERT FAULTS ON A STACK NODE ──
    #
    # They are not twins and copy nobody's label: they have their own three
    # draws, with their own intervals declared in the catalogue (wait
    # U(520,1200), duration from 15 to 90 seconds depending on the type, tail
    # U(60,600)). They are added AFTER the main loop, with a separate seed
    # stream, so that the seeds of the dummy node runs stay seed+i+1 and the
    # dry run without them reproduces character by character. They are
    # independent draws from the same intervals run_block.sh uses.
    #
    # The segment of an overt fault is 2-9 windows over a recording of 60-190:
    # it is the most different geometry of the block, while the other runs
    # have a segment covering 20 to 55 per cent of the recording.
    if with_overt:
        overt = overt_faults_from_catalog(targets)
        n_blocks = (n_run + runs_per_block - 1) // runs_per_block
        for block in range(n_blocks):
            for k, entry in enumerate(overt):
                kind = public_type(entry)
                master = seed + 100000 + block * 100 + k
                injector.init_position(recording_mode, targets, entry, seme_master=master)
                injector._LEAD["s"] = float(lead_s)
                plan = plan_of(injector, targets.get(entry, {}) or {})
                wait = float(plan["wait_s"])
                duration = float(plan["degradation_duration_s"])
                tail = plan["tail_s"]
                tail = float(tail) if tail is not None else 120.0
                n = int(round((wait + duration + tail) / WINDOW_S))
                i0 = int(wait // WINDOW_S)
                i1 = int((wait + duration) // WINDOW_S)
                i1 = min(i1, n - 1)
                if i0 > i1 or n < 3:
                    continue
                y = np.zeros(n, dtype=int)
                y[i0:i1 + 1] = 1
                et[f"{block:02d}__f{k:02d}_{kind}"] = (y, f"block{block:02d}")
    return et


def check_guarantees(targets: dict, types: list[str], mode: str,
                     n_draws: int, seed: int,
                     lead_s: float = 240.0) -> list[dict]:
    """The guarantees of the protocol, over the WHOLE draw interval.

    The average case does not check them: lengthening the tail also changes
    how long the dummy node lives after the fault, and shortening the wait
    moves the birth of the d30_* columns relative to the onset. Both things
    break at the EXTREMES, not in the middle, and an extreme that breaks a
    guarantee once in twenty is found out after the campaign is over.

    For each type n_draws runs are drawn and the WORST cases are reported, not
    the means:

      d30_birth - onset     check_protocol.py (a), needs >= 4 windows
      death - end           check_protocol.py (a), needs >= 4 windows
      clean windows         build_dataset --min-pre-windows, needs >= 12
      valid d30 in P0       support of the d30 in the run reference
      survival              the tail must stay within post_run_seconds
    """
    from ros2_anomaly.injection import anomaly_injector as injector      # noqa: E402
    import io                                # noqa: E402
    import contextlib                        # noqa: E402

    recording_mode = schema2("value", mode)
    rows = []
    for kind in types:
        entry = catalogue_type(kind)
        d30, death, pre, d30v, duration, tot, max_tail = [], [], [], [], [], [], 0.0
        post_run = float((targets.get(entry) or {}).get("post_run_seconds", 0.0))
        for k in range(n_draws):
            with contextlib.redirect_stderr(io.StringIO()):
                # init_position also seeds the 0-200 jitter from the master,
                # and does it again at every call: in economical and fixed
                # modes the wait IS 400 + jitter, so without a new jitter for
                # each draw the guarantees would be checked on a single wait
                # value instead of over the whole interval.
                injector.init_position(recording_mode, targets, entry, seme_master=seed + k)
                injector._LEAD["s"] = float(lead_s)
                p = plan_of(injector, targets.get(entry, {}) or {})
            a = float(p["wait_s"])
            dd = float(p["degradation_duration_s"])
            c = float(p["tail_s"]) if p["tail_s"] is not None else 120.0
            max_tail = max(max_tail, c)
            n = int(round((a + dd + c) / WINDOW_S))
            i0 = int(a // WINDOW_S)
            i1 = min(n - 1, int((a + dd) // WINDOW_S))
            # The d30_* are born 30 windows after the dummy node, which is born
            # with the recording: always at window 30.
            d30.append(abs(30 - i0))
            death.append((n - 1) - i1)
            pre.append(i0)
            d30v.append(max(0, i0 - 30))
            duration.append(i1 - i0 + 1)
            tot.append(n * WINDOW_S / 60.0)
        rows.append(dict(
            type=kind, mode=mode, n_draws=n_draws,
            min_d30_onset_distance=min(d30),
            min_death_end_distance=min(death),
            min_clean_windows=min(pre),
            min_valid_d30_in_p0=min(d30v),
            median_valid_d30_in_p0=int(np.median(d30v)),
            min_segment_windows=min(duration), max_segment_windows=max(duration),
            distinct_segment_windows=len(set(duration)),
            min_recording_minutes=round(min(tot), 1),
            mean_recording_minutes=round(float(np.mean(tot)), 1),
            max_recording_minutes=round(max(tot), 1),
            max_tail_s=round(max_tail, 1),
            post_run_seconds=post_run,
            survival_ok=bool(post_run <= 0
                             or max_tail <= post_run
                             - injector.SURVIVAL_MARGIN_S)))
    return rows


def print_guarantees(rows: list[dict]) -> bool:
    print()
    print("== guarantees of the protocol, checked over the WHOLE draw "
          "interval")
    all_ok = True
    for r in rows:
        checks = [
            ("d30 birth - onset", r["min_d30_onset_distance"], 4,
             "check_protocol (a)"),
            ("dummy node death - end", r["min_death_end_distance"], 4,
             "check_protocol (a)"),
            ("clean windows pre onset", r["min_clean_windows"], 12,
             "build_dataset --min-pre-windows"),
        ]
        print(f"   {r['type']}  (mode {r['mode']}, {r['n_draws']} draws)")
        for name, worst, minimum, source in checks:
            ok = worst >= minimum
            all_ok &= ok
            print(f"     [{'ok  ' if ok else 'FAIL'}] {name:26s} worst case "
                  f"{worst:4d}  needs >= {minimum:3d}   ({source})")
        ok = r["survival_ok"]
        all_ok &= ok
        print(f"     [{'ok  ' if ok else 'FAIL'}] {'dummy node survival':26s} "
              f"max tail {r['max_tail_s']:.0f}s against post_run_seconds "
              f"{r['post_run_seconds']:.0f}s")
        print(f"            valid d30 in the P0 reference: minimum "
              f"{r['min_valid_d30_in_p0']}, median "
              f"{r['median_valid_d30_in_p0']} (below 45 it is "
              f"a WARNING on a __pre reference, not a FAIL)")
        print(f"            segment from {r['min_segment_windows']} to "
              f"{r['max_segment_windows']} windows, "
              f"{r['distinct_segment_windows']} distinct values")
        print(f"            recording from "
              f"{r['min_recording_minutes']} to "
              f"{r['max_recording_minutes']} minutes, mean "
              f"{r['mean_recording_minutes']}")
    return all_ok


def labels_from_geometry(csv: Path, terrains: list[str]) -> dict:
    """The labels rebuilt from posizione_segmenti.csv of the positional-oracle lane (its column names).

    It is the TRUE geometry already measured, not a simulation: it serves both
    to run the criteria on recorded data and as a self-check of the
    measurement code (on 30 corr runs recorded without the anti-position
    protocol it gives stopwatch 0.7000, null 0.3737, tail oracle 1.0000).
    """
    d = pd.read_csv(csv)
    d = d[d["terreno"].isin(terrains)]
    et = {}
    for _, r in d.iterrows():
        n = int(r["n_finestre"])
        y = np.zeros(n, dtype=int)
        y[int(r["onset_ordinale"]):int(r["fine_ordinale"]) + 1] = 1
        et[str(r["run_id"])] = (y, str(r["fold"]))
    return et


# =====================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=None,
                    help="dataset built by build_dataset.py")
    ap.add_argument("--all-runs", action="store_true",
                    help="with --dataset: also judges the runs without the "
                         "anti-oracle protocol")
    ap.add_argument("--geometry", type=Path, default=None,
                    help="posizione_segmenti.csv already measured")
    ap.add_argument("--terrains", nargs="+", default=["r1_corr"],
                    help="with --geometry: which terrains to judge")
    ap.add_argument("--dry-run", action="store_true",
                    help="draws N runs with the recipe of the fault catalogue")
    ap.add_argument("--targets", type=Path,
                    default=CONFIGS_DIR / "faults/tiago_pro.yaml")
    ap.add_argument("--n-runs", type=int, default=42,
                    help="how many runs to draw in the dry run")
    ap.add_argument("--runs-per-block", type=int, default=6,
                    help="runs per boot, that is per fold")
    # Without --position-mode the mode declared by the catalogue applies, as
    # for the injector and for run_block.sh: a checker that judged by default a
    # recipe different from the one being collected would pass or fail a
    # protocol nobody is using.
    ap.add_argument("--position-mode", choices=POSITION_MODES, default=None)
    ap.add_argument("--seed", type=int, default=20260816)
    ap.add_argument("--types", nargs="+", default=[
        "callback_correlation", "corr_publish_ratio", "corr_cpu_per_message",
        "corr_thread_leak", "corr_broken_link", "cpu_creep"])
    ap.add_argument("--with-twins", action="store_true",
                    help="with --dry-run: adds to every block the twin "
                         "recordings on a stack node, which inherit from the "
                         "dummy node the same three draws and hence the same "
                         "geometry")
    ap.add_argument("--with-overt", action="store_true",
                    help="with --dry-run: adds to every block the overt-fault "
                         "recordings on a stack node, which are twins of "
                         "nothing and have three draws of their own")
    ap.add_argument("--guarantees", action="store_true",
                    help="checks the guarantees of the protocol (birth of the "
                         "d30, death of the dummy node, clean windows, "
                         "survival) over the WHOLE draw interval and not only "
                         "in the average case")
    ap.add_argument("--n-draws", type=int, default=4000,
                    help="with --guarantees: how many draws per type")
    ap.add_argument("--lead-s", type=float, default=240.0,
                    help="the seconds of clean data run_block.sh passes to "
                         "the injector as its lead. In complete mode it "
                         "changes nothing, in economical and fixed modes it "
                         "is half of the warm-up.")
    for _label, _option in DIMENSIONS:
        ap.add_argument(f"--{_option}", nargs=2, type=float, default=None,
                        metavar=("MIN", "MAX"),
                        help=f"with --dry-run or --guarantees: replaces the "
                             f"{_option} interval of the catalogue, to compare "
                             f"recipes before choosing one. It touches "
                             f"neither the catalogue nor any recording.")
    ap.add_argument("--post-run-s", type=float, default=None,
                    help="with the intervals above: raises "
                         "post_run_seconds, which is the survival ceiling "
                         "of the dummy node. A longer tail without this is "
                         "rejected, and rightly so.")
    ap.add_argument("--ignore-constraints", action="store_true",
                    help="ONLY in the dry run: also draws below the "
                         "minimums of anomaly_injector.py. It measures "
                         "how much a constraint costs, it is not for "
                         "collecting: the real collection rejects them anyway.")
    ap.add_argument("--oracle-threshold", type=float, default=ORACLE_THRESHOLD,
                    help=f"threshold of criterion (4). Default "
                         f"{ORACLE_THRESHOLD:.2f}, the one of the check. "
                         f"Raising it is a decision and it is flagged in the "
                         f"verdict.")
    ap.add_argument("--csv", type=Path, default=None,
                    help="writes the run-by-run geometry to this CSV")
    args = ap.parse_args(argv)

    if not (args.dataset or args.geometry or args.dry_run
            or args.guarantees):
        ap.error("--dataset, --geometry, --dry-run or --guarantees is needed")

    if args.position_mode is None and (args.dry_run or args.guarantees):
        from ros2_anomaly.injection import anomaly_injector as injector  # noqa: E402
        import yaml                          # noqa: E402
        try:
            _t = yaml.safe_load(args.targets.expanduser().read_text()) or {}
        except OSError:
            _t = {}
        args.position_mode = names.field_value(injector.default_mode(_t), "default position mode of the catalogue")

    outcomes = []
    guarantees_ok = True

    def targets_with_overrides() -> dict:
        import yaml                          # noqa: E402
        t = yaml.safe_load(args.targets.expanduser().read_text()) or {}
        gen = dict(t.get("protocollo_posizione") or {})
        changed = []
        for name, option in DIMENSIONS:
            v = getattr(args, option)
            if v is None:
                continue
            gen[f"{name}_s"] = [float(v[0]), float(v[1])]
            changed.append(name)
        if changed:
            t["protocollo_posizione"] = gen
            # The per-type override of the catalogue would win over the command
            # line, which is not what one expects when writing --tail. ONLY
            # the touched dimension is removed: changing the tail must not
            # silently erase the long wait of cpu_creep, which is there for
            # the calibration of the Slow Drift p-values and not for the
            # position.
            for k, v in t.items():
                if not isinstance(v, dict):
                    continue
                loc = v.get("protocollo_posizione")
                if isinstance(loc, dict):
                    for name in changed:
                        loc.pop(f"{name}_s", None)
                        if name == "coda":
                            loc.pop("coda_economico_s", None)
            print(f"   note: {', '.join(o for n, o in DIMENSIONS if n in changed)} replaced from the command "
                  f"line also where the catalogue had a per-type override; "
                  f"the other dimensions of the catalogue stay")
        if args.post_run_s is not None:
            for k, v in t.items():
                if isinstance(v, dict) and float(
                        v.get("post_run_seconds", 0.0)) > 0:
                    v["post_run_seconds"] = float(args.post_run_s)
        if args.ignore_constraints:
            from ros2_anomaly.injection import anomaly_injector as injector  # noqa: E402
            for name, _ in DIMENSIONS:
                injector.DRAW_MINIMUMS[name] = 0.0
            print("   note: --ignore-constraints active, the minimums of "
                  "anomaly_injector.py are off IN THIS TEST. The "
                  "real collection applies them anyway.")
        return t

    if args.dataset:
        ds = args.dataset.expanduser().resolve()
        terrains = labels_from_dataset(ds, not args.all_runs)
        if not terrains:
            print(f"no labelled run in {ds}", file=sys.stderr)
            return 2
        for name, et in terrains.items():
            e = judge(et, args.oracle_threshold)
            print_verdict(f"dataset {ds.name}, terrain {name}", e,
                          args.oracle_threshold)
            outcomes.append(e)
        print(f"\n   negative control: {negative_control(ds)}")

    if args.geometry:
        # One terrain at a time, as in the real evaluation: mixing the corr
        # and the creeps would give the floor of a set nobody evaluates.
        empty = True
        for terrain in args.terrains:
            et = labels_from_geometry(args.geometry.expanduser().resolve(),
                                      [terrain])
            if not et:
                continue
            empty = False
            e = judge(et, args.oracle_threshold)
            print_verdict(f"measured geometry, terrain {terrain}",
                          e, args.oracle_threshold)
            outcomes.append(e)
        if empty:
            print("no run in the requested terrains", file=sys.stderr)
            return 2

    if args.guarantees:
        targets = targets_with_overrides()
        rows = check_guarantees(targets, args.types, args.position_mode,
                                args.n_draws, args.seed,
                                args.lead_s)
        guarantees_ok = print_guarantees(rows)
        if args.csv:
            f = args.csv.with_name(args.csv.stem + "_guarantees.csv")
            pd.DataFrame(rows).to_csv(f, index=False)
            print(f"\n   guarantees per type: {f}")

    if args.dry_run:
        targets = targets_with_overrides()
        et = drawn_labels(targets, args.types, args.n_runs, args.position_mode,
                          args.seed, args.runs_per_block,
                          args.lead_s, args.with_twins,
                          args.with_overt)
        if not et:
            print("no run drawn", file=sys.stderr)
            return 2
        e = judge(et, args.oracle_threshold)
        duration = e["geometry"]["n_windows"].astype(float) * WINDOW_S / 60.0
        n_tot = len(et)
        pieces = []
        if args.with_twins:
            pieces.append("the twins on a stack node")
        if args.with_overt:
            pieces.append("the overt faults on a stack node")
        twins_label = (f", plus {' and '.join(pieces)} ({n_tot} "
                       f"recordings in all)" if pieces else "")
        print_verdict(
            f"dry run: {args.n_runs} runs, mode {args.position_mode}, "
            f"seed {args.seed}, targets {args.targets.name}"
            f"{twins_label}",
            e, args.oracle_threshold)
        print(f"   cost: mean recording {duration.mean():.1f} minutes "
              f"(from {duration.min():.1f} to {duration.max():.1f}), "
              f"{duration.sum() / 60.0:.1f} hours for {n_tot} recordings")
        outcomes.append(e)

    if args.csv and outcomes:
        pd.concat([e["geometry"] for e in outcomes]).to_csv(args.csv, index=False)
        print(f"\n   run-by-run geometry: {args.csv}")

    print()
    if all(e["passed"] for e in outcomes) and guarantees_ok:
        print("== position check: PASSED")
        return 0
    print("== position check: FAILED. On data recorded without the "
          "anti-position protocol it is the EXPECTED outcome, and it is the "
          "acceptance test of this checker: if it passed them it would be "
          "broken.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
