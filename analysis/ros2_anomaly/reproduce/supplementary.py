"""Supplementary development analyses of the paper: the creeps and the delays of the shortlists, and the fixed band on
a column of the culprit.

Extended judgement (``extended_judgement``): an entry of a shortlist is judged again fold by fold, with the same
training and judged recordings and the same procedure and reading as its judgement, and for every fault run of every
class (creeps included) the first alarm onset with the catch rule of the Step is read: the onset in the zone from the
start of the fault to 30 s after its end, its row, whether the node named there is right (the culprit rank limit of the
configuration), the delay, whether it falls in the recovery tail, the alarms in the tail, and whether the alarm is still
on at the end of the fault. The per-recording judgement of the same pass is returned beside it, to check that the pass
gives the judgement back.

From the extended rows: ``creeps`` counts the creeps (the slow rise inside a node, on /move_group or on a dummy node)
caught and caught with the right node per machine, target and point; ``class_delays`` the delay of the catches of the
class of the entry, median and quartiles over the runs caught with the right node.

Fixed band (``band_counts``): from the per-run effects of the development faults on the columns of the culprit, a run is
shown by a fixed band when some column of the detector set has at least half of its fault windows outside the band and
at most a tenth of its judged clean windows outside it; for the shadow saturations the columns of the machine.

Comparison rows (``comparison_counts``): the faults caught with the right node at the threshold set for one false
episode per hour, the faults, the false episodes there and the clean hours of a per-recording judgement, over the
machines and as means over the repetitions; the cells Detected and False per h of the development table.

Paired intervals of the Step (``paired_intervals``): the boots are resampled with replacement inside every machine
(one generator, the machines in the order tiago, tiago_pro, simulation, the boots in name order, 20,000 resamples); every
resample weighs the boots of every table the same way, and gives the area of every machine and their harmonic mean. The
first entry of the shortlist against the Mahalanobis baseline, both nested (in fold k the recordings of fold k judged by
the unit chosen without k), with the 95% percentile interval of the difference; and the gain of the procedure of the
shortlist over the fixed thresholds, the mean over the six entries of the difference of the harmonic means.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.alarms.bench import FOLDS, BenchData, Entry, NO_ATTRIBUTION
from ros2_anomaly.alarms.gate_and_scale import apply_with_warning, reading_states, suspensions
from ros2_anomaly.evaluation.area import harmonic_mean
from ros2_anomaly.evaluation.episodes import (TOLERANCE_S, equivalent_episodes, from_file_columns, judge_recording,
                                              read_recording_table, recording_rows)
from ros2_anomaly.evaluation.intervals import boot_sums, weighted_area
from ros2_anomaly.evaluation.operating_points import POINT_LABELS, WINDOW_SECONDS
from ros2_anomaly.reproduce.step import CSV_FLOAT, PROCEDURES

CREEP_TYPES = ("creep_stack_node", "cpu_creep")
TARGET_STACK, TARGET_DUMMY, TARGET_OUTSIDE = "stack_node", "dummy_node", "outside_graph"
MACHINE_ORDER = ("tiago", "tiago_pro", "simulation")
# the order of the per-machine and per-target rows of the creep table as published
CREEP_MACHINE_ORDER = ("simulation", "tiago", "tiago_pro")
CREEP_POINT_ORDER = ("p1", "p1over3", "p1over6", "p6")
ALL = "all"


def write_extended(table: pd.DataFrame, path: Path) -> None:
    """The extended rows (or the per-recording judgement of the same pass) with every digit of the floats."""
    table.to_csv(path, index=False, float_format=CSV_FLOAT)


def read_extended(path: Path, exact: bool = True) -> pd.DataFrame:
    """The extended rows written by the stage. The creep table was computed from the rows read back exactly, the delay
    table of the class from the rows read back with the default parser of pandas; both are kept so that the tables are
    the published ones."""
    return pd.read_csv(path, dtype={"machine": str}, float_precision="round_trip" if exact else None)


def run_type_of(run: str) -> str:
    """The run type from the name of the run (the bench keeps one type for the creeps on both targets)."""
    return re.sub(r"^.*__\d+_", "", str(run))


def target_of(run_type: str) -> str:
    return TARGET_STACK if "stack_node" in run_type else (TARGET_OUTSIDE if "shadow" in run_type else TARGET_DUMMY)


# ---------------------------------------------------------------------------------------------------- extended judgement
def extended_rows(rec, X, trigger: bool, names_nodes: bool) -> list[dict]:
    """X: (rows, points) alarm state of the reading. One row per point for a run with a fault."""
    j = rec.judged
    if j.long_clean or not (np.isfinite(j.start_s) and np.isfinite(j.end_s)):
        return []
    A = np.ascontiguousarray(np.asarray(X, bool).T)
    P = A.shape[0]
    on = A if trigger else (A & ~np.c_[np.zeros(P, bool), A[:, :-1]])
    t0, t1, a, b = j.t0, j.t1, j.start_s, j.end_s
    zone = (t1 > a) & (t0 <= b + TOLERANCE_S)
    zone_without_tail = (t1 > a) & (t0 < b)
    tail = t0 > b + TOLERANCE_S
    inside = (t0 >= a) & (t1 <= b)
    zone_s = float(min(b + TOLERANCE_S, t1[-1]) - max(a, t0[0])) if len(t0) else 0.0
    rows = []
    for jj, p in enumerate(POINT_LABELS):
        d = dict(point=p)
        i = np.flatnonzero(on[jj] & zone)
        if len(i):
            i = int(i[0])
            d.update(caught=True, right_node=bool(j.right_node[i]), delay=float(t1[i] - a), catch_t0=float(t0[i]), catch_t1=float(t1[i]),
                     in_tail=bool(t0[i] >= b), ends_after=bool(t1[i] > b))
        else:
            d.update(caught=False, right_node=False, delay=np.nan, catch_t0=np.nan, catch_t1=np.nan, in_tail=False, ends_after=False)
        i2 = np.flatnonzero(on[jj] & zone_without_tail)
        d.update(caught_without_tail=bool(len(i2)), right_node_without_tail=bool(len(i2) and j.right_node[int(i2[0])]))
        m = A[jj] & tail
        d.update(tail_episodes=float(m.sum()) if trigger else float(equivalent_episodes(m[None, :])[0]),
                 tail_onsets=int((on[jj] & tail).sum()), tail_alarm_rows=int(m.sum()))
        before = np.flatnonzero(t0 < b)
        d["alarm_at_fault_end"] = bool(A[jj, before[-1]]) if len(before) else False
        d["fault_share_in_alarm"] = float(A[jj, inside].mean()) if inside.any() else np.nan
        rows.append(d)
    common = dict(machine=j.machine, run=str(j.run), run_fault_class=j.fault_class, run_type=j.run_type, start_s=float(a), end_s=float(b),
                  near_death_s=float(j.near_death_s), fault_duration_s=float(b - a), zone_s=zone_s, tail_rows=int(tail.sum()),
                  tail_hours=float(tail.sum() * WINDOW_SECONDS / 3600.0), names_nodes=bool(names_nodes),
                  right_node_never=bool(not j.right_node.any()))
    return [dict(common, **d) for d in rows]


def extended_judgement(entry: Entry, data_folder: Path, procedure: str, parameters: dict | None = None,
                       reading: str = "only_if_wrong", name: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The entry judged again fold by fold with the procedure (fixed_thresholds or gate_and_scale) and the reading of
    its judgement (not_counted for the fixed thresholds); returns the per-recording judgement and the extended rows."""
    method_class = PROCEDURES[procedure]
    data = BenchData(entry, Path(data_folder))
    ctx = data.context()
    slow_drift = entry.fault_class == "slow_drift"
    changes = {str(k): int(c) for k, c in (data.doc.get("regime_changes") or {}).items()}
    names_nodes = data.attribution != NO_ATTRIBUTION
    base, ext = [], []
    for rep in data.repetitions:
        for k in range(FOLDS):
            training, judged = data.view(rep, k)
            m = method_class(**(parameters or {}))
            m.fit([r.clean_view(bool(m.uses_nodes), bool(m.uses_reference)) for r in training], ctx)
            trigger = m.alarm_kind == "trigger"
            counts = []
            for r in judged:
                if procedure == "gate_and_scale":
                    A, AV, SU, OP, _mute = apply_with_warning(m, r)
                    X = reading_states(A, AV, r.clean, suspensions(SU, OP, np.asarray(r.windows).astype(int), changes.get(str(r.run))))[reading]
                else:
                    from ros2_anomaly.alarms.bench import apply
                    X = np.ascontiguousarray(apply(m, r).T)
                counts.append(judge_recording(r.judged, np.ascontiguousarray(X.T), trigger, slow_drift))
                for x in extended_rows(r, X, trigger, names_nodes):
                    ext.append(dict(entry=name or entry.name, repetition=rep, fold=k, **x))
            base += recording_rows(name or entry.name, entry.fault_class, entry.reference, rep, k, [r.judged for r in judged], counts)
    return pd.DataFrame(base), pd.DataFrame(ext)


# ---------------------------------------------------------------------------------------------------- creeps and delays
def _quantile(x, k):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, k)) if len(x) else np.nan


def _truth(s: pd.Series) -> pd.Series:
    return s.map(lambda v: (str(v) == "True") if isinstance(v, str) else (bool(v) if v == v else False))


def creeps(extended: pd.DataFrame) -> pd.DataFrame:
    """The creeps of an entry per machine and target, per point, and over the machines and targets: creeps, caught,
    caught with the right node (when the entry names nodes), caught in the tail, delay of the catches."""
    E = extended.copy()
    for c in ("caught", "right_node", "in_tail", "names_nodes"):
        E[c] = _truth(E[c])
    E["kind"] = E.run.map(run_type_of)
    E = E[E.kind.isin(CREEP_TYPES)]
    E["target"] = E.kind.map(target_of)
    names = bool(E.names_nodes.iloc[0]) if len(E) else False
    groups = []
    for m in CREEP_MACHINE_ORDER:
        for t in (TARGET_DUMMY, TARGET_STACK):
            for p in CREEP_POINT_ORDER:
                groups.append(((m, t, p), E[(E.machine == m) & (E.target == t) & (E.point == p)]))
    groups += [((ALL, ALL, p), E[E.point == p]) for p in POINT_LABELS]
    groups += [((m, ALL, p), E[(E.machine == m) & (E.point == p)]) for m in MACHINE_ORDER for p in POINT_LABELS]
    rows = []
    for (m, t, p), g in groups:
        if not len(g):
            continue
        nr = g.repetition.nunique()
        delay = g.loc[g.caught, "delay"]
        rows.append(dict(machine=m, target=t, point=p, creeps=len(g) / nr, caught=g.caught.sum() / nr,
                         caught_right_node=(g.caught & g.right_node).sum() / nr if names else np.nan,
                         caught_in_tail=(g.caught & g.in_tail).sum() / nr, delay_median_s=_quantile(delay, 0.5),
                         delay_q1_s=_quantile(delay, 0.25), delay_q3_s=_quantile(delay, 0.75), names_nodes=names, repetitions=nr))
    return pd.DataFrame(rows)


def creeps_on_target(table: pd.DataFrame, target: str, column: str, point: str = "p1") -> float:
    """A column of creeps() summed over the machines for one target."""
    x = table[(table.machine != ALL) & (table.target == target) & (table.point == point)]
    return float(x[column].sum())


def class_delays(extended: pd.DataFrame, fault_class: str) -> pd.DataFrame:
    """The delay of the catches of the faults of the class of the entry (creeps left out), per machine and point: median,
    quartiles and maximum over the runs caught with the right node, every run and repetition once."""
    E = extended.copy()
    for c in ("caught", "right_node"):
        E[c] = _truth(E[c])
    E = E[(E.run_fault_class == fault_class) & ~E.run_type.astype(str).str.contains("creep")]
    rows = []
    for p in POINT_LABELS:
        for m in (ALL,) + MACHINE_ORDER:
            x = E[E.point == p] if m == ALL else E[(E.point == p) & (E.machine.astype(str) == m)]
            nrep = max(1, x.repetition.nunique())
            caught_any = x[x.caught]
            caught = x[x.caught & x.right_node]
            rr = caught.delay.to_numpy(float)
            rc = caught_any.delay.to_numpy(float)
            q = lambda v, k: float(np.percentile(v, k)) if len(v) else np.nan  # noqa: E731
            rows.append(dict(machine=m, point=p, faults=len(x) / nrep, caught=len(caught) / nrep, caught_any_node=len(caught_any) / nrep,
                             delay_median_s=q(rr, 50), delay_q1_s=q(rr, 25), delay_q3_s=q(rr, 75),
                             delay_max_s=float(rr.max()) if len(rr) else np.nan, delay_any_node_median_s=q(rc, 50)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------- the fixed band
# the thirteen columns per node that the step and broken-correlation detectors read, the six ratios, the machine columns
DETECTOR_COLUMNS = ("cb_count", "cb_max_us", "cb_mean_us", "cb_p95_us", "cb_p99_us", "cb_std_us", "cpu_pct_max", "cpu_pct_mean",
                    "invol_ctx_per_s", "num_threads_mean", "pub_count", "rss_mb_mean", "vol_ctx_per_s")
RATIO_COLUMNS = ("r_pub_cb", "r_cpu_cb", "r_p95_mean", "r_std_mean", "r_max_p95", "r_ictx_vctx")
MACHINE_COLUMNS = ("global_cpu_pct", "global_ram_pct", "global_ram_avail_mb", "load_avg_1m", "load_avg_5m")


def band_counts(per_run: pd.DataFrame, effects: pd.DataFrame, detector_columns=DETECTOR_COLUMNS, ratios=RATIO_COLUMNS,
                machine_columns=MACHINE_COLUMNS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs shown by a fixed band on a column of the culprit, per class and over all classes, on the detector columns
    alone and with the six ratios. per_run: one row per fault run (dataset, run, fault_class); effects: one row per
    run, place (target or machine) and column, with the share of fault windows (outside_fault) and of judged clean
    windows (outside_clean) outside the band. Returns the counts and the per-run table."""
    E = effects.copy()
    E["trivial"] = (E.outside_fault >= 0.5) & (E.outside_clean <= 0.10)
    with_ratios = list(detector_columns) + list(ratios)
    rows = []
    for (ds, run), q in E.groupby(["dataset", "run"], sort=True):
        info = per_run[(per_run.dataset == ds) & (per_run.run == run)].iloc[0]
        node = q[q.place == "target"]
        machine = q[q.place == "machine"]
        on_node = bool(len(node[node.column.isin(with_ratios)]))
        f_det = node[node.column.isin(list(detector_columns))] if on_node else machine[machine.column.isin(list(machine_columns))]
        f_all = node[node.column.isin(with_ratios)] if on_node else machine[machine.column.isin(list(machine_columns))]
        rows.append(dict(dataset=ds, run=run, fault_class=info.fault_class, on_node=on_node, shown=bool(f_det.trivial.any()),
                         shown_with_ratios=bool(f_all.trivial.any())))
    B = pd.DataFrame(rows)
    tot = B.groupby("fault_class").agg(runs=("run", "size"), shown=("shown", "sum"), shown_with_ratios=("shown_with_ratios", "sum"))
    tot.loc[ALL] = [len(B), int(B.shown.sum()), int(B.shown_with_ratios.sum())]
    return tot.reset_index(), B


def band_macros(counts: pd.DataFrame) -> dict:
    """\\AtwoBand<Class> and <Class>Tot: runs shown by a fixed band on the detector columns, and runs."""
    word = {"broken_correlation": "Corr", "slow_drift": "Drift", "step": "Step", ALL: "All"}
    out = {}
    for x in counts.itertuples():
        out[f"AtwoBand{word[x.fault_class]}"] = f"{int(x.shown)}"
        out[f"AtwoBand{word[x.fault_class]}Tot"] = f"{int(x.runs)}"
        out[f"AtwoBand{word[x.fault_class]}Ratios"] = f"{int(x.shown_with_ratios)}"
    return out


# ---------------------------------------------------------------------------------------------------- comparison rows
COMPARISON_POINT = "p1"
PLAIN_BASELINE = "mahalanobis_node_plain"


def read_judgement(path) -> pd.DataFrame:
    """A per-recording judgement as the stages write it, with the false episodes under the names of the core."""
    return from_file_columns(read_recording_table(path))


COMPARISON_CLASSES = {"step": "step", "correlation": "broken_correlation", "drift": "slow_drift"}


def check_frozen_rule(table: pd.DataFrame, fault_class: str) -> None:
    """A row of comparison is judged with the fixed thresholds and the rule frozen for that row (reproduce/simple_rows.py:
    K36 for the Step and the Broken Correlation, S for the Slow Drift); a judgement whose entry names another rule stops
    the command. The entry of the Slow Drift row (protocol of the launch) carries no rule and is not checked."""
    from ros2_anomaly.reproduce.simple_rows import CONFIGURATION, PROCEDURE, ROWS
    row = next(r for r in ROWS if r.fault_class == fault_class)
    if set(table.procedure.astype(str)) != {PROCEDURE}:
        raise SystemExit(f"{fault_class}: the row of comparison is judged with {PROCEDURE}, not {sorted(set(table.procedure))}")
    for entry in sorted(set(table.entry.astype(str))):
        if "@" in entry and entry.split(".")[:2] != [f"{CONFIGURATION}@{row.reference}", row.rule]:
            raise SystemExit(f"{fault_class}: the judgement is of {entry}; the row of comparison is "
                             f"{CONFIGURATION}@{row.reference}.{row.rule}, the frozen rule")


def comparison_counts(table: pd.DataFrame, point: str = COMPARISON_POINT) -> dict:
    """Per machine and over the machines: faults caught with the right node at `point`, faults, false episodes there and
    clean hours, each the sum over the recordings divided by the repetitions."""
    reps = table.repetition.nunique()
    out = {}
    for m in MACHINE_ORDER:
        g = table[table.machine.astype(str) == m]
        ev = g.event.astype(bool).to_numpy()
        out[m] = dict(caught_right_node=float(g[f"right_node_{point}"].to_numpy()[ev].astype(bool).sum() / reps),
                      faults=float(ev.sum() / reps), false_episodes=float(g[f"episodes_{point}"].to_numpy(float).sum() / reps),
                      clean_hours=float(g.clean_hours.to_numpy(float).sum() / reps))
    out[ALL] = {k: sum(out[m][k] for m in MACHINE_ORDER) for k in ("caught_right_node", "faults", "false_episodes", "clean_hours")}
    return out


def count_text(x: float) -> str:
    """A count as the tables print it: an integer, or a mean over the repetitions with at most two decimals."""
    if x != x:
        return "--"
    return f"{float(x):.2f}".rstrip("0").rstrip(".") if abs(float(x) - round(float(x))) > 1e-9 else str(int(round(float(x))))


def comparison_cells(counts: dict) -> tuple[str, str]:
    """The cells Detected (caught with the right node / faults) and False per h of a row."""
    c = counts[ALL]
    return f"{count_text(c['caught_right_node'])}/{count_text(c['faults'])}", f"{c['false_episodes'] / c['clean_hours']:.2f}"


# ---------------------------------------------------------------------------------------------------- paired intervals
INTERVAL_RESAMPLES = 20000
INTERVAL_SEED = 20261126
READING_OF = {"gate_and_scale": "only_if_wrong", "fixed_thresholds": "not_counted"}
STEP_REFERENCE = "moving24"


def step_unit_file(judgements: Path, model: str, rule: str, procedure: str) -> Path:
    """The per-recording judgement of a Step unit: the reading of the procedure (only if wrong for the method, not
    counted for the fixed thresholds)."""
    return Path(judgements) / f"{model}@{STEP_REFERENCE}.{rule}__{procedure}" / f"{READING_OF[procedure]}.csv.gz"


def parse_unit(text: str) -> tuple[str, str, str]:
    """'model#fingerprint|rule (procedure)' to (model, rule, procedure)."""
    unit, procedure = text.rsplit(" (", 1)
    configuration, rule = unit.split("|")
    return configuration.split("#")[0], rule, procedure.rstrip(")")


def nested_table(pieces) -> pd.DataFrame:
    """pieces: (fold k, judgement of the unit chosen without k); in fold k count the recordings of fold k."""
    T = pd.concat([R[R.fold == k] for k, R in pieces], ignore_index=True)
    if T.groupby("boot").fold.nunique().max() != 1:
        raise ValueError("a boot in two folds")
    if len({frozenset(R.repetition.unique()) for _, R in pieces}) != 1:
        raise ValueError("different repetitions in the units of the folds")
    return T


def boot_weights(boots: dict, resamples: int = INTERVAL_RESAMPLES, seed: int = INTERVAL_SEED) -> dict:
    """{machine: [resample, boot] multinomial counts}: one generator, the machines in the order of MACHINE_ORDER."""
    rng = np.random.default_rng(seed)
    return {m: rng.multinomial(len(boots[m]), np.full(len(boots[m]), 1 / len(boots[m])), size=resamples).astype(float)
            for m in MACHINE_ORDER if m in boots}


def resampled_areas(table: pd.DataFrame, boots: dict, W: dict) -> dict:
    """The areas of a table: per machine the observed area and one per resample, and the harmonic mean of the machines
    (observed, and per resample, NaN when a machine has no area)."""
    S = boot_sums(table)
    out = {}
    for m in MACHINE_ORDER:
        sums = S[m]
        idx = np.array([boots[m].index(a) for a in sums[0]])
        out[m] = (weighted_area(sums, np.ones(len(sums[0]))), np.array([weighted_area(sums, w) for w in W[m][:, idx]]))
    A = np.c_[[out[m][1] for m in MACHINE_ORDER]].T
    H = np.array([harmonic_mean(a) for a in A])
    H[np.isnan(A).any(1)] = np.nan
    out["harmonic"] = (harmonic_mean([out[m][0] for m in MACHINE_ORDER]), H)
    return out


def _interval(d) -> tuple[float, float, int]:
    ok = np.isfinite(d)
    return float(np.percentile(d[ok], 2.5)), float(np.percentile(d[ok], 97.5)), int(ok.sum())


def paired_difference(a: dict, b: dict) -> dict:
    """Difference of the harmonic areas of two resampled tables, in points, with the 95% percentile interval."""
    d = 100 * (a["harmonic"][1] - b["harmonic"][1])
    low, high, valid = _interval(d)
    pa, pb = 100 * a["harmonic"][0], 100 * b["harmonic"][0]
    return dict(area_a=pa, area_b=pb, difference=pa - pb, low=low, high=high, valid_resamples=valid)


def mean_paired_difference(A: list, B: list) -> dict:
    """The mean over pairs (A[i] against B[i]) of the difference of the harmonic areas; a resample counts only when every
    table has all its machines."""
    Ha = np.array([x["harmonic"][1] for x in A])
    Hb = np.array([x["harmonic"][1] for x in B])
    d = 100 * (Ha - Hb).mean(0)
    d[~(np.isfinite(Ha).all(0) & np.isfinite(Hb).all(0))] = np.nan
    low, high, valid = _interval(d)
    pa = float(np.mean([100 * x["harmonic"][0] for x in A]))
    pb = float(np.mean([100 * x["harmonic"][0] for x in B]))
    return dict(area_a=pa, area_b=pb, difference=pa - pb, low=low, high=high, valid_resamples=valid)


def paired_intervals(judgements: Path, complete_table: pd.DataFrame, shortlist: pd.DataFrame,
                     resamples: int = INTERVAL_RESAMPLES, seed: int = INTERVAL_SEED) -> pd.DataFrame:
    """The first entry of the Step shortlist against the Mahalanobis baseline, both nested, and the gain of the
    procedure of the shortlist over the fixed thresholds on its six entries, from the per-recording judgements of the
    Step stage (`judgements`), its complete table (units in the folds, procedure) and its shortlist (model, rule)."""
    full = complete_table.set_index("model")

    def nested(model):
        pieces = []
        for k, u in enumerate(str(full.loc[model, "units_in_folds"]).split(";")):
            pieces.append((k, read_judgement(step_unit_file(judgements, *parse_unit(u)))))
        return nested_table(pieces)

    first = str(shortlist.model.iloc[0])
    tables = {"first_nested": nested(first), "plain_nested": nested(PLAIN_BASELINE)}
    gated, fixed = [], []
    for x in shortlist.itertuples():
        procedure = str(full.loc[x.model, "procedure"])
        tables[f"list_{x.place}"] = read_judgement(step_unit_file(judgements, x.model, x.rule, procedure))
        tables[f"fixed_{x.place}"] = (tables[f"list_{x.place}"] if procedure == "fixed_thresholds" else
                                      read_judgement(step_unit_file(judgements, x.model, x.rule, "fixed_thresholds")))
        gated.append(f"list_{x.place}")
        fixed.append(f"fixed_{x.place}")
    boots = {m: sorted({b for T in tables.values() for b in T[T.machine.astype(str) == m].boot.unique()}) for m in MACHINE_ORDER}
    W = boot_weights(boots, resamples, seed)
    R = {k: resampled_areas(T, boots, W) for k, T in tables.items()}
    rows = [dict(comparison="first entry minus the Mahalanobis baseline, nested", a=first, b=PLAIN_BASELINE,
                 **paired_difference(R["first_nested"], R["plain_nested"])),
            dict(comparison="gain of the procedure of the shortlist over the fixed thresholds, mean of the six entries",
                 a="+".join(shortlist.model.astype(str)), b="+".join(shortlist.model.astype(str)),
                 **mean_paired_difference([R[k] for k in gated], [R[k] for k in fixed]))]
    out = pd.DataFrame(rows)
    out["boots"] = sum(len(v) for v in boots.values())
    out["resamples"] = resamples
    return out


def signed(x: float, digits: int = 1) -> str:
    """A number for the text: a minus sign in math mode."""
    s = f"{x:.{digits}f}"
    return "$-$" + s[1:] if s.startswith("-") else s


def interval_macros(intervals: pd.DataFrame) -> dict:
    """kpaivSOneMinusSimpleNested with its interval (Lo, Hi), and kpaivGateGain."""
    n = intervals.iloc[0]
    g = intervals.iloc[1]
    return {"kpaivSOneMinusSimpleNested": signed(n.difference), "kpaivSOneMinusSimpleNestedLo": signed(n.low),
            "kpaivSOneMinusSimpleNestedHi": signed(n.high), "kpaivGateGain": signed(g.difference)}


# ---------------------------------------------------------------------------------------------------- macros and the stage
POSITION_WORD = {"1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "N": "N"}


def creep_macros(creep_table: pd.DataFrame, position: str) -> dict:
    """The creeps of a Step entry at one false episode per hour, over the machines: on /move_group, the creeps
    (aTreCreepStep<position>StackCaughtOne, as the text uses it) and those caught with the right node
    (kpaaTreCreepStep<position>StackCaughtOne)."""
    w = POSITION_WORD[position]
    return {f"aTreCreepStep{w}StackCaughtOne": f"{creeps_on_target(creep_table, TARGET_STACK, 'creeps'):g}",
            f"kpaaTreCreepStep{w}StackCaughtOne": f"{creeps_on_target(creep_table, TARGET_STACK, 'caught_right_node'):g}"}


def delay_macros(delays: pd.DataFrame, position: str) -> dict:
    """The delay of the catches of the class with the right node, at one false episode per hour over the machines."""
    x = delays[(delays.machine == ALL) & (delays.point == "p1")].iloc[0]
    w = POSITION_WORD[position]
    fmt = lambda v: "--" if v != v else f"{v:.0f}"  # noqa: E731
    return {f"kpaaTreDelayStep{w}MedianOne": fmt(x.delay_median_s), f"kpaaTreDelayStep{w}QOneOne": fmt(x.delay_q1_s),
            f"kpaaTreDelayStep{w}QThreeOne": fmt(x.delay_q3_s), f"kpaaTreDelayStep{w}MaxOne": fmt(x.delay_max_s)}


def main(argv=None) -> int:
    import argparse
    import json
    from ros2_anomaly.alarms.bench import resolve
    from ros2_anomaly.reproduce import step as S
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reproduce.supplementary", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("creeps", help="extended judgement of Step entries: creeps and delays")
    c.add_argument("--data", required=True, help="the bench data folder of the Step (scores/, boots.json, models.json)")
    c.add_argument("--entry", action="append", required=True, help="POSITION=ENTRY, e.g. 1=ridge_cost_on_work_top5@moving24.K36")
    c.add_argument("--procedure", default="gate_and_scale")
    c.add_argument("--reading", default="only_if_wrong")
    c.add_argument("--out", required=True)
    b = sub.add_parser("band", help="runs shown by a fixed band on a column of the culprit")
    b.add_argument("--per-run", required=True)
    b.add_argument("--effects", required=True)
    b.add_argument("--out", required=True)
    r = sub.add_parser("comparison-rows", help="Detected and False per h of the Mahalanobis baseline of the three classes")
    for cls in ("step", "correlation", "drift"):
        r.add_argument(f"--{cls}", required=True, help=f"per-recording judgement of the baseline row of the {cls} class, "
                                                       "with the fixed thresholds and the frozen rule of the row")
    r.add_argument("--out", required=True)
    i = sub.add_parser("intervals", help="paired intervals of the Step: first entry against the baseline, gain of the procedure")
    i.add_argument("--step-stage", required=True, help="the outputs of the Step stage (judgements/, complete_table.csv, shortlist.csv)")
    i.add_argument("--resamples", type=int, default=INTERVAL_RESAMPLES)
    i.add_argument("--seed", type=int, default=INTERVAL_SEED)
    i.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    macros = {}
    if a.command == "creeps":
        reg = S.entries_registry(json.loads((Path(a.data) / "models.json").read_text()), Path(a.data))
        for spec in a.entry:
            position, name = spec.split("=", 1)
            entry = resolve(name, reg)[0]
            model = name.split("@")[0]
            base, ext = extended_judgement(entry, Path(a.data), a.procedure, {"without_names": S.without_names(model)} if a.procedure == "gate_and_scale" else {}, a.reading)
            write_extended(base, out / f"{model}__per_recording.csv.gz")
            write_extended(ext, out / f"{model}__extended.csv.gz")
            C = creeps(read_extended(out / f"{model}__extended.csv.gz"))
            D = class_delays(read_extended(out / f"{model}__extended.csv.gz", exact=False), entry.fault_class)
            C.to_csv(out / f"{model}__creeps.csv", index=False)
            D.to_csv(out / f"{model}__class_delays.csv", index=False)
            macros.update(creep_macros(C, position))
            macros.update(delay_macros(D, position))
    elif a.command == "comparison-rows":
        rows = []
        for cls in ("step", "correlation", "drift"):
            table = read_judgement(getattr(a, cls))
            check_frozen_rule(table, COMPARISON_CLASSES[cls])
            c = comparison_counts(table)
            detected, false_per_hour = comparison_cells(c)
            rows.append(dict(fault_class=cls, model=PLAIN_BASELINE, detected=detected, false_per_hour=false_per_hour,
                             **{f"{k}_{m}": v for m in MACHINE_ORDER + (ALL,) for k, v in c[m].items()}))
        pd.DataFrame(rows).to_csv(out / "comparison_rows.csv", index=False)
    elif a.command == "intervals":
        st = Path(a.step_stage)
        rd = dict(keep_default_na=False, na_values=[""])
        T = paired_intervals(st / "judgements", pd.read_csv(st / "complete_table.csv", **rd),
                             pd.read_csv(st / "shortlist.csv", dtype={"place": str}, **rd), a.resamples, a.seed)
        T.to_csv(out / "paired_intervals.csv", index=False, float_format=CSV_FLOAT)
        macros.update(interval_macros(T))
    else:
        counts, per_run = band_counts(pd.read_csv(a.per_run), pd.read_csv(a.effects))
        counts.to_csv(out / "band_counts.csv", index=False)
        per_run.to_csv(out / "band_per_run.csv", index=False)
        macros.update(band_macros(counts))
    (out / "supplementary_macros.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    print(f"{len(macros)} macros written to {out / 'supplementary_macros.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
