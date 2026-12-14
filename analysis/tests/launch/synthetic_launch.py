"""SYNTHETIC data for the tests of the launch: no real file, no real boot, no real score.

Blocks 900-999, outside every list of the code. A run is a series of 10 s windows with the fault in [a, b]; the
segments go through event_metrics.segments, so that the tests exercise the real path of the meter.
"""
import numpy as np

from ros2_anomaly.orchestration.launch import fold_assignment as FA
from ros2_anomaly.orchestration.launch import meter

TYPES = {"step": "callback_slowdown", "broken_correlation": "corr_broken_link", "slow_drift": "saturate_cpu",
         "long_clean": "callback_slowdown"}


def perimeter(n_per_machine=None, strata=None):
    """Two fake machines, boots acc_<m>_<i>, blocks 900+ (sim) and 950+ (r238)."""
    n_per_machine = n_per_machine or {"simulation": 10, "r238": 11}
    strata = strata or ["step", "step", "step", "broken_correlation", "broken_correlation", "broken_correlation", "slow_drift", "slow_drift", "long_clean",
                        "step", "broken_correlation", "slow_drift"]
    machines = {}
    for mi, (m, n) in enumerate(sorted(n_per_machine.items())):
        base = 900 + 50 * mi
        machines[m] = {"development": [{"block": base + i, "boot": f"boot_{m}_{i:02d}", "stratum": strata[i]}
                                    for i in range(n)],
                       "sealed": [base + 40], "division_test": [base + 41], "reserved": [base + 42],
                       "pilot": [base + 43], "mai": [base + 44]}
    return {"machines": machines, "pool": {"L_two": sorted(n_per_machine)}}


def assignment(per=None):
    return FA.build(per or perimeter(), "", safety_belt=set())


def synthetic_run(name, fault_type, n=360, a=2400.0, b=3000.0, clean=None, fault=None, tq=None):
    """(rows of the npz, entry of the manifest). `clean` and `fault`: scores of the rows before and inside."""
    w = np.arange(n)
    t1 = (w + 1) * 10.0
    s = np.zeros(n)
    pre = t1 <= a
    inside = (t1 > a) & (w * 10.0 < b)
    for mask, v in ((pre, clean), (inside, fault)):
        if v is None:
            continue
        v = np.asarray(v, float)
        s[mask] = v[mask] if v.ndim and len(v) == n else v
    man = {"start_seconds": a, "end_seconds": b, "n_pre_windows": int(a // 10), "anomaly_type": fault_type}
    if tq is not None:
        man["t_near_death"] = tq
    return dict(run=np.array([name] * n), role=np.array(["judged"] * n), window_id=w, score=s), man


def merge(parts):
    d = {k: np.concatenate([p[k] for p in parts]) for k in ("run", "role", "window_id", "score")}
    return d


INFO = {"protocol": "P1", "arm": "synthetic", "model": "fake", "dataset": "/none/L_fake"}


def universe(assignment, model, seed=0, perturb_fold=None, equal_durations=False):
    """One run per boot of the assignment, scores of `model`:
    - buono: clean |N(0,1)|, fault 8 + |N|;
    - step_only: catches the Steps, on the Broken Correlation the fault is like the clean data;
    - medio: fault 2.5 + |N| (about half);
    - casuale: U(0, 3) everywhere.
    `perturb_fold`: the runs of that fold change scores and labels (type, start, end)."""
    idx, _ = meter.build_index(assignment)
    parts, man, run_boot = [], {}, {}
    for boot in sorted(idx):
        m, f = idx[boot]
        stratum = assignment["machines"][m]["stratum"][boot]
        block = assignment["machines"][m]["blocks"][boot][0]
        name = f"block{block}__run_01"
        fault_type = TYPES[stratum]
        rng = np.random.default_rng([seed, block])        # one generator per run: perturbing one fold
        a, b = (2400.0, 3000.0) if equal_durations else (2400.0, 2700.0 + 30.0 * (block % 7))   # does not move the others
        n = 360
        tq = None
        if stratum == "slow_drift":                          # long ramp: near death 33 minutes after the start
            a, b, tq = 1200.0, 3300.0, 3200.0
        clean = np.abs(rng.normal(size=n))
        if model == "good":
            g = 8 + np.abs(rng.normal(size=n))
        elif model == "step_only":
            g = (8 + np.abs(rng.normal(size=n))) if fault_type == "callback_slowdown" else np.abs(rng.normal(size=n))
        elif model == "mean":
            g = 2.5 + np.abs(rng.normal(size=n))
        else:
            clean = rng.uniform(0, 3, size=n)
            g = rng.uniform(0, 3, size=n)
        if perturb_fold is not None and f == perturb_fold:
            fault_type = "corr_publish_ratio" if fault_type == "callback_slowdown" else "callback_slowdown"
            a, b = 1200.0, 1800.0
            other = np.random.default_rng([seed, block, 99])
            clean = other.uniform(0, 50, size=n)
            g = other.uniform(0, 50, size=n)
        p, mr = synthetic_run(name, fault_type, n, a, b, clean, g, tq)
        parts.append(p)
        man[name] = mr
        run_boot[name] = boot
    return merge(parts), man, run_boot


def source(assignment, model, seed=0, **kw):
    idx, _ = meter.build_index(assignment)
    d, man, run_boot = universe(assignment, model, seed, **kw)
    f, dropped = meter.source_from_data(f"{model}_{seed}", d, dict(INFO, model=model), man, run_boot, idx,
                                        fitted_on_run=True)
    assert not dropped
    return f
