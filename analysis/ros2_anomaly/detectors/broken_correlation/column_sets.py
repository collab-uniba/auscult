"""The column sets of the comparison of the metric set: the column switch.

The launch reads the metric set ``v1_launch``: the 13 per-node and per-process columns of V1 that reach the models
(V1 without io_write_kbs; cb_cpu_share and io_read_kbs are dropped by the dataset builder) and, in the lanes of the
scheduler, the six ratios r_*. The comparison of the metric set judges four wider sets next to it, fixed before any
result of the launch:

  label  name          per-node and per-process columns                                       with the 6 ratios
  S0     v1_launch     the 13 columns of the launch                                                19
  S1     s1_v2         V2 without io_write_kbs: V1 plus majflt_per_s, minflt_per_s,              26
                       vms_mb_mean, take_count, take_lat_mean_us, take_lat_p95_us, take_lat_max_us
  S2     s2_all        S1 plus cb_min_us, cb_cpu_time_us, rss_mb_max (all 23)                    29
  S3     s3_take       V1 plus take_lat_mean_us, take_lat_p95_us, take_lat_max_us                22
  S4     s4_take_min   V1 plus take_lat_p95_us and cb_min_us                                     21

io_write_kbs and the d30_* columns are in no set.

How a set is chosen. With BENCH_SET=<name>, the variable the bench already reads and that the launch sets to
v1_launch in every cell: the bench families read the set (bench/i_input_variants.py), and the hard-wired lists that
copy V1 take the columns of the set outside V1 at their end; the lanes of the scheduler read the set plus the six
ratios (Step: orchestration/run_step.ALLOW; Broken Correlation: orchestration/scheduler.resolve_metrics from the name
that plan.launch_metric_set puts in the cell). With BENCH_SET=v1_launch, v1 or v2, or without the variable, nothing
changes: the launch reads S0. alarms/moving_reference.py scores a model with a set (``column_set``).

Page faults only on the row of the owner (S1 and S2). The dataset builder masks the process columns on the rows of the
nodes that are not the psutil owner of the process, but not majflt_per_s and minflt_per_s, which stay copied on every
node of the process. Under a set that reads them, detectors/broken_correlation/data.load_aggregated calls mask_faults:
the rule of the builder, NaN where psutil_owner is set and differs from node_name.

The name-free lane reads every per-node column already. With NAME_FREE_SET=<name> (v1_launch for S0) its census of the
columns keeps only the columns of the set plus the six ratios; without the variable it is unchanged.
"""
from __future__ import annotations

import os

from .data import DEFAULT_METRIC_ALLOWLIST, METRIC_ALLOWLIST_V2

ENV_SET = "BENCH_SET"
ENV_NAME_FREE_SET = "NAME_FREE_SET"
LAUNCH_SET = "v1_launch"
RESERVED_NAMES = ("v1", "v2", LAUNCH_SET)
FORBIDDEN = ("io_write_kbs",)
FORBIDDEN_PREFIXES = ("d30_",)


def forbidden(metric: str) -> bool:
    m = str(metric).split("::", 1)[-1]
    return m in FORBIDDEN or m.startswith(FORBIDDEN_PREFIXES)


RATIOS = ("r_pub_cb", "r_cpu_cb", "r_p95_mean", "r_std_mean", "r_max_p95", "r_ictx_vctx")
FAULTS = ("majflt_per_s", "minflt_per_s")
# process columns: build_dataset.PSUTIL_COLUMNS (masked outside the owner by the builder) plus the two page faults
PROCESS = ("cpu_pct_mean", "cpu_pct_max", "rss_mb_mean", "rss_mb_max", "vms_mb_mean", "num_threads_mean",
           "io_write_kbs", "vol_ctx_per_s", "invol_ctx_per_s") + FAULTS

V1_LAUNCH = tuple(m for m in DEFAULT_METRIC_ALLOWLIST if not forbidden(m))
DROPPED_BY_BUILDER = ("cb_cpu_share", "io_read_kbs")
# the 13 columns of V1 that reach the models
V1_EFFECTIVE = tuple(m for m in V1_LAUNCH if m not in DROPPED_BY_BUILDER)
S1_V2 = tuple(m for m in METRIC_ALLOWLIST_V2 if not forbidden(m))
S2_ALL = S1_V2 + ("cb_min_us", "cb_cpu_time_us", "rss_mb_max")
S3_TAKE = V1_LAUNCH + ("take_lat_mean_us", "take_lat_p95_us", "take_lat_max_us")
S4_TAKE_MIN = V1_LAUNCH + ("take_lat_p95_us", "cb_min_us")

SETS = {"s1_v2": S1_V2, "s2_all": S2_ALL, "s3_take": S3_TAKE, "s4_take_min": S4_TAKE_MIN}
LABELS = {"S0": LAUNCH_SET, "S1": "s1_v2", "S2": "s2_all", "S3": "s3_take", "S4": "s4_take_min"}
# every per-node and per-process column a set can hold (never io_write_kbs nor d30_*)
UNIVERSE = tuple(dict.fromkeys(V1_LAUNCH + S2_ALL + RATIOS))
# For the models with hard-wired families that copy V1 (b, c, network a, network b, i): the columns outside V1, at the
# end of their list; i_input_variants.extra_active() keeps those of the active set (none under v1, v2 and v1_launch,
# so the lists stay as they are).
EXTRA_TO_V1 = tuple(m for m in UNIVERSE if m not in DEFAULT_METRIC_ALLOWLIST)
EXTRA_TO_V1_PROCESS = tuple(m for m in EXTRA_TO_V1 if m in PROCESS)

if any(forbidden(c) for s in SETS.values() for c in s):
    raise ImportError("column_sets: a forbidden column in a set")
if not all(set(V1_EFFECTIVE) <= set(s) for s in SETS.values()):
    raise ImportError("column_sets: a set does not contain V1")
if [len(set(s) - set(DROPPED_BY_BUILDER)) for s in (V1_LAUNCH, S1_V2, S2_ALL, S3_TAKE, S4_TAKE_MIN)] != [13, 20, 23, 16, 15]:
    raise ImportError("column_sets: the sets do not hold 13, 20, 23, 16 and 15 columns")


def column_sets() -> dict:
    """{name: columns} of the wider sets (S1-S4). S0 is v1_launch and is not here."""
    return dict(SETS)


def columns_of(label: str) -> int:
    """The per-node and per-process columns that reach the models under a set (13, 20, 23, 16, 15)."""
    name = name_of(label)
    cols = V1_LAUNCH if name == LAUNCH_SET else SETS[name]
    return len(set(cols) - set(DROPPED_BY_BUILDER))


def name_of(x: str) -> str:
    """The name of a set from its label (S0-S4) or its name; an error if it is not a set of the comparison."""
    n = LABELS.get(str(x), str(x))
    if n != LAUNCH_SET and n not in SETS:
        raise ValueError(f"unknown column set {x!r}: labels {sorted(LABELS)}, names {sorted(LABELS.values())}")
    return n


def mask_faults_active(metric_allowlist) -> bool:
    """True under a wider set (BENCH_SET) when the metric list of the call reads a page fault column."""
    return (os.environ.get(ENV_SET, "") in SETS
            and any(f in set(metric_allowlist or ()) for f in FAULTS))


def mask_faults(wide, metric_allowlist):
    """The page faults only on the row of the owner of the process, with the rule of the dataset builder
    (build_dataset.mask_shared_psutil): NaN where psutil_owner is set, not empty and different from node_name. Outside a
    wider set, or without psutil_owner, the DataFrame comes back as it is (the same object)."""
    if not mask_faults_active(metric_allowlist) or "psutil_owner" not in wide.columns:
        return wide
    owner = wide["psutil_owner"].astype("string")
    copy = (owner.notna() & (owner.str.strip() != "") & (owner != wide["node_name"].astype("string"))).fillna(False)
    cols = [c for c in FAULTS if c in wide.columns]
    if not cols or not bool(copy.any()):
        return wide
    wide = wide.copy()
    wide.loc[copy.to_numpy(), cols] = float("nan")
    return wide


def name_free_columns(columns) -> list:
    """The name-free lane restricted to a set: with NAME_FREE_SET=<set> (v1_launch for S0) only the columns of the set
    plus the six ratios, in the given order; without the variable the list comes back as it is."""
    name = os.environ.get(ENV_NAME_FREE_SET, "")
    if not name:
        return columns
    if name == LAUNCH_SET:
        keep = set(V1_LAUNCH) | set(RATIOS)
    elif name in SETS:
        keep = set(SETS[name]) | set(RATIOS)
    else:
        raise ValueError(f"{ENV_NAME_FREE_SET}={name!r} unknown ({[LAUNCH_SET] + sorted(SETS)})")
    return [c for c in columns if c in keep]
