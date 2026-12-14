# `gating.csv` schema

Written by the Step detector and the main **input of the Broken Correlation detector**. It holds one row for every observed `(series, window)`, with an `is_clean` flag that the Broken Correlation side must use to filter its training data.

Current version: **v1.0**.

## Columns

| # | Name | Type | Description |
|---|---|---|---|
| 1 | `window_id` | int | Index of the collector window. |
| 2 | `series_key` | string | Key `node::metric` (see [alerts_csv_schema.md](alerts_csv_schema.md)). |
| 3 | `node_name` | string | Name of the ROS 2 node. |
| 4 | `metric` | string | Name of the metric. |
| 5 | `value` | float | Observed value (original units). |
| 6 | `is_clean` | int (0 \| 1) | `1` if the series had at most `max_violations_per_series` gating violations in that window; `0` otherwise. |
| 7 | `violations_count` | int | Number of flagged samples for that `(series, window)`. With aggregated input it is 0 or 1. |

## Example

```csv
window_id,series_key,node_name,metric,value,is_clean,violations_count
142,/head_controller::cpu_pct_max,/head_controller,cpu_pct_max,87.3,0,1
142,/head_controller::cb_mean_us,/head_controller,cb_mean_us,3.1,1,0
```

## How the Broken Correlation side must use it

It iterates over `gating.csv` and treats **only the rows with `is_clean=1`** as valid training data for the autoencoder.

Reference pseudocode:

```python
import pandas as pd
g = pd.read_csv("gating.csv")
clean_mask = g["is_clean"] == 1
training_df = g[clean_mask]
# pivot to get the (window_id × series_key) -> value matrix
matrix = training_df.pivot(index="window_id", columns="series_key", values="value")
```

Rows with `is_clean=0` are windows in which at least one metric was anomalous according to the Step detector; they must be left out of training to avoid contamination.

## Guarantees

- **Append-only**: same guarantee as `alerts.csv`.
- **Density**: every `window_id` has exactly N rows, where N is the number of series the collector saw in that window. Inactive series produce no rows.
- **Ordering**: by increasing `window_id`; within one window the order of `series_key` is not guaranteed.
- **Encoding**: UTF-8, comma separator.

## Addendum of 2026-08-12: collector schema 2 and upstream representation

The columns and guarantees of `gating.csv` are those of v1.0. This addendum fixes how the dataset builder (`ros2_anomaly/data/build_dataset.py`) represents the new cases of collector schema 2, because those are the values that then feed the Step and Broken Correlation detectors.

An aggregated CSV is schema 2 if it contains the column `attribution_source` or the column `schema_version`. Schema 1 CSVs already collected are processed exactly as before, bit for bit (checked with hashes at the time; the evidence lived in a local working directory that was never committed).

Pass-through columns of schema 2, kept in the dataset as coordinates and NEVER as features: `schema_version`, `attribution_source` (how the post-processing attributed the row), `psutil_owner`, `generation` (generation within the same session; it counts the restarts of pal_startup inside the trace). The Broken Correlation loader selects metrics through an allowlist, so these columns do not reach the models unless someone adds them to the allowlist.

NA callback fields: an empty `cb_*` field in schema 2 declares that the callback channel does not exist for that node (rclpy nodes without tracepoints). It stays NA along the whole chain, and the loader treats it as a series absent from that window. It must NEVER become zero: the explicit zeros of the old data are the defect recorded on 2026-08-12 (123,786 rows).

Shared PIDs, chosen representation: one measurement, one carrier. When several node names share a process, collector v2 DECLARES the fact (`sys=psutil_condiviso` inside `attribution_source`) but does not elect an owner, because during recording the bookkeeping has to stay light (POSTPROCESS=0). The election happens in the dataset: `deriva_psutil_owner()` in `build_dataset.py` picks, for every (window_id, pid) pair, the lexicographically smallest name among the rows that share it, and writes the column `psutil_owner`; if a future collector writes `psutil_owner` itself, that column wins. In the dataset the psutil columns (`cpu_pct_*`, `rss_mb_*`, `vms_mb_mean`, `num_threads_mean`, `io_*`, `*_ctx_per_s`) keep a value ONLY on the rows where `psutil_owner == node_name`; on the rows of the other names they become NA (absent series). No photocopies: the 49,610 copies found in the census must not come back. A consumer that wants the process measurement for a non-owner name finds it by following `psutil_owner`.

Sidecar files: `graph*.json` (a snapshot of the ROS graph at the start of the run), `node_pid_map*.json` and `tombstone*.json` (records of node deaths) are copied by `build_dataset.py` into the dataset folder `sessions/<name>/`, next to `aggregated_000.csv`. That is the documented place to find them; no model reads them today. When two files have the same name (for example the graph before and after a restart), the later copy gets the prefix of its source folder. Mind the timestamps inside these files: the robot clock is 2 hours behind the server, and every timestamp must declare its clock source.

Minimum support per column: with `--con-supporto-minimo` (off by default, to be turned on with the new data) the `node::metric` series with fewer than `--min-supporto-colonna` non-NA observations in the reference (default 45, against the recipient flaw: columns that entered the reference with a single observation) are listed as not judgeable in the run's `meta.json`, under the key `supporto_minimo`. They are marked, not removed: it is up to the consumer to exclude them from judgement.

Stitching: with `--con-ricuciture` (off by default) the `unknown_<pid>` rows whose suffix matches a PID carried by a named node in the same run are reattributed to that node (a deterministic map from `stitching_map` in `ros2_anomaly/data/identity_lane.py`); without the flag they are dropped as always.

## Typical volume

For a 20-minute session with `window_seconds=5` and about 50 active nodes:

```
20 min × 12 windows/min × 50 nodes × 13 metrics = 156,000 rows
```

Size on disk: about 10 MB. No problem for pandas or Dask in memory.
