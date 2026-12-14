# `alerts.csv` schema

Written by the Step detector (and, later, by the Broken Correlation and Slow Drift detectors with variants). It holds one row for every sample that crossed the alert threshold (`k_alert × scale + absolute_floor_alert`).

Current version: **v1.0**.

## Columns

| # | Name | Type | Description |
|---|---|---|---|
| 1 | `window_id` | int | Index of the collector window in which the alert was raised. It grows monotonically during a session. |
| 2 | `window_start_ns` | int (uint64) | Wall-clock start of the window, in nanoseconds since the epoch. Useful to correlate with other logs. |
| 3 | `node_name` | string | Name of the ROS 2 node (for example `/head_controller`). |
| 4 | `metric` | string | Name of the collector metric (for example `cpu_pct_max`, `cb_p99_us`, `pub_count`). |
| 5 | `series_key` | string | Composite key `node::metric` (for example `/head_controller::cb_p99_us`). |
| 6 | `value` | float | Observed value, in original units (after undoing the log transform, if any). |
| 7 | `lower_bound` | float | Lower edge of the alert band, in original units. |
| 8 | `upper_bound` | float | Upper edge of the alert band, in original units. |
| 9 | `reason` | string | Reason code: `above_bound`, `below_bound`. Can be extended with `correlation_anomaly` for Broken Correlation and `context_drift` for Slow Drift. |

## Example

```csv
window_id,window_start_ns,node_name,metric,series_key,value,lower_bound,upper_bound,reason
142,1776786020328896000,/head_controller,cpu_pct_max,/head_controller::cpu_pct_max,87.3,5.2,12.1,above_bound
```

## Guarantees

- **Append-only**: new rows are added at the end. Earlier rows are never changed.
- **Ordered by `window_id`**: monotonically increasing within a session.
- **Encoding**: UTF-8, `\n` line terminator, comma separator.
- **Quoting**: strings that contain commas must be quoted (standard Python `csv`).

## Future extensions

- Broken Correlation will add `reason: correlation_anomaly` with the extra fields `recon_error` and `recon_error_norm` (the schema will then move to v1.1, keeping compatibility).
- Slow Drift will add `reason: context_drift` with `cluster_from`, `cluster_to`, `policy_id`.
