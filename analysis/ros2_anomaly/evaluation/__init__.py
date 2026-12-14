"""
ros2_anomaly.evaluation: common evaluation utilities for L1, L2, L3.

Public API:
- pa_f1(y_true, y_pred): Point-Adjusted F1 (Xu et al. WWW 2018)
- range_f1(y_true, y_pred, **kw): Range-based F1 (Tatbul et al. NeurIPS 2018)
- detection_latency(y_true, y_pred, window_size_s): Δt onset to first alert
- vus_pr(scores, y_true, window=None): Volume Under the PR Surface, faithful
  port of the TSB-AD reference (Liu & Paparrizos, NeurIPS 2024 D&B; metric from
  Paparrizos et al., VLDB 2022). Comparable with published VUS-PR values.
- dilated_ap(scores, y_true, l_max=None): average precision over binary
  ground-truth dilations. Simpler, NOT comparable with published VUS-PR.
- label_windows(gating_csv, anomaly_intervals): ground-truth labelling

All metric functions take binary numpy arrays of equal length:
    y_true: 0 = clean, 1 = anomaly (ground truth)
    y_pred: 0 = clean, 1 = anomaly (model prediction)

Return float in [0, 1] except detection_latency (seconds).
"""

from ros2_anomaly.evaluation.pa_f1 import pa_f1
from ros2_anomaly.evaluation.range_f1 import range_f1
from ros2_anomaly.evaluation.detection_latency import detection_latency
from ros2_anomaly.evaluation.vus_pr import default_l_max, default_vus_window, dilated_ap, vus_pr
from ros2_anomaly.evaluation.labeller import (label_windows, load_anomaly_log, parse_intervals, parse_time_intervals, time_range_to_window_ids)

__all__ = [
    "pa_f1",
    "range_f1",
    "detection_latency",
    "vus_pr",
    "dilated_ap",
    "default_vus_window",
    "default_l_max",
    "label_windows",
    "load_anomaly_log",
    "parse_intervals",
    "parse_time_intervals",
    "time_range_to_window_ids",
]
