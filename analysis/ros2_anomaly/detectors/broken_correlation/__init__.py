"""
Broken Correlation detector: Level 2 multivariate anomaly detector.

L2 learns the joint distribution of CLEAN collector windows (as gated by L1)
and flags windows whose feature vector is atypical, with per-feature
attribution for node-level localization.

This package currently provides the infrastructure only: data loading and
window-matrix construction (`data`), robust normalization (`normalize`),
threshold selection (`thresholds`), the model interface + registry
(`models`), and the offline evaluation harness (`eval_harness`). Actual
multivariate models plug in via `models.registry.register`.
"""

__version__ = "0.1.0"
