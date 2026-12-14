#!/usr/bin/env python3
"""C5, the measured cause: the order of the rows of the pool comes from the NAMES.

`pooled_training_samples` (maha_node.py:111-132) stacks the blocks with `for node in sorted(groups)`. The order of the rows of the canonical model therefore depends on the ALPHABETICAL order of the node names. Here it is measured, without touching a line of the model:

  1. are the blocks the same sets of rows in the two orders? (comparison of the multiset, that is of the rows reordered by content)
  2. does `LedoitWolf` on the two orders give the same bytes?
  3. and if one stacks by CONTENT instead of by name, do the bytes coincide? If yes, the three-line repair is justified by the measurement.

Usage: python -m ros2_anomaly.detectors.name_free.mechanisms.M1_c5_cause [RUN]
"""
from __future__ import annotations

import logging
import os
import sys

import numpy as np

from ros2_anomaly.config import CAMPAIGN_DATASETS_DIR, REPO_ROOT

DS = CAMPAIGN_DATASETS_DIR / "C2_robot"
DEFAULT_RUN = "2026-09-23_block140__02_freeze_stack_node"


def main() -> None:
    run = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RUN

    os.chdir(REPO_ROOT)
    # The broken-correlation package was ros2_l2_detector: its loggers are now named after the new package.
    logging.getLogger("ros2_anomaly.detectors.broken_correlation").setLevel(logging.ERROR)
    from ros2_anomaly.detectors.name_free.mechanisms import M1_canonical_variation as M1
    from ros2_anomaly.detectors.broken_correlation import eval_harness as harness
    from ros2_anomaly.detectors.broken_correlation.data import DEFAULT_METRIC_ALLOWLIST
    from ros2_anomaly.detectors.broken_correlation.models.maha_node import canonicalize_node, col_medians, dist_stats
    from sklearn.covariance import LedoitWolf

    allow = tuple(DEFAULT_METRIC_ALLOWLIST) + M1.DERIVED
    cap = M1.Capture(harness, M1.MIN_WINDOWS, without_unseen=True)
    d = M1.prepare_run(harness, cap, DS, DS / "P0" / run, allow)
    m, X = d["model"], d["x_ref"]
    print(f"run {run}\n  {X.shape[0]} windows, {len(m._groups)} nodes, {len(m._metric_index)} canonical metrics")

    def stack(order):
        blocks = []
        for node in order:
            cols = m._groups[node]
            blk = canonicalize_node(X, cols, m._col_metrics[cols], m._metric_index)
            keep = ~np.isnan(blk).all(axis=1)
            if keep.any():
                blocks.append(blk[keep])
        s = np.vstack(blocks)
        med = col_medians(s)
        return np.where(np.isnan(s), med, s)

    nodes = sorted(m._groups)
    # the permutation of C5: each node takes the name of the next one, so
    # the alphabetical order of the NEW names reorders the SAME blocks.
    perm = dict(zip(nodes, list(nodes[1:]) + [nodes[0]]))
    base_order = nodes
    perm_order = [n for n, _ in sorted(((n, perm[n]) for n in nodes), key=lambda kv: kv[1])]
    print(f"  the first three blocks change place: base {base_order[:2]} -> perm {perm_order[:2]}")

    A, B = stack(base_order), stack(perm_order)
    print(f"\n1. same rows?  shape {A.shape} and {B.shape}")
    sa = A[np.lexsort(A.T[::-1])]; sb = B[np.lexsort(B.T[::-1])]
    print(f"   rows reordered by CONTENT identical bit for bit: {np.array_equal(sa, sb)}")
    print(f"   in the two stacking orders, identical bit for bit: {np.array_equal(A, B)}")

    print("\n2. LedoitWolf on the two orders")
    la, lb = LedoitWolf().fit(A), LedoitWolf().fit(B)
    cov_equal = np.array_equal(la.covariance_, lb.covariance_)
    dmax = float(np.max(np.abs(la.covariance_ - lb.covariance_)))
    rel = dmax / float(np.max(np.abs(la.covariance_)))
    print(f"   covariance identical bit for bit: {cov_equal} | max|diff| {dmax:.3e} (relative {rel:.3e})")
    for name, l, M_ in (("base", la, A), ("perm", lb, B)):
        dd = np.sqrt(np.maximum(l.mahalanobis(M_), 0.0))
        mu, sd = dist_stats(dd)
        print(f"   {name}: d_mean {mu:.17g}  d_std {sd:.17g}  shrinkage {l.shrinkage_:.17g}")

    print("\n3. and stacking by CONTENT instead of by name?")
    lc, ld = LedoitWolf().fit(sa), LedoitWolf().fit(sb)
    print(f"   covariance identical bit for bit: {np.array_equal(lc.covariance_, ld.covariance_)}")
    da = np.sqrt(np.maximum(lc.mahalanobis(sa), 0.0)); db = np.sqrt(np.maximum(ld.mahalanobis(sb), 0.0))
    print(f"   d_mean/d_std identical: {dist_stats(da) == dist_stats(db)}  ({dist_stats(da)})")
    print("   -> the cause is the ORDER, not the name: the three-line repair holds up to the measurement"
          if np.array_equal(lc.covariance_, ld.covariance_) else "   -> reordering by content is NOT enough")


if __name__ == "__main__":
    main()
