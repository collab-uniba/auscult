"""Conformal core for the L2 and L3 levels.

Pure, model-agnostic building blocks:

* ``pvalues``: split/cross conformal p-values against a frozen clean
  calibration set (the L1-filtered windows).
* ``multiple_testing``: BH, BY (the default: valid under arbitrary
  dependence) and e-BH.
* ``evalues``: p-to-e calibrators, binomial e-value for L1 flag counts,
  arithmetic-mean merging (valid under arbitrary dependence).
* ``martingale``: Simple Jumper conformal test martingale with
  alpha-spending reset semantics (threshold doubles per reset so the
  lifetime false-alarm budget stays bounded).
* ``two_window``: frozen-reference two-window drift test (MMC+ style)
  used by the reference lifecycle to authorise fine-tuning.

Implemented in-house because the reference library (nonconform) requires
Python >= 3.12 while the robot runs 3.10. Kept dependency-light on
purpose: numpy + scipy only.
"""

from .pvalues import SplitConformal, cross_conformal_pvalue
from .multiple_testing import benjamini_hochberg, benjamini_yekutieli, e_benjamini_hochberg
from .evalues import binomial_evalue, mean_evalue, p_to_e_calibrator
from .martingale import SimpleJumperMartingale
from .two_window import TwoWindowResult, two_window_test

__all__ = [
    "SplitConformal",
    "cross_conformal_pvalue",
    "benjamini_hochberg",
    "benjamini_yekutieli",
    "e_benjamini_hochberg",
    "p_to_e_calibrator",
    "binomial_evalue",
    "mean_evalue",
    "SimpleJumperMartingale",
    "two_window_test",
    "TwoWindowResult",
]
