"""
Model interface for L2 window models.

A WindowModel consumes a normalized window matrix as a plain numpy array
(windows x features, features = series_key columns in a fixed order) and
produces one anomaly score per window. Models that can attribute the score
to individual features expose `contributions`, which the eval harness
aggregates per node for localization.

Unseen-series capability (optional)
-----------------------------------
In the phase5 benchmark the injected node exists ONLY in the test session,
so its series are absent from the training matrix. A model that can score
such columns declares the OPTIONAL class attribute

    handles_unseen: bool = False   # default when absent

and accepts the extended, BACKWARDS-COMPATIBLE signatures

    score(X, series_meta=None)
    contributions(X, series_meta=None)

When `handles_unseen` is True the harness passes a test matrix whose
columns are the UNION of the training columns and the unseen test columns,
together with the union `series_meta` (indexed by series_key, columns
[node_name, metric], aligned with X's columns). The harness guarantees the
ordering contract: the fit-time columns come FIRST, in fit order, followed
by the unseen columns: so `X[:, :n_fit_features]` is exactly the matrix
the model was fitted on. Models route the extra columns to whatever
population-pooled machinery they have and fold the resulting node scores
into the final aggregation and into `contributions` (whose width must
match X). Models that do not declare the attribute keep the default behaviour:
the harness never passes them `series_meta` and their input is reindexed
to the training columns.

Concrete models register themselves in `registry` and are instantiated by
name; the harness and CLI never import model classes directly.

NOTE: `handles_unseen` is documented here but deliberately NOT a member of
the runtime-checkable Protocol below, so existing models without the
attribute still satisfy `isinstance(model, WindowModel)`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd


@runtime_checkable
class WindowModel(Protocol):
    """Protocol every L2 window model must satisfy."""

    name: str

    def fit(self, X: np.ndarray, series_meta: pd.DataFrame) -> None:
        """
        Train on clean windows.

        Args:
            X: (n_windows, n_features) normalized matrix, NaN-free except for
               unseen-series columns the caller chose to keep.
            series_meta: DataFrame indexed by series_key (same order as the
               columns of X) with columns [node_name, metric].
        """
        ...

    def score(self, X: np.ndarray, series_meta: pd.DataFrame | None = None) -> np.ndarray:
        """
        Return one score per window; higher = more anomalous.

        `series_meta` is only ever passed to models declaring
        `handles_unseen = True` (see module docstring): it describes ALL the
        columns of X, whose first n_fit_features columns are the fit-time
        ones in fit order.
        """
        ...

    def contributions(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> np.ndarray | None:
        """
        Per-feature contribution to each window score, shape
        (n_windows, n_features): n_features = X.shape[1], including any
        unseen columns when `series_meta` is passed (see module docstring).
        None if the model cannot attribute.
        """
        ...

    def save(self, path: Path) -> None:
        """Persist model state to `path`."""
        ...

    def load(self, path: Path) -> None:
        """Restore model state from `path` (in place)."""
        ...
