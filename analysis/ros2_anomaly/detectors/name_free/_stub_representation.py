#!/usr/bin/env python3
"""STUB MODULE, TO BE REPLACED by ros2_anomaly/detectors/name_free/representation.py.

Written because the executor of the name-free lane (run_name_free) was needed at once and the real representation, the one with the three name-free feature channels, was being written by someone else. This file is not the representation: it is the CONTRACT the executor expects, plus the poorest filling that satisfies it, so that the executor can be tried on real data before the representation exists.

As soon as the representation module is there, the executor imports it by itself and this file stops being used: it is deleted, not fixed.

THE CONTRACT, in three pieces. The names below are looked up by name by the executor, so they keep their Italian spelling.

  CHANNELS      tuple of the names of the channels the module can build.

  costruisci(sessione, canali=None) -> Matrix
              reads a session of the dataset (the folder with the aggregated_*.csv inside) and returns a Matrix. The module reads the session, not the executor: the real representation also needs the sidecars (graph.json, node_pid_map.json) for the channels of message types and neighbourhood, and the executor must not know which files it needs.

  allinea(a, b) -> (a2, b2)
              keeps only the features present in both and puts them in the same order. It is needed because reference and test are two different sessions and a channel can produce different features on the two.

THE MATRIX (its field names are read by the executor and keep their names).

  X            ndarray (n_rows, n_features), float64. NaNs are ALLOWED and must be left: whoever imputes is the executor, with the median of the REFERENCE, because only it knows which is the reference. Imputing here, with the median of the session itself, would mean using the test to normalise the test.
  righe        DataFrame with window_id (integer) and node_name (string), one row per row of X and in the same order.
  names_feature list of strings, as long as the columns of X.
  canali       from channel name to the list of its column indices.
  sorgente     where it comes from, for the log.

THE RULE THAT MAKES THE LANE NAME-FREE. node_name is in `rows` and NOT in `names_feature`. It is a label that serves only to aggregate the scores at the end, and it must not enter X either directly or in disguise (no columns indexed by node, no one-hot, no ordering by name). The model is ONE for the whole reference: if the columns were per node, on a never-seen machine half of the columns would be empty, which is the measured defect of the old lane (between 238 and Pro only 52% of the node names exist on both machines).

WHAT THIS FILLING DOES. It takes the 40 metric columns of the (window, node) row and puts them into X as they are, in a single channel called "raw". It is not an interesting name-free representation, it is the floor: it is already name-free, because a row of the aggregated CSV is already one row per node and the columns are metrics, not nodes. The real representation must beat this one, and that is why it is worth keeping as a control afterwards too, launching the executor with --representation finta.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

VERSION = "stub 1 (name-free lane)"

# A single channel: the numbers of the row, without names. The real representation will have three.
CHANNELS: tuple[str, ...] = ("raw",)

# THE COLUMNS THAT ARE NOT METRICS.
#
# Measured on the aggregated CSV of C2_robot: 48 columns in all, 43 numeric. Of those 43, three are not measurements of the node and go away:
#   window_id   is the time, the index of the row, not a feature
#   pid         is a process number: it changes at every boot and identifies the node as much as the name does, so it breaks the name-freeness
#   generation  is a schema counter of the collector
# The other five columns (window_start, window_end, node_name, attribution_source, psutil_owner) are not numeric. 40 metrics are left.
IDENTITY_COLUMNS: tuple[str, ...] = (
    "window_start",
    "window_end",
    "window_id",
    "node_name",
    "pid",
    "attribution_source",
    "psutil_owner",
    "generation",
)


@dataclass
class Matrix:
    """The return value of the contract. See the module docstring."""

    X: np.ndarray
    rows: pd.DataFrame
    names_feature: list[str]
    channels: dict[str, list[int]] = field(default_factory=dict)
    source: str = ""

    def __post_init__(self) -> None:
        # Checks that cost nothing and remove the worst class of errors: an X and rows that are misaligned give scores attributed to the wrong node, and nobody notices.
        if self.X.ndim != 2:
            raise ValueError(f"X must be two-dimensional, it has shape {self.X.shape}")
        if len(self.rows) != self.X.shape[0]:
            raise ValueError(
                f"rows ({len(self.rows)}) and X ({self.X.shape[0]}) are not aligned")
        if len(self.names_feature) != self.X.shape[1]:
            raise ValueError(
                f"names_feature ({len(self.names_feature)}) does not match the "
                f"columns of X ({self.X.shape[1]})")
        for column in ("window_id", "node_name"):
            if column not in self.rows.columns:
                raise ValueError(f"rows must have the column '{column}'")


def build(session: str | Path, *, channels: Sequence[str] | None = None) -> Matrix:
    """Reads a session and makes a Matrix out of it. See the contract at the top.

    `channels` is accepted to respect the contract but here there is only one: a name other than "raw" is an error, because asking for a channel that does not exist and silently receiving something else is the way to measure the wrong thing for days.
    """
    session = Path(session)
    if channels is not None:
        unknown = [c for c in channels if c not in CHANNELS]
        if unknown:
            raise ValueError(
                f"unknown channels {unknown}: this is the stub module and it offers "
                f"solo {list(CHANNELS)}")

    csv_files = sorted(session.glob("aggregated_*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"no aggregated_*.csv in {session}")
    wide = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

    for column in ("window_id", "node_name"):
        if column not in wide.columns:
            raise ValueError(f"{session}: the column '{column}' is missing")

    metrics = [c for c in wide.columns
               if c not in IDENTITY_COLUMNS
               and pd.api.types.is_numeric_dtype(wide[c])]
    if not metrics:
        raise ValueError(f"{session}: no metric column")

    rows = pd.DataFrame({
        "window_id": wide["window_id"].to_numpy(dtype=np.int64),
        "node_name": wide["node_name"].astype(str).to_numpy(),
    })
    X = wide[metrics].to_numpy(dtype=np.float64)
    # Infinities become NaN: for the executor a gap is a gap, and an infinity that reaches the model makes it explode silently.
    X[~np.isfinite(X)] = np.nan

    return Matrix(
        X=X,
        rows=rows,
        names_feature=list(metrics),
        channels={"raw": list(range(len(metrics)))},
        source=f"{session.name} [{VERSION}]",
    )


def align(a: Matrix, b: Matrix) -> tuple[Matrix, Matrix]:
    """Keeps only the common features, in the same order in both.

    The order is that of `a`, that is of the reference: so the column order depends on the reference and not on the test, and two different tests on the same reference produce comparable matrices.
    """
    common = [n for n in a.names_feature if n in set(b.names_feature)]
    if not common:
        raise ValueError("reference and test have no feature in common")

    def _cut(m: Matrix) -> Matrix:
        index = {n: i for i, n in enumerate(m.names_feature)}
        kept = [index[n] for n in common]
        remap = {n: i for i, n in enumerate(common)}
        channels = {}
        for channel, columns in m.channels.items():
            new = [remap[m.names_feature[c]] for c in columns
                   if m.names_feature[c] in remap]
            if new:
                channels[channel] = sorted(new)
        return Matrix(
            X=m.X[:, kept],
            rows=m.rows,
            names_feature=list(common),
            channels=channels,
            source=m.source,
        )

    return _cut(a), _cut(b)
