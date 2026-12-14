"""Shared fixtures: synthetic collector sessions in the WIDE schema."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

DEFAULT_NODES = ("/ctrl", "/lidar", "/nav")


def make_wide_session(
    n_windows: int = 120,
    nodes: tuple[str, ...] = DEFAULT_NODES,
    seed: int = 0,
    constant_threads: bool = True,
) -> pd.DataFrame:
    """Nominal session: one row per (window, node), stationary noise.

    ``num_threads_mean`` is constant per node when ``constant_threads``
    (the MAD=0 case, common in real telemetry).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(n_windows):
        for k, node in enumerate(nodes):
            rows.append(
                {
                    "window_id": w,
                    "node_name": node,
                    "cpu_pct_mean": 20.0 + 5.0 * k + rng.normal(0.0, 2.0),
                    "rss_mb_mean": 150.0 + 30.0 * k + rng.normal(0.0, 5.0),
                    "cb_mean_us": float(np.exp(rng.normal(5.0 + 0.2 * k, 0.3))),
                    "io_read_kbs": abs(rng.normal(50.0 + 10.0 * k, 8.0)),
                    "io_write_kbs": abs(rng.normal(20.0, 4.0)),
                    "pub_count": float(rng.poisson(50 + 5 * k)),
                    "vol_ctx_per_s": rng.normal(100.0 + 20.0 * k, 10.0),
                    "num_threads_mean": (8.0 + k) if constant_threads
                    else 8.0 + k + rng.normal(0.0, 0.5),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def make_session():
    return make_wide_session
