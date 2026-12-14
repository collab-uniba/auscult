"""Sequential accumulation lanes of L3.

All charts implement the ``SequentialChart`` contract: one ``update`` per
closed window, reset governed ONLY by the reference lifecycle (never by
the per-window fusion, never by the conformal layer), checkpointable
state (state class: sequential).

Input convention: charts consume conformal p-values (lower = more
anomalous). The CUSUM statistic and every score follow the system-wide
convention higher = more anomalous.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.stats import norm

from ros2_anomaly.stats.conformal import SimpleJumperMartingale  # noqa: E402
from ros2_anomaly.stats.conformal.martingale import MartingaleState  # noqa: E402


@dataclass(slots=True)
class ChartState:
    """Snapshot of a chart after one update (and its checkpoint payload)."""

    statistic: float
    triggered: bool
    n_updates: int


@runtime_checkable
class SequentialChart(Protocol):
    """Contract of every L3 accumulation lane."""

    def update(self, value: float) -> ChartState:
        """Consume one window value; return the chart state after it."""
        ...

    def reset(self) -> None:
        """Lifecycle-governed reset (authorised retraining only)."""
        ...

    def get_state(self) -> object:
        """Checkpoint payload; round-trips through ``set_state``."""
        ...

    def set_state(self, state: object) -> None:
        ...


class PvalueCusum:
    """One-sided CUSUM on probit-transformed conformal p-values.

    z = -Phi^{-1}(p) is standard normal under the null (uniform p), large
    positive under anomaly (small p). S = max(0, S + z - k) with the SPC
    allowance k; the transform makes the chart immune to the scale and
    tails of the raw metric (no raw-value targets on
    60-window estimates).

    The chart triggers only once it has seen ``n_min_activation`` updates:
    before that it accumulates evidence but stays silent, so short-lived
    series never alarm on warm-up noise.
    """

    def __init__(
        self,
        allowance: float = 0.5,
        threshold: float = 5.0,
        n_min_activation: int = 30,
        p_floor: float = 1e-6,
    ) -> None:
        if allowance < 0.0:
            raise ValueError(f"allowance must be >= 0, got {allowance}")
        if threshold <= 0.0:
            raise ValueError(f"threshold must be > 0, got {threshold}")
        if not 0.0 < p_floor < 0.5:
            raise ValueError(f"p_floor must be in (0, 0.5), got {p_floor}")
        self.allowance = float(allowance)
        self.threshold = float(threshold)
        self.n_min_activation = int(n_min_activation)
        self.p_floor = float(p_floor)
        self._statistic = 0.0
        self._n_updates = 0

    @property
    def statistic(self) -> float:
        return self._statistic

    @property
    def n_updates(self) -> int:
        return self._n_updates

    @property
    def active(self) -> bool:
        return self._n_updates >= self.n_min_activation

    @property
    def triggered(self) -> bool:
        return self.active and self._statistic >= self.threshold

    def update(self, value: float) -> ChartState:
        """Consume one conformal p-value."""
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"p-value must be in [0,1], got {value}")
        p = min(max(value, self.p_floor), 1.0 - self.p_floor)
        z = float(-norm.ppf(p))
        self._statistic = max(0.0, self._statistic + z - self.allowance)
        self._n_updates += 1
        return self.state()

    def state(self) -> ChartState:
        return ChartState(
            statistic=self._statistic,
            triggered=self.triggered,
            n_updates=self._n_updates,
        )

    def reset(self) -> None:
        self._statistic = 0.0
        self._n_updates = 0

    def get_state(self) -> ChartState:
        return self.state()

    def set_state(self, state: ChartState) -> None:
        self._statistic = float(state.statistic)
        self._n_updates = int(state.n_updates)


class RegimeAwareCusum:
    """One ``PvalueCusum`` per regime, with freeze/resume semantics.

    ``update(value, regime)`` advances ONLY the chart of the current
    regime; every other chart is frozen (statistic and activation counter
    untouched). A creep that spans several regime changes keeps its
    accumulated evidence in its regime's chart and survives the changes.
    """

    def __init__(
        self,
        allowance: float = 0.5,
        threshold: float = 5.0,
        n_min_activation: int = 30,
        p_floor: float = 1e-6,
    ) -> None:
        self._kwargs = dict(
            allowance=allowance,
            threshold=threshold,
            n_min_activation=n_min_activation,
            p_floor=p_floor,
        )
        self._charts: dict[str, PvalueCusum] = {}

    def chart(self, regime: object) -> PvalueCusum:
        """The chart of ``regime``, created lazily on first access."""
        key = str(regime)
        if key not in self._charts:
            self._charts[key] = PvalueCusum(**self._kwargs)
        return self._charts[key]

    @property
    def regimes(self) -> list[str]:
        return sorted(self._charts)

    @property
    def any_triggered(self) -> bool:
        return any(c.triggered for c in self._charts.values())

    @property
    def triggered_regimes(self) -> list[str]:
        return sorted(k for k, c in self._charts.items() if c.triggered)

    def update(self, value: float, regime: object) -> ChartState:
        return self.chart(regime).update(value)

    def reset(self) -> None:
        for chart in self._charts.values():
            chart.reset()

    def get_state(self) -> dict[str, ChartState]:
        return {k: c.get_state() for k, c in self._charts.items()}

    def set_state(self, state: dict[str, ChartState]) -> None:
        self._charts = {}
        for key, chart_state in state.items():
            self.chart(key).set_state(chart_state)


def mann_kendall_test(values) -> tuple[float, float]:
    """Two-sided Mann-Kendall trend test with tie correction.

    Returns ``(p_value, z)``; z > 0 for an increasing trend. For fewer
    than 3 points or a degenerate (all-tied) series returns (1.0, 0.0).
    """
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 3:
        return 1.0, 0.0
    diff_sign = np.sign(x[None, :] - x[:, None])
    s = float(np.sum(np.triu(diff_sign, k=1)))
    _, counts = np.unique(x, return_counts=True)
    ties = counts[counts > 1]
    var = (n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18.0
    if var <= 0.0:
        return 1.0, 0.0
    if s > 0:
        z = (s - 1.0) / np.sqrt(var)
    elif s < 0:
        z = (s + 1.0) / np.sqrt(var)
    else:
        z = 0.0
    p = float(2.0 * norm.sf(abs(z)))
    return min(p, 1.0), float(z)


def sen_slope(values) -> float:
    """Sen's slope: median of all pairwise slopes. 0.0 below 2 points."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        return 0.0
    idx = np.arange(n, dtype=np.float64)
    di = idx[None, :] - idx[:, None]
    dx = x[None, :] - x[:, None]
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    return float(np.median(dx[mask] / di[mask]))


@dataclass(slots=True)
class TrendResult:
    p_value: float
    slope: float
    n: int


@dataclass(slots=True)
class TrendVoteState:
    values: tuple
    n_updates: int


class TrendVote:
    """Second trend vote: Mann-Kendall + Sen slope on a long window.

    The only chart allowed to judge a node from birth: with fewer than
    ``min_points`` observations it is NEUTRAL (p=1, slope=0), never an
    exception. Default window: 360 windows (1 hour at 10 s/window).
    """

    def __init__(self, window: int = 360, min_points: int = 10, alpha: float = 0.05) -> None:
        if window < min_points:
            raise ValueError(f"window ({window}) must be >= min_points ({min_points})")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0,1), got {alpha}")
        self.window = int(window)
        self.min_points = int(min_points)
        self.alpha = float(alpha)
        self._values: deque[float] = deque(maxlen=self.window)
        self._n_updates = 0

    @property
    def n_updates(self) -> int:
        return self._n_updates

    def result(self) -> TrendResult:
        vals = list(self._values)
        if len(vals) < self.min_points:
            return TrendResult(p_value=1.0, slope=0.0, n=len(vals))
        p, _ = mann_kendall_test(vals)
        return TrendResult(p_value=p, slope=sen_slope(vals), n=len(vals))

    def update(self, value: float) -> ChartState:
        if not np.isfinite(value):
            raise ValueError(f"value must be finite, got {value}")
        self._values.append(float(value))
        self._n_updates += 1
        res = self.result()
        return ChartState(
            statistic=res.slope,
            triggered=res.n >= self.min_points and res.p_value < self.alpha,
            n_updates=self._n_updates,
        )

    def reset(self) -> None:
        self._values.clear()
        self._n_updates = 0

    def get_state(self) -> TrendVoteState:
        return TrendVoteState(values=tuple(self._values), n_updates=self._n_updates)

    def set_state(self, state: TrendVoteState) -> None:
        self._values = deque(state.values, maxlen=self.window)
        self._n_updates = int(state.n_updates)


@dataclass(slots=True)
class HostLaneState:
    cusum: dict
    martingale: dict


class HostLane:
    """CUSUM + martingale on the host-global series.

    Covers the distributed creep that no per-node series sees and provides the statistical half of the monotonicity veto for
    the regime policy: ``veto_active`` is True as soon as either the
    CUSUM or the martingale of ANY host series has triggered.

    One (PvalueCusum, SimpleJumperMartingale) pair per host series,
    created lazily; feed the conformal p-value of each series' window.
    """

    def __init__(
        self,
        cusum_kwargs: dict | None = None,
        martingale_kwargs: dict | None = None,
    ) -> None:
        self._cusum_kwargs = dict(cusum_kwargs or {})
        self._martingale_kwargs = dict(martingale_kwargs or {})
        self._cusums: dict[str, PvalueCusum] = {}
        self._martingales: dict[str, SimpleJumperMartingale] = {}

    def lane(self, series: str = "host") -> tuple[PvalueCusum, SimpleJumperMartingale]:
        if series not in self._cusums:
            self._cusums[series] = PvalueCusum(**self._cusum_kwargs)
            self._martingales[series] = SimpleJumperMartingale(**self._martingale_kwargs)
        return self._cusums[series], self._martingales[series]

    @property
    def series(self) -> list[str]:
        return sorted(self._cusums)

    @property
    def veto_active(self) -> bool:
        return any(c.triggered for c in self._cusums.values()) or any(
            m.triggered for m in self._martingales.values()
        )

    def update(self, value: float, series: str = "host") -> ChartState:
        """Consume one conformal p-value of one host-global series."""
        cusum, martingale = self.lane(series)
        state = cusum.update(value)
        martingale.update(value)
        return state

    def reset(self) -> None:
        for cusum in self._cusums.values():
            cusum.reset()
        for martingale in self._martingales.values():
            martingale.reset()

    def get_state(self) -> HostLaneState:
        return HostLaneState(
            cusum={k: c.get_state() for k, c in self._cusums.items()},
            martingale={k: m.get_state() for k, m in self._martingales.items()},
        )

    def set_state(self, state: HostLaneState) -> None:
        self._cusums = {}
        self._martingales = {}
        for key, chart_state in state.cusum.items():
            cusum, _ = self.lane(key)
            cusum.set_state(chart_state)
        for key, mart_state in state.martingale.items():
            _, martingale = self.lane(key)
            if not isinstance(mart_state, MartingaleState):
                mart_state = MartingaleState(**mart_state)
            martingale.set_state(mart_state)
