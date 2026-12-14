"""The alarm method of the Step: a per-node scale, a gate on regime changes, thresholds calibrated as for fixed
thresholds.

At every window of a recording the method:

1. standardises each node score with the centre and the scale of that node on the clean windows of the training
   boots of the same machine, ``z = (score - centre) / scale``, and takes the largest ``z``, or the mean of the five
   largest when the detector aggregates its nodes that way (``scaled_statistic``);
2. passes that statistic through the gate (``RegimeGate``): when ``K`` or more nodes jump together against their own
   recent history, the window is a regime change and not a fault, the channel is suspended and its value does not
   count until the detector has settled again;
3. compares the value with the thresholds calibrated at the four nominal rates on the clean windows of the training
   boots passed through the same chain, under the persistence rule of the entry.

Centres and scales are learned per node name, where the trailing random identifier of a node name (six or more
hexadecimal digits, or four or more decimal digits) is replaced by ``#``, so that the nodes that change name at every
start share their centre and scale. A node never seen in training, seen on fewer than ``min_windows`` clean windows,
or constant there, takes the centre and the scale of the typical node of the machine (the medians over the nodes that
are seen enough); every scale is at least ``floor`` times the scale of the typical node.

When the detector does not read node names (``without_names``), there is no scale and the gate works on the score of
the detector. When the class of the entry is not one of ``classes``, when the entry has no node scores, or when the
persistence rule is the cumulative sum and the scale would be used, the method falls back to fixed thresholds.

While the channel is suspended the gate can raise a warning: the channel is suspended, the alarm is off, and the
persistence rule on the statistic that is not suspended (less the accepted shift) would be on. The warning is read in
one of three ways (``READINGS``): never counted; counted on the clean windows only within the suspensions that do not
open within ``WARNING_TOLERANCE_WINDOWS`` windows of the regime change declared in the recording
(``regime_change.py``); always counted on the clean windows.
"""
from __future__ import annotations

import copy
import re
import warnings
from collections import deque

import numpy as np

from ros2_anomaly.alarms.bench import Method
from ros2_anomaly.evaluation.operating_points import NOMINAL_RATES, calibrate
from ros2_anomaly.evaluation.persistence import OnlineRule

# the frozen choices (configs/alarms/step_method.yaml): the gate, the scale, the reading of the warning
GATE = dict(K=10, H=36, return_to_quiet=True, guard=6, quiet=6, cap=2, W=24, c=4.0, min_history=6)
SCALE = dict(q=0.99, floor=0.10, min_windows=120)
CLASSES = ("step", "broken_correlation")
READINGS = ("not_counted", "only_if_wrong", "always_counted")
WARNING_TOLERANCE_WINDOWS = 6


# ====================================================================== the gate
class RegimeGate:
    """The gate on regime changes, measured on the history of each node within the recording.

    A node jumps at a window when its score is above ``median + c * max(max - median, |median| / 2)`` of its last
    ``W`` finite scores in the recording (at least ``min_history`` of them). With ``K`` or more nodes jumping the
    window is wide: the history of the nodes is not updated, and the channel is suspended (at most ``cap`` times per
    recording). With ``return_to_quiet`` the channel comes back when at least ``guard`` windows have passed since the
    last wide window and the last ``quiet`` windows have the statistic back below its level before the event (median
    plus five robust deviations of its last ``W`` windows that were not high); if after ``H`` windows from the last
    wide window it has not come back, the new level is accepted: the median of the last 12 values less the level of
    before is subtracted from then on. Without ``return_to_quiet`` the suspension lasts ``H`` windows after the last
    wide one. While suspended, and at the wide window that opens a suspension, the gate returns -inf."""

    def __init__(self, K, H, return_to_quiet, guard, quiet, cap, W, c, min_history):
        self.K, self.H, self.return_to_quiet = int(K), int(H), bool(return_to_quiet)
        self.guard, self.quiet, self.cap = int(guard), int(quiet), int(cap)
        self.W, self.c, self.min_history = int(W), float(c), int(min_history)
        self.history = None                      # node history, circular (W, nodes)
        self.pos = 0
        self.level_history = deque(maxlen=self.W)    # last values that were not high (already shifted)
        self.last_values = deque(maxlen=12)          # last values, for the shift that accepts a new level
        self.i, self.last_wide, self.quiet_run = -1, -10 ** 9, 0
        self.suspended, self.openings, self.shift = False, 0, 0.0

    def _wide(self, nodes):
        if nodes is None:
            return False
        x = np.asarray(nodes, float)
        if self.history is None:
            self.history = np.full((self.W, len(x)), np.nan)
        finite = np.isfinite(x)
        ok = np.isfinite(self.history).sum(0) >= self.min_history
        wide = False
        if ok.any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(self.history, axis=0)
                mx = np.nanmax(self.history, axis=0)
            level = med + self.c * np.maximum(np.maximum(mx - med, 0.5 * np.abs(med)), 1e-9)
            wide = int(np.count_nonzero(ok & finite & (x > level))) >= self.K
        if not wide:
            self.history[self.pos] = np.where(finite, x, np.nan)
            self.pos = (self.pos + 1) % self.W
        return wide

    def _high(self, x):
        """Is the value above its level of before (the history of the values that were not high)?"""
        if len(self.level_history) < self.min_history:
            return False, None
        v = np.fromiter(self.level_history, float)
        m0 = float(np.median(v))
        d = float(1.4826 * np.median(np.abs(v - m0)))
        return x > m0 + 5.0 * max(d, 0.05 * abs(m0), 1e-9), m0

    def window(self, s, nodes):
        self.i += 1
        wide = self._wide(nodes)
        finite = np.isfinite(s)
        x = s - self.shift if finite else np.nan
        high, m0 = self._high(x) if finite else (False, None)
        if finite:
            self.last_values.append(x)
        if wide:
            if not self.suspended and self.openings < self.cap:
                self.suspended = True
                self.openings += 1
            if self.suspended:
                self.last_wide, self.quiet_run = self.i, 0
        elif self.suspended:
            since = self.i - self.last_wide
            if self.return_to_quiet:
                self.quiet_run = 0 if (high or not finite) else self.quiet_run + 1
                if since >= self.guard and self.quiet_run >= self.quiet:
                    self.suspended = False
                elif since >= self.H:
                    if m0 is not None and len(self.last_values):
                        step = float(np.median(np.fromiter(self.last_values, float))) - m0
                        if step > 0:
                            self.shift += step
                            x -= step
                    self.suspended = False
            elif since > self.H:
                self.suspended = False
        if finite and not high and not self.suspended and not wide:
            self.level_history.append(x)
        if self.suspended or wide and self.openings <= self.cap and self.i == self.last_wide:
            return -np.inf
        return x if finite else -np.inf


def jumping_nodes(history, x, c, min_history):
    """How many nodes of the window `x` jump against the gate history taken just before the window (read only)."""
    if history is None or x is None:
        return 0
    x = np.asarray(x, float)
    finite = np.isfinite(x)
    ok = np.isfinite(history).sum(0) >= min_history
    if not ok.any():
        return 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(history, axis=0)
        mx = np.nanmax(history, axis=0)
    level = med + c * np.maximum(np.maximum(mx - med, 0.5 * np.abs(med)), 1e-9)
    return int(np.count_nonzero(ok & finite & (x > level)))


# ====================================================================== the scale per node
_RANDOM_ID = re.compile(r"_(?:[0-9a-f]{6,}|[0-9]{4,})$")


def node_form(name):
    """The form of a node name: a trailing random identifier becomes #."""
    return _RANDOM_ID.sub("_#", str(name))


def columns_per_form(names):
    """{form: column indices} for the node names of a recording."""
    out = {}
    for j, x in enumerate(names):
        out.setdefault(node_form(x), []).append(j)
    return out


class NodeScales:
    """Centre and scale per node form on one machine, from the clean windows given.

    centre = median; scale = quantile ``q`` less the median, at least ``floor`` times the scale of the typical node.
    A form is alive if it has at least ``min_windows`` finite clean scores and a positive scale. The typical node has
    the median of the centres and the median of the scales of the alive forms; a form that is not alive takes them."""

    def __init__(self, q=SCALE["q"], floor=SCALE["floor"], min_windows=SCALE["min_windows"]):
        self.q, self.floor, self.min_windows = float(q), float(floor), int(min_windows)
        self.centre, self.scale, self.n, self.recordings = {}, {}, {}, {}
        self.typical_centre, self.typical_scale, self.scale_floor = 0.0, 1.0, 0.0

    def fit(self, recordings):
        """recordings: list of (node names, matrix rows x nodes of the clean windows only)."""
        per = {}
        for names, M in recordings:
            if M is None or not len(M) or not len(names):
                continue
            for f, jj in columns_per_form(names).items():
                x = np.asarray(M[:, jj], float).ravel()
                x = x[np.isfinite(x)]
                if x.size:
                    per.setdefault(f, []).append(x)
        alive = {}
        for f, pieces in per.items():
            x = np.concatenate(pieces)
            med = float(np.median(x))
            d = float(np.quantile(x, self.q) - med)
            self.n[f], self.recordings[f] = int(x.size), len(pieces)
            if x.size >= self.min_windows and d > 0:
                alive[f] = (med, d)
        if alive:
            self.typical_centre = float(np.median([c for c, _ in alive.values()]))
            self.typical_scale = float(np.median([d for _, d in alive.values()]))
            self.scale_floor = self.floor * self.typical_scale
            forms = sorted(alive)
            for f, d in zip(forms, [alive[f][1] for f in forms]):
                self.centre[f], self.scale[f] = alive[f][0], max(d, self.scale_floor)
        return self

    def of(self, form):
        """(centre, scale, alive) of a form; for a form that is not alive, those of the typical node."""
        if form in self.centre:
            return self.centre[form], self.scale[form], True
        return self.typical_centre, self.typical_scale, False

    def vectors(self, names):
        """Centre, scale and alive, column by column, for the node names of a recording."""
        c = np.empty(len(names))
        s = np.empty(len(names))
        v = np.zeros(len(names), bool)
        for j, x in enumerate(names):
            c[j], s[j], v[j] = self.of(node_form(x))
        return c, s, v


def scaled_statistic(M, centre, scale, top5):
    """The statistic of every row of M (rows x nodes): the largest standardised node score, or the mean of the (up
    to) five largest finite ones with top5. Scores that are not finite do not count; a row without finite scores
    gives NaN."""
    M = np.asarray(M, float)
    if M.ndim == 1:
        M = M[None, :]
    n, p = M.shape
    if p == 0:
        return np.full(n, np.nan)
    finite = np.isfinite(M)
    with np.errstate(invalid="ignore"):
        Z = (M - centre[None, :]) / scale[None, :]
    Zm = np.where(finite, Z, -np.inf)
    if top5:
        k = min(5, Zm.shape[1])
        highest = -np.partition(-Zm, k - 1, axis=1)[:, :k]
        ok = np.isfinite(highest)
        total = np.where(ok, highest, 0.0).sum(1)
        count = ok.sum(1)
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)
    m = Zm.max(axis=1)
    return np.where(np.isfinite(m), m, np.nan)


def aggregates_top5(training):
    """True if on the clean training windows the score of the detector is the mean of its five highest node scores
    (within rtol 1e-4 and atol 1e-6 on at least 80% of the windows where both are finite)."""
    ok = total = 0
    for p in training:
        if p.node_scores is None or p.node_scores.shape[1] < 5 or not len(p.scores):
            continue
        A = np.where(np.isfinite(p.node_scores), p.node_scores, -np.inf).astype(float)
        t5 = -np.partition(-A, 4, axis=1)[:, :5]
        t5 = t5.mean(1)
        f = np.isfinite(p.scores) & np.isfinite(t5)
        ok += int(np.isclose(t5[f], p.scores[f], rtol=1e-4, atol=1e-6).sum())
        total += int(f.sum())
    return total > 0 and ok / total >= 0.8


# ====================================================================== the method
class GateAndScale(Method):
    """The alarm method of the Step (module docstring). Parameters: without_names (required, True or False: the
    detector does not read node names); the gate (GATE); the scale (SCALE); scale (True); cross_fitted (True: the clean
    windows of each training fold are standardised with centres and scales learned on the other training folds);
    classes."""
    name = "gate_and_scale"
    uses_nodes = True

    def __init__(self, without_names=None, K=GATE["K"], H=GATE["H"], return_to_quiet=GATE["return_to_quiet"],
                 guard=GATE["guard"], quiet=GATE["quiet"], cap=GATE["cap"], W=GATE["W"], c=GATE["c"],
                 min_history=GATE["min_history"], q=SCALE["q"], floor=SCALE["floor"], min_windows=SCALE["min_windows"],
                 scale=True, cross_fitted=True, classes=CLASSES):
        super().__init__(without_names=without_names, K=K, H=H, return_to_quiet=return_to_quiet, guard=guard,
                         quiet=quiet, cap=cap, W=W, c=c, min_history=min_history, q=q, floor=floor,
                         min_windows=min_windows, scale=scale, cross_fitted=cross_fitted, classes=classes)
        if not isinstance(without_names, (bool, np.bool_)):
            raise ValueError("gate_and_scale: the parameter without_names (the detector does not read node names: "
                             f"True or False) must be given; got {without_names!r}")
        self.without_names = bool(without_names)
        self.gate_arguments = (int(K), int(H), bool(return_to_quiet), int(guard), int(quiet), int(cap), int(W),
                               float(c), int(min_history))
        self.q, self.floor, self.min_windows = float(q), float(floor), int(min_windows)
        self.wants_scale, self.cross_fitted = bool(scale), bool(cross_fitted)
        self.classes = tuple(classes)
        self.name = "gate_and_scale" + ("" if (scale and not self.without_names) else ":gate_only")

    # ------------------------------------------------------------------ fitting
    def _scales(self, recordings, machine):
        mine = [p for p in recordings if p.machine == machine and p.node_scores is not None and len(p.scores)]
        return NodeScales(q=self.q, floor=self.floor, min_windows=self.min_windows).fit(
            [(p.node_names, p.node_scores) for p in mine])

    def _statistic(self, scales, names, M):
        c, s, _v = scales.vectors(names)
        return scaled_statistic(M, c, s, self.top5)

    def _gated(self, statistic, nodes):
        """The series of a recording passed through a new gate, window by window."""
        g = RegimeGate(*self.gate_arguments)
        if nodes is None:
            return np.array([g.window(x, None) for x in np.asarray(statistic, float).tolist()], float)
        return np.array([g.window(x, nodes[i]) for i, x in enumerate(np.asarray(statistic, float).tolist())], float)

    def fit(self, training, context):
        self.rule = context.rule
        self.alarm_kind = "trigger" if self.rule == "CU" else "level"
        self.machines = tuple(context.machines)
        rates = np.asarray(context.nominal_rates, float)
        with_nodes = [p for p in training if p.node_scores is not None and len(p.scores)]
        self.on = context.fault_class in self.classes and bool(with_nodes)
        self.with_scale = self.on and self.wants_scale and not self.without_names
        if self.with_scale and self.rule == "CU":
            self.on = self.with_scale = False             # declared: out of the field of use, fixed thresholds
        every = [p for p in training if len(p.scores)]
        if not self.on:
            self.thresholds = {m: calibrate([p.scores for p in every if p.machine == m], self.rule, rates)
                               for m in self.machines}
            return
        statistic = {}
        if self.with_scale:
            self.top5 = aggregates_top5(with_nodes)
            self.scales = {m: self._scales(with_nodes, m) for m in self.machines}
            folds = sorted({p.fold for p in with_nodes})
            if self.cross_fitted and len(folds) >= 2:
                for t in folds:
                    others = [p for p in with_nodes if p.fold != t]
                    scales_t = {m: self._scales(others, m) for m in self.machines}
                    for p in with_nodes:
                        if p.fold == t:
                            statistic[id(p)] = self._statistic(scales_t[p.machine], p.node_names, p.node_scores)
            else:
                for p in with_nodes:
                    statistic[id(p)] = self._statistic(self.scales[p.machine], p.node_names, p.node_scores)
            used = with_nodes                              # a recording without node scores has no statistic
        else:
            for p in every:
                statistic[id(p)] = np.asarray(p.scores, float)
            used = every
        series = {id(p): self._gated(statistic[id(p)], p.node_scores) for p in used}
        self.thresholds = {m: calibrate([series[id(p)] for p in used if p.machine == m], self.rule, rates)
                           for m in self.machines}

    # ------------------------------------------------------------------ judging
    def new_recording(self, info):
        m = info["machine"]
        th, k = self.thresholds.get(m, (np.full(len(NOMINAL_RATES), np.nan), 0.0))
        rule = OnlineRule(self.rule, th, k)
        if not self.on:
            return _AsFixed(rule)
        gate = RegimeGate(*self.gate_arguments)
        if not self.with_scale:
            return _State(None, None, gate, rule, False)
        names = info.get("node_names")
        if names is None:
            return _Mute()
        return _State(self.scales[m], names, gate, rule, self.top5)


class _AsFixed:
    mute = False

    def __init__(self, rule):
        self.rule = rule

    def window(self, s, nodes):
        return self.rule.window(s)


class _Mute:
    """A recording without node names where they are needed: it never alarms. A judge sees it from `mute`."""
    mute = True

    def window(self, s, nodes):
        return np.zeros(len(NOMINAL_RATES), bool)


class _State:
    """Online: statistic (with the scale), gate, persistence rule. It keeps, for who looks from outside, the last
    statistic (u), whether the channel is suspended (suspended) and whether a suspension opened at this window
    (warning: the warning of a regime change, one per suspension)."""
    mute = False

    def __init__(self, scales, names, gate, rule, top5):
        self.scales, self.names, self.gate, self.rule, self.top5 = scales, names, gate, rule, top5
        self.ready = False
        self.u, self.x, self.suspended, self.warning = np.nan, np.nan, False, False

    def window(self, s, nodes):
        if self.scales is None:
            u = s
        elif nodes is None:
            u = np.nan
        else:
            if not self.ready:
                self.c, self.s, self.v = self.scales.vectors(self.names)
                self.ready = True
            u = float(scaled_statistic(nodes, self.c, self.s, self.top5)[0])
        before = self.gate.suspended
        x = self.gate.window(u, nodes)
        self.u, self.x = u, x
        self.suspended = bool(self.gate.suspended) or (x == -np.inf and np.isfinite(u))
        self.warning = bool(self.gate.suspended and not before)
        return self.rule.window(x)


# ====================================================================== the warning and its three readings
def apply_with_warning(method, rec, names=None):
    """The fitted method on one recording, one window at a time, with the state of the gate.

    Returns (A, AV, SU, OP, mute): alarms (rows, 4); warning (rows, 4): the channel is suspended, the alarm is off,
    and the persistence rule of the entry on the statistic that is not suspended (less the accepted shift), with the
    thresholds of the method, would be on; SU: the channel is suspended (rows); OP: a suspension opens at the row
    (rows); mute. Without a gate (fixed thresholds, or the method out of its field of use) AV, SU and OP are all
    false. `names` are the node names given to the method (None: those of the recording)."""
    m = copy.deepcopy(method)
    names = list(rec.node_names) if (names is None and rec.node_names is not None) else names
    st = m.new_recording({"machine": rec.machine, "node_names": names})
    n = rec.n
    A, AV = np.zeros((n, len(NOMINAL_RATES)), bool), np.zeros((n, len(NOMINAL_RATES)), bool)
    SU, OP = np.zeros(n, bool), np.zeros(n, bool)
    g = getattr(st, "gate", None)
    free = None
    if g is not None:
        th, kk = method.thresholds[rec.machine]
        free = OnlineRule(method.rule, th, kk)
    uses = bool(method.uses_nodes) and rec.node_scores is not None
    s = rec.scores.tolist()
    for i in range(n):
        opened_before = g.openings if g is not None else 0
        A[i] = st.window(s[i], rec.node_scores[i].copy() if uses else None)
        if g is not None:
            u = st.u
            x = float(u) - g.shift if np.isfinite(u) else np.nan
            q = free.window(x)
            SU[i] = g.suspended
            AV[i] = q & ~A[i] & g.suspended
            OP[i] = g.openings > opened_before
    return A, AV, SU, OP, bool(getattr(st, "mute", False))


def apply_with_details(method, rec, names=None):
    """apply_with_warning, and for every warning (the window where a suspension opens) its row, the number of nodes that
    jump against the gate history taken just before the window and the number of alive nodes; and per row the index of
    the suspension it belongs to (-1 outside). Returns a dict with A, AV, SU, OP, mute, suspension, warnings."""
    m = copy.deepcopy(method)
    names = list(rec.node_names) if (names is None and rec.node_names is not None) else names
    st = m.new_recording({"machine": rec.machine, "node_names": names})
    n = rec.n
    A, AV = np.zeros((n, len(NOMINAL_RATES)), bool), np.zeros((n, len(NOMINAL_RATES)), bool)
    SU, OP = np.zeros(n, bool), np.zeros(n, bool)
    which = np.full(n, -1, int)
    warnings_ = []
    g = getattr(st, "gate", None)
    free = None
    if g is not None:
        th, kk = method.thresholds[rec.machine]
        free = OnlineRule(method.rule, th, kk)
    uses = bool(method.uses_nodes) and rec.node_scores is not None
    s = rec.scores.tolist()
    k = -1
    for i in range(n):
        history = g.history.copy() if (g is not None and g.history is not None) else None
        opened_before = g.openings if g is not None else 0
        A[i] = st.window(s[i], rec.node_scores[i].copy() if uses else None)
        if g is not None:
            u = st.u
            x = float(u) - g.shift if np.isfinite(u) else np.nan
            q = free.window(x)
            SU[i] = g.suspended
            AV[i] = q & ~A[i] & g.suspended
            OP[i] = g.openings > opened_before
            if st.warning:
                k += 1
                row = rec.node_scores[i] if rec.node_scores is not None else None
                alive = int(np.isfinite(row).sum()) if row is not None else 0
                warnings_.append((i, jumping_nodes(history, row, g.c, g.min_history), alive))
            if g.suspended:
                which[i] = k
    return dict(A=A, AV=AV, SU=SU, OP=OP, mute=bool(getattr(st, "mute", False)), suspension=which, warnings=warnings_)


def suspensions(SU, OP, windows, declared_change, tolerance=WARNING_TOLERANCE_WINDOWS):
    """[(opening row, last suspended row, right, distance)]: a suspension is right when its opening window is at
    most `tolerance` windows from the regime change declared in the recording (None: no change declared)."""
    out, n = [], len(SU)
    for i0 in np.flatnonzero(OP).tolist():
        j1 = i0
        while j1 + 1 < n and SU[j1 + 1] and not OP[j1 + 1]:
            j1 += 1
        d = None if declared_change is None else int(windows[i0]) - int(declared_change)
        out.append((i0, j1, d is not None and abs(d) <= tolerance, d))
    return out


def reading_states(A, AV, clean, susp):
    """The alarm state of the three readings: not counted (the alarms only); only if wrong (on the clean rows the
    alarm or the warning of the suspensions that are not right); always counted (on the clean rows the alarm or the
    warning)."""
    wrong = np.zeros(len(clean), bool)
    for i0, j1, right, _ in susp:
        if not right:
            wrong[i0:j1 + 1] = True
    return {"not_counted": A, "only_if_wrong": np.where(clean[:, None], A | (AV & wrong[:, None]), A),
            "always_counted": np.where(clean[:, None], A | AV, A)}
