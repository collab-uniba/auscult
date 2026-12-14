"""The betting method of the Slow Drift.

One series per machine: the window score of an entry. At every window the score gets a p-value against the clean
windows of the training boots of the same machine, p = (1 + #{clean >= s}) / (n + 1), ties counted against. The
series is split into L phases (the index of the window modulo L, counted from the first judged window, non-finite
windows included) and only the phase of the window bets. Every phase holds one capital per calibrator k in KAPPAS, and
the bet of k is e = k p^(k - 1); before a bet a capital below 1 is brought back to 1, S <- max(S, 1) e. The statistic
is the mean of the 6 L capitals. When it reaches the threshold of an operating point the window is a trigger and every
capital of that threshold goes back to 1; one trigger on clean windows costs one false episode.

The threshold of the nominal rate r is either the theoretical one of an e-detector, 360 / (r L) (one bet every L
windows per phase, 360 windows of 10 s per hour), or the lowest threshold of a fixed grid whose rate of triggers on the
clean training windows is at most r.

The stationary start. On the clean training windows of the machine the detector runs as a single stream: the
recordings in an order drawn with the seed [FLOW_SEED, FLOW_MACHINE_SEEDS[machine]], the p-values of every training
recording taken against the clean windows of the other boots, two passes with the state carried from one recording to
the next; in the second pass the state is saved every SAVE_EVERY windows and at the end of every recording, and the
triggers of that pass give the calibration rate. A judged recording starts from one of the saved states, the one given
by the crc32 of its first finite score (a little-endian double) and of the seed (a 64-bit integer), modulo the number
of states; the seeds 0, 1, 2 and 3 count as repetitions. Before its first finite score a recording only counts windows,
so that the phase of every window stays its index.

A series bets only when its machine has clean training windows from at least MIN_OTHER_BOOTS + 1 boots (so that every
training recording is compared with at least two other boots) and at least MIN_REFERENCE_WINDOWS of them; otherwise its
thresholds are infinite and it never triggers.

The method uses no label, no fault start, no prologue length, no window before the judged ones, no node name and no
future window: the threshold comes from the formula and from L, or from the clean training windows.
"""
from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ros2_anomaly.alarms.bench import Method
from ros2_anomaly.evaluation.operating_points import NOMINAL_RATES, WINDOW_SECONDS

KAPPAS = np.array([0.15, 0.25, 0.40, 0.50, 0.70, 0.80])
THRESHOLD_GRID = np.geomspace(1.0, 1e12, 277)
MIN_REFERENCE_WINDOWS = 32
MIN_OTHER_BOOTS = 2
SAVE_EVERY = 25
FLOW_SEED = 20261126
# the frozen seeds of the order of the stream of each machine: they fix the saved states, and with them every judgement
FLOW_MACHINE_SEEDS = {"tiago": 80164162, "tiago_pro": 1807013631, "simulation": 785039888}
JUDGEMENT_SEEDS = (0, 1, 2, 3)
DEFAULT_PHASES = 18
THRESHOLD_KINDS = ("theoretical", "calibrated")
CALIBRATION_FORMAT = "betting_calibration/1"
INSUFFICIENT_HISTORY = "insufficient history: the series does not bet"


def p_values(clean_scores: np.ndarray, scores) -> np.ndarray:
    """p = (1 + #{clean >= s}) / (n + 1) against clean scores sorted in increasing order; NaN where s is not finite."""
    s = np.asarray(scores, float)
    n = len(clean_scores)
    p = (1.0 + n - np.searchsorted(clean_scores, s, side="left")) / (n + 1.0)
    return np.where(np.isfinite(s), p, np.nan)


def bets(p) -> np.ndarray:
    """(windows, calibrators): e = k p^(k - 1) for every k of KAPPAS; NaN where p is NaN."""
    p = np.asarray(p, float)[:, None]
    return KAPPAS[None, :] * p ** (KAPPAS[None, :] - 1.0)


def theoretical_thresholds(rates, phases: int) -> np.ndarray:
    """The threshold of an e-detector for every nominal rate r of false triggers per hour: 360 / (r L)."""
    return 360.0 / (np.asarray(rates, float) * int(phases))


class Engine:
    """The capitals of one series for G thresholds at once: capitals (G, phases, calibrators)."""

    def __init__(self, thresholds, phases: int, state=None):
        self.thresholds = np.asarray(thresholds, float)
        self.active = np.isfinite(self.thresholds)
        self.phases = int(phases)
        self.capitals = (np.ones((len(self.thresholds), self.phases, len(KAPPAS))) if state is None
                         else np.array(state, float))
        self.total = self.capitals.sum(axis=(1, 2))
        self.n = self.phases * len(KAPPAS)
        self.count = 0

    def step(self, e) -> np.ndarray:
        """e: the bets of the window (calibrators,), or None when the window does not bet. The triggers (G,)."""
        f = self.count % self.phases
        self.count += 1
        if e is None:
            return np.zeros(len(self.thresholds), bool)
        v = self.capitals[:, f, :]
        n = np.maximum(v, 1.0) * e[None, :]
        self.total += (n - v).sum(axis=1)
        self.capitals[:, f, :] = n
        trigger = (self.total / self.n >= self.thresholds) & self.active
        if trigger.any():
            self.capitals[trigger] = 1.0
            self.total[trigger] = self.n
        return trigger

    def statistic(self) -> np.ndarray:
        return self.total / self.n


@dataclass
class MachineCalibration:
    """What the method learns on one machine.

    clean_scores: the finite clean training scores, sorted; thresholds: one per nominal rate; states: the saved states
    (states, thresholds, phases, calibrators) or None; calibration_rate: triggers per clean hour of the second pass at
    the thresholds (None with an insufficient history); hours: clean training hours; theoretical_thresholds and
    calibration_rate_at_theoretical: for calibrated thresholds, the theoretical ones and the rate of the grid threshold
    reached by each of them."""
    machine: str
    phases: int
    threshold_kind: str
    clean_scores: np.ndarray
    thresholds: np.ndarray
    states: np.ndarray | None
    calibration_rate: np.ndarray | None
    hours: float
    boots: int
    recordings: int
    note: str = ""
    theoretical_thresholds: np.ndarray | None = None
    calibration_rate_at_theoretical: np.ndarray | None = None

    def diagnosis(self) -> dict:
        """The calibration in short, one value per field (lists for the four operating points)."""
        d = dict(machine=self.machine, phases=self.phases, recordings=self.recordings, boots=self.boots,
                 reference_windows=len(self.clean_scores))
        if self.note:
            d["note"] = self.note
            return d
        d.update(thresholds=[float(x) for x in self.thresholds],
                 calibration_rate=[float(x) for x in self.calibration_rate])
        if self.threshold_kind == "calibrated":
            d.update(theoretical_thresholds=[float(c) for c in self.theoretical_thresholds],
                     calibration_rate_at_theoretical=[float(x) for x in self.calibration_rate_at_theoretical])
        d["calibration_hours"] = self.hours
        return d


def empty_calibration(machine: str, phases: int = DEFAULT_PHASES, threshold_kind: str = "theoretical",
                      n_points: int = len(NOMINAL_RATES)) -> MachineCalibration:
    """The calibration of a machine without training: no clean scores, infinite thresholds, no state."""
    return MachineCalibration(machine=machine, phases=int(phases), threshold_kind=threshold_kind, clean_scores=np.zeros(0),
                              thresholds=np.full(n_points, np.inf), states=None, calibration_rate=None, hours=0.0, boots=0,
                              recordings=0, note=INSUFFICIENT_HISTORY)


def calibrate_machine(recordings: Sequence[tuple[str, np.ndarray]], machine: str, phases: int = DEFAULT_PHASES,
                      threshold_kind: str = "theoretical", rates=NOMINAL_RATES) -> MachineCalibration:
    """The calibration on one machine. recordings: (boot, clean scores) of the training recordings of the machine, in
    the order of the training set (the stream follows a permutation of that order). threshold_kind: "theoretical" (360
    / (r L)) or "calibrated" (the lowest threshold of THRESHOLD_GRID with a calibration rate at most r)."""
    if threshold_kind not in THRESHOLD_KINDS:
        raise ValueError(f"threshold_kind {threshold_kind!r}")
    phases = int(phases)
    rates = np.asarray(rates, float)
    recs = [(str(b), np.asarray(s, float)) for b, s in recordings if len(s)]
    boots = sorted({b for b, _ in recs})
    clean = np.sort(np.concatenate([s[np.isfinite(s)] for _, s in recs])) if recs else np.zeros(0)
    if len(boots) < MIN_OTHER_BOOTS + 1 or len(clean) < MIN_REFERENCE_WINDOWS:
        c = empty_calibration(machine, phases, threshold_kind, len(rates))
        c.clean_scores, c.boots, c.recordings = clean, len(boots), len(recs)
        return c
    # the p-values of a training recording leave out its own boot
    per_boot = {b: np.sort(np.concatenate([s[np.isfinite(s)] for c, s in recs if c != b])) for b in boots}
    E = [bets(p_values(per_boot[b], s)) if len(per_boot[b]) >= MIN_REFERENCE_WINDOWS
         else np.full((len(s), len(KAPPAS)), np.nan) for b, s in recs]
    hours = sum(len(s) for _, s in recs) * WINDOW_SECONDS / 3600.0
    th = theoretical_thresholds(rates, phases) if threshold_kind == "theoretical" else THRESHOLD_GRID
    counts = np.zeros(len(th))
    saved = []
    order = np.random.default_rng([FLOW_SEED, FLOW_MACHINE_SEEDS[machine]]).permutation(len(E))
    engine = Engine(th, phases)
    for second_pass in (False, True):
        k = 0
        for i in order:
            e = E[i]
            for t in range(len(e)):
                trig = engine.step(e[t] if np.isfinite(e[t, 0]) else None)
                if second_pass:
                    counts += trig
                    k += 1
                    if k % SAVE_EVERY == 0 or t == len(e) - 1:
                        saved.append(engine.capitals.copy())
    rate = counts / hours
    c = MachineCalibration(machine=machine, phases=phases, threshold_kind=threshold_kind, clean_scores=clean,
                           thresholds=th.copy(), states=None, calibration_rate=rate, hours=hours, boots=len(boots),
                           recordings=len(recs))
    selected = list(range(len(th)))
    if threshold_kind == "calibrated":
        idx = []
        for r in rates:
            ok = np.flatnonzero(rate <= r)
            idx.append(int(ok[0]) if len(ok) else -1)
        c.thresholds = np.array([th[i] if i >= 0 else np.inf for i in idx])
        c.calibration_rate = np.array([float(rate[i]) if i >= 0 else 0.0 for i in idx])
        theo = theoretical_thresholds(rates, phases)
        at = [int(min(np.searchsorted(th, x, side="left"), len(th) - 1)) for x in theo]
        c.theoretical_thresholds = theo
        c.calibration_rate_at_theoretical = np.array([float(rate[i]) for i in at])
        selected = [i if i >= 0 else 0 for i in idx]
    c.states = np.stack([s[selected] for s in saved]) if saved else None
    return c


class BettingRecording:
    """The online state of the betting on one recording: window(score) gives one boolean per operating point."""

    def __init__(self, calibration: MachineCalibration, seed: int = 0):
        self.clean_scores = calibration.clean_scores
        self.thresholds = calibration.thresholds
        self.states = calibration.states
        self.phases = int(calibration.phases)
        self.seed = int(seed)
        self.engine = None
        self.skipped = 0

    def _start(self, s: float) -> None:
        state = None
        if self.states is not None:
            j = zlib.crc32(struct.pack("<dq", float(s), self.seed)) % len(self.states)
            state = self.states[j]
        self.engine = Engine(self.thresholds, self.phases, state)
        self.engine.count = self.skipped

    def window(self, s, nodes=None) -> np.ndarray:
        if s is None or not np.isfinite(s):
            if self.engine is None:
                self.skipped += 1
                return np.zeros(len(self.thresholds), bool)
            return self.engine.step(None)
        if self.engine is None:
            self._start(s)
        if len(self.clean_scores) < MIN_REFERENCE_WINDOWS:
            return self.engine.step(None)
        n = len(self.clean_scores)
        p = (1.0 + n - np.searchsorted(self.clean_scores, s, side="left")) / (n + 1.0)
        return self.engine.step(KAPPAS * p ** (KAPPAS - 1.0))


def apply_calibration(scores, calibration: MachineCalibration, seed: int = 0) -> np.ndarray:
    """One whole recording, one window at a time in time order: the triggers (windows, points)."""
    rec = BettingRecording(calibration, seed)
    s = np.asarray(scores, float).tolist()
    return np.array([rec.window(x) for x in s], bool).reshape(len(s), len(rec.thresholds))


class Betting(Method):
    """The betting as a method of the bench. Parameters: threshold_kind ("theoretical" or "calibrated"), phases (L, the
    constant of the detector; DEFAULT_PHASES when it is not known) and seed (the choice of the starting state)."""
    name = "betting"
    alarm_kind = "trigger"

    def __init__(self, threshold_kind: str = "theoretical", phases: int = DEFAULT_PHASES, seed: int = 0, **parameters):
        super().__init__(threshold_kind=threshold_kind, phases=phases, seed=seed, **parameters)
        if threshold_kind not in THRESHOLD_KINDS:
            raise ValueError(f"threshold_kind {threshold_kind!r}")
        self.threshold_kind, self.phases, self.seed = threshold_kind, int(phases), int(seed)

    def fit(self, training, context) -> None:
        self.calibrations, self.diagnosis = {}, {}
        for m in context.machines:
            recs = [(p.boot, p.scores) for p in training if p.machine == m and len(p.scores)]
            c = calibrate_machine(recs, m, self.phases, self.threshold_kind, context.nominal_rates)
            self.calibrations[m] = c
            self.diagnosis[m] = c.diagnosis()

    def new_recording(self, info) -> BettingRecording:
        c = self.calibrations.get(info["machine"])
        if c is None:
            c = empty_calibration(info["machine"], self.phases, self.threshold_kind)
        return BettingRecording(c, self.seed)


def save_calibration(calibrations: dict, path, extra: dict | None = None) -> None:
    """The calibrated file of the betting, {machine: MachineCalibration}: an npz without objects (it reads with
    allow_pickle=False), the parameters in a JSON string."""
    arrays = {}
    meta = dict(format=CALIBRATION_FORMAT, kappas=KAPPAS.tolist(), nominal_rates=NOMINAL_RATES.tolist(),
                min_reference_windows=MIN_REFERENCE_WINDOWS, min_other_boots=MIN_OTHER_BOOTS, save_every=SAVE_EVERY,
                flow_seed=FLOW_SEED, judgement_seeds=list(JUDGEMENT_SEEDS), machines={}, extra=extra or {})
    for m, c in calibrations.items():
        rate = c.calibration_rate if c.calibration_rate is not None else np.zeros(len(c.thresholds))
        arrays[f"{m}__clean_scores"] = np.asarray(c.clean_scores, float)
        arrays[f"{m}__thresholds"] = np.asarray(c.thresholds, float)
        arrays[f"{m}__calibration_rate"] = np.asarray(rate, float)
        if c.states is not None:
            arrays[f"{m}__states"] = np.asarray(c.states, float)
        meta["machines"][m] = dict(phases=c.phases, boots=c.boots, recordings=c.recordings, hours=c.hours,
                                   states=None if c.states is None else int(len(c.states)),
                                   reference_windows=int(len(c.clean_scores)), note=c.note)
    arrays["parameters"] = np.array(json.dumps(meta, sort_keys=True))
    np.savez(path, **arrays)


def load_calibration(path) -> tuple[dict, dict]:
    """({machine: MachineCalibration}, parameters) from a file written by save_calibration."""
    z = np.load(Path(path), allow_pickle=False)
    meta = json.loads(str(z["parameters"]))
    if meta.get("format") != CALIBRATION_FORMAT:
        raise ValueError(f"{path}: format {meta.get('format')}, expected {CALIBRATION_FORMAT}")
    out = {}
    for m, d in meta["machines"].items():
        out[m] = MachineCalibration(machine=m, phases=int(d["phases"]), threshold_kind="theoretical",
                                    clean_scores=z[f"{m}__clean_scores"], thresholds=z[f"{m}__thresholds"],
                                    states=z[f"{m}__states"] if f"{m}__states" in z.files else None,
                                    calibration_rate=z[f"{m}__calibration_rate"], hours=float(d["hours"]),
                                    boots=int(d["boots"]), recordings=int(d["recordings"]), note=d.get("note", ""))
    return out, meta
