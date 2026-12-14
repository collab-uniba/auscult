"""The floors: scores that learn nothing and must be beaten anyway.

WHAT A FLOOR IS FOR
To know where the zero of the scale is. A VUS-PR of 0.86 means nothing until one knows how much a score that does not look at the data gets on the same recording. In this project the floor has already won twice: the null model scored 0.719 on the creep runs from the 53 per cent prevalence alone, and the stopwatch beat a blind control by 0.0875 with a consistent direction on four folds out of four.

WHICH FLOORS LIVE HERE
Those that are computed without training anything:

- ``null_floor``       constant score.
- ``random_floor``     random score, with the declared seed.
- ``stopwatch_floor``  score that is a function ONLY of the position in the
                       recording. It is the floor that has already beaten the
                       models here once.
- ``n_sigma_floor``    per-metric N-Sigma: median and robust deviation on the
                       reference, score equal to the largest normalised
                       deviation across the columns. The project documents
                       report a published measurement in which, with the fault
                       instant known, this trivial floor ties or beats complex
                       models: 0.86 against 0.86, 0.96 against 0.95, 0.77
                       against 0.81. Those three numbers are quoted, not
                       measured here.

WHICH FLOOR DOES NOT LIVE HERE, AND WHY
The LOO positional oracle, which is the fourth floor declared by the project. It builds the label template of the OTHER recordings, so it needs the complete set and a fold scheme. It cannot be computed from a single recording and has no place in a module that promises to train nothing. It stays where it is, in ros2_anomaly/evaluation/positional_oracle_loo.py.

THE STOPWATCH FOLLOWS THE REPOSITORY CONVENTION
``score = window index``, identical to ``ros2_anomaly/pipeline/step_multi_method.py:floor_scores``. Changing it here would make the new numbers not comparable with those already published. The normalised variant exists only for readability: it is a monotone transform, so on any ranking metric it gives the same value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

# --------------------------------------------------------------------------
# Declared constants.
# --------------------------------------------------------------------------

# Seed of the random floor. Declared here once because a floor that changes at every run is not a floor: two tables made
# on different days would no longer be comparable. The value has no other meaning.
RANDOM_SEED = 20261017

# Factor that makes the MAD comparable with the standard deviation of a
# Gaussian. It is the classic consistency constant, the same already used in
# ros2_anomaly/detectors/step/baselines/zscore.py: changing it would decouple
# the two modules.
K_MAD = 1.4826

# Divisor that makes the IQR comparable with the standard deviation of a
# Gaussian, i.e. 2 * Phi^-1(0.75). It is used only as a fallback when the MAD
# is exactly zero.
IQR_DIVISOR = 1.349

# Below this number of samples in the reference, the median and the robust deviation are not estimated and the column is
# discarded. MEASURED on 20,000 standard Gaussian draws, where the true scale is 1.0: the rescaled MAD has median 0.752
# and interquartile range 0.657 with 5 samples, 0.845 and 0.483 with 8, 0.942 and 0.340 with 20. It is a guard against
# degenerate columns, not a calibration: even at 8 samples the estimate is 15 per cent low and such a short reference
# stays a bad reference. The real references of this project are longer than 100 windows.
MIN_REFERENCE_SAMPLES = 8

# Score assigned to a window in which no column has a usable value. Zero and
# not NaN for two reasons: a floor must never cry anomaly where it has no
# data, and a NaN propagates into every ranking metric, spoiling the whole
# row. The indices stay listed in ``NSigmaScore.no_data_indices`` for those
# who prefer to exclude them.
NO_DATA_SCORE = 0.0

__all__ = [
    "IQR_DIVISOR",
    "K_MAD",
    "MIN_REFERENCE_SAMPLES",
    "NO_DATA_SCORE",
    "RANDOM_SEED",
    "NSigmaScore",
    "NSigmaReference",
    "fit_n_sigma",
    "floor_names",
    "random_floor",
    "stopwatch_floor",
    "n_sigma_floor",
    "null_floor",
    "all_floors",
]


def _check_n(n: int) -> int:
    n = int(n)
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    return n


def _matrix(x, name: str) -> np.ndarray:
    m = np.asarray(x, dtype=float)
    if m.ndim == 1:
        m = m.reshape(-1, 1)
    if m.ndim != 2:
        raise ValueError(f"{name}: expected a windows x columns matrix, got {m.shape}")
    return m


# --------------------------------------------------------------------------
# Null floor
# --------------------------------------------------------------------------

def null_floor(n: int, value: float = 1.0) -> np.ndarray:
    """Constant score: it does not look at the data and orders nothing.

    The chosen value does not matter, because every ranking metric sees only the comparisons between scores and here they are all ties. One is the convention already in use in ros2_anomaly/pipeline/step_multi_method.py.

    What it measures is NOT zero: it is how much a blind model gets given the prevalence of that recording. On a creep run, where more than half of the windows are labelled as faulty, it is high by construction.
    """
    return np.full(_check_n(n), float(value), dtype=float)


# --------------------------------------------------------------------------
# Random floor
# --------------------------------------------------------------------------

def random_floor(n: int, seed: int = RANDOM_SEED) -> np.ndarray:
    """Uniform random score in [0, 1), reproducible from the seed.

    The seed is an argument and not a global variable because a serious random floor is looked at over several seeds: a single draw is a sample of one, and on short recordings its variance is not negligible.
    """
    return np.random.default_rng(int(seed)).random(_check_n(n))


# --------------------------------------------------------------------------
# Stopwatch floor
# --------------------------------------------------------------------------

def stopwatch_floor(n: int, normalised: bool = False) -> np.ndarray:
    """Score that is a function ONLY of the position in the recording.

    It opens no column: it only knows which window it is looking at. When it wins, it means the injections always fall at the same point of the recording and the model is learning the protocol, not the fault.
    """
    n = _check_n(n)
    i = np.arange(n, dtype=float)
    if not normalised:
        return i
    return i / (n - 1) if n > 1 else np.zeros(1, dtype=float)


# --------------------------------------------------------------------------
# Per-metric N-Sigma floor
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class NSigmaReference:
    """Per-column centres and scales, estimated on the clean reference.

    ``used_columns`` are the indices of the columns that passed the estimate; ``discard_reasons`` says, for each discarded column, why.
    """

    centres: np.ndarray
    scales: np.ndarray
    used_columns: np.ndarray
    discarded_columns: np.ndarray
    scale_method: list[str]
    discard_reasons: dict[int, str]
    n_reference: int


def _robust_scale(v: np.ndarray, centre: float) -> tuple[float, str]:
    """Robust deviation with two fallbacks, in order of preference.

    The MAD is the first choice. It becomes exactly zero when more than half of the reference samples are identical, which happens in this dataset (stalled counters, CPU shares pinned at 0 or 1). In that case the IQR can still be non-zero and is worth more than a NaN; if the IQR is zero too, the standard deviation remains. If all three are zero, the column is constant in the reference and cannot say how many sigmas a deviation is worth: it is discarded instead of receiving an invented scale.
    """
    mad = float(np.median(np.abs(v - centre)))
    if mad > 0.0:
        return K_MAD * mad, "mad"
    q25, q75 = np.percentile(v, [25.0, 75.0])
    iqr = float(q75 - q25)
    if iqr > 0.0:
        return iqr / IQR_DIVISOR, "iqr"
    sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    if sd > 0.0:
        return sd, "std"
    return 0.0, "constant"


def fit_n_sigma(
    reference,
    min_samples: int = MIN_REFERENCE_SAMPLES,
) -> NSigmaReference:
    """Estimate median and robust deviation per column on the clean reference.

    Median and MAD instead of mean and standard deviation because the reference of this project is never perfectly clean: it contains the start-up transients of the nodes, and a mean falls into them.
    """
    ref = _matrix(reference, "reference")
    n_ref, n_col = ref.shape
    centres = np.zeros(n_col, dtype=float)
    scales = np.zeros(n_col, dtype=float)
    methods: list[str] = []
    used: list[int] = []
    discarded: list[int] = []
    reasons: dict[int, str] = {}

    for j in range(n_col):
        col = ref[:, j]
        col = col[np.isfinite(col)]
        if len(col) < int(min_samples):
            methods.append("discarded")
            discarded.append(j)
            reasons[j] = f"only {len(col)} finite samples, minimum {int(min_samples)}"
            continue
        centre = float(np.median(col))
        scale, method = _robust_scale(col, centre)
        methods.append(method)
        if scale <= 0.0:
            discarded.append(j)
            reasons[j] = "constant column in the reference: no scale"
            continue
        centres[j] = centre
        scales[j] = scale
        used.append(j)

    return NSigmaReference(
        centres=centres,
        scales=scales,
        used_columns=np.asarray(used, dtype=int),
        discarded_columns=np.asarray(discarded, dtype=int),
        scale_method=methods,
        discard_reasons=reasons,
        n_reference=int(n_ref),
    )


@dataclass(frozen=True)
class NSigmaScore:
    """Per-window N-Sigma score, with the column that decided it.

    ``culprit_column`` is -1 in windows with no usable data. It is free attribution: the floor also says WHICH metric went out of range, and a model that cannot do at least this is gaining nothing.

    With ``above_only`` the -1 means TWO things: no data, or data that sits entirely below the reference median. The two are told apart by ``no_data_indices``, which lists only the former.

    On equal normalised deviation the column with the smallest index wins, i.e. the order of the input columns. It is the behaviour of ``np.argmax``: deterministic, but arbitrary. VERIFIED with three identical columns: the culprit always comes out as 0.
    """

    score: np.ndarray
    culprit_column: np.ndarray
    no_data_indices: np.ndarray
    reference: NSigmaReference


def n_sigma_floor(
    x,
    reference,
    min_samples: int = MIN_REFERENCE_SAMPLES,
    above_only: bool = False,
) -> NSigmaScore:
    """Per-metric N-Sigma floor.

    Score of a window = maximum, over the columns, of ``|value - median| / robust_deviation``, with median and deviation taken from the reference. No training: two statistics per column.

    It applies no threshold. It returns the continuous score, because the threshold is a decision of the caller and putting it in here would turn a floor into a detector.

    A one-dimensional input is read as ONE COLUMN over several windows, not as one window over several columns. A single window needs an explicit (1, n_columns) shape.

    Args:
        x: (windows x columns) matrix to evaluate.
        reference: clean (windows x columns) matrix, same columns in the same order; or an already estimated ``NSigmaReference``.
        min_samples: minimum samples to estimate the scale of a column.
        above_only: if True counts only upward deviations. It serves quantities for which going down is not a fault, for example a publication count; left at False, which is the classic N-Sigma.
    """
    m = _matrix(x, "x")
    ref = (
        reference
        if isinstance(reference, NSigmaReference)
        else fit_n_sigma(reference, min_samples)
    )
    if m.shape[1] != len(ref.centres):
        raise ValueError(
            f"x has {m.shape[1]} columns, the reference has {len(ref.centres)}"
        )

    n = m.shape[0]
    score = np.full(n, float(NO_DATA_SCORE), dtype=float)
    culprit = np.full(n, -1, dtype=int)

    used = ref.used_columns
    if used.size == 0:
        return NSigmaScore(score, culprit, np.arange(n), ref)

    values = m[:, used]
    # Which cells hold a value is decided on the INPUT, not on the result of the division. If the mask looked at the
    # ratio, a ratio that OVERFLOWS would end up among the holes and the most anomalous window of all would get the
    # lowest score. MEASURED: with scale 5e-324 in the reference and value 1e300 such a mask gives the score 0.0,
    # together with an overflow RuntimeWarning.
    has_value = np.isfinite(values)
    deviations = values - ref.centres[used]
    if not above_only:
        deviations = np.abs(deviations)
    with np.errstate(over="ignore", invalid="ignore"):
        normalised = deviations / ref.scales[used]
    # An overflowed ratio stays the largest in absolute value, with its sign:
    # with above_only a downward overflow must not become an anomaly.
    overflow = has_value & ~np.isfinite(normalised)
    if np.any(overflow):
        normalised = np.where(
            overflow, np.sign(normalised) * np.finfo(float).max, normalised
        )
    # A column with no value in this window does not take part in the
    # maximum: -inf excludes it without moving the result of the others.
    normalised = np.where(has_value, normalised, -np.inf)

    has_data = np.any(has_value, axis=1)
    if np.any(has_data):
        arg = np.argmax(normalised[has_data], axis=1)
        score[has_data] = normalised[has_data, arg]
        culprit[has_data] = used[arg]
    if above_only:
        # With above_only a window entirely below the median gives a negative
        # maximum. It is clipped at zero, because a negative score would order
        # the wrong way round, and the culprit is removed: a column below the
        # reference median is not to blame.
        below = score < 0.0
        score = np.maximum(score, 0.0)
        culprit[below] = -1

    return NSigmaScore(score, culprit, np.flatnonzero(~has_data), ref)


# --------------------------------------------------------------------------
# All together
# --------------------------------------------------------------------------

def all_floors(
    n: int,
    x=None,
    reference=None,
    seed: int = RANDOM_SEED,
    stopwatch: Literal["index", "normalised"] = "index",
    min_samples: int = MIN_REFERENCE_SAMPLES,
) -> dict[str, np.ndarray]:
    """All the computable floors, ready to go in a table column.

    The N-Sigma appears only if both ``x`` and ``reference`` are given: without a reference it cannot be estimated, and filling the hole with the test data would remove the meaning of a floor.

    ``random`` here is A SINGLE draw, and a single draw is not a floor. MEASURED over 400 seeds against the labels of a slow creep run (900 windows, prevalence 0.801): the VUS-PR of the random floor lies between 0.767 and 0.852, with median 0.807, and the default seed falls at the 7.5th percentile, i.e. it gives 0.789, a floor lower than the typical one. For a table to be published, call ``random_floor`` on many seeds and report the band, not this number.

    The keys of the returned dict (``constant_null``, ``random``, ``clock``, ``n_sigma``) are the column names of the CSV files that the repository writes.
    """
    n = _check_n(n)
    if stopwatch not in ("index", "normalised"):
        # Any string other than "index" and "normalised" is an error: if it silently gave the index stopwatch, a typo
        # would go unnoticed inside a table.
        raise ValueError(f"unknown stopwatch: {stopwatch}")
    out: dict[str, np.ndarray] = {
        "constant_null": null_floor(n),
        "random": random_floor(n, seed),
        "clock": stopwatch_floor(n, normalised=(stopwatch == "normalised")),
    }
    if x is not None and reference is not None:
        ns = n_sigma_floor(x, reference, min_samples=min_samples)
        if len(ns.score) != n:
            raise ValueError(f"x has {len(ns.score)} windows, expected {n}")
        out["n_sigma"] = ns.score
    return out


def floor_names(with_n_sigma: bool = True) -> list[str]:
    """Names of the floors, in the order they go in a table."""
    names = ["constant_null", "random", "clock"]
    return names + ["n_sigma"] if with_n_sigma else names
