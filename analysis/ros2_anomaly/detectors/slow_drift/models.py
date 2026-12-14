"""The models of the Slow Drift (L3) bench. Single interface: fit(x) on clean data, score(x).

x always has shape (N, W, M): N sliding windows, W steps, M metrics.
Higher score = more anomalous.

The class names, their constructor parameters and the registry keys are named
in the model catalogue and in cell identifiers: they keep their names.
"""
from __future__ import annotations
import numpy as np
from .bench import SlowDriftModel


class Null(SlowDriftModel):
    """Null control: constant score. It MUST come last.

    This is not a formality. The metrics of this bench have a floor that
    depends on the prevalence, and without a model that does not look at the
    data nobody knows where the zero of the scale is. On the L2 bench it
    already happened that the creep gave 0.72 to a blind model, from the 53%
    prevalence alone.
    """
    name = "null"
    training_serve = False

    def fit(self, x): pass
    def score(self, x): return np.zeros(len(x), dtype=float)


def _mean_std(x: np.ndarray) -> np.ndarray:
    """Mean and standard deviation of the window, for every metric.

    Two statistics per metric, 2M numbers per window. There is nothing
    temporal: the order of the steps inside the window does not enter. It is
    the poorest representation the bench contains, and it is the one that wins.
    """
    xa = np.nan_to_num(x)
    return np.concatenate([xa.mean(axis=1), xa.std(axis=1)], axis=1)


class PureZeta(SlowDriftModel):
    """THE MANDATORY REFERENCE OF THE BENCH (pure z-score). No model, just a deviation.

    Median and MAD of every feature on clean data, score = the largest
    standardised deviation. Three lines. No parameter to choose, no random
    seed, no internal threshold, instant training.

    It is here because, measured, it beats all sixteen other models of the
    bench, including five deep architectures:

        AUC of the culprit against itself        1.000  (minimum 1.000 over the 5 runs)
        culprit in the top 5 nodes out of 74     5 runs out of 5
        ramps detected with the right node       5 out of 5, median delay 600 s
        alarms before the fault                  0
        false alarms on the 47 control runs      0

    Two ablations say where the result comes from, and it is not from here:

      - the same score with the historical calibration detects 1 ramp out of 5
        and fires before the fault; with the rank on the level it detects 0 out
        of 5. The credit goes to the anchoring on the node's first windows, not
        to the statistic.
      - a detector made ONLY of slopes (second half minus first, last step
        minus first) gives AUC 0.493, that is chance. Trend features do not
        help: mean and deviation do.

    A model that does not beat this one is gaining nothing from its own
    complexity, and the paper must say so.

    SCALE FLOOR (parameter 'floor', default None = historical behaviour:
    mad>1e-9 -> 1.4826*mad, otherwise 1.0; with a floor given,
    scale = max(1.4826*mad, floor)). Measured on the bench,
    "tied" representation, "tied_still" calibration, per-series threshold 20;
    "max clean" is the largest raw score on the calibration windows:

        floor       max clean    creep detected
        None        6.5e9        5/5
        1e-6        5.7e8        5/5
        1e-4        5.7e6        1/5
        1e-3        5.7e5        0/5
        1e-2        5.7e4        0/5

    No value of the grid brings the clean maximum below 1e4, and from 1e-4
    upwards the detections collapse: the signal lives exactly in the feature
    with near-zero MAD (the deviation of pub_count), so raising the floor
    erases the detector. The measurement is NOT clear-cut and the default
    stays the historical one; if the raw scale must be bounded the recommended
    value is 1e-6, the only one tried that keeps 5/5.
    """
    name = "pure_zeta"

    def __init__(self, floor: float | None = None):
        # scale floor: scale = max(1.4826*mad, floor). The default None
        # keeps the branch mad>1e-9 -> 1.4826*mad, otherwise 1.0, that is it
        # does not change any existing number.
        self.floor = floor

    def fit(self, x):
        f = _mean_std(x)
        self.med = np.median(f, axis=0)
        mad = np.median(np.abs(f - self.med), axis=0)
        if self.floor is None:
            self.scale = np.where(mad > 1e-9, 1.4826 * mad, 1.0)
        else:
            self.scale = np.maximum(1.4826 * mad, self.floor)

    def score(self, x):
        return np.abs((_mean_std(x) - self.med) / self.scale).max(axis=1)


class DevPublications(SlowDriftModel):
    """THE WINNER OF THE BENCH, and a single feature: the regularity of publications.

    Score = standardised deviation of the STANDARD DEVIATION of pub_count
    inside the window. One feature out of twenty-six.

    Why it works, and it is the most interesting thing to come out of the
    bench. For a healthy timer-driven node the number of publications per
    window is a CONSTANT of the software, not a statistic: measured over nine
    power-ons spread over eight days, 25 nodes out of 73 have a rate with
    exactly zero variability, and the values fall on round numbers (10, 20,
    150, 200, 500 per 10 s window). As a consequence the deviation of
    pub_count inside the window is zero, and its MAD on clean data is 6e-08,
    that is zero in 32-bit floating point.

    When the node is starved of CPU the timer starts missing beats, the count
    stops being constant, and that deviation moves away from zero. It is not a
    model that has learnt something subtle: it is a SPECIFICATION being
    violated, found automatically because it was the only quantity with zero
    variance in the reference.

    Measured, with anchoring and rank among peers:

        AUC of the culprit against itself    1.000 (minimum 1.000 over 5 runs)
        culprit in the top 5 out of 74       5 runs out of 5
        ramps detected                       5 out of 5, median delay 600 s
        alarms before the fault              0
        false alarms on the 47 control runs  0

    IDENTICAL to ZetaPura with all twenty-six features. Removing this single
    feature, ZetaPura collapses to AUC 0.028 and zero ramps. The other
    twenty-five do not contribute: they dilute it.

    The limit, which must be stated together with the result: it is measured
    on one fault type only (CPU ramp) and on one synthetic probe node. That a
    real node starved of CPU loses its timer regularity is plausible and is
    not shown here.

    SCALE FLOOR (parameter 'floor', default None = historical behaviour).
    Here the scale is ONE scalar: under rank calibration the score is
    invariant to a positive factor, so the floor cannot change the detections,
    only the raw scale. Measured (tied, tied_still, per-series
    threshold 20): creep 5/5, latency 650 s and fa identical for floor None,
    1e-6, 1e-4, 1e-3, 1e-2; largest clean score from 6.5e9 (None) to 5.7e4
    (1e-2). No value of the grid goes below 1e4, so the default stays the
    historical one; the recommended value is 1e-2, which gives the lowest
    clean maximum measured with no degradation at all.
    """
    name = "dev_publications"
    # The column is computed, it is not the constant 17. pub_count is metric 4, and
    # _mean_std puts the M means first and then the M deviations, so the deviation
    # of pub_count is at column M + 4. With the thirteen historical metrics that
    # makes 17; with the screening bench, which removes io_write_kbs (the last
    # one), it makes 16. A fixed constant would read the deviation of cpu_pct_mean
    # without any error. (PUB_COUNT_INDEX is read by data/build_campaign_bench.py.)
    PUB_COUNT_INDEX = 4

    def __init__(self, floor: float | None = None):
        # same scale floor as ZetaPura, default None = old branch
        self.floor = floor

    def _column(self, x) -> int:
        m = int(x.shape[2])
        if m <= self.PUB_COUNT_INDEX:
            raise ValueError(f"{m} metrics: pub_count is not there")
        return m + self.PUB_COUNT_INDEX

    def fit(self, x):
        self.n_metrics = int(x.shape[2])
        f = _mean_std(x)[:, self._column(x)]
        self.med = float(np.median(f))
        mad = float(np.median(np.abs(f - self.med)))
        if self.floor is None:
            self.scale = 1.4826 * mad if mad > 1e-9 else 1.0
        else:
            self.scale = max(1.4826 * mad, self.floor)

    def score(self, x):
        # Fitted on M metrics and scored on a
        # different number would mean comparing two different quantities: it
        # stops instead of answering
        m = getattr(self, "n_metrics", None)
        if m is not None and int(x.shape[2]) != m:
            raise ValueError(f"fitted on {m} metrics, scored on {x.shape[2]}")
        return np.abs((_mean_std(x)[:, self._column(x)] - self.med) / self.scale)


class PureTrend(SlowDriftModel):
    """ABLATION (pure trend): only the slopes, to see whether they do the work.

    The same two trend features the Isolation Forest received together with
    mean and deviation, standardised as in ZetaPura. Measured: AUC 0.493 and
    zero ramps detected. The slopes alone do not carry the signal, and they
    made the Isolation Forest worse: removing them takes it from 0.896 to
    0.958.
    """
    name = "pure_trend"

    @staticmethod
    def _f(x):
        xa = np.nan_to_num(x)
        m = xa.shape[1] // 2
        return np.concatenate([xa[:, m:, :].mean(axis=1) - xa[:, :m, :].mean(axis=1),
                               xa[:, -1, :] - xa[:, 0, :]], axis=1)

    def fit(self, x):
        f = self._f(x)
        self.med = np.median(f, axis=0)
        mad = np.median(np.abs(f - self.med), axis=0)
        self.scale = np.where(mad > 1e-9, 1.4826 * mad, 1.0)

    def score(self, x):
        return np.abs((self._f(x) - self.med) / self.scale).max(axis=1)


class DuoWindow(SlowDriftModel):
    """The hand-made construction, brought onto the bench interface.

    The essence of L3-DUO: the CONTRAST between the two halves of the window.
    The second half minus the first cancels by algebra any constant offset,
    and only what is CHANGING remains. It is blind to steps by construction,
    because a step moves the two halves in the same way if it falls outside,
    and moves them only once if it falls inside.

    No training: it is a statistic, not a model. That is the point of the
    contest: a model that does not beat it is gaining nothing from its own
    complexity.
    """
    name = "window_duo"
    training_serve = False

    def fit(self, x): pass

    def score(self, x):
        w = x.shape[1]
        half = w // 2
        d = np.nanmean(x[:, half:, :], axis=1) - np.nanmean(x[:, :half, :], axis=1)
        # L2 norm over the contrast of the metrics: a fault that moves MORE
        # metrics of the same node weighs more than one that moves only one,
        # which is the same logic as the "second e-process" of the full design.
        return np.sqrt(np.nansum(d ** 2, axis=1))


class PcaReconstruction(SlowDriftModel):
    """PCA on the flattened windows, score = reconstruction error.

    It is the baseline the literature points to as hard to beat under honest
    evaluation (Quo Vadis, ICML 2024). Here it sees the whole window as a
    vector of W*M numbers, so it treats time as one more coordinate and not as
    an axis with a structure.
    """
    name = "pca_reconstruction"

    def __init__(self, n_comp: int = 16):
        self.n_comp = n_comp
        self.mean = None
        self.components = None

    def fit(self, x):
        v = x.reshape(len(x), -1)
        self.mean = np.nanmean(v, axis=0)
        v = np.nan_to_num(v - self.mean)
        # Truncated SVD: more stable than the eigendecomposition of the
        # covariance when the columns are thousands and the samples tens of
        # thousands.
        _, _, vt = np.linalg.svd(v, full_matrices=False)
        self.components = vt[:min(self.n_comp, vt.shape[0])]

    def score(self, x):
        v = np.nan_to_num(x.reshape(len(x), -1) - self.mean)
        rec = (v @ self.components.T) @ self.components
        return np.sqrt(((v - rec) ** 2).sum(axis=1))


class MahaWindow(SlowDriftModel):
    """Mahalanobis on the flattened windows, with Ledoit-Wolf shrinkage.

    It answers a precise question: how much of the performance comes from
    modelling the COVARIANCE between metrics and instants, with no explicit
    temporal structure.
    """
    name = "maha_window"

    def __init__(self, n_comp: int = 64):
        self.n_comp = n_comp
        self.mean = None
        self.proj = None
        self.inv = None

    def fit(self, x):
        from sklearn.covariance import LedoitWolf
        v = np.nan_to_num(x.reshape(len(x), -1))
        self.mean = v.mean(axis=0)
        c = v - self.mean
        # In W*M dimensions the full covariance cannot be estimated: we first
        # project onto a subspace, then estimate there. Without this the
        # matrix is singular and the distance does not exist.
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        self.proj = vt[:min(self.n_comp, vt.shape[0])]
        z = c @ self.proj.T
        lw = LedoitWolf().fit(z)
        self.inv = np.linalg.pinv(lw.covariance_)

    def score(self, x):
        v = np.nan_to_num(x.reshape(len(x), -1)) - self.mean
        z = v @ self.proj.T
        return np.sqrt(np.einsum('ij,jk,ik->i', z, self.inv, z))


class ArResidual(SlowDriftModel):
    """Linear prediction of the last step from the previous ones; score = the error.

    It is the cheapest way to use the time axis: if the near future is
    predictable from the near past, an accelerating degradation breaks the
    prediction. It costs one least-squares regression and serves to establish
    how much the temporal structure is worth BEFORE bringing out the networks.
    """
    name = "ar_residual"

    def __init__(self, order: int = 8):
        # `order` is the autoregressive order (constructor parameter named in configs/models.yaml)
        self.order = order
        self.beta = None

    def fit(self, x):
        p = self.order
        xa = np.nan_to_num(x)
        # for every metric, one regression of the last step on the p previous
        # ones, shared across all nodes: the model learns the typical DYNAMICS.
        n, w, m = xa.shape
        A = xa[:, w - p - 1:w - 1, :].transpose(0, 2, 1).reshape(-1, p)
        b = xa[:, w - 1, :].reshape(-1)
        self.beta, *_ = np.linalg.lstsq(A, b, rcond=None)

    def score(self, x):
        p = self.order
        xa = np.nan_to_num(x)
        n, w, m = xa.shape
        A = xa[:, w - p - 1:w - 1, :].transpose(0, 2, 1).reshape(-1, p)
        pred = (A @ self.beta).reshape(n, m)
        return np.sqrt(((xa[:, w - 1, :] - pred) ** 2).sum(axis=1))


class IForestWindow(SlowDriftModel):
    """Isolation Forest on summary statistics of the window.

    It models neither covariance nor time: it isolates the rare points in
    feature space. It is in the bench as a non-parametric baseline, and it is
    the one that should suffer most on a fault that is not rare but SLOW.
    """
    name = "iforest_window"

    def __init__(self, n_trees: int = 300, seed: int = 0):
        # `n_trees` (number of trees) and `seed` are constructor parameters
        # named in the model catalogue. The seed COMES from the parameter: the
        # default is 0, so every published result stays the same until someone
        # asks for a list of seeds (the evaluator sees the seed parameter in the
        # signature and builds one variant per seed).
        self.n_trees = n_trees
        self.seed = int(seed)
        self.forest = None

    @staticmethod
    def _features(x):
        xa = np.nan_to_num(x)
        w = xa.shape[1]
        half = w // 2
        return np.concatenate([
            xa.mean(axis=1), xa.std(axis=1),
            xa[:, half:, :].mean(axis=1) - xa[:, :half, :].mean(axis=1),
            xa[:, -1, :] - xa[:, 0, :],
        ], axis=1)

    def fit(self, x):
        from sklearn.ensemble import IsolationForest
        self.forest = IsolationForest(n_estimators=self.n_trees,
                                      random_state=self.seed,
                                      n_jobs=4).fit(self._features(x))

    def score(self, x):
        return -self.forest.score_samples(self._features(x))


class IForestMeanDev(IForestWindow):
    """ABLATION: the same forest, but without the trend features (mean and deviation only).

    It decides whether the Isolation Forest was winning because of the trees
    or because of the features I had chosen for it. Answer: removing the
    slopes IMPROVES it, from 0.896 to 0.958-0.979 over four seeds. The slopes
    were noise.
    """
    name = "iforest_mean_dev"

    @staticmethod
    def _features(x):
        return _mean_std(x)


# Registry keys are model names used in cells and in configs/models.yaml.
BASE_REGISTRY = {
    "null": Null,
    "pure_zeta": PureZeta,
    "dev_publications": DevPublications,
    "pure_trend": PureTrend,
    "window_duo": DuoWindow,
    "pca_reconstruction": PcaReconstruction,
    "maha_window": MahaWindow,
    "ar_residual": ArResidual,
    "iforest_window": IForestWindow,
    "iforest_mean_dev": IForestMeanDev,
}
