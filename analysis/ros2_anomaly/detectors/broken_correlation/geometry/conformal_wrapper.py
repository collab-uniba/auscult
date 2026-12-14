"""Conformal thresholding layer over a NodeScorerBank.

``ConformalL2`` turns raw per-(node, window) scores into calibrated
p-values and a cross-node decision:

1. The clean windows are split chronologically: the first part fits the
   bank, the rest becomes the calibration set (proper split conformal).
2. Calibration hygiene: :meth:`refine_calibration` applies the minimal
   SRR recipe (ensemble agreement on disjoint subsets) as the SECOND
   anti-circularity filter after L1's univariate gate.
3. Per-node ``SplitConformal`` p-values; nodes judged by the pooled
   scorer (or with too few calibration windows) use a global calibration
   built from the pooled scorer's scores.
4. Cross-node decision per window: Benjamini-Yekutieli at fixed alpha
   (valid under arbitrary dependence).
5. Any-change lane: a window where a node's constant series changed
   value gets its p-value clamped to the calibration resolution floor.
6. Per-regime calibration API: active for a (node, regime) only when it
   has >= ``per_regime_min_cal`` calibration windows, otherwise global
   fallback (logged).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ros2_anomaly.stats.conformal import SplitConformal, benjamini_yekutieli

from .features import FeatureBatch
from .scorers import MahaNodeScorer, NodeScorerBank

logger = logging.getLogger(__name__)

DECISION_COLUMNS = (
    "window_id", "node_name", "score", "source", "pvalue",
    "cal_source", "flagged", "top_features",
)


def _regime_series(regime_labels, index: pd.Index) -> pd.Series:
    """Normalize regime labels (mapping or Series keyed by window_id)."""
    s = pd.Series(regime_labels)
    windows = index.get_level_values("window_id")
    out = s.reindex(windows)
    out.index = index
    return out


class ConformalL2:
    """Conformal wrapper: bank scores -> p-values -> BY decision."""

    def __init__(
        self,
        bank: NodeScorerBank,
        alpha: float = 0.1,
        train_fraction: float = 0.5,
        min_node_cal: int = 30,
        srr_subsets: int = 3,
        srr_top_q: float = 0.05,
        per_regime_min_cal: int = 200,
    ) -> None:
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0,1), got {alpha}")
        if not 0 < train_fraction < 1:
            raise ValueError(f"train_fraction must be in (0,1), got {train_fraction}")
        if srr_subsets < 2:
            raise ValueError(f"srr_subsets must be >= 2, got {srr_subsets}")
        if not 0 < srr_top_q < 1:
            raise ValueError(f"srr_top_q must be in (0,1), got {srr_top_q}")
        self.bank = bank
        self.alpha = float(alpha)
        self.train_fraction = float(train_fraction)
        self.min_node_cal = int(min_node_cal)
        self.srr_subsets = int(srr_subsets)
        self.srr_top_q = float(srr_top_q)
        self.per_regime_min_cal = int(per_regime_min_cal)
        self._node_cal: dict[str, SplitConformal] = {}
        self._regime_cal: dict[tuple[str, object], SplitConformal] = {}
        self._global_cal: SplitConformal | None = None

    # ------------------------------------------------------------------
    # Calibration hygiene
    # ------------------------------------------------------------------

    def refine_calibration(self, features: pd.DataFrame) -> np.ndarray:
        """SECOND anti-circularity filter on the calibration set.

        Minimal SRR recipe: the L1
        univariate gate lets sub-threshold MULTIVARIATE anomalies into
        the "clean" windows, which would silently widen the conformal
        calibration. Here the calibration rows are split into
        ``srr_subsets`` disjoint subsets by window; a ``MahaNodeScorer``
        is fitted per subset (cross-node pool); a row is EXCLUDED when
        it lands in the top ``srr_top_q`` fraction of the scores of ALL
        the models fitted on the other subsets (agreement rule: one
        model's opinion is never enough).

        Returns the boolean KEEP mask aligned with ``features`` rows.
        """
        X = features.to_numpy(dtype=np.float64)
        n, p = X.shape
        windows = features.index.get_level_values("window_id")
        uniq = sorted(windows.unique())
        subset_of_window = {w: i % self.srr_subsets for i, w in enumerate(uniq)}
        row_subset = np.asarray([subset_of_window[w] for w in windows])

        models = []
        for j in range(self.srr_subsets):
            rows_j = row_subset == j
            if int(rows_j.sum()) < p + 2:
                logger.warning(
                    "SRR refine skipped: subset %d has %d rows < %d",
                    j, int(rows_j.sum()), p + 2,
                )
                return np.ones(n, dtype=bool)
            models.append(MahaNodeScorer(method="lw").fit(X[rows_j]))

        scores = np.stack([m.score(X) for m in models])  # (s, n)
        flagged = np.zeros_like(scores, dtype=bool)
        for j in range(self.srr_subsets):
            other = row_subset != j
            thr = float(np.quantile(scores[j][other], 1.0 - self.srr_top_q))
            flagged[j] = scores[j] >= thr
        # Excluded iff flagged by ALL models of the OTHER subsets.
        n_other_flags = flagged.sum(axis=0) - flagged[row_subset, np.arange(n)]
        excluded = n_other_flags == (self.srr_subsets - 1)
        if excluded.any():
            logger.info(
                "SRR refine: excluding %d / %d calibration rows", int(excluded.sum()), n
            )
        return ~excluded

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        clean: FeatureBatch,
        regime_labels=None,
        refine: bool = True,
    ) -> "ConformalL2":
        """Fit the bank and calibrate the conformal layer on clean windows.

        Args:
            clean: feature batch of L1-clean windows.
            regime_labels: optional mapping/Series window_id -> regime
                label. Per-(node, regime) calibration activates only
                where n_cal >= ``per_regime_min_cal``; otherwise the
                node-global calibration is used and the fallback logged.
            refine: apply :meth:`refine_calibration` (SRR) before
                calibrating.
        """
        features = clean.features
        windows = sorted(features.index.get_level_values("window_id").unique())
        if len(windows) < 4:
            raise ValueError(f"need at least 4 clean windows, got {len(windows)}")
        n_train = int(round(self.train_fraction * len(windows)))
        n_train = min(max(n_train, 1), len(windows) - 1)
        train_w = set(windows[:n_train])
        in_train = features.index.get_level_values("window_id").map(train_w.__contains__)
        train_feats = features.loc[np.asarray(in_train, dtype=bool)]
        cal_feats = features.loc[~np.asarray(in_train, dtype=bool)]

        self.bank.fit(train_feats)

        if refine:
            keep = self.refine_calibration(cal_feats)
            cal_feats = cal_feats.loc[keep]

        cal_scores = self.bank.score_frame(cal_feats)

        # Global calibration: the pooled member's scores on every
        # calibration row (the same scorer that judges unseen nodes).
        self._global_cal = SplitConformal().fit(self.bank.pooled_scores(cal_feats))

        self._node_cal.clear()
        for node, grp in cal_scores.groupby("node_name"):
            node = str(node)
            if node not in self.bank.node_scorers:
                continue
            if len(grp) >= self.min_node_cal:
                self._node_cal[node] = SplitConformal().fit(grp["score"].to_numpy())
            else:
                logger.info(
                    "node %s: %d < %d calibration windows, global fallback",
                    node, len(grp), self.min_node_cal,
                )

        self._regime_cal.clear()
        if regime_labels is not None:
            regimes = _regime_series(regime_labels, cal_feats.index)
            cal_scores = cal_scores.assign(
                regime=regimes.reindex(
                    pd.MultiIndex.from_frame(cal_scores[["window_id", "node_name"]])
                ).to_numpy()
            )
            for (node, regime), grp in cal_scores.groupby(["node_name", "regime"]):
                node = str(node)
                if node not in self._node_cal:
                    continue
                if len(grp) >= self.per_regime_min_cal:
                    self._regime_cal[(node, regime)] = SplitConformal().fit(
                        grp["score"].to_numpy()
                    )
                else:
                    logger.info(
                        "regime calibration fallback: (node=%s, regime=%s) has "
                        "%d < %d windows, using node-global calibration",
                        node, regime, len(grp), self.per_regime_min_cal,
                    )
        return self

    # ------------------------------------------------------------------
    # Decide
    # ------------------------------------------------------------------

    def _calibration_for(
        self, node: str, regime
    ) -> tuple[SplitConformal, str]:
        if regime is not None and (node, regime) in self._regime_cal:
            return self._regime_cal[(node, regime)], f"regime:{regime}"
        if node in self._node_cal:
            return self._node_cal[node], "node"
        assert self._global_cal is not None
        return self._global_cal, "global"

    def decide(self, batch: FeatureBatch, regime_labels=None) -> pd.DataFrame:
        """Score, calibrate and decide a batch of windows.

        Returns one row per (window, node) with columns
        ``DECISION_COLUMNS``; ``flagged`` is the Benjamini-Yekutieli
        rejection at level ``alpha`` computed cross-node WITHIN each
        window.
        """
        if self._global_cal is None:
            raise RuntimeError("ConformalL2 is not fitted")
        features = batch.features
        sf = self.bank.score_frame(features)

        # Rows without a usable node calibration are re-scored by the
        # pooled member so score and calibration come from the same scorer.
        needs_pooled = ~sf["node_name"].isin(set(self._node_cal))
        if needs_pooled.any():
            pooled = pd.Series(self.bank.pooled_scores(features), index=features.index)
            keys = pd.MultiIndex.from_frame(sf[["window_id", "node_name"]])
            sf.loc[needs_pooled, "score"] = (
                pooled.reindex(keys).to_numpy()[needs_pooled.to_numpy()]
            )
            sf.loc[needs_pooled, "source"] = "pooled"

        regimes = None
        if regime_labels is not None:
            regimes = pd.Series(regime_labels)

        any_change_row = (
            batch.any_change.any(axis=1)
            if batch.any_change.shape[1] > 0
            else pd.Series(False, index=features.index)
        )

        pvals = np.empty(len(sf))
        cal_sources = []
        for i, row in enumerate(sf.itertuples(index=False)):
            regime = None
            if regimes is not None and row.window_id in regimes.index:
                regime = regimes[row.window_id]
            cal, cal_source = self._calibration_for(row.node_name, regime)
            p = cal.pvalue(float(row.score))
            key = (row.window_id, row.node_name)
            if key in any_change_row.index and bool(any_change_row.loc[key]):
                p = min(p, cal.resolution_floor)
            pvals[i] = p
            cal_sources.append(cal_source)
        sf = sf.assign(pvalue=pvals, cal_source=cal_sources)

        flagged = np.zeros(len(sf), dtype=bool)
        for _, grp in sf.groupby("window_id"):
            idx = grp.index.to_numpy()
            flagged[idx] = benjamini_yekutieli(
                grp["pvalue"].to_numpy(), alpha=self.alpha
            )
        sf = sf.assign(flagged=flagged)
        return sf[list(DECISION_COLUMNS)]
