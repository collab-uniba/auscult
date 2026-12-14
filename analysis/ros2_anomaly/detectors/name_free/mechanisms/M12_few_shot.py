"""M12. FEW SHOT ON OUR DATA: five approaches, one single setup.

It asks whether the two approaches of a paper on Dyson spheres (Mignone and De Carolis, Expert Systems With Applications 310 (2026) 131232, DOI 10.1016/j.eswa.2026.131232), that is prototypical networks and siamese networks, be carried over to our time series?

THE ANSWER OF THE LITERATURE, and it is why this file has the shape it has: ON THE WINDOW AXIS, NO. The prototypical family saturates at K of about 5 support examples, and our minimum support is 41 windows with median 106, that is eight times above. We do not have the problem those methods solve. ON THE AXIS OF MACHINES AND BOOTS, YES: two machines, 27 usable boots. There few shot is the right frame, and its lesson is a different one.

WHAT WE TAKE FROM HIS PAPER is the SYMMETRIC TWO-PHASE SCHEME (sec. 3.1): two independent models on two complementary reference sets, one on the normal and one on the anomalous, fused with

    prob = alpha * anomalous_score + (1 - alpha) * normal_score

The data has only the normal branch. The anomalous branch does not exist, and we have the material to build it: about 3,470 injected windows with known target and instant, over 21 mechanisms and 19 distinct targets.

THE GOAL, and it wins over the other lines: the paper says that a node is ANOMALOUS, not which fault it is. No output per mechanism, no metric on the mechanism. The mechanisms are training VARIETY.

THE THREE TRAPS THIS FILE AVOIDS BY CONSTRUCTION, all measured:

1. CARDINALITY MUST NOT CHOOSE THE GEOMETRY. The per-node vector never has all its coordinates: on 970 nodes looked at the maximum is 27 and the median 16. A prototype compared with a norm or a Mahalanobis distance makes the score depend on HOW MANY metrics the node populates, that is it orders the nodes by their mask of missing values. It is the objection that killed M9. HERE: the prototype is built COLUMN BY COLUMN and the aggregation is `share_outside`, that is a FRACTION over the available columns, invariant to cardinality. It is the same operator as M7b, which is the best mechanism we have (+0.1203 paired on 30 runs out of 43).

2. THE ANOMALOUS BRANCH MUST NOT LEARN THE TARGET. `/move_group` is the target in 97.1% of the real-node arm. Attracting the labelled positives to each other IS learning `/move_group`. The literature says so too: MOSAD measures +20.7 APR for the variant that does NOT attract the seen anomalies to each other (ECAI 2024, DOI 10.3233/FAIA240716). HERE: `--exclude-target` is a DECLARED ABLATION, and the constant-node floor comes out in every row.

3. THE EMBARGO. The windows of a node overlap six times (paired autocorrelation +0.653 against -0.008 on disjoint cells). Support and verification never touch: EMBARGO_WINDOWS separates them.

THE FIVE APPROACHES, chosen with --approach:

  fixed_prototype   no learned parameter. It is the FLOOR: a trained approach that does not beat it by more than 0.08 has not measured learning, it has measured the normalisation.
  two_phase          the declared scheme: normal branch plus anomalous branch, fused with alpha. Alpha = 0 is exactly fixed_prototype.
  hard_negative     two_phase plus mining of the hard negatives, which in his paper is the variant that WINS together with the isolation forest. The hard ones are the degradation rows closest to the normal prototype.
  siamese           metric learned on true pairs: positives from the clean windows, negatives from the injections. It is the declared question in the form he asked it.
  contrastivo       like siamese but the anomalies are NOT attracted to each other: it is the variant measured +20.7 APR by MOSAD, and for us it is worth more than for them because of the constant target.

Four fixes from the verification of the screening, and none changes the goal or the approaches:
  1. THE POOL IS A WHITE LIST. `cell_pool` builds it from the runs the caller lists (`training_run`) only: the runner puts there the training boots of the split and nothing else. Before, the pool was «everything that is not judged», and it contained the test of the split: 7 runs out of 32 on C1, 20 out of 70 on C3. Without the list, if the pool is needed, an error is raised instead of taking it all.
  2. THE CENTRE OF THE PROTOTYPE is estimated on all the rows that have the column. Before, it was estimated only on the OUT-OF-SUPPORT rows, that is on the tails of the reference, and the «centre of the clean» was a centre of the extremes.
  3. THE EMBARGO IS REALLY APPLIED. On P0 the `__pre` is a prefix of the `__test`: the support loses its last 30 windows and judging starts only after the end of the `__pre`, so support and judgment do not touch and no judged window is a training window. In the pool the clean rows lose the same 30 windows, so positives and negatives of the same recording do not touch.
  4. THE ADAPTER INTERFACE: `prepare_cell` once per cell, `score_run` for each run, `score_session` for the baselines of the threshold and of the negatives. `run_run` stays, as a wrapper of those two, for the main and for the renaming check.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.detectors.name_free.mechanisms import M7_per_entity_quantiles as M7   # noqa: E402

APPROACHES = ("fixed_prototype", "two_phase", "hard_negative", "siamese",
              "contrastive")

# THE EMBARGO. PIANO_PREPROCESSING:94 makes it mandatory at the fold boundary;
# here it serves the same purpose INSIDE a recording, between support and
# verification, because the window slides by ten seconds over sixty.
EMBARGO_WINDOWS = 30

# How many columns a node must have for its score to mean
# something. Measured: the median is 16, the minimum 1. Below this threshold the
# fraction is over so few columns that it is noise, and the row comes out NaN
# instead of coming out with a fake number.
MIN_COLUMNS = 4

VERSION = "M12 1.1, screening"

# THE HYPERPARAMETERS WITH THEIR DEFAULTS, in one place only.
# They are the defaults the runner used (run_mechanisms.py)
# and those of the main, which coincide. A key that is not
# here DIES in `hyper_m12` instead of being ignored: a cell with a
# hyperparameter silently dropped produces a plausible number.
DEFAULT_HYPER = dict(approach="fixed_prototype", alpha=0.0, threshold=3.0,
                    hard_share=0.3, k=64, steps=200, lr=0.05, margin=0.5,
                    exclude_target=False, loo=True)


# --------------------------------------------------------------- the prototype

def prototype_per_column(D: np.ndarray, F: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray]:
    """The centre, ONE COLUMN AT A TIME, and how many rows voted for it.

    The per-column construction is the point: a vector prototype asks that all rows have all coordinates, and for us that never happens. Here every column has its own centre, estimated on the rows that have that column, and the columns do not talk to each other. So the mask of missing values does not enter the geometry: it enters only the count, which is declared.

    The median and not the mean: the reference contains out-of-support tails, and the acceptance test measured that the clean data out of sample is more extreme than the injection in two runs out of four.

    The centre is estimated on ALL the rows that have the column. A line that takes `D[F[:, j], j]`, and `F` is the OUT-OF-SUPPORT flag of `M7.depth`: the centre of the clean was estimated on the tails of the reference only, that is it was a centre of the extremes, and the votes counted the extreme rows. `F` stays in the signature because M13 and the anomalous branches call it that way, and it no longer decides anything. Declared consequence: `votes` now counts the rows that have the column, so gate G1 (10 median votes) measures the population of the column and no longer how many rows lie outside the support.
    """
    n, m = D.shape
    centre = np.full(m, np.nan, dtype=float)
    votes = np.zeros(m, dtype=int)
    for j in range(m):
        v = D[:, j]
        v = v[np.isfinite(v)]
        votes[j] = v.size
        if v.size:
            centre[j] = float(np.median(v))
    return centre, votes


def deviation_from_centre(D: np.ndarray, centre: np.ndarray, scale: np.ndarray
                          ) -> np.ndarray:
    """The deviation per cell, in units of the column scale. No sums."""
    s = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    return np.abs(D - centre[None, :]) / s[None, :]


def scale_per_column(D: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """MAD per column, with the floor of the resolution of the instrument.

    The floor is not a matter of taste: `normalize.py:41` has the defect of letting a null scale silently become 1.0, and the measured resolution of our instrument is 0.08. A column finer than that is not believed.
    """
    m = D.shape[1]
    out = np.full(m, np.nan, dtype=float)
    for j in range(m):
        v = D[:, j]
        v = v[np.isfinite(v)]
        if v.size < 3:
            continue
        mad = float(np.median(np.abs(v - centre[j]))) * 1.4826
        out[j] = max(mad, 0.08)
    return out


def outside_share(S: np.ndarray, threshold: float) -> np.ndarray:
    """THE AGGREGATION INVARIANT TO CARDINALITY.

    Fraction of the AVAILABLE columns that lie beyond the threshold. A row with four columns and one with twenty-seven are compared, because the denominator is its own, not the maximum. It is the operator of M7b.
    """
    ok = np.isfinite(S)
    n = ok.sum(axis=1)
    outside = (np.nan_to_num(S, nan=-1.0) > threshold) & ok
    out = np.where(n >= MIN_COLUMNS, outside.sum(axis=1) / np.maximum(n, 1),
                   np.nan)
    return out


# ------------------------------------------------------- the learned metric

def train_metric(Dp: np.ndarray, Fp: np.ndarray, Dn: np.ndarray,
                 Fn: np.ndarray, k: int, steps: int, lr: float,
                 margin: float, seed: int, attract_negatives: bool
                 ) -> np.ndarray:
    """Weights per column, learned on pairs. NOT a network: one weight per column.

    THE PARAMETER COUNT, declared first because it is the objection a reviewer raises first: `m` weights, one per column, that is at most 43. With 27 independent boots they make 1.6 parameters per episode. A dense d x k projection with k = 4 would make 172, that is 6.4 per episode, and on 27 episodes it cannot be defended. This is the largest form our data supports, and we say so instead of finding it out afterwards.

    `attract_negatives` is the difference between `siamese` and `contrastive`: with False the anomalies are not attracted to each other, which is the variant measured +20.7 APR by MOSAD and which for us avoids learning the constant target.
    """
    rng = np.random.default_rng(seed)
    m = Dp.shape[1]
    w = np.ones(m, dtype=float)
    if Dp.shape[0] < 8 or Dn.shape[0] < 8:
        return w
    # CANONICAL ORDER WITHOUT NAMES, and it is not an embellishment.
    # Measured with the invariance gate: the pairs are
    # drawn by POSITION, and the rows arrive sorted by node name,
    # so renaming the nodes changed the pairs and changed the weights. The renaming
    # check came out FALSE on `contrastive`. Here the rows are reordered
    # by their CONTENT, which the name does not touch: the same matrix gives
    # the same pairs whatever the nodes are called.
    Dp = Dp[np.lexsort(np.nan_to_num(Dp, nan=-1e18).T)]
    Dn = Dn[np.lexsort(np.nan_to_num(Dn, nan=-1e18).T)]
    for _ in range(steps):
        ip = rng.integers(0, Dp.shape[0], size=k)
        iq = rng.integers(0, Dp.shape[0], size=k)
        ineg = rng.integers(0, Dn.shape[0], size=k)
        # similar pair: two clean rows. dissimilar pair: clean against
        # degraded. The distance is per column and weighted, never a norm.
        dpos = np.abs(Dp[ip] - Dp[iq])
        dneg = np.abs(Dp[ip] - Dn[ineg])
        mpos = np.isfinite(dpos)
        mneg = np.isfinite(dneg)
        sp = np.nansum(np.where(mpos, dpos * w[None, :], 0.0), axis=1) / \
            np.maximum(mpos.sum(axis=1), 1)
        sn = np.nansum(np.where(mneg, dneg * w[None, :], 0.0), axis=1) / \
            np.maximum(mneg.sum(axis=1), 1)
        # hinge: the dissimilar pair must be at least `margin` further away
        violates = (sp + margin) > sn
        if not violates.any():
            continue
        gp = np.nanmean(np.where(mpos[violates], dpos[violates], np.nan), axis=0)
        gn = np.nanmean(np.where(mneg[violates], dneg[violates], np.nan), axis=0)
        g = np.nan_to_num(gp - gn, nan=0.0)
        if not attract_negatives:
            # the anomalies are not attracted to each other: the term that
            # brings them closer is removed, and only the push away from the clean remains
            g = np.nan_to_num(-gn, nan=0.0)
        w = np.clip(w - lr * g, 0.05, 20.0)
        w = w / max(float(np.mean(w)), 1e-9)
    return w


# ------------------------------------------------- the matrix of a session

def matrix(df: pd.DataFrame, cols: list[str],
           state: dict[str, M7.NodeReference], loo: bool
           ) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, list[str]]:
    """From rows (window, node) to the matrix of depths per cell.

    The representation is the one of M7, that is the best we have measured: every cell says how deep that value is in the tail of the reference OF ITS NODE. It has no names as a decision key, because the name serves only to find the reference, not to order.
    """
    rows_D, rows_F, nodes, windows = [], [], [], []
    for node, g in df.groupby("node_name", sort=True):
        r = state.get(node)
        w = g["window_id"].to_numpy(dtype=np.int64)
        columns = [c for c in cols if r is not None and c in r.sorted_values]
        D = np.full((len(w), len(cols)), np.nan, dtype=float)
        F = np.zeros((len(w), len(cols)), dtype=bool)
        for c in columns:
            j = cols.index(c)
            d, f = M7.depth(r, c, g[c].to_numpy(dtype=float), loo=loo)
            D[:, j], F[:, j] = d, f
        rows_D.append(D)
        rows_F.append(F)
        nodes.extend([node] * len(w))
        windows.append(w)
    if not rows_D:
        empty = np.zeros((0, len(cols)), dtype=float)
        return empty, empty.astype(bool), [], np.zeros(0, dtype=np.int64), cols
    return (np.vstack(rows_D), np.vstack(rows_F), nodes,
            np.concatenate(windows), cols)


def embargo_cut(w: np.ndarray, limit: int) -> np.ndarray:
    """True for the windows that lie BEFORE the limit minus the embargo.

    Until the 20th it was defined and nobody called it. The rule applied now is `M7.trim_support`, which makes the same cut on the support and also says where judging begins; this one stays for whoever imports it, with the same constant.
    """
    return w < (limit - EMBARGO_WINDOWS)


# ------------------------------------------------------------- the execution
#
# THE ADAPTER INTERFACE. Three functions, and the
# same signature is used by M13 and the new mechanisms (M14, M15, M16), because
# the adapter of the runner treats them all the same way:
#   prepare_cell(dataset, protocollo, *, training_run, seme,
#                 dispositivo="auto", **iper) -> state
#   score_run(state, dataset, protocollo, run) -> dict
#   score_session(state, dataset, sessione) -> DataFrame
# What is learned from several boots is learned ONCE, in
# `prepare_cell`, from the white list only; what is estimated on the support
# of the run is estimated per run, as before. For M12 the first part is the anomalous
# pool, the second everything else.

def hyper_m12(hyper: dict) -> dict:
    """The hyperparameters with their defaults, and an unknown key dies."""
    unknown = sorted(set(hyper) - set(DEFAULT_HYPER))
    if unknown:
        raise ValueError(f"unknown hyperparameters for M12: {unknown}; "
                         f"the real ones are {sorted(DEFAULT_HYPER)}")
    kw = dict(DEFAULT_HYPER)
    kw.update(hyper)

    def _bool(v) -> bool:
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "si", "yes")
        return bool(v)

    out = dict(approach=str(kw["approach"]), alpha=float(kw["alpha"]),
               threshold=float(kw["threshold"]), hard_share=float(kw["hard_share"]),
               k=int(kw["k"]), steps=int(kw["steps"]), lr=float(kw["lr"]),
               margin=float(kw["margin"]),
               exclude_target=_bool(kw["exclude_target"]),
               loo=_bool(kw["loo"]))
    if out["approach"] not in APPROACHES:
        raise ValueError(f"unknown approach {out['approach']!r}: "
                         f"they are {APPROACHES}")
    return out


def needs_training_pool(kw: dict) -> bool:
    """The anomalous branch exists only with positive alpha and a learned approach.

    It is the same condition as the branch of `run_run`: with `fixed_prototype`, or with alpha zero, the score is the normal branch only and nothing is learned from other recordings.
    """
    return not (kw["approach"] == "fixed_prototype" or kw["alpha"] <= 0.0)


def prepare_cell(dataset: Path, protocol: str, *,
                  training_run: list[str] | None, seed: int,
                  device: str = "auto", **hyper) -> dict:
    """The state of the cell: the hyperparameters and, if needed, the anomalous pool.

    `training_run` is the WHITE LIST: the only runs the pool can come from. If the calibration pool is needed and the list is missing or empty an error is raised: the previous fallback, «everything that is not judged», is the defect that put the test of the split into the calibration pool of wave_10. `device` is in the common signature and is not used here: M12 has no network.
    """
    kw = hyper_m12(hyper)
    state = {"mechanism": "M12", "version": VERSION,
             "dataset": str(dataset), "protocol": protocol, "hyper": kw,
             "seed": int(seed), "cols": None, "training_pool": None,
             "training_run": sorted(training_run or ()),
             "adaptation_sessions": [], "anomalous_only_sessions": [],
             "outcome": "ok", "counters": {"training_pool_used": 0}}
    if not needs_training_pool(kw):
        return state
    if not training_run:
        raise ValueError(
            "M12 with the anomalous branch learns from other recordings and the white "
            "list of the training runs is missing: «everything that is not judged» "
            "is not taken, because in wave_10 it contained the test "
            "of the split")
    training_pool = cell_training_pool(dataset, protocol, training_run,
                     kw["exclude_target"], kw["loo"])
    state.update(cols=training_pool["cols"], training_pool=training_pool,
                 adaptation_sessions=list(training_pool["sessions"]),
                 anomalous_only_sessions=list(training_pool["anomalous_only_sessions"]))
    state["counters"] = {"training_pool_used": 1, **training_pool["counters"]}
    return state


def _score(state: dict, df_ref: pd.DataFrame, header: list[str],
           ref_name: str, df_test: pd.DataFrame, meta: dict | None,
           run: str | None) -> dict:
    """The heart of M12 on a support and a session to judge.

    It is the chain of `run_run`, line by line, with three declared changes: the pool comes from the state of the cell instead of from all the other runs, the embargo cuts support and judgment when they lie in the same recording, and the fault windows take their origin from the session and not from the first row. `meta` None means a session scored outside a run: no fault, no target.
    """
    kw = state["hyper"]
    cols = M7.useful_columns(header)
    counters: dict = {"columns": len(cols), "window_embargo": EMBARGO_WINDOWS}
    if state.get("cols") is not None and list(cols) != list(state["cols"]):
        # The pool is built on a list of columns; a run with a
        # different list is not compared with it. Measured:
        # the 29 columns are identical on all development sessions of C1
        # and C2, so this branch is a guard, not an expected case.
        return {"outcome": "columns_differ_from_training_pool", "counters": counters}
    window_s = float((meta or {}).get("window_size_s", 10.0))
    # The origin before the edges of the meter, if removed (M7.w0_of)
    w0 = M7.w0_of(df_test)

    # THE EMBARGO, REALLY APPLIED. On P0 the support is the `__pre` of the run,
    # which is a prefix of the `__test`: without the cut its rows were
    # judged again, and the last ones touched the fault. The support loses
    # its last 30 windows and judging starts only where the `__pre` ends.
    support, ref_removed, limit = M7.trim_support(df_ref, ref_name,
                                                  EMBARGO_WINDOWS)
    judged = df_test
    test_removed = 0
    if limit is not None and M7.internal_boundary(ref_name, run):
        wt_all = df_test["window_id"].to_numpy(dtype=np.int64)
        test_removed = int(np.unique(wt_all[wt_all < limit]).size)
        judged = df_test[wt_all >= limit]
    counters.update(windows_removed_ref_embargo=ref_removed,
                    test_windows_removed_in_sample=test_removed)

    state_m7, census = M7.build_state(support, cols)
    if not state_m7:
        return {"outcome": "without_state", "counters": counters}
    Dt, Ft, nodes_t, wt, cols = matrix(judged, cols, state_m7, kw["loo"])
    if Dt.shape[0] == 0:
        return {"outcome": "empty_test", "counters": counters}
    anom = (M7.anomalous_windows_by_row(wt, meta, window_s, w0)
            if meta is not None else np.zeros(len(wt), dtype=bool))

    # ---- THE NORMAL BRANCH: the prototype of the clean, from the SUPPORT
    Dr, Fr, _, wr, _ = matrix(support, cols, state_m7, loo=True)
    centre_n, votes_n = prototype_per_column(Dr, Fr)
    scale = scale_per_column(Dr, centre_n)
    Sn = deviation_from_centre(Dt, centre_n, scale)
    p_normal = outside_share(Sn, kw["threshold"])
    counters.update(n_ref_rows=int(Dr.shape[0]), n_test_rows=int(Dt.shape[0]),
                    min_votes=int(votes_n.min()),
                    medians_votes=int(np.median(votes_n)))

    if not needs_training_pool(kw):
        score = p_normal
        counters["branch"] = "normal only"
    else:
        # ---- THE ANOMALOUS BRANCH: the prototype of degradation, from the POOL of the cell
        training_pool = state.get("training_pool")
        if training_pool is None:
            raise ValueError("the anomalous branch is needed and the state has no calibration pool: "
                             "prepare_cell was not called with the list")
        Da, Fa = training_pool["anomalous"]
        counters["n_anomalous_rows"] = int(Da.shape[0])
        counters["n_training_pool_runs"] = int(len(training_pool["runs"]))
        if Da.shape[0] < 20:
            return {"outcome": "few_anomalous_rows", "counters": counters}

        if kw["approach"] == "hard_negative":
            # THE MINING OF HARD NEGATIVES, which in the declared paper is the
            # variant that wins: keep the fraction of degradation rows
            # CLOSEST to the normal prototype, because they are the ones the
            # normal branch gets wrong and that therefore carry new information.
            # The normal prototype is the one of THIS support, so the
            # mining is redone for each run and the pool of the state is not touched.
            closeness = np.nanmean(deviation_from_centre(Da, centre_n, scale),
                                   axis=1)
            alive = np.isfinite(closeness)
            if alive.sum() >= 20:
                q = np.nanquantile(closeness[alive], kw["hard_share"])
                keep = alive & (closeness <= q)
                if keep.sum() >= 20:
                    Da, Fa = Da[keep], Fa[keep]
            counters["n_hard_rows"] = int(Da.shape[0])

        centre_a, _ = prototype_per_column(Da, Fa)
        scale_a = scale_per_column(Da, centre_a)
        if kw["approach"] in ("siamese", "contrastive"):
            w_learned = train_metric(
                Dr, Fr, Da, Fa, k=kw["k"], steps=kw["steps"], lr=kw["lr"],
                margin=kw["margin"], seed=state["seed"],
                attract_negatives=(kw["approach"] == "siamese"))
            counters["weights_min"] = float(np.min(w_learned))
            counters["weights_max"] = float(np.max(w_learned))
            counters["n_parameters"] = int(w_learned.size)
            scale = scale / np.maximum(w_learned, 1e-6)
            scale_a = scale_a / np.maximum(w_learned, 1e-6)
            Sn = deviation_from_centre(Dt, centre_n, scale)
            p_normal = outside_share(Sn, kw["threshold"])

        # close to the anomalous prototype = more anomalous, so it is inverted
        Sa = deviation_from_centre(Dt, centre_a, scale_a)
        p_anomalous = 1.0 - outside_share(Sa, kw["threshold"])

        # MICHELE'S FUSION. Both min-max normalised first, as
        # in his eq. (2), or the more dispersed one dominates by scale alone.
        # WARNING from the screening: the min-max is estimated on the scored
        # session, so every session has its maximum near 1, and
        # an absolute threshold across sessions suffers from it. It is declared here and in the
        # report, it is not changed: it is a choice of the method.
        score = (kw["alpha"] * minmax(p_anomalous) +
                 (1.0 - kw["alpha"]) * minmax(p_normal))
        counters["branch"] = f"due rami, alfa={kw['alpha']}"

    tab = pd.DataFrame({"node_name": nodes_t, "window_id": wt,
                        "score": score, "anomalous": anom})
    counters["mask_selectivity"] = mask_selectivity(Dt, Ft, score)
    counters["n_abstained_rows"] = int((~np.isfinite(score)).sum())
    return {"outcome": "ok", "table": tab, "counters": counters}


def score_run(state: dict, dataset: Path, protocol: str, run: str
                  ) -> dict:
    """A judged run: the support is its reference, the judgment the test.

    Returns run, esito ("ok" or the reason), bersaglio, tabella (node_name, window_id, punteggio, anomala), contatori and read_sessions, with the names as they are in `datasets/<ds>/sessions`.
    """
    if protocol != state["protocol"]:
        raise ValueError(f"the state is for {state['protocol']} and the run is "
                         f"requested on {protocol}")
    meta = M7.read_meta(dataset, protocol, run)
    ref_name = M7.session_of(meta, "ref")
    test_name = M7.session_of(meta, "test")
    read = [M7.session_name(ref_name), M7.session_name(test_name)]
    df_ref, header = M7.load_session(dataset, ref_name)
    df_test, _ = M7.load_session(dataset, test_name)
    out = _score(state, df_ref, header, ref_name, df_test, meta, run)
    return {"run": run, "outcome": out["outcome"], "target_name": M7.target_of(meta),
            "table": out.get("table"), "counters": out.get("counters", {}),
            "read_sessions": read, "approach": state["hyper"]["approach"]}


def _empty_table(reason: str, read: list[str], counters: dict | None = None
                 ) -> pd.DataFrame:
    empty = pd.DataFrame({"node_name": pd.Series(dtype=str),
                          "window_id": pd.Series(dtype=np.int64),
                          "score": pd.Series(dtype=float)})
    empty.attrs.update(outcome=reason, read_sessions=list(read),
                       counters=dict(counters or {}))
    return empty


def score_session(state: dict, dataset: Path, session: str
                       ) -> pd.DataFrame:
    """A baseline outside a run: for the threshold and for the negatives.

    The support is the one the protocol gives to the runs of the same block (`M7.session_support`), with the same embargo cut as the judged runs, so the distribution of the clean scores is estimated with the same rule used afterwards to judge. The columns are node_name, window_id, punteggio; `attrs` holds esito, read_sessions, supporto and contatori. A rejected session comes back empty with the reason in `attrs`.
    """
    ref, support_run, reason = M7.session_support(
        dataset, state["protocol"], session)
    if ref is None:
        return _empty_table(reason, [])
    read = [M7.session_name(ref), M7.session_name(session)]
    df_ref, header = M7.load_session(dataset, ref)
    df_t, _ = M7.load_session(dataset, M7.session_path(session))
    out = _score(state, df_ref, header, ref, df_t, None, None)
    if out["outcome"] != "ok":
        return _empty_table(out["outcome"], read, out.get("counters"))
    tab = out["table"][["node_name", "window_id", "score"]].copy()
    tab.attrs.update(outcome="ok", read_sessions=read,
                     support=M7.session_name(ref), staging_run=support_run,
                     counters=out["counters"])
    return tab


def run_run(dataset: Path, protocol: str, run: str, approach: str,
               alpha: float, threshold: float, hard_share: float, k: int,
               steps: int, lr: float, margin: float, seed: int,
               exclude_target: bool, loo: bool,
               training_run: list[str] | None = None) -> dict:
    """One recording, from start to verdict. No global state.

    It is a wrapper of `prepare_cell` and `score_run`, and returns the shape (run, esito, bersaglio, tabella, approccio and the diagnostic fields) for the main and for the renaming check. `fold_di` and `fold_ammessi` are gone: the fold used to be given by exclusion, and now it is given by listing, in `training_run`. The judged run cannot be in the list: it would be judged with a pool that contains itself.
    """
    if training_run and run in set(training_run):
        raise ValueError(f"{run} is in the white list of the pool and is also "
                         "judged: it is the leak the list must prevent")
    state = prepare_cell(dataset, protocol,
                          training_run=training_run, seed=seed,
                          approach=approach, alpha=alpha, threshold=threshold,
                          hard_share=hard_share, k=k, steps=steps, lr=lr,
                          margin=margin,
                          exclude_target=exclude_target, loo=loo)
    r = score_run(state, dataset, protocol, run)
    if r["outcome"] != "ok":
        return {"run": run, "outcome": r["outcome"], **r["counters"]}
    return {"run": run, "outcome": "ok", "target_name": r["target_name"],
            "table": r["table"], "approach": approach,
            **r["counters"]}


def minmax(x: np.ndarray) -> np.ndarray:
    v = x[np.isfinite(x)]
    if v.size == 0:
        return x
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-12:
        return np.where(np.isfinite(x), 0.0, np.nan)
    return (x - lo) / (hi - lo)


# THE POOL OF THE CELL, a WHITE LIST.
#
# A pool built from `_blocchi_anomali` and `righe_anomale_di_altre`,
# which built the pool as «all non-sealed runs» minus the judged
# folds: the pool was the complement of the judgment, and the complement
# contained the test of the split (7 runs out of 32 on C1, 20 out of 70 on C3) and the
# two boots the split leaves out (verification of the screening,
# 1.4). Now the pool is the list that arrives, and nothing else: the caller
# lists the runs of the training boots, and if the list is missing the pool
# is not built. A forgotten exclusion lets a leak in; a
# forgotten inclusion only removes material.

_TRAINING_POOL_CACHE: dict = {}


def cell_training_pool(dataset: Path, protocol: str,
              training_runs: list[str], exclude_target: bool,
              loo: bool) -> dict:
    """The REFERENCE SET of the cell, that is Phase 1 of the declared paper.

    For each run of the list: the support is its reference, cut by the embargo if it is its `__pre`; the DEGRADED rows are the injected windows of its `__test`, in depth with respect to that support; the CLEAN rows are the rows of the support itself, which M13 needs. The embargo cut is the point: on P0 the last windows of the `__pre` border the first ones of the fault, and without the cut a positive and a negative of the same recording overlap six times.

    Returns a dictionary with `anomalous` (D, F), `clean` (D), `cols`, `run`, `sessions` (every session read), `anomalous_only_sessions` (the `__test` from which ONLY the injected windows entered: their clean stretch was not used for learning), `per_run`, `discarded` and `counters`. The pool does not depend on the judged run, so it is built once and kept in memory: the key carries the modification time of the manifest, so that a rebuilt dataset is not served by an old copy.

    `exclude_target` removes the rows of the target. It is not a cure, it is an ABLATION: if the score holds without them, the mechanism has learned how a node breaks; if it collapses, it had learned `/move_group`, and that collapse is the result to publish, not to hide.
    """
    if training_runs is None:
        raise ValueError("white list of the pool missing")
    listed = tuple(sorted(dict.fromkeys(str(r) for r in training_runs)))
    if not listed:
        raise ValueError("white list of the pool empty")
    # The edges of the meter enter the key, or a cell with the
    # placeholder would take from memory the pool read without edges by a
    # previous cell in the same process (and M13 the network, whose key
    # contains this one).
    key = (str(dataset), (dataset / "manifest.json").stat().st_mtime_ns,
           protocol, listed, bool(exclude_target), bool(loo),
           EMBARGO_WINDOWS, bool(getattr(M7, "EDGES", False)))
    if key in _TRAINING_POOL_CACHE:
        return _TRAINING_POOL_CACHE[key]

    cols: list[str] | None = None
    anom_D, anom_F, clean_D = [], [], []
    sessions: list[str] = []
    anomalous_only: list[str] = []
    per_run: dict = {}
    discarded: dict = {}
    removed = 0
    for r2 in listed:
        meta2 = M7.read_meta(dataset, protocol, r2)
        ref2 = M7.session_of(meta2, "ref")
        test2 = M7.session_of(meta2, "test")
        df_r2, header2 = M7.load_session(dataset, ref2)
        df_t2, _ = M7.load_session(dataset, test2)
        sessions += [M7.session_name(ref2), M7.session_name(test2)]
        if cols is None:
            # The columns of the cell are those of the first run of the list:
            # measured, the 29 useful columns are the same on
            # all development sessions of C1 and C2.
            cols = M7.useful_columns(header2)
        cols2 = [c for c in M7.useful_columns(header2) if c in cols]
        sup2, t2, _ = M7.trim_support(df_r2, ref2, EMBARGO_WINDOWS)
        removed += t2
        state2, _ = M7.build_state(sup2, cols2)
        if not state2:
            discarded[r2] = "without_state: the support has no judgeable cell"
            continue
        # The `__test` contributes only the injected windows when the
        # support is a different recording. On P0 the support is its
        # `__pre`, that is the clean stretch of the same `__test`: there the
        # `__test` was used entirely, and it is declared so.
        if not M7.internal_boundary(ref2, r2):
            anomalous_only.append(M7.session_name(test2))
        # The origin before the edges of the meter, if removed (M7.w0_of)
        w0 = M7.w0_of(df_t2)
        if exclude_target:
            b = M7.target_of(meta2)
            if b:
                df_t2 = df_t2[df_t2["node_name"] != b]
        D2, F2, _, w2, _ = matrix(df_t2, cols, state2, loo)
        a2 = M7.anomalous_windows_by_row(
            w2, meta2, float(meta2.get("window_size_s", 10.0)), w0)
        if a2.any():
            anom_D.append(D2[a2])
            anom_F.append(F2[a2])
        Dc2, _, _, _, _ = matrix(sup2, cols, state2, loo=True)
        if Dc2.shape[0]:
            clean_D.append(Dc2)
        per_run[r2] = {"anomalous_rows": int(a2.sum()),
                       "clean_rows": int(Dc2.shape[0]),
                       "removed_windows_embargo": int(t2)}

    m = len(cols or ())
    empty = np.zeros((0, m), dtype=float)
    Da = np.vstack(anom_D) if anom_D else empty
    Fa = np.vstack(anom_F) if anom_F else empty.astype(bool)
    Dp = np.vstack(clean_D) if clean_D else empty
    training_pool = {
        "key": key,
        "anomalous": (Da, Fa),
        "clean": Dp,
        "cols": list(cols or ()),
        "runs": list(listed),
        "sessions": sorted(set(sessions)),
        "anomalous_only_sessions": sorted(set(anomalous_only)),
        "per_run": per_run,
        "discarded": discarded,
        "counters": {"n_allowlist_runs": len(listed),
                      "n_used_training_pool_runs": len(per_run),
                      "n_discarded_training_pool_runs": len(discarded),
                      "n_anomalous_training_pool_rows": int(Da.shape[0]),
                      "n_clean_training_pool_rows": int(Dp.shape[0]),
                      "training_pool_windows_removed_by_embargo": int(removed),
                      "n_training_pool_sessions": len(set(sessions))},
    }
    _TRAINING_POOL_CACHE[key] = training_pool
    return training_pool


# ------------------------------------------------------------- the two measures

def measures(tab: pd.DataFrame, target: str) -> dict:
    """THE ONLY TWO OUTPUTS: when, and who. Nothing on the mechanism.

    And the CONSTANT-NODE FLOOR always comes out next to them, in the same row: the target is `/move_group` in 44 runs out of 44 of the real-node arm, and an attributor that always answers that has accuracy 1.000. An attribution number without its floor is not a result.
    """
    out: dict = {}
    anom = tab["anomalous"].to_numpy(dtype=bool)
    p = tab["score"].to_numpy(dtype=float)
    alive = np.isfinite(p)
    out["n_rows"] = int(len(p))
    out["n_alive"] = int(alive.sum())
    out["n_anomalous"] = int(anom.sum())
    if alive.sum() < 10 or anom.sum() == 0 or (~anom & alive).sum() == 0:
        return out

    # WHEN: per window, aggregating the nodes with the maximum
    per_w = tab[alive].groupby("window_id").agg(
        s=("score", "max"), a=("anomalous", "max"))
    y = per_w["a"].to_numpy(dtype=bool)
    s = per_w["s"].to_numpy(dtype=float)
    if y.any() and (~y).any():
        order = np.argsort(-s, kind="mergesort")
        yo = y[order]
        tp = np.cumsum(yo)
        prec = tp / np.arange(1, len(yo) + 1)
        out["auc_pr"] = float(np.sum(prec * yo) / max(int(y.sum()), 1))
        out["prevalence"] = float(y.mean())

    # WHO: the rank of the target inside the anomalous windows
    if target:
        sub = tab[anom & alive]
        if len(sub):
            med = sub.groupby("node_name")["score"].max()
            ranked = med.sort_values(ascending=False)
            # THE RANKING ALWAYS COMES OUT, even when the target is not there:
            # without it the constant-node floor cannot be computed,
            # and an attribution number without a floor is not a result.
            out["node_scores"] = {str(k): float(v)
                                    for k, v in ranked.items()}
            out["indicated"] = str(ranked.index[0]) if len(ranked) else None
            if target in med.index:
                pos = int(list(ranked.index).index(target))
                out["first_place"] = int(pos == 0)
                out["rank_norm"] = float(pos / max(len(ranked) - 1, 1))
                out["n_judged_nodes"] = int(len(ranked))
            else:
                out["first_place"] = 0
                out["target_without_score"] = 1
    return out


# ------------------------------------------------- the declared condition

def gate(diag: dict) -> tuple[str, str]:
    """THE VERIFIABLE CONDITION, declared BEFORE measuring.

    Three parts, and all three can really fail. A check that cannot fail proves nothing: it is the blow the acceptance test dealt to M2 and that killed M9, and here it is avoided by declaring the thresholds first.
    """
    n = diag.get("n_test_rows", 0)
    if n < 50:
        return "FAILED", f"only {n} test rows, under 50"
    vm = diag.get("medians_votes", 0)
    if vm < 10:
        return "FAILED", f"the prototype has {vm} median votes per column"
    sel = diag.get("mask_selectivity")
    if sel is not None and sel > 0.5:
        return "FAILED", (f"the mask of absences alone is worth {sel:.3f} of the "
                           "score: it is reading the identity")
    return "OK", ""


def mask_selectivity(Dt: np.ndarray, Ft: np.ndarray, score: np.ndarray
                     ) -> float:
    """THE CONFOUNDING PROBE, and it is mandatory.

    Measured: the binary vector of missing values is an identity fingerprint, and the ten nearest neighbours given by the fingerprint coincide at 41% with those given by the missing values alone, against a random-draw floor of 0.068. Here the question is: how much of the score is explained by cardinality ALONE? If the rank correlation is high, the mechanism orders the nodes by how many metrics they populate, which is the trap that killed M9.
    """
    card = np.isfinite(Dt).sum(axis=1).astype(float)
    alive = np.isfinite(score) & np.isfinite(card)
    if alive.sum() < 30:
        return float("nan")
    a = pd.Series(score[alive]).rank().to_numpy()
    b = pd.Series(card[alive]).rank().to_numpy()
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(abs(np.corrcoef(a, b)[0, 1]))


def rename_check(dataset: Path, protocol: str, run: str, **kw) -> dict:
    """RENAMING INVARIANCE, bit for bit. If it fails, the mechanism is fake.

    The nodes are renamed with a meaningless label and the table is required to come out IDENTICAL. The name-free lane passed it on 24,993 rows by 701 columns; the runner did not, and its three causes are located.
    """
    import hashlib

    def fingerprint(tab: pd.DataFrame) -> str:
        """The fingerprint is on the SCORES in window order, not node order.

        The order of the rows depends on the name, because `matrix` groups by sorted node: comparing the tables row by row would measure the sorting and not the mechanism. What is compared is the sorted set of scores per window, which is what the verdict really uses.
        """
        v = (tab.groupby("window_id")["score"].apply(
            lambda x: tuple(np.sort(np.round(x.to_numpy(dtype=float), 9))))
            .sort_index())
        return hashlib.sha256(repr(list(v.items())).encode()).hexdigest()[:16]

    a = run_run(dataset, protocol, run, **kw)
    if a.get("outcome") != "ok":
        return {"outcome": a.get("outcome"), "invariant": None}
    true_fp = fingerprint(a["table"])

    orig_load = M7.load_session
    mapping: dict = {}

    def load_renamed(ds, name):
        # THE MAP IS ONE FOR ALL SESSIONS, and this is the point:
        # one map per session would give reference and test two different
        # names for the same node, and the mechanism would no longer find its
        # state. It would be a defect of the CHECK, not of the mechanism.
        df, header = orig_load(ds, name)
        df = df.copy()
        for n in sorted(df["node_name"].unique()):
            if n not in mapping:
                mapping[n] = f"node_{len(mapping):05d}"
        df["node_name"] = df["node_name"].map(mapping)
        return df, header

    # The pool is emptied before and after: built with the true names, it would be
    # reused by the run with the fake names and the check would not see it.
    _TRAINING_POOL_CACHE.clear()
    try:
        M7.load_session = load_renamed
        b = run_run(dataset, protocol, run, **kw)
    finally:
        M7.load_session = orig_load
        _TRAINING_POOL_CACHE.clear()
    if b.get("outcome") != "ok":
        return {"outcome": b.get("outcome"), "invariant": None}
    fake_fp = fingerprint(b["table"])
    return {"invariant": bool(true_fp == fake_fp), "original": true_fp, "renamed": fake_fp}


def main_lists(dataset: Path, protocol: str,
               judged_folds: list[str] | None,
               training_folds: list[str] | None,
               run: str | None) -> tuple[list[str], list[str]]:
    """The runs to judge and the white list of the pool, for the hand-run mains.

    Without judged folds the main REFUSES, instead of judging all non-sealed runs and taking the pool by itself. The lists are made from `folds.json` and drop sealed and reserved blocks by block number. P0 only: on P1 the reference is a baseline of another boot, and checking that it is a training one is the job of the runner (`esegui_meccanismi.prepara`), not of this main. M13 uses it too.
    """
    if protocol != "P0":
        raise SystemExit(f"the hand-run main runs only on P0, and {protocol} goes "
                         "through the runner, which checks the references")
    if not judged_folds:
        raise SystemExit("--judged-folds is required: without judged folds "
                         "everything is not judged, it is refused")
    judged_set, train_set = set(judged_folds), set(training_folds or ())
    if judged_set & train_set:
        raise SystemExit(f"boots both judged and in the pool: {sorted(judged_set & train_set)}")
    folds = json.loads((dataset / "folds.json").read_text())
    fd = {r: f for f, rr in folds.items() for r in rr}
    excluded = M7.SEALED_BLOCKS | M7.RESERVED_BLOCKS
    all_runs = [r for r in M7.run_list(dataset, protocol, with_sealed=False)
                if M7.block_of(r) not in excluded]
    judged = [r for r in all_runs if fd.get(r) in judged_set]
    training_pool = [r for r in all_runs if fd.get(r) in train_set]
    if run:
        if run not in judged:
            raise SystemExit(f"--run {run} is not in the judged folds")
        judged = [run]
    return judged, training_pool


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("dummy_node", "run", "invariance"))
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--protocol", default="P0")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--how-many", type=int, default=0)
    ap.add_argument("--run", default=None)
    # The folds are declared, not deduced
    ap.add_argument("--judged-folds", nargs="*", default=None,
                    help="the boots to judge; without them, the main refuses")
    ap.add_argument("--training-folds", nargs="*", default=None,
                    help="the boots of the pool: the WHITE LIST")
    ap.add_argument("--approach", choices=APPROACHES, default="fixed_prototype")
    # THE HYPERPARAMETERS, and each one has its reason written down
    ap.add_argument("--alpha", type=float, default=0.0,
                    help="the fusion of the paper: 0 = normal branch "
                         "only, 1 = anomalous branch only")
    ap.add_argument("--threshold", type=float, default=3.0,
                    help="how many column scales count as 'outside'")
    ap.add_argument("--hard-share", type=float, default=0.3,
                    help="hard negative mining: the fraction of degradation "
                         "rows closest to the normal that are kept")
    ap.add_argument("--k", type=int, default=64, help="pairs per step")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-target", action="store_true",
                    help="ABLATION: removes the rows of the target "
                         "from the anomalous set")
    ap.add_argument("--no-loo", action="store_true")
    a = ap.parse_args(argv)

    try:
        run, training_pool = main_lists(a.dataset, a.protocol, a.judged_folds,
                               a.training_folds, a.run)
    except SystemExit as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    kw = dict(approach=a.approach, alpha=a.alpha, threshold=a.threshold,
              hard_share=a.hard_share, k=a.k, steps=a.steps, lr=a.lr,
              margin=a.margin, seed=a.seed,
              exclude_target=a.exclude_target, loo=not a.no_loo,
              training_run=training_pool or None)
    if a.how_many:
        run = run[:a.how_many]

    if a.mode == "invariance":
        rows = [dict(run=r, **rename_check(a.dataset, a.protocol, r, **kw))
                for r in run]
        print(json.dumps(rows, indent=1))
        return 0 if all(x.get("invariant") for x in rows) else 1

    rows = []
    for r in run:
        try:
            e = run_run(a.dataset, a.protocol, r, **kw)
        except Exception as exc:
            rows.append({"run": r, "outcome": "exception", "error": repr(exc)})
            continue
        if e.get("outcome") != "ok":
            rows.append({k: v for k, v in e.items() if k != "table"})
            continue
        tab = e.pop("table")
        e.update(measures(tab, e.get("target_name", "")))
        verdict, reason = gate(e)
        e["gate"], e["reason_gate"] = verdict, reason
        rows.append(e)
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            tab.to_csv(a.out / f"rows_{r}.csv", index=False)

    good = [x for x in rows if x.get("outcome") == "ok"]
    print(f"\n{a.approach}: {len(good)} runs out of {len(rows)}")
    for field in ("auc_pr", "first_place", "rank_norm"):
        v = [x[field] for x in good if field in x and
             np.isfinite(float(x[field]))]
        if v:
            print(f"  {field:14s} median {np.median(v):.4f}  n={len(v)}")
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "rows.json").write_text(json.dumps(rows, indent=1,
                                                     default=str))
        print(f"  written to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
