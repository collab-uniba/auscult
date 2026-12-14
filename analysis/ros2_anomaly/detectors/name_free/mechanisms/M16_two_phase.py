"""M16. THE TWO PHASES OF MICHELE'S PAPER on top of the latent space of M14.

Mignone and De Carolis, Expert Systems With Applications 310 (2026) 131232, DOI 10.1016/j.eswa.2026.131232, sec. 3.1: two models on two complementary reference sets, fused with

    prob = alpha * anomalous_score + (1 - alpha) * normal_score

In the paper the winners are the PN with hard negative mining and the isolation forest. Here:
  normal branch     the score of M14, or of M15 with `normal_branch`: how far the node moves away from its normal.
  anomalous branch  how much the node resembles the known faults MORE than it resembles its hardest healthy neighbours, in the latent space of the shared network.

THE GOAL IS BINARY (the sheet puts it above everything): the node is anomalous, never which fault it is. The fault types serve to make MORE PROTOTYPES, one per type, because «degradation» has many shapes and a single mean would be a bad summary of eleven different shapes; the output stays a single one, the distance from the closest prototype. No output per type.

THE ANOMALOUS BRANCH, and every choice closes a measured trap:
  - THE POSITIVES ARE ONLY THE TARGET NODE, in the fault windows of the training runs. M12 took all nodes of the injected windows (map of the arms, 20 October): the prototype became the mean of the machine under fault, not of the broken node.
  - THE HARD NEGATIVES are the NON-target nodes in the SAME windows, chosen by closeness to the prototype. They are the ones the normal branch gets wrong: the process siblings of the target, which share with it the process columns, and the nodes that move with the load of the machine. The sheet of the paper says so: hard negative mining attacks the worst defect, a target that is /move_group almost always and a constant attributor that scores 1.000. Without the negatives, «resembles the fault» would mean «resembles /move_group».
  - THE SCORE is the distance from the closest hard negative minus the distance from the closest prototype, that is similarity to the prototype minus similarity to the negative with similarity as the distance with its sign changed: positive when the node is closer to a known fault than to a healthy node that resembles it.
  - THE EMBARGO. Prototypes and negatives live in the fault windows; the statistics that normalise the two branches live in clean windows of the same runs at least EMBARGO = 30 windows away from the fault on both sides (M12.EMBARGO_FINESTRE): the windows of a node are correlated with each other, and statistics taken close to the fault would see the fault. Positives and negatives instead share the windows by construction, and it is exactly what makes them hard: there is no node on both sides, because the negative is never the target.

THE FUSION. The two scores are normalised before summing them, as in his eq. (2), but NOT with the min-max on the judged run: that would use the fault itself to fix the scale (CONTRATTO V26). Median and MAD of each branch come from the training runs, on clean windows only, out of sample for both branches: far from the fault because of the embargo, and never among those on which the network took gradient steps (for the training boots the tail after the fault remains, for those held out for stopping also the stretch before). With alpha = 0 EXACTLY the normal branch comes out, without normalisation and without reading a single fault window: it is the check that makes M16 and M14 comparable.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ros2_anomaly.detectors.name_free.mechanisms import M12_few_shot as M12   # noqa: E402
from ros2_anomaly.detectors.name_free.mechanisms import M14_shared_network as M14   # noqa: E402
from ros2_anomaly.detectors.name_free.mechanisms import M15_light_adaptation as M15   # noqa: E402
from ros2_anomaly.detectors.name_free.mechanisms import M7_per_entity_quantiles as M7   # noqa: E402

VERSION = "M16.1 2026-10-21"

NORMAL_BRANCHES = ("M14", "M15_recalibration", "M15_affine")
DEFAULT = {"alpha": 0.5, "n_negatives": 32, "normal_branch": "M14"}

#: The windows of distance between the fault and the statistics of the fusion.
EMBARGO = M12.EMBARGO_WINDOWS
#: A prototype from fewer than three windows is a window, not a centre.
MIN_POSITIVES = 3
#: Below these clean rows median and MAD of the two branches are not believed, and the
#: cell dies instead of fusing two scores on invented scales.
MIN_STATISTICS_ROWS = 200
SCALE_FLOOR = 1e-6


def resolve(own: dict) -> dict:
    q = dict(DEFAULT)
    q.update(own)
    q = {"alpha": float(q["alpha"]), "n_negatives": int(q["n_negatives"]),
         "normal_branch": str(q["normal_branch"])}
    if not (0.0 <= q["alpha"] <= 1.0):
        raise ValueError(f"alfa {q['alpha']} outside [0, 1]")
    if q["n_negatives"] < 1:
        raise ValueError(f"n_negatives {q['n_negatives']} < 1")
    if q["normal_branch"] not in NORMAL_BRANCHES:
        raise ValueError(f"normal_branch {q['normal_branch']!r}: allowed "
                         f"{NORMAL_BRANCHES}")
    return q


def prepare_cell(dataset: Path, protocol: str, *, training_run: list[str],
                  seed: int, device: str = "auto", **hyper) -> dict:
    """The M14 network once, then prototypes, negatives and statistics."""
    t0 = time.time()
    hyper = dict(hyper)
    own = {k: hyper.pop(k) for k in list(hyper) if k in DEFAULT}
    q = resolve(own)
    if q["normal_branch"] == "M14":
        # An M15 lever with the M14 branch would be inert: M14 refuses it
        # as an unknown key, and it is right that the cell dies.
        state = M14.prepare_cell(dataset, protocol,
                                  training_run=training_run,
                                  seed=seed, device=device, **hyper)
    else:
        variant = q["normal_branch"].split("_", 1)[1]
        if hyper.get("variant", variant) != variant:
            raise ValueError(f"variant {hyper['variant']!r} conflicts with "
                             f"normal_branch {q['normal_branch']!r}")
        hyper["variant"] = variant
        state = M15.prepare_cell(dataset, protocol,
                                  training_run=training_run,
                                  seed=seed, device=device, **hyper)
    state["mechanism"] = "M16"
    state["version"] = f"{VERSION} on {M14.VERSION}"
    state["m16"] = dict(q)
    if q["alpha"] > 0.0:
        anomalous = anomalous_branch(state, Path(dataset), protocol)
        state["adaptation_sessions"] = anomalous.pop("read_sessions")
        state["m16"].update(anomalous)
    m = state["m16"]
    state["m16_summary"] = {
        "alpha": q["alpha"], "normal_branch": q["normal_branch"],
        "n_negatives_per_prototype": q["n_negatives"],
        "tipi": m.get("tipi", []), "n_positives": m.get("n_positives", {}),
        "n_negatives": int(len(m["negatives"])) if "negatives" in m else 0,
        "n_statistics_rows": m.get("n_statistics_rows", 0),
        "statistics": {k: m[k] for k in ("anomalous_stat", "normal_stat")
                        if k in m},
        "run_counts": m.get("run_counts", {}),
        # The numbers of the anomalous branch are vectors in the latent space, not
        # learned weights: they are declared separately, with the two centres and the two scales.
        "anomalous_branch_values": int((len(m.get("prototypes", [])) +
                                    len(m.get("negatives", []))) *
                                   state["hyper"]["latent"] + 4) if q["alpha"] > 0 else 0,
    }
    state["preparation_seconds"] = round(time.time() - t0, 2)
    return state


# ======================================================================
# THE TWO BRANCHES
# ======================================================================

def normal_branch(state: dict, g: dict) -> tuple[np.ndarray, dict]:
    if state["m16"]["normal_branch"] == "M14":
        return (M14.errors(state["network"], g["X"], g["M"], state["device"]),
                {"normal_branch": "M14"})
    p, extra = M15.scores(state, g)
    return p, {**extra, "normal_branch": state["m16"]["normal_branch"]}


def _min_distance(Z: np.ndarray, R: np.ndarray, dev: str,
                  chunk: int = 32768) -> np.ndarray:
    """The Euclidean distance of each row from the closest point of the set R."""
    if not len(Z):
        return np.zeros(0, dtype=np.float64)
    r = torch.from_numpy(np.ascontiguousarray(R, dtype=np.float64)).to(dev)
    out = []
    for k in range(0, len(Z), chunk):
        z = torch.from_numpy(np.ascontiguousarray(Z[k:k + chunk],
                                                  dtype=np.float64)).to(dev)
        out.append(torch.cdist(z, r).min(dim=1).values.cpu().numpy())
    return np.concatenate(out)


def anomalous_score(Zs: np.ndarray, m: dict, dev: str) -> np.ndarray:
    """Distance from the closest hard negative minus that from the prototype."""
    return (_min_distance(Zs, m["negatives"], dev)
            - _min_distance(Zs, m["prototypes"], dev))


def _robust(v: np.ndarray) -> list[float]:
    v = v[np.isfinite(v)]
    c = float(np.median(v))
    return [c, max(1.4826 * float(np.median(np.abs(v - c))), SCALE_FLOOR)]


def anomalous_branch(state: dict, dataset: Path, protocol: str) -> dict:
    """Prototypes, hard negatives and statistics, from the runs of the list only.

    Labels and target are read here and ONLY here, for the training runs: the judged run never sees them.
    """
    net, dev = state["network"], state["device"]
    stopping = set(state["stop_boots"])
    seen = state["seen_windows"]
    read = set(state["adaptation_sessions"])
    pos: dict[str, list] = {}
    negc: dict[str, list] = {}
    Zs, Ns = [], []
    counts = {"read_runs": 0, "run_without_judgement": 0, "run_without_fault": 0,
              "run_without_target_scored": 0}
    for r in state["training_run"]:
        meta = M7.read_meta(dataset, protocol, r)
        ref = M14.session_name(M7.session_of(meta, "ref"))
        test = M14.session_name(M7.session_of(meta, "test"))
        df_ref = M14.load(dataset, ref)
        df_test = df_ref if test == ref else M14.load(dataset, test)
        read |= {ref, test}
        counts["read_runs"] += 1
        g = M14.judgment(state, df_ref, df_test, M14.same_recording(ref, test))
        if g["outcome"] != "ok" or not len(g["X"]):
            counts["run_without_judgement"] += 1
            continue
        w_all = np.sort(df_test["window_id"].unique())
        # With the edges of the meter the origin is the first window before
        # the cut (M7.w0_of); without edges it stays w_all[0], as before
        a = (M7.anomalous_windows_by_row(w_all, meta,
                                         float(meta.get("window_size_s", 10.0)),
                                         M7.w0_of(df_test))
             if df_test.attrs.get("removed_edges") else
             M7.anomalous_windows(w_all, meta, float(meta.get("window_size_s", 10.0))))
        fault = w_all[a]
        if not fault.size:
            counts["run_without_fault"] += 1
            continue
        wid = g["window_id"]
        nodes = np.asarray(g["nodes"], dtype=object)
        inside = np.isin(wid, fault)
        is_target = nodes == M7.target_of(meta)
        kind = str(meta.get("anomaly_type") or "?")
        far = (wid < int(fault.min()) - EMBARGO) | (wid > int(fault.max()) + EMBARGO)
        out_of_sample = ((M14.boot_of(dataset, r) in stopping)
                         | (wid > seen.get(ref, np.iinfo(np.int64).min)))
        stat = far & out_of_sample
        if not (inside & is_target).any():
            counts["run_without_target_scored"] += 1
        needed = inside | stat
        z = np.full((len(wid), state["hyper"]["latent"]), np.nan)
        z[needed] = M14.latents(net, g["X"][needed], g["M"][needed], dev)
        pos.setdefault(kind, []).append(z[inside & is_target])
        negc.setdefault(kind, []).append(z[inside & ~is_target])
        if stat.any():
            n, _ = normal_branch(state, g)
            Zs.append(z[stat])
            Ns.append(n[stat])
    Z_stat = np.concatenate(Zs) if Zs else np.zeros((0, state["hyper"]["latent"]))
    N_stat = np.concatenate(Ns) if Ns else np.zeros(0)
    if len(Z_stat) < MIN_STATISTICS_ROWS:
        raise ValueError(f"only {len(Z_stat)} clean out-of-sample rows for the "
                         f"statistics of the fusion, minimum {MIN_STATISTICS_ROWS}")
    # THE SPACE IS MEASURED ON THE CLEAN: centre and scale per coordinate from the rows
    # of the statistics, so a wide coordinate does not decide the distance
    # alone, and the scale does not come from the faults it must measure.
    centre = np.median(Z_stat, axis=0)
    scale = np.fmax(1.4826 * np.median(np.abs(Z_stat - centre), axis=0), SCALE_FLOOR)

    def std(Z):
        return (Z - centre) / scale

    prototypes, kinds, negatives, n_pos = [], [], [], {}
    for kind in sorted(pos):
        P = np.concatenate(pos[kind]) if pos[kind] else np.zeros((0, len(centre)))
        n_pos[kind] = int(len(P))
        if len(P) < MIN_POSITIVES:
            continue
        p = np.median(std(P), axis=0)
        N = np.concatenate(negc[kind]) if negc[kind] else np.zeros((0, len(centre)))
        if len(N):
            N = std(N)
            # ORDER FROM CONTENT before the choice: at equal distance
            # the row that comes first wins, and the arrival order follows the names.
            N = N[np.lexsort(N.T[::-1])]
            d = np.sqrt(((N - p[None, :]) ** 2).sum(axis=1))
            negatives.append(N[np.argsort(d, kind="stable")[:state["m16"]["n_negatives"]]])
        prototypes.append(p)
        kinds.append(kind)
    if not prototypes:
        raise ValueError(f"no type with at least {MIN_POSITIVES} fault windows "
                         f"of the target: positives per type {n_pos}")
    if not negatives:
        raise ValueError("no hard negative in the fault windows")
    m = {"prototypes": np.stack(prototypes), "tipi": kinds,
         "negatives": np.concatenate(negatives), "centre_z": centre,
         "scale_z": scale}
    a_stat = anomalous_score(std(Z_stat), m, dev)
    m.update({"anomalous_stat": _robust(a_stat), "normal_stat": _robust(N_stat),
              "n_statistics_rows": int(len(Z_stat)), "n_positives": n_pos,
              "run_counts": counts, "read_sessions": sorted(read)})
    return m


# ======================================================================
# THE COMMON INTERFACE
# ======================================================================

def scores(state: dict, g: dict) -> tuple[np.ndarray, dict]:
    n, extra = normal_branch(state, g)
    m = state["m16"]
    if m["alpha"] == 0.0:
        return n, {**extra, "branch": "normal only, alpha 0"}
    z = M14.latents(state["network"], g["X"], g["M"], state["device"])
    a = anomalous_score((z - m["centre_z"]) / m["scale_z"], m,
                        state["device"])
    (ca, sa), (cn, sn) = m["anomalous_stat"], m["normal_stat"]
    p = m["alpha"] * (a - ca) / sa + (1.0 - m["alpha"]) * (n - cn) / sn
    extra.update({"branch": f"due rami, alfa={m['alpha']}",
                  "n_prototypes": int(len(m["prototypes"])),
                  "n_negatives": int(len(m["negatives"])),
                  "share_closer_to_a_fault": float(np.mean(a > 0)) if len(a) else 0.0})
    return p, extra


def score_run(state: dict, dataset: Path, protocol: str, run: str) -> dict:
    t0 = time.time()
    a = M14.open_run(state, dataset, protocol, run)
    if a["outcome"] != "ok":
        return M14.failed_outcome(a)
    p, extra = scores(state, a["judgement"])
    return M14.compose_run_outcome(state, a, p, extra, t0=t0)


def score_session(state: dict, dataset: Path, session: str) -> pd.DataFrame:
    g = M14.open_session(state, dataset, session)
    p, _ = scores(state, g)
    return M14.session_table(g, p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    M14.common_arguments(ap)
    M15.arguments_m15(ap)
    ap.add_argument("--alpha", type=float, default=DEFAULT["alpha"])
    ap.add_argument("--n-negatives", type=int, default=DEFAULT["n_negatives"])
    ap.add_argument("--normal-branch", choices=NORMAL_BRANCHES,
                    default=DEFAULT["normal_branch"])
    a = ap.parse_args(argv)
    hyper = {**M14.hyper_from_args(a), "alpha": a.alpha,
             "n_negatives": a.n_negatives, "normal_branch": a.normal_branch}
    if a.normal_branch != "M14":
        q = M15.hyper_m15(a)
        q.pop("variant")
        hyper.update(q)
    module = sys.modules[__name__]
    if a.mode == "invariance":
        return M14.rename_check(module, a, hyper)
    return M14.run_trial(module, a, hyper)


if __name__ == "__main__":
    raise SystemExit(main())
