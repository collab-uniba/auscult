"""S4: detectors for saturation, written before the saturation data.
robust_zscore_machine_margin (margin), time_to_exhaustion (exhaustion), quantile_exceedance_share_of_nodes (contagion), robust_zscore_machine_callback_work (work). Deterministic.
Usage: OMP_NUM_THREADS=8 python -m ros2_anomaly.bench.s_S4_machine [--dataset <ds,...>]
Attribution: M1 and M2 read only the machine totals and M4 the sum of the work of all the nodes: they do not attribute (the saturation attributor is used). M3 attributes weakly: the deviation z - q95 of the cb_p95_us column of every node. With BENCH_OUTPUT it writes elsewhere.
"""
import sys

import numpy as np

from ros2_anomaly.bench import measurement_bench as B
from ros2_anomaly.bench import i_input_variants as I

L_TS = 18


def machine_series(ds, r):
    P, T, a, b = I.matrices(ds, r.name, ("global_cpu_pct", "global_ram_avail_mb"))
    if len(T) != len(r.z):
        raise SystemExit(f"{r.name}: {len(T)} machine windows against {len(r.z)}")
    cpu = T[[c for c in T.columns if c.endswith("::global_cpu_pct")][0]].to_numpy(float)
    mem = T[[c for c in T.columns if c.endswith("::global_ram_avail_mb")][0]].to_numpy(float)
    return cpu, mem


def mad_ref(x, nr, floor):
    ref = x[1:nr]
    med = np.median(ref)
    return med, max(1.4826 * np.median(np.abs(ref - med)), floor)


def m1(cpu, mem, nr, idx):
    mc, sc = mad_ref(cpu, nr, 1.0)
    mm, sm = mad_ref(mem, nr, 50.0)
    return np.maximum(np.maximum((cpu[idx] - mc) / sc, (mm - mem[idx]) / sm), 0.0)


def theil_sen(y):
    i, j = np.triu_indices(len(y), 1)
    return float(np.median((y[j] - y[i]) / (j - i)))


def m2(cpu, mem, idx):
    out = np.zeros(len(idx))
    for k, t in enumerate(idx):
        lo = max(1, t - L_TS + 1)
        if t - lo + 1 < 6:
            continue
        pc, pm = theil_sen(cpu[lo:t + 1]), theil_sen(mem[lo:t + 1])
        times = []
        if pc > 0:
            times.append(max(100.0 - cpu[t], 0.0) / pc)
        if pm < 0:
            times.append(max(mem[t], 0.0) / -pm)
        if times:
            out[k] = 1.0 / max(min(times), 1e-3)
    return out


def m3(r):
    cols = [i for i, m in enumerate(r.metric) if m == "cb_p95_us"]
    z = r.z[:, cols].astype(float)
    q = np.quantile(z[1:r.n_ref], 0.95, axis=0)
    # weak attribution: the deviation from its own q95, one cb_p95_us column per node
    names = [r.node[i] for i in cols]
    if len(set(names)) != len(names):
        raise SystemExit(f"{r.name}: more than one cb_p95_us column per node")
    return (z[r.idx] > q[None]).mean(axis=1), (z[r.idx] - q[None], names)


def m4(r):
    nodes = sorted(set(r.node))
    work = np.zeros(len(r.z))
    for n in nodes:
        ic = [i for i, (a, m) in enumerate(zip(r.node, r.metric)) if a == n and m == "cb_count"]
        im = [i for i, (a, m) in enumerate(zip(r.node, r.metric)) if a == n and m == "cb_mean_us"]
        if ic and im:
            work += np.nan_to_num(r.x[:, ic[0]].astype(float) * r.x[:, im[0]].astype(float))
    med, s = mad_ref(work, r.n_ref, 1e-6 + 0.01 * abs(np.median(work[1:r.n_ref])))
    return np.abs(work[r.idx] - med) / s


def main():
    sys.argv = B.options(sys.argv)
    for ds in B.DATASET:          # BENCH_DATASET or --dataset, by default C1_sim and C2_robot
        with B.cell(["robust_zscore_machine_margin", "time_to_exhaustion", "quantile_exceedance_share_of_nodes", "robust_zscore_machine_callback_work"], ds):
            data = B.load(ds)
            p = {k: {} for k in ("robust_zscore_machine_margin", "time_to_exhaustion", "quantile_exceedance_share_of_nodes", "robust_zscore_machine_callback_work")}
            n3 = {}
            for name, r in data.items():
                cpu, mem = machine_series(ds, r)
                p["robust_zscore_machine_margin"][name] = m1(cpu, mem, r.n_ref, r.idx)
                p["time_to_exhaustion"][name] = m2(cpu, mem, r.idx)
                p["quantile_exceedance_share_of_nodes"][name], n3[name] = m3(r)
                p["robust_zscore_machine_callback_work"][name] = m4(r)
            # the `how` texts are written into the npz info
            attr = {"robust_zscore_machine_margin": dict(attribution=B.NOT_ATTRIBUTED, how="reads only global_cpu_pct and "
                                       "global_ram_avail_mb of the machine"),
                    "time_to_exhaustion": dict(attribution=B.NOT_ATTRIBUTED, how="Theil-Sen slopes of the totals "
                                           "global_cpu_pct and global_ram_avail_mb of the machine"),
                    "robust_zscore_machine_callback_work": dict(attribution=B.NOT_ATTRIBUTED, how="sum over all the nodes of cb_count times "
                                      "cb_mean_us, no node score"),
                    "quantile_exceedance_share_of_nodes": dict(attribution="node", nodes=n3, check=B.check_share(),
                                        how="WEAK: deviation z - q95 of the cb_p95_us column of the node; the window is "
                                            "the share of the nodes above their own q95, the model by construction "
                                            "names many nodes and not one culprit")}
            for m, v in p.items():
                B.write(m, ds, v, scalar=f"{m}, family S4", calibration_pool_in_sample=False, **attr[m])
            print("written", ds, flush=True)
    B.measure(["robust_zscore_machine_margin", "time_to_exhaustion", "quantile_exceedance_share_of_nodes", "robust_zscore_machine_callback_work"])


if __name__ == "__main__":
    main()
