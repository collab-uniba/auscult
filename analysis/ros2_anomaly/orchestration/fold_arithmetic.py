"""The real arithmetic of the folds, measured on the campaign manifests.

The protocol needs it: every number of the protocol comes out of here, so whoever reads it can rerun and find the same figures. It does not read a single CSV, only manifest.json and folds.json.
"""
import collections
import json

from ros2_anomaly.config import CAMPAIGN_DATASETS_DIR

BASE = CAMPAIGN_DATASETS_DIR

# The three degradation classes. The map is the one of event_metrics.fault_class: corr_link_stack_node in Broken
# Correlation, the saturation in Slow Drift.
CORRELATION = {"callback_correlation", "corr_publish_ratio", "corr_cpu_per_message",
               "corr_thread_leak", "corr_broken_link", "corr_link_stack_node"}
SATURATION = {"saturate_cpu", "saturate_mem", "saturate_cpu_shadow", "saturate_mem_shadow"}


def degradation_class(kind):
    if kind == "cpu_creep" or kind in SATURATION:
        return "Slow Drift"
    return "Broken Correlation" if kind in CORRELATION else "Step"


def main():
    for ds in ["C1_sim", "C2_robot", "C3_sim_robot"]:
        man = json.load(open(BASE/ds/"manifest.json"))
        folds = json.load(open(BASE/ds/"folds.json"))
        run = man["runs"]
        print("="*72)
        print(f"{ds}: {len(run)} runs, {len(folds)} boots with runs")

        # composition per boot
        comp = {}
        for f, ks in folds.items():
            c = collections.Counter(degradation_class(run[k]["anomaly_type"]) for k in ks)
            mac = sorted({run[k].get("machine") or "?" for k in ks})
            comp[f] = (c, ",".join(mac))

        # how many boots carry each class
        carries = collections.Counter()
        for f, (c, _) in comp.items():
            for cl in c:
                carries[cl] += 1
        print("  boots that contain at least one run of the class:")
        for cl in ["Step", "Broken Correlation", "Slow Drift"]:
            nrun = sum(1 for k in run if degradation_class(run[k]["anomaly_type"]) == cl)
            print(f"    {cl:20s} {carries[cl]:3d} boots   {nrun:3d} runs")

        # pure / mixed boots
        pure = collections.Counter()
        for f, (c, _) in comp.items():
            if len(c) == 1:
                pure[next(iter(c))] += 1
            else:
                pure["MIXED"] += 1
        print("  pure boots per class / mixed:", dict(pure))

        # per machine
        per_machine = collections.Counter(m for _, (_, m) in comp.items())
        print("  boots per machine:", dict(per_machine))

        # table per boot
        print("  detail (boot: Step/BrokenCorr/SlowDrift, machine):")
        for f in sorted(comp, key=lambda x: sorted(folds[x])[0]):
            c, m = comp[f]
            print(f"    {f:20s} {c['Step']}/{c['Broken Correlation']}/{c['Slow Drift']}"
                  f"  n={sum(c.values())}  {m}")

        # targets: how many runs on an already existing node
        targets = collections.Counter(run[k].get("target_name") for k in run)
        nv = sum(1 for k in run if run[k].get("target_is_stack_node"))
        print(f"  runs on an already existing node: {nv}/{len(run)}; most frequent targets:",
              targets.most_common(4))

        # available baselines (__baseline sessions)
        nbase = sum(1 for s in man["sessions"] if s.endswith("__baseline"))
        print(f"  baseline sessions (clean material): {nbase}")


if __name__ == "__main__":
    main()
