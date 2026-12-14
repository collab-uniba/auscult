"""The tables of the intervals of the shortlists, from the resampling of the boots.

interval_table takes, for every entry, the harmonic mean of the areas over the machines with its 95% intervals (the
percentiles and the bias-corrected ones of the resampling, its standard error and the valid replicates) and the area
of the worst machine with its percentile interval. comparison_table gives, for every class, the pair of entries of the
shortlist with the smallest p-value after the Holm correction, the pairs whose resampled p-value is below 0.05, how
often the first entry stays first and the order stays the same, and how often the same five models with names (and the
same model without names) come back when the choice is made again on resampled folds or boots.
"""
from __future__ import annotations

import pandas as pd

PAIRS_PER_CLASS = 15


def interval_table(long: pd.DataFrame) -> pd.DataFrame:
    """long: one row per entry, scope and measure (fault_class, entry, model, configuration, rule, scope, measure,
    estimate, percentile_low, percentile_high, bca_low, bca_high, standard_error, finite_replicates)."""
    harmonic = long[(long["scope"] == "harmonic") & (long["measure"] == "area")]
    worst = long[(long["scope"] == "worst") & (long["measure"] == "area")].set_index(["fault_class", "model"])
    rows = []
    for r in harmonic.itertuples(index=False):
        w = worst.loc[(r.fault_class, r.model)]
        rows.append(dict(fault_class=r.fault_class, entry=r.entry, model=r.model, configuration=r.configuration, rule=r.rule, area_harmonic=r.estimate,
                         ci95_low=r.percentile_low, ci95_high=r.percentile_high, bca_low=r.bca_low, bca_high=r.bca_high, standard_error=r.standard_error,
                         replicates=r.finite_replicates, area_worst_machine=w.estimate, area_worst_machine_ci95_low=w.percentile_low,
                         area_worst_machine_ci95_high=w.percentile_high))
    return pd.DataFrame(rows)


def comparison_table(pairs: pd.DataFrame, summary: dict, same_five: dict) -> pd.DataFrame:
    """pairs: the paired comparisons (fault_class, measure, a, b, difference, p_boot, p_holm); summary: the resampled
    ranks, keys <class>|harmonic|area|prob_first_stays_first and |prob_same_order; same_five: per class, for the rules
    harmonic and worst and the resampling per fold and per boot, share_same_five_models and share_same_without_names."""
    listed = pairs[(pairs["measure"] == "area_harmonic") & pairs["p_holm"].notna()]
    rows = []
    for fc, g in listed.groupby("fault_class", sort=False):
        assert len(g) == PAIRS_PER_CLASS, (fc, len(g))
        m = g.sort_values(["p_holm", "p_boot"]).iloc[0]
        s = same_five[fc]
        rows.append(dict(fault_class=fc, p_holm_min=m.p_holm, pair=f"{m.a} versus {m.b}", difference=m.difference, p_boot=m.p_boot, pairs=len(g),
                         pairs_with_p_boot_below_005=int((g["p_boot"] < 0.05).sum()),
                         prob_first_stays_first=summary[f"{fc}|harmonic|area|prob_first_stays_first"], prob_same_order=summary[f"{fc}|harmonic|area|prob_same_order"],
                         share_same_five_per_fold=s["harmonic"]["per_fold"]["share_same_five_models"],
                         share_same_five_per_boot=s["harmonic"]["per_boot"]["share_same_five_models"],
                         share_same_five_per_fold_worst_rule=s["worst"]["per_fold"]["share_same_five_models"],
                         share_same_five_per_boot_worst_rule=s["worst"]["per_boot"]["share_same_five_models"],
                         share_same_without_names_per_fold=s["harmonic"]["per_fold"]["share_same_without_names"],
                         share_same_without_names_per_boot=s["harmonic"]["per_boot"]["share_same_without_names"]))
    return pd.DataFrame(rows)
