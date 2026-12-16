# Supplementary material

The supplementary material of the paper "Runtime Monitoring of Gray Failures in ROS 2-Based Robotic Systems" is placed in this folder when the paper is released: its PDF and its LaTeX source, with the tables and the files of macros it inputs. Until then the folder holds only this file.

## Which tables the code writes

The tables of the supplement come from three sources, the same as the numbers of the paper ([`REPRODUCE.md`](../REPRODUCE.md#where-each-number-comes-from)).

**Written by the code of this repository from the outputs of the development sessions.** These commands write the tables, in the layout of the code, and their data (`data/*.csv`); the supplement prints the same cells with the names and marks of the paper, which the build of the supplement applies when it is placed here.

| table of the supplement | content | command |
|---|---|---|
| `tab_all_Step_{1,2,3}.tex`, `tab_all_Broken_Correlation_{1,2,3}.tex`, `tab_all_Slow_Drift_{1,2,3}.tex` | every candidate of a class on the development sessions: its area, its areas under the three trainings, the mean and standard deviation over the folds of the area and of AUF1@k, the reference, the thresholds and, for a row with gated thresholds, the area with calibrated ones; with `--all-measures-at-k`, the same tables with AUF1@k, AUP@k and AUR@k, under `REPORTS/supplementary/tables/`. The supplement prints these last for the Step and the Broken Correlation; for the Slow Drift it prints instead every candidate with the betting among the alarm rules, from the functions `betting_among_rules` and `development_rows` of `analysis/ros2_anomaly/reproduce/drift_betting.py`, which have no command line | `python -m ros2_anomaly.reproduce reports --stage-outputs OUT --out REPORTS --all-measures-at-k` (`analysis/ros2_anomaly/reports/tables/development.py`) |
| `tab_shortlist_dev.tex` | the six entries of each shortlist with the rows of comparison; the main table of the paper prints a selection of its rows and columns | the same command |
| `tab_columnsets-k1` (`tab_columnsets_k1.tex`) | the free entries judged again with every wider column set | `python -m ros2_anomaly.reproduce.column_sets rebuild --sets SETS --out OUT/column_sets` |
| `tab_threshold_stability.tex`, `tab_strictest_thresholds.tex` | how far the calibrated thresholds of the first two entries of the Step and of the Broken Correlation move from one fold to another, with the calibration of Table V and with the nested one; the strictest thresholds of the first Step entry and of the Mahalanobis baseline with and without the three recordings that set them | `python -m ros2_anomaly.reproduce.threshold_stability --table ...` ([REPRODUCE.md](../REPRODUCE.md#threshold-stability-on-the-development-sessions)) |

The files of macros that go with them (`numbers_development.tex`, `numbers_common.tex`, the macros of `which_node`, of the comparison rows and of the paired intervals) are written by the commands of [the families of macros](../REPRODUCE.md#families-of-macros). The gain of the gated thresholds over the calibrated ones, averaged over the six entries of the Step shortlist (five gated, one with calibrated thresholds, whose gain is zero), is the second row of `paired_intervals.csv` of `python -m ros2_anomaly.reproduce.supplementary intervals`: `\kpaivGateGain` is its column `difference`, which the command also writes as a macro, and `\kpaivGateGainLo` and `\kpaivGateGainHi` are its columns `low` and `high` with one decimal (11.4, $-$1.7 and 19.4 on the development outputs of the paper).

**Written by the port of the held-out side, from the outputs of the original code.** The tables of the held-out sessions in the supplement were written by the original code. This repository holds their port, checked on development folds standing in for the held-out sessions, never on the held-out sessions themselves:

| table of the supplement | port |
|---|---|
| `tab_shortlist_sealed.tex`, `tab_sealed_by_machine_step.tex`, `tab_sealed_by_machine_corr.tex`, `tab_sealed_by_machine_drift.tex`, `tab_sealed_lead_drift.tex` | `analysis/ros2_anomaly/reports/tables/sealed.py` |
| the held-out sessions as one set (Table VI of the paper) | `analysis/ros2_anomaly/reproduce/held_out_union.py` |
| the randomly drawn targets | `analysis/ros2_anomaly/reproduce/pilot.py` |
| the faults detected and the false alarms of the first entry and of the Mahalanobis baseline of each class at the four thresholds (`tab_held_out_thresholds.tex`), summed over the machines of the union of the held-out sessions | `analysis/ros2_anomaly/reproduce/held_out_union.py` |

**Written by the authors from the outputs above.** The other tables of the supplement (the rule and the persistence of each entry, the calibration on the held-out sessions, the delays, the which-node tables at every threshold and the other analyses of its last sections) are assembled from the judgements of the development sessions, which the commands above write, and from the outputs of the original code on the held-out sessions; no single command of this repository writes them.
