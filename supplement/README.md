# Supplementary material

The supplementary material of the paper "Runtime Monitoring of Gray Failures in ROS 2-Based Robotic Systems" is placed in this folder when the paper is released: its PDF and its LaTeX source, with the tables and the files of macros it inputs. Until then the folder holds only this file.

## Which tables the code writes

The tables of the supplement come from three sources, the same as the numbers of the paper ([`REPRODUCE.md`](../REPRODUCE.md#where-each-number-comes-from)).

**Written by the code of this repository from the outputs of the development sessions.** These commands write the tables, in the layout of the code, and their data (`data/*.csv`); the supplement prints the same cells with the names and marks of the paper, which the build of the supplement applies when it is placed here.

| table of the supplement | content | command |
|---|---|---|
| `tab_all_Step_{1,2,3}.tex`, `tab_all_Broken_Correlation_{1,2,3}.tex`, `tab_all_Slow_Drift_{1,2,3}.tex` | every candidate of a class on the development sessions, with its areas, its nested area and the ranking measures AUF1@k, AUP@k and AUR@k | `python -m ros2_anomaly.reproduce reports --stage-outputs OUT --out REPORTS` (`analysis/ros2_anomaly/reports/tables/development.py`) |
| `tab_shortlist_dev.tex` | the six entries of each shortlist with the rows of comparison; the main table of the paper prints a selection of its rows and columns | the same command |
| `tab_columnsets-k1` (`tab_columnsets_k1.tex`) | the free entries judged again with every wider column set | `python -m ros2_anomaly.reproduce.column_sets rebuild --sets SETS --out OUT/column_sets` |

The files of macros that go with them (`numbers_development.tex`, `numbers_common.tex`, the macros of `which_node`, of the comparison rows and of the paired intervals) are written by the commands of [the families of macros](../REPRODUCE.md#families-of-macros).

**Written by the port of the held-out side, from the outputs of the original code.** The tables of the held-out sessions in the supplement were written once by the original code. This repository holds their port, checked on development folds standing in for the held-out sessions, never on the held-out sessions themselves:

| table of the supplement | port |
|---|---|
| `tab_shortlist_sealed.tex`, `tab_sealed_by_machine_step.tex`, `tab_sealed_by_machine_corr.tex`, `tab_sealed_by_machine_drift.tex`, `tab_sealed_lead_drift.tex` | `analysis/ros2_anomaly/reports/tables/sealed.py` |
| the held-out sessions as one set (Table VI of the paper) | `analysis/ros2_anomaly/reproduce/held_out_union.py` |
| the randomly drawn targets | `analysis/ros2_anomaly/reproduce/pilot.py` |

**Written by the authors from the outputs above.** The other tables of the supplement (the rule and the persistence of each entry, the calibration on the held-out sessions, the delays, the which-node tables at every threshold and the other analyses of its last sections) are assembled from the judgements of the development sessions, which the commands above write, and from the outputs of the original code on the held-out sessions; no single command of this repository writes them.
