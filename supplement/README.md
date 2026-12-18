# Supplementary material

This folder holds the LaTeX source of the supplementary material of the paper "Runtime Monitoring of Gray Failures in ROS 2-Based Robotic Systems": `supplement.tex`, the 51 tables it inputs (`tables/`), the macros it prints (`numbers/`), the symbols of the paper (`collab_symbols.tex`) and the commands of its tables (`table_preamble.tex`). The PDF is not kept in the repository, where it would only repeat the source; it is released with the paper, and it is built from this folder:

```bash
cd supplement
latexmk -pdf supplement.tex          # or pdflatex supplement.tex three times
```

The build needs pdfLaTeX with the class IEEEtran (the package `ieeetran` of CTAN, part of TeX Live; on Debian and Ubuntu in `texlive-publishers`) and the packages amsmath, array, textcomp, xurl, fontenc, graphicx, cite, tikz, rotating, placeins, booktabs and tabularx. For version 1.0.4 it was built with pdfTeX 1.40.25 of TeX Live 2023: 36 pages, no undefined reference, the same text as the source of the authors. `.gitignore` keeps the files of the build out of git.

`numbers/` holds only the 330 macros that the supplement prints, in eight files ([Macros](#macros)); `tables/` holds every table the supplement inputs, with the names and marks of the paper already applied.

## Tables

Every table, by its label, with the file it inputs and where its cells come from. *Code* means the code of this repository on the outputs of the development sessions; *port* means the original code on the held-out sessions, whose port this repository holds and checks on development folds standing in for the held-out sessions ([`REPRODUCE.md`](../REPRODUCE.md#where-each-number-comes-from)); *authors* means assembled by the authors from the judgements that the commands below write and from the outputs of the original code on the held-out sessions, with no single command of this repository behind the table.

On the held-out sessions the original code counted an in-graph saturation as localized by the saturation attributor, the answer of the Slow Drift detectors that rank no node, when the culprit node was among the first five of its ranking; the culprit process ranked first, which the paper defines and this repository uses since version 1.0.3, gives the same judgements on the development sessions for every entry of the paper, and the held-out sessions were not judged again. The held-out cells of those detectors that count localized saturations, the areas built from them and the Top-1 of the saturations in `tab:rv-topk-mrr` therefore follow the earlier criterion ([`REPRODUCE.md`](../REPRODUCE.md#notes-on-the-paper)).

| label | file | content | source |
|---|---|---|---|
| `tab:key` | `tab_key.tex` | the symbols, the columns and the marks of every table | paper source |
| `tab:columnsets-k1` | `tab_columnsets.tex` | the free entries judged again with every wider column set | code: `python -m ros2_anomaly.reproduce.column_sets rebuild` ([below](#written-by-the-code)) |
| `tab:all-step`, `tab:all-corr`, `tab:all-drift` | `tab_all_Step_{1,2,3}.tex`, `tab_all_Broken_Correlation_{1,2,3}.tex`, `tab_all_Slow_Drift_{1,2,3}.tex` | every candidate of a class on the development sessions | code: the reports stage, and for the slow drift `reproduce/drift_betting.py` ([below](#written-by-the-code)) |
| `tab:results` | `tab_shortlist_dev.tex` | the shortlists of the step and of the broken correlation, with the rows of comparison | code: the reports stage |
| `tab:rv-shortlist-dev-drift` | `tab_shortlist_dev_drift_betting.tex` | the shortlist of the slow drift, with the betting among the alarm rules | code: `reproduce/drift_betting.py` (functions `betting_among_rules` and `development_rows`, no command line) |
| `tab:results-sealed` | `tab_shortlist_sealed.tex` | the shortlists on the held-out sessions | port: `reports/tables/sealed.py` |
| `tab:sealed-step`, `tab:sealed-corr`, `tab:sealed-drift` | `tab_sealed_by_machine_{step,corr,drift}.tex` | the same, machine by machine | port: `reports/tables/sealed.py` |
| `tab:sealed-lead` | `tab_sealed_lead_drift.tex` | saturations predicted and lead time of the slow drift | port: `reports/tables/sealed.py` |
| `tab:rv-detected-localized` | `tab_detected_localized.tex` | failures detected and faults localized, development and held-out sessions, per machine | authors |
| `tab:rv-topk-mrr` | `tab_topk_mrr_process.tex` | rank of the faulty process among the processes alive at the alarm | authors |
| `tab:rv-results-dev` | `tab_results_dev.tex` | entries, baseline and controls on the development sessions, with every measure | authors, from the cells of the reports stage, `table_row` and the slow-drift functions above |
| `tab:rv-results-closed` | `tab_results_closed.tex` | entries, baseline and controls on the held-out sessions, with every measure | port: `reproduce/held_out_union.py`, assembled by the authors |
| `tab:rv-which-node-all` | `tab_which_node_all_points.tex` | faulty process and faulty node on the development sessions | authors, from `python -m ros2_anomaly.reproduce.which_node` |
| `tab:rv-closed-node` | `tab_closed_node.tex` | faulty process and faulty node on the held-out sessions | authors, from the port of the held-out side |
| `tab:rv-node-controls`, `tab:rv-node-controls-entries` | `tab_node_controls.tex`, `tab_node_controls_entries.tex` | the controls of the localization | authors, from `which_node` |
| `tab:rv-dummy-before-onset` | `tab_dummy_before_onset.tex` | the planted node before the onset of the fault | authors, from `which_node` |
| `tab:rv-comparison-rows` | `tab_comparison_rows.tex` | the entries against the baseline and the controls | authors; Detected and False per h of the baseline: `python -m ros2_anomaly.reproduce.supplementary comparison-rows` |
| `tab:rv-step-strength` | `tab_step_strength.tex` | strength of the step faults | authors; the fixed band: `python -m ros2_anomaly.reproduce.supplementary band` |
| `tab:rv-creep` | `tab_creep.tex` | the creeps judged with the detection rule of the step | authors, from `python -m ros2_anomaly.reproduce.supplementary creeps` |
| `tab:rv-delay`, `tab:rv-tail` | `tab_delay.tex`, `tab_tail.tex` | delays, and alarms after the end of the fault | authors, from the extended judgement of `supplementary creeps` |
| `tab:rv-fault-free` | `tab_sham.tex` | fault-free runs with an alarm | authors |
| `tab:rv-persistence`, `tab:rv-persistence-drift` | `tab_persistence.tex`, `tab_persistence_drift_betting.tex` | the entries under every alarm rule | authors |
| `tab:rv-counts` | `tab_counts.tex` | sessions, runs and hours by machine | authors; the deposit ([Table III and the dataset counts](../REPRODUCE.md#table-iii-and-the-dataset-counts-from-the-deposit)) |
| `tab:rv-calibration`, `tab:rv-calibration-by-machine` | `tab_calibration.tex`, `tab_calibration_by_machine.tex` | false alarms per hour measured at the four thresholds | authors |
| `tab:rv-held-out-thresholds` | `tab_held_out_thresholds.tex` | first entries and baselines on the held-out sessions at the four thresholds | port: `reproduce/held_out_union.py` |
| `tab:rv-threshold-stability`, `tab:rv-strictest-thresholds` | `tab_threshold_stability.tex`, `tab_strictest_thresholds.tex` | how far the calibrated thresholds move between folds; the strictest thresholds with and without three recordings | code: `python -m ros2_anomaly.reproduce.threshold_stability --table` |
| `tab:rv-betting-threshold` | `tab_betting_threshold.tex` | false alarms of the betting on the development sessions, against its bound | code: `rate_table` (10,000 resamples), `theoretical_bound_table` and `start_term_table` of `reproduce/drift_betting.py` (no command line) |
| `tab:rv-dev-intervals` | `tab_dev_intervals.tex` | development results with intervals by session | authors; the paired intervals of the step: `python -m ros2_anomaly.reproduce.supplementary intervals` |
| `tab:rv-closed-by-session` | `tab_closed_by_boot.tex` | held-out results with intervals by session | port: `evaluation/held_out_tables.py` |
| `tab:rv-nested`, `tab:rv-nested-drift` | `tab_nested.tex`, `tab_nested_drift_betting.tex` | nested areas | authors; the reports stage and `drift_betting.py` write most of them |
| `tab:rv-type-left-out` | `tab_type_left_out.tex` | shortlists made without one fault type | authors |
| `tab:rv-planted-node-labels` | `tab_dummy_node_labels.tex` | results with and without the faults on the planted node | authors |
| `tab:rv-fixed-reference` | `tab_fixed_reference.tex` | the time to exhaustion judged from other windows | authors; `reproduce/drift_from_fourth_minute.py` for the fourth minute |
| `tab:rv-ramps` | `tab_ramps.tex` | ramps of the development saturations and alarms of the betting | code: `ramp_table` of `reproduce/drift_betting.py`, the port of the summary of the authors (no command line) |
| `tab:rv-pilot-target` | `tab_pilot_target.tex` | faults on randomly drawn targets | port: `reproduce/pilot.py` |

Three labels of earlier versions of the supplement are gone, because their tables were merged into others: `tab:rv-detected-localized-beyond` and `tab:rv-results-closed-rows` are now in `tab:rv-detected-localized`, `tab:rv-results-closed` and `tab:rv-closed-node`, and `tab:rv-which-node` is now in `tab:rv-which-node-all`. `tab:key` is new.

## Written by the code

These commands write the tables in the layout of the code, and their data (`data/*.csv`); the supplement prints the same cells with the names, symbols and marks of the paper.

| table of the supplement | content | command |
|---|---|---|
| `tab_all_Step_{1,2,3}.tex`, `tab_all_Broken_Correlation_{1,2,3}.tex`, `tab_all_Slow_Drift_{1,2,3}.tex` | every candidate of a class on the development sessions: its area, its areas under the three trainings, the mean and standard deviation over the folds of the area and of AUF1@k, the reference, the thresholds and, for a row with gated thresholds, the area with calibrated ones; with `--all-measures-at-k`, the same tables with AUF1@k, AUP@k and AUR@k, under `REPORTS/supplementary/tables/`. The supplement prints these last for the Step and the Broken Correlation; for the Slow Drift it prints instead every candidate with the betting among the alarm rules, from the functions `betting_among_rules` and `development_rows` of `analysis/ros2_anomaly/reproduce/drift_betting.py`, which have no command line | `python -m ros2_anomaly.reproduce reports --stage-outputs OUT --out REPORTS --all-measures-at-k` (`analysis/ros2_anomaly/reports/tables/development.py`) |
| `tab_shortlist_dev.tex` | the six entries of the shortlists of the Step and of the Broken Correlation with the rows of comparison; the main table of the paper prints a selection of its rows and columns | the same command |
| `tab_shortlist_dev_drift_betting.tex` | the shortlist of the Slow Drift with the betting among the alarm rules | `betting_among_rules` and `development_rows` of `reproduce/drift_betting.py` |
| `tab_columnsets.tex` (`tab:columnsets-k1`) | the free entries judged again with every wider column set | `python -m ros2_anomaly.reproduce.column_sets rebuild --sets SETS --out OUT/column_sets`, which writes `report/tab_columnsets_k1.tex` |
| `tab_threshold_stability.tex`, `tab_strictest_thresholds.tex` | how far the calibrated thresholds of the first two entries of the Step and of the Broken Correlation move from one fold to another, with the calibration of Table V and with the nested one; the strictest thresholds of the first Step entry and of the Mahalanobis baseline with and without the three recordings that set them | `python -m ros2_anomaly.reproduce.threshold_stability --table ...` ([REPRODUCE.md](../REPRODUCE.md#threshold-stability-on-the-development-sessions)) |

Where the supplement prints a cell differently from the table the code writes:

- **The shortlist of the Slow Drift.** The reports stage writes in `tab_shortlist_dev.tex` the Slow Drift block of the launch list, judged with the fixed rules only. The supplement prints instead the list of the paper, with the betting among the alarm rules (`tab_shortlist_dev_drift_betting.tex`), and its nested areas choose the rule too, betting included, inside each fold: in `betting_among_rules` they are the column `nested` of the table of all models and `nested_fixed_model` of the shortlist (`nested_fixed` is the same choice among the fixed rules only). For the gradient-boosted trees this gives 29.7 against 1.8 with the fixed rules only, and for the masked autoencoder 15.3 against 19.1; the Slow Drift rows of the other tables of the supplement (`tab_results_dev.tex`, `tab_dev_intervals.tex`, `tab_comparison_rows.tex`) carry the nested areas with the betting among the rules.
- **The nested area of the Mahalanobis baseline of the Broken Correlation.** The code computes it with the inner-fold thresholds also set on the judged fold, 41.4, and marks it with ‖ (`nested_area_loose` of `data/all_models_broken_correlation.csv`). The tables of the supplement that print the nested areas of the entries with nothing from the judged fold (`tab_shortlist_dev.tex`, `tab_results_dev.tex`, `tab_comparison_rows.tex`, `tab_nested.tex`) print for the baseline the nested area computed the same way, 44.8 (`\kpaaFiveNestCorrFloor`), which the authors computed and the code of this repository does not ([`REPRODUCE.md`](../REPRODUCE.md#notes-on-the-paper) defines it); the others (`tab_dev_intervals.tex`, `tab_columnsets.tex`) print 41 with the mark.
- **The rule of the Mahalanobis baseline of the Step** in the shortlist is 3 of 6, the rule frozen for the rows of comparison, as the code writes it; the table of every detector gives the baseline with the rule of its largest area, 1 of 1.

## Macros

The macros of `numbers/` are the 330 that the supplement prints, copied from the files of macros of the authors with the values they had there; nothing else from those files is kept.

| file | macros | source |
|---|---|---|
| `development.tex` | `\hDriftOne` and the false alarms per day of the entries at the two strictest thresholds (`\hNumBaseCells`, `\hBaseMedSixth`, `\hBaseMaxSixth`, `\hBaseMedThird`, `\hBaseMaxThird`) | code: the development generator of the reports stage, `numbers_development.tex` ([Families of macros](../REPRODUCE.md#families-of-macros)) |
| `development_intervals.tex` | `\kpaivGateGain`, `\kpaivGateGainLo`, `\kpaivGateGainHi`; `\kpaivSOneCaughtSixthBoots`, `\kpaivSOneCaughtSixthBootsCPLo` | code for the first three (below); authors for the other two, the 19 sessions with step faults and the lower end of the Clopper-Pearson interval of the first step entry over them |
| `column_sets.tex` | `\kccNumPairs`, `\kccNumLevel`, `\kccNumBelow`, `\kccCorrTreesThirteenNestTabIV` | code: `column_sets rebuild` ([The comparison of the column sets](../REPRODUCE.md#the-comparison-of-the-column-sets)) |
| `comparison_rows.tex` | `\AtwoBand...` (faults separated by a fixed band) and `\Atwo...ProtocolClock...` (the area of the onset oracle and its difference from the first slow-drift entry) | code for the first: `python -m ros2_anomaly.reproduce.supplementary band`; authors for the second |
| `nested.tex` | `\kpaaFiveNestCorrFivePosts`, `\kpaaFiveNestCorrFloor` | authors |
| `betting.tex` | `\aseiRunCleanMin`, the clean minutes judged in a development run, mean over the runs, for the start term of the bound of the betting | authors |
| `fourth_minute.tex` | `\sdoDevBetArea` and `\sdoHeldBetArea`: the area of the time to exhaustion with the betting judged from minute 4 as the paper judges it, 82 on the development sessions and 86 on the held-out ones | code for the first: the family `fourth` (`reproduce/drift_from_fourth_minute.py`, functions without a command line, [Families of macros](../REPRODUCE.md#families-of-macros)); port for the second: the family `held_sdo`, the original code on the held-out sessions, with an in-graph saturation localized when the culprit node was among the first five of the attributor, as said above |
| `process_rank.tex` | `\tkm...`: top-1, top-3 and mean reciprocal rank of the faulty process at the alarm, and their random values | authors |

The gain of the gated thresholds over the calibrated ones, averaged over the six entries of the Step shortlist (five gated, one with calibrated thresholds, whose gain is zero), is the second row of `paired_intervals.csv` of `python -m ros2_anomaly.reproduce.supplementary intervals`: `\kpaivGateGain` is its column `difference`, which the command also writes as a macro, and `\kpaivGateGainLo` and `\kpaivGateGainHi` are its columns `low` and `high` with one decimal (11.4, $-$1.7 and 19.4 on the development outputs of the paper).

The code also writes macros that the supplement no longer prints, among them `\hFive...`, `\hNumStepNotRefit` and `\hNumCorrNotRefit` of the development generator. `\hNumStepNotRefit` and `\hNumCorrNotRefit` count 16 detectors fitted on the run and kept with the fixed reference window in each class: 15 candidates and one control, the robust z-score of the node-agnostic rows (`status` and `role` of `data/all_models_step.csv` and `data/all_models_broken_correlation.csv`); the supplement speaks of the fifteen candidates.

## Intervals by session

The intervals by session of the supplement resample the sessions inside every machine with 20,000 draws and the seed 20261126 ([How a detector is judged](../docs/analysis/judging.md)), except the false alarms of the betting against its bound (`tab:rv-betting-threshold`), which use 10,000 draws with frozen seeds (`BOOTSTRAP_DRAWS` and `BOOTSTRAP_SEED` of `reproduce/drift_betting.py`).
