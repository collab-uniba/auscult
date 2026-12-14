"""The text of the tables of development and of the closed boots: floats, captions and keys around the tables.

The captions of the shortlists end with the sentences of the five best entries (five_best.SENTENCE and SHORT_SENTENCE); the keys are
macros the text defines and uses (keystep, keycorr, keydrift, keythr, keyref, keyall) and captionall builds the captions of the
tables of all the detectors.
"""

from pathlib import Path

from ros2_anomaly.reports import five_best

TEXT = r"""\newcommand{\keyref}{Ref. & reference of the run\keysep mov.: moving, the detector is fitted again every 12 windows on the 24 windows that end 12 windows before\keysep first: the first reference protocol, the first 60\% of the clean prologue \\}
\newcommand{\keythr}{Thr. & how the threshold is applied\keysep gated: a scale for each node and a gate that holds the alarm while ten or more nodes jump together (the gate alone for a name-free detector); a hold that does not fall within six windows of a regime change declared by the rule on the callback counts counts as false episodes; used for a detector only where it loses no fault that the fixed thresholds catch with the right node at one false episode per hour\keysep fixed: thresholds for each machine on the score of the detector, set on the clean windows of the training boots at the four false-alarm rates \\}
\newcommand{\keyall}{%
\begin{tabkey}{\textwidth}
Fit & what the detector is fitted on\keysep run: the reference of the run judged and nothing else, so it applies to another machine as it is\keysep boots: the clean windows of the training boots\keysep labels: the fault labels of the training boots \\
Training & Each machine: one model per machine\keysep TIAGo + Pro: one model on the two robots together, judged on them alone\keysep All three: one model on the three machines together\keysep $=$: fitted on the run, the training does not apply \\
Marks & rank in bold: in the shortlist\keysep training in bold: the setting that ranks the detector\keysep $^{\circ}$: name-free lane\keysep $0^{\ast}$: below the zero of the scale\keysep $^{\dagger}$: 100 in each fold\keysep --: not judged\keysep the comparison rows of the class close the table \\
\end{tabkey}}
\newcommand{\keystep}{%
\begin{tabkey}{\textwidth}
Fit & what the detector is fitted on\keysep run: the reference of the run judged and nothing else, so it applies to another machine as it is\keysep boots: the clean windows of the training boots\keysep labels: the fault labels of the training boots \\
Training & Each machine: one model per machine\keysep TIAGo + Pro: one model on the two robots together, judged on them alone\keysep All three: one model on the three machines together\keysep $=$: fitted on the run, the training does not apply \\
\keyref
\keythr
Fixed & the area of the same detector, setting and alarm rule with the moving reference and fixed thresholds\keysep $=$: the row has fixed thresholds already\keysep --: not run with the moving reference \\
Marks & rank in bold: in the shortlist\keysep training in bold: the setting that ranks the detector\keysep $^{\circ}$: name-free lane\keysep $^{\ddagger}$: fitted on the run but not run with the moving reference, with the numbers of the first protocol (\hNumStepNotRefit{} detectors: six of the name-free lane, whose representation is fitted on the reference too; five scan statistics that take a parameter pooled over the training folds; five peer ranks whose score depends on the length of the recording)\keysep $^{\S}$: one of the four repetitions of the first protocol\keysep AUF1@$k$ with the moving reference ranks the score of the detector, before the gate for the gated thresholds\keysep $0^{\ast}$: below the zero of the scale\keysep $^{\dagger}$: 100 in each fold\keysep the comparison rows of the class close the table \\
\end{tabkey}}
\newcommand{\keycorr}{%
\begin{tabkey}{\textwidth}
Fit & what the detector is fitted on\keysep run: the reference of the run judged and nothing else, so it applies to another machine as it is\keysep boots: the clean windows of the training boots\keysep labels: the fault labels of the training boots \\
Training & Each machine: one model per machine\keysep TIAGo + Pro: one model on the two robots together, judged on them alone\keysep All three: one model on the three machines together\keysep $=$: fitted on the run, the training does not apply\keysep --: the detector is trained for each machine only \\
\keyref
Thr. & fixed: thresholds for each machine on the score of the detector, set on the clean windows of the training boots at the four false-alarm rates \\
Fixed & the area with the moving reference and fixed thresholds\keysep $=$: the row has them already\keysep --: not run with the moving reference \\
Marks & rank in bold: in the shortlist\keysep training in bold: the setting that ranks the detector\keysep $^{\circ}$: name-free lane\keysep $^{\ddagger}$: fitted on the run but not run with the moving reference, with the numbers of the first protocol (\hNumCorrNotRefit{} detectors, the same as for the step)\keysep $^{\S}$: one of the four repetitions of the first protocol\keysep $0^{\ast}$: below the zero of the scale\keysep $^{\dagger}$: 100 in each fold\keysep the comparison rows of the class close the table \\
\end{tabkey}}
\newcommand{\keydrift}{%
\begin{tabkey}{\textwidth}
Fit & what the detector is fitted on\keysep run: the reference of the run judged and nothing else, so it applies to another machine as it is\keysep boots: the clean windows of the training boots\keysep labels: the fault labels of the training boots \\
Training & Each machine: one model per machine\keysep TIAGo + Pro: one model on the two robots together, judged on them alone\keysep All three: one model on the three machines together\keysep $=$: fitted on the run, the training does not apply \\
Thr. & betting: a capital that bets on the p-value of each window score against the clean windows of the training boots of the machine (six bets, cells of 18 windows, floor at one, reset after each alarm) and raises the alarm when it reaches $360/(rL)$, $r$ the false-alarm rate and $L$ the length of the cell, with no calibration and no persistence rule\keysep fixed: thresholds for each machine on the score, set on the clean windows of the training boots at the four false-alarm rates \\
Fixed & the area of the same detector and setting with fixed thresholds\keysep $=$: the row has fixed thresholds already \\
Marks & rank in bold: in the shortlist\keysep training in bold: the setting that ranks the detector\keysep $^{\circ}$: name-free lane\keysep n.a.: not computed for the betting, whose statistic goes back to one at each alarm with a state for each threshold, so there is no single score to rank\keysep $0^{\ast}$: below the zero of the scale\keysep $^{\dagger}$: 100 in each fold\keysep --: not judged\keysep the comparison rows of the class close the table \\
\end{tabkey}}
\newcommand{\captionall}[2]{Every candidate detector on the development boots, #1, ordered by its area#2. Area: harmonic mean, $\times 100$, of the areas on the machines judged, all folds pooled, for the best setting of the detector. Area by training: on the TIAGo, the TIAGo Pro and the simulation, for the best setting under each of the three trainings. Mean $\pm$ s.d. over the folds: the best setting, mean and standard deviation over the folds (five; four for the broken correlation) of the area and of AUF1@$k$, which is computed for each machine and averaged over the machines judged; AUP@$k$ and AUR@$k$ of every detector are in the replication package.}

\begin{table*}[p]
\caption{\captionall{\clstep~step}{}. The detectors fitted on the run are judged with the moving reference, with the gated or the fixed thresholds (Ref., Thr.); the others keep the first reference protocol and the fixed thresholds.}
\label{tab:all-step}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\input{tables/tab_all_Step_1}
\keystep
\end{table*}
\begin{table*}[p]
\caption{\captionall{\clstep~step}{ (continued)}}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\input{tables/tab_all_Step_2}
\end{table*}
\begin{table*}[p]
\caption{\captionall{\clstep~step}{ (continued)}}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\input{tables/tab_all_Step_3}
\end{table*}

\begin{table*}[p]
\caption{\captionall{\clcorr~broken correlation}{}. Every row has fixed thresholds. The detectors fitted on the run and the two detectors new to the class (topic-graph relations, learned column pairs) are judged with the moving reference, the others keep the first reference protocol (Ref.).}
\label{tab:all-corr}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\input{tables/tab_all_Broken_Correlation_1}
\keycorr
\end{table*}
\begin{table*}[p]
\caption{\captionall{\clcorr~broken correlation}{ (continued)}}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\input{tables/tab_all_Broken_Correlation_2}
\end{table*}
\begin{table*}[p]
\caption{\captionall{\clcorr~broken correlation}{ (continued)}}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\input{tables/tab_all_Broken_Correlation_3}
\end{table*}

\begin{table*}[p]
\caption{\captionall{\cldrift~slow drift}{}. Every row: first reference protocol; the time to exhaustion with the betting, every other row with the fixed thresholds (Thr.).}
\label{tab:all-drift}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\input{tables/tab_all_Slow_Drift_1}
\keydrift
\end{table*}
\begin{table*}[p]
\caption{\captionall{\cldrift~slow drift}{ (continued)}}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\input{tables/tab_all_Slow_Drift_2}
\end{table*}
\begin{table*}[p]
\caption{\captionall{\cldrift~slow drift}{ (continued)}}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\input{tables/tab_all_Slow_Drift_3}
\end{table*}

\begin{table*}[p]
\caption{The shortlists on the development boots, with the comparison rows of each class. <<SENTENCE>> Area: harmonic mean, $\times 100$, of the areas on the machines judged, all folds pooled; it orders the detectors. Area by training: on the TIAGo, the TIAGo Pro and the simulation, for the best setting under each of the three trainings; in bold the training of the setting that goes to the sealed boots. Mean $\pm$ s.d. over the folds: that setting, mean and standard deviation over the folds (four for the broken correlation, where one fold holds no fault of the class); the ranking measures are computed for each machine and averaged over the machines judged. Nested: the area of the detector when its setting, and for the step the choice between gated and fixed thresholds, is chosen without the fold judged, all folds pooled; for the broken-correlation entries the inner folds see nothing of the fold judged, in thresholds or in models (for the two new detectors, the choice among their variants). Reference of the run: moving for the step and broken-correlation rows fitted on the run and for the two new detectors, the first reference protocol for every other row. The same detectors on the closed boots are in Table~\ref{tab:results-sealed}.}
\label{tab:results}
\centering
\scriptsize
\setlength{\tabcolsep}{2pt}
\input{tables/tab_shortlist_dev}
\begin{tabkey}{\textwidth}
Fit & run, boots, labels, and the three trainings, as in Table~\ref{tab:all-step} \\
Alarm & the persistence rule\keysep $k$ of $n$: the alarm is raised when $k$ of the last $n$ windows exceed the threshold\keysep cum.\ sum: cumulative sum of the excess over the threshold\keysep gated: with the gated thresholds of Table~\ref{tab:all-step}, otherwise fixed thresholds for each machine set on the clean windows of the training boots at the four false-alarm rates\keysep betting: the betting of Table~\ref{tab:all-drift}, with no persistence rule \\
Nested & mean of the five named entries: step \hFiveStepRep{} reported, \hFiveStepFixed{} with the five fixed, \hFiveStepNest{} chosen again place by place; broken correlation \hFiveCorrRep, \hFiveCorrFixed, \hFiveCorrNest; slow drift \hFiveDriftRep, \hFiveDriftFixed, \hFiveDriftNest \\
Marks & $^{\circ}$: name-free lane\keysep $0^{\ast}$: below the zero of the scale, the detector names the right node for too few faults\keysep $^{\dagger}$: 100 in each fold\keysep $^{\|}$: nested as for the other classes\keysep n.a.: not computed for the betting (Table~\ref{tab:all-drift})\keysep --: machine or training not judged \\
\end{tabkey}
\end{table*}

\begin{table*}[p]
\caption{The shortlists on the closed boots, with the columns of Table~\ref{tab:results}. <<SHORT_SENTENCE>> Area: harmonic mean, $\times 100$, of the areas on the machines of the group. By machine: on the TIAGo, the TIAGo Pro and the simulation. Caught: faults caught with the right node, over the faults of the class, at the threshold set for one false episode per hour, summed over the machines, with the exact 95\% interval of that share, in percent; False: false episodes at that threshold. Ranking measures: on the closed runs of each machine, averaged over the machines that hold faults of the class. Dev. area: the area on the development boots of the same setting and threshold. For the step and for the time to exhaustion the first two rows give the threshold of the shortlist and the next two the other threshold on the same runs.}
\label{tab:results-sealed}
\centering
\scriptsize
\setlength{\tabcolsep}{2pt}
\input{tables/tab_shortlist_sealed}
\begin{tabkey}{\textwidth}
Boots & sealed: \cHoursStepSTiago, \cHoursStepSPro{} and \cHoursStepSSim{} clean hours on the TIAGo, the TIAGo Pro and the simulation for the step and \cHoursCorrSTiago, \cHoursCorrSPro{} and \cHoursCorrSSim{} for the broken correlation with the moving reference, \cHoursFirstSTiago, \cHoursFirstSPro{} and \cHoursFirstSSim{} with the first protocol\keysep division: the boots of the TIAGo and of the simulation set apart when the recordings were first divided, \cHoursStepDTiago{} and \cHoursStepDSim{} clean hours for the step, \cHoursCorrDTiago{} and \cHoursCorrDSim{} for the broken correlation, \cHoursFirstDTiago{} and \cHoursFirstDSim{} with the first protocol; the TIAGo Pro has none \\
Ref. & moving for every step row and for the broken-correlation rows above the trees, the first reference protocol for the trees and the slow drift, as in Table~\ref{tab:results}\keysep launch judge, first reference protocol: the trees, judged by the judge of the launch \\
Alarm & the persistence rule, as in Table~\ref{tab:results}; where an entry is judged with two thresholds, the threshold is written under the rule\keysep gated or fixed for the step; for the time to exhaustion the betting, then the fixed thresholds \\
Marks & area in bold: the threshold of the shortlist\keysep --: a machine of the group holds no fault of the class, so it has no area and no ranking measure, and the group no harmonic mean; the sealed boots of the simulation hold no broken correlation, and the division test holds no saturation\keysep n.a.: not computed for the betting (Table~\ref{tab:all-drift}); with the moving reference the ranking uses the score of the detector, before the gate for the gated thresholds\keysep $0^{\ast}$: below the zero of the scale\keysep fractions: mean over the repetitions of a detector trained with several seeds, or over the four starting seeds of the betting, on which the interval is then taken\keysep $^{\circ}$: name-free lane \\
\end{tabkey}
\end{table*}

\begin{table*}[p]
\caption{The step shortlist on the closed boots, machine by machine, with the columns of Table~\ref{tab:results-sealed} and the moving reference; for each entry the threshold of the shortlist first, then the other threshold, written under the alarm rule. Hours: clean hours judged. Per h: exact 95\% Poisson interval of the false episodes per clean hour. Dev. area: the area on the development boots of the same machine and threshold.}
\label{tab:sealed-step}
\centering
\scriptsize
\setlength{\tabcolsep}{1.8pt}
\input{tables/tab_sealed_by_machine_step}
\end{table*}
\begin{table*}[p]
\caption{The broken-correlation shortlist on the closed boots, machine by machine, with the columns of Table~\ref{tab:results-sealed}.}
\label{tab:sealed-corr}
\centering
\scriptsize
\setlength{\tabcolsep}{1.8pt}
\input{tables/tab_sealed_by_machine_corr}
\end{table*}
\begin{table*}[p]
\caption{The slow-drift shortlist on the closed boots, machine by machine, with the columns of Table~\ref{tab:results-sealed}; for the time to exhaustion the betting first, then the fixed thresholds. The division test holds no saturation: its rows give false episodes only.}
\label{tab:sealed-drift}
\centering
\scriptsize
\setlength{\tabcolsep}{1.8pt}
\input{tables/tab_sealed_by_machine_drift}
\end{table*}

\begin{table*}[t]
\caption{Lead time of the slow-drift shortlist, at the threshold set for one false episode per hour, on the TIAGo / TIAGo Pro / simulation. Warned: saturations whose first alarm after the start of the rise comes at least ten minutes before the near-saturation written by the injector (a mean over the seeds where there are several); Saturations: the saturations of the boots; Median lead: in minutes, over the saturations caught. Sealed: the sealed boots, where the lead time was computed only for the time to exhaustion (n.a.: not computed).}
\label{tab:sealed-lead}
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\input{tables/tab_sealed_lead_drift}
\end{table*}
"""


def write(out_dir) -> Path:
    """Write text/content_tables.tex under the output folder of the reports."""
    path = Path(out_dir) / "text/content_tables.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEXT.replace("<<SENTENCE>>", five_best.SENTENCE).replace("<<SHORT_SENTENCE>>", five_best.SHORT_SENTENCE))
    return path
