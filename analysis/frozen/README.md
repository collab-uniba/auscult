# Frozen code of the held-out runs

This folder holds the original code of two pieces that only the runs on the held-out data used. It is not translated: it is the code that produced the outputs from which the held-out numbers of the paper are computed, so a reader can check what was run. It is meant to be read, not run (see below). File names, comments and messages are in Italian, as in the original.

The only changes are placeholders for private locations and names (see "Placeholders"). They touch string literals and comments only; the logic is the same as in the original, file by file. `SHA256SUMS` lists the files as stored here (`sha256sum -c SHA256SUMS` from this folder). The SHA256 of the original files are kept by the authors and given on request: published, they would let a reader confirm a guess of a private location by hashing the file with the guess in place of the placeholder.

The rest of the package is ported, with public names in English, and checked with a parity test on development data. These two pieces are not: they read only held-out data. Their outputs, written once when each piece ran, are the inputs of the held-out numbers of the paper. A control run that would recompute the held-out judgements, tables and macros from those outputs with the ported code, and compare them with the published values, was planned and not done: the held-out numbers of the paper rest on the original code as it ran.

## The two pieces

### 1. The held-out scoring lanes of the extended opening (`extended_opening/apertura_estesa/`)

What it does: scores the held-out sessions (the sealed sessions and the division test) for the eighteen shortlist entries: `corsie_estese.py` runs the launch cells adapted on the run over the datasets that contain the held-out sessions, `punteggia_addestrati.py`, `punteggia_bt.py`, `punteggia_rb.py` and `punteggia_sn.py` score them with the models trained on every development fold, and `cambi_esteso.py` writes the regime changes used by the rebased round. `comune_esteso.py` holds what they share; `voci_estese.py` reads the entry table. The judge of the extended opening is ported (`ros2_anomaly/reproduce/launch_shortlist.py`).

Paper numbers that depend on it: the Theil-Sen row of Table VI (`tab:closed`) and `\sdfDriftFiveCaught`, `\sdfDriftFiveFaults`, `\sdfDriftFiveFalseRate`, `\sdfDriftFiveCuCaught`, `\sdfDriftFiveCuFalseRate` (the betting on the Theil-Sen scores of these lanes), and the Table VI cells of the extended opening that the held-out table generator reads.

### 2. The extended-opening summary (`extended_opening/apertura_estesa/riassunto_esteso.py`)

What it does: from the per-judgement and per-run tables of the judge of the extended opening, writes the areas, counts and false alarms per entry, group and machine of the held-out sessions, which the held-out table generator (`ros2_anomaly/reports/tables/sealed.py`) and the held-out union (`ros2_anomaly/reproduce/held_out_union.py`) read. It shares `comune_esteso.py` and `voci_estese.py` with piece 1.

Paper numbers that depend on it: the Table VI cells of the extended opening, through those two readers.

## Why it is read, not run

Each piece was run once, by its own driver, with its own seal file, and every step wrote a row to a registry of the openings of the held-out data. The scripts take `--sigillo` (the seal) for the real run, `--prova` or `--prova-fold K` for a dry run on a development fold, and `--out` (a new folder). The drivers and the seal scripts are not in this folder. As stored here the code does not run, by design:

- it loads code by absolute path from folders that are not in this repository: the code of the first test opening, of the second round of the launch, of the bench of the extended test, of the threshold study and of the new Broken Correlation models; the launch code (orchestrator and campaign code) is in the launch archive;
- it reads the outputs of the launch (the downstream lists and the scored files of the launch cells), even in the dry run;
- every script checks the registry of the openings before it reads a held-out session and refuses when the opening is closed ("non si rilegge niente", nothing is read again): each opening was run once and closed, so running the code again would mean a new opening of the held-out data;
- the placeholders below are not valid paths.

## Placeholders

| placeholder | stands for |
|---|---|
| `<AUTHOR_WORKDIR>` | the working folder of the author on the analysis machine |
| `<CAMPAIGN_STORAGE>` | the storage of the campaign (raw archive, launch datasets, launch outputs, registries of the openings) |
| `<MACHINE_TIAGO>`, `<MACHINE_TIAGO_PRO>`, `<MACHINE_SIMULATION>` | the internal names of the three machines (public names: tiago, tiago_pro, simulation) |
| `<AUTHOR>` | the name of the author |

`SANITIZATION.tsv` lists every changed line: file, line number and the line as stored here. Up to version 1.0.0 it also gave the SHA256 of each original line, which let a reader confirm a guess of the line; that column is now kept by the authors with the hashes of the original files. Two checks show that the logic did not change, for every file: the abstract syntax tree with every string constant replaced by one token is identical before and after (the token is `"<S>"`; its SHA256, from `ast.dump` of Python 3.12, is in `LOGIC_DIGESTS.tsv`, and `python scripts/check_frozen_digests.py` recomputes it from the files here: 9 of 9), and every changed token is a string or a comment that equals the original after the substitutions of the table above. 8 of the 9 files have at least one placeholder, 33 lines in all.
