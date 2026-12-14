"""Tables, macros and figures of the paper, written from the outputs of the reproduction stages.

Every generator reads files written by an earlier stage (`python -m ros2_anomaly.reproduce`), checks what it reads
against the fingerprints of the run that wrote it, recomputes the numbers it can recompute from what it reads and stops
when one does not match, and writes LaTeX tables, LaTeX macros (one `\\newcommand` per number used in the text), a
table of the source of every macro and the data behind each table as CSV. Detectors are named in the outputs with the
name of the published method they build on and a configuration column, never with the identifiers of the code.
"""
