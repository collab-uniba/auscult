"""The extracts of the outer scheme from the judgement tables of the launch.

The meter of the launch writes, for every scheme of the nested evaluation, one row per judged run and operating point
(the per-run table) and one row per judgement (the per-judgement table). The evaluation on the development boots reads
only the outer scheme, so this first stage keeps the rows of the outer scheme and the columns that the later stages
read, and writes them as a pickle where the repeated text columns are categories.

The tables are large. The lines are first filtered as bytes, keeping the header and every line that holds the name of
the outer scheme between two commas: a superset of the rows of the scheme, which the exact filter on the schema column
then cuts. The kept lines are parsed in chunks of CHUNK_ROWS rows, and pandas infers the types of every chunk on its own
rows, so the same lines in the same order give the same types.

The role of the null models is the word null, which pandas reads as a missing value by default: every table of the
evaluation is read with NA_VALUES, the default missing values of pandas without that word.
"""
from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import pandas as pd

OUTER = "outer"
CHUNK_ROWS = 500_000
RUN_COLUMNS = ("configuration", "repetition", "model", "dataset", "role", "leak", "machine", "schema", "outer_fold", "rule",
               "point", "run", "run_role", "boot", "fault_class", "run_type", "catch", "delay_s", "chance", "warned_5min",
               "warned_10min", "chance_warned_10min", "warned_15min", "vus_pr", "arm", "right_process_k1",
               "right_process_k5", "chance_right_process_k5", "saturation_right", "attribution", "t_near_death",
               "chance_warned_5min", "chance_warned_15min")
JUDGEMENT_COLUMNS = ("configuration", "repetition", "model", "dataset", "role", "machine", "schema", "outer_fold", "rule",
                     "point", "error", "n_runs", "n_long_cleans", "long_clean_episodes", "long_clean_hours", "false_episodes",
                     "hours", "shams", "stretches", "tail_episodes", "tail_hours", "clean_rows", "clean_rows_in_alarm")
CATEGORY_COLUMNS = ("configuration", "model", "dataset", "role", "machine", "schema", "rule", "point", "run", "run_role",
                    "boot", "fault_class", "run_type", "arm", "attribution")
KINDS = {"per_run": RUN_COLUMNS, "per_judgement": JUDGEMENT_COLUMNS}
NA_VALUES = ("", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA",
             "NULL", "NaN", "None", "n/a", "nan")


def read_csv(source, **kwargs) -> pd.DataFrame:
    """pandas.read_csv with NA_VALUES as the only missing values, so that the role null stays a word."""
    return pd.read_csv(source, na_values=list(NA_VALUES), keep_default_na=False, **kwargs)


class _KeptLines(io.RawIOBase):
    """A binary stream of the header of a table and of its lines that contain `needle`."""

    def __init__(self, path, needle: bytes):
        self._fh = open(path, "rb")
        self._needle = needle
        self._first = True
        self._rest = bytearray()

    def readable(self):
        return True

    def _next_line(self) -> bytes:
        for line in self._fh:
            if self._first:
                self._first = False
                return line
            if self._needle in line:
                return line
        return b""

    def readinto(self, buffer):
        while len(self._rest) < len(buffer):
            line = self._next_line()
            if not line:
                break
            self._rest += line
        n = min(len(buffer), len(self._rest))
        buffer[:n] = self._rest[:n]
        del self._rest[:n]
        return n

    def close(self):
        self._fh.close()
        super().close()


def outer_lines(path, scheme: str = OUTER) -> io.BufferedReader:
    """The header of a judgement table and the lines that hold `scheme` between two commas, as a binary stream."""
    return io.BufferedReader(_KeptLines(path, f",{scheme},".encode()))


def extract(stream, kind: str, fault_class: str | None = None, scheme: str = OUTER,
            chunk_rows: int = CHUNK_ROWS, columns=None) -> tuple[pd.DataFrame, int]:
    """The rows of the scheme from a table stream, with the columns of its kind (or the columns given, for a table
    that has only some of them); with fault_class, only the rows whose class contains it (a regular expression, as
    pandas.Series.str.contains). The columns keep the order of the table. Returns the extract and the number of rows
    read from the stream."""
    columns = list(KINDS[kind] if columns is None else columns)
    parts, n = [], 0
    for chunk in read_csv(stream, usecols=columns, chunksize=chunk_rows, low_memory=False):
        n += len(chunk)
        chunk = chunk[chunk["schema"] == scheme]
        if fault_class is not None:
            chunk = chunk[chunk["fault_class"].astype(str).str.contains(fault_class)]
        parts.append(chunk)
    out = pd.concat(parts, ignore_index=True)
    for c in CATEGORY_COLUMNS:
        if c in out.columns:
            out[c] = out[c].astype("category")
    return out, n


def write(table: pd.DataFrame, path) -> None:
    """The extract as a pickle, gzip-compressed when the name ends in .gz."""
    path = str(path)
    table.to_pickle(path, compression="gzip" if path.endswith(".gz") else None)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="extract the rows of the outer scheme from a judgement table of the launch")
    ap.add_argument("kind", choices=sorted(KINDS))
    ap.add_argument("table", help="the per-run or per-judgement table of the launch (CSV)")
    ap.add_argument("out", help="the pickle to write (.pkl, or .pkl.gz to compress it)")
    ap.add_argument("--fault-class", default=None, help="keep only the rows of this class")
    ap.add_argument("--columns", default=None, help="the columns to keep, comma separated (default: every column of the kind)")
    a = ap.parse_args(argv)
    t0 = time.time()
    with outer_lines(a.table) as stream:
        table, n = extract(stream, a.kind, a.fault_class, columns=a.columns.split(",") if a.columns else None)
    write(table, a.out)
    print(f"{a.kind}: {n} lines kept by the filter, {len(table)} rows of the outer scheme, {time.time() - t0:.0f} s -> {a.out}",
          flush=True)


if __name__ == "__main__":
    main()
