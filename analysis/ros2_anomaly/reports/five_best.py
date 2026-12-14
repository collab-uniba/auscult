"""The five entries of each class in the main tables, the sixth in the supplementary material.

Every shortlist has six entries per class. The main tables of the paper show, for each class, the five entries with the
highest development area (the harmonic mean over the machines); the table with all six goes to the supplementary
material with the same name and the same header. Nothing changes in the numbers: the main table is the full table
without the rows of the sixth entry, and for the Slow Drift the entries are reordered and renumbered by area.

The generators write the full table under `supplementary/` and the main table with `main_table`; the macros of the
Slow Drift carry the place of the main tables (`drift_macro_name`), and the captions of the main tables end with one
of the two sentences below.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

CLASS_MARK = {"step": "step", "broken_correlation": "corr", "slow_drift": "drift"}
# the shortlists judged outside the development sessions (the held-out sessions):
# the lists the frozen runs judged, one row per entry with its class code, place, model, config, rule and threshold, as
# the development generator (reports/tables/development.py) writes them with the culprit among the first five nodes
OUTSIDE_DEVELOPMENT_SHORTLIST = Path(__file__).resolve().parents[2] / "configs" / "alarms" / "shortlist_outside_development.csv"
# the class names of the shortlist written by the development generator (data/shortlist.csv) and their codes
CLASS_CODE = {"Step": "step", "Broken Correlation": "broken_correlation", "Slow Drift": "slow_drift"}


def read_shortlist(path: Path | None = None) -> pd.DataFrame:
    """A shortlist file (class, place, model, config, rule, threshold, ...), the place as text and the class as its code
    whichever form the file writes (the codes, or the class names of data/shortlist.csv of the development generator).
    Without a path, the shortlists judged outside the development sessions (OUTSIDE_DEVELOPMENT_SHORTLIST)."""
    L = pd.read_csv(path or OUTSIDE_DEVELOPMENT_SHORTLIST, dtype={"place": str})
    unknown = sorted(set(L["class"].astype(str)) - set(CLASS_MARK) - set(CLASS_CODE))
    if unknown:
        raise ValueError(f"{path}: unknown classes {unknown}")
    L["class"] = L["class"].astype(str).map(lambda c: CLASS_CODE.get(c, c))
    return L
PLACES = ("1", "2", "3", "4", "5", "N")
ENTRY = re.compile(r"(?:\\phantom\{)?\\cl(step|corr|drift)\}?~(1|2|3|4|5|N)\b")
# the placement the paper reports; the generators stop when the shortlist gives another one
PAPER_PLACEMENT = {"step": {"1": "1", "2": "2", "3": "3", "4": "4", "5": "5", "N": None},
                   "corr": {"1": "1", "2": "2", "3": "3", "4": "4", "5": "5", "N": None},
                   "drift": {"1": "1", "2": "2", "3": "4", "4": "5", "5": None, "N": "3"}}
# the place in the names of the Slow Drift macros: list place -> place in the main tables (the sixth is Six)
DRIFT_MACRO_PLACE = {"N": "Three", "Three": "Four", "Four": "Five", "Five": "Six"}
_DRIFT_IN_NAME = re.compile(r"(?<=Drift)(N|Three|Four|Five)(?=[A-Z]|$)")
_DRIFT_IN_TEXT = re.compile(r"(\\|')([a-zA-Z]*Drift)(N|Three|Four|Five)([A-Za-z]*)(?![A-Za-z])")
SENTENCE = ("The five entries of each class with the highest development area among the six of the shortlist (the five best "
            "detectors that read node names and the best one that does not); the sixth is in the supplementary material.")
SHORT_SENTENCE = "The five entries of each class of Table~\\ref{tab:results}; the sixth is in the supplementary material."
# the tables with six entries in the supplementary material, in the order of the paper; the table of the three classes
# together is left out of the supplementary text (the three tables by class are enough)
SUPPLEMENTARY_TABLES = ("tables/tab_shortlist_dev", "tables/tab_shortlist_sealed", "tables/tab_sealed_by_machine",
                        "tables/tab_sealed_by_machine_step", "tables/tab_sealed_by_machine_corr",
                        "tables/tab_sealed_by_machine_drift", "tables/tab_sealed_lead_drift")
NOT_IN_SUPPLEMENTARY_TEXT = ("tables/tab_sealed_by_machine",)


def placement(shortlist: pd.DataFrame) -> dict:
    """(class mark, place in the shortlist) -> place in the main tables, or None for the sixth entry."""
    out = {}
    for cls, mark in CLASS_MARK.items():
        q = shortlist[shortlist["class"] == cls].sort_values("area_harmonic", ascending=False, kind="stable")
        assert len(q) == 6, cls
        for k, p in enumerate(q.place):
            out[(mark, str(p))] = str(k + 1) if k < 5 else None
    for mark, expected in PAPER_PLACEMENT.items():
        assert {p: out[(mark, p)] for p in PLACES} == expected, (mark, {p: out[(mark, p)] for p in PLACES})
    return out


def _entry(row: str):
    """(class mark, place) when the row opens the block of an entry (in its first two cells), else None."""
    for cell in row.split(" & ")[:2]:
        m = ENTRY.search(cell)
        if m:
            return m.group(1), m.group(2)
    return None


def is_data_row(row: str) -> bool:
    return " & " in row and row.rstrip().endswith("\\\\")


def _continues(row: str) -> bool:
    """A row that continues the block of the entry above: a data row with an empty first cell and no entry, or the
    small space between the two thresholds of one entry."""
    if row.startswith(r"\addlinespace[0.5pt]"):
        return True
    if not is_data_row(row) or _entry(row) or r"\multicolumn" in row and r"\emph" in row:
        return False
    return row.split(" & ")[0].strip() == ""


def blocks(rows: list[str]) -> list[tuple]:
    """('entry', class mark, place, rows) or ('other', row), in order."""
    out, i = [], 0
    while i < len(rows):
        e = _entry(rows[i]) if is_data_row(rows[i]) else None
        if e:
            j = i + 1
            while j < len(rows) and _continues(rows[j]):
                j += 1
            while j - 1 > i and rows[j - 1].startswith(r"\addlinespace[0.5pt]"):   # a trailing small space is not the entry's
                j -= 1
            out.append(("entry", e[0], e[1], rows[i:j]))
            i = j
        else:
            out.append(("other", rows[i]))
            i += 1
    return out


def _renumber(row: str, mark: str, old: str, new: str) -> str:
    return ENTRY.sub(lambda m: m.group(0)[:-len(old)] + new if (m.group(1) == mark and m.group(2) == old) else m.group(0),
                     row, count=1)


def _main_text(six: str, where: dict) -> str:
    kept = []
    for x in blocks(six.splitlines()):
        if x[0] == "entry" and where[(x[1], x[2])] is None:      # the sixth entry goes, with the space before it
            if kept and kept[-1][0] == "other" and kept[-1][1].startswith(r"\addlinespace"):
                kept.pop()
            continue
        kept.append(x)
    idx = [k for k, x in enumerate(kept) if x[0] == "entry" and x[1] == "drift"]
    if idx:                                                       # the Slow Drift: new order, new places, same separators
        a, b = idx[0], idx[-1]
        separators = [x for x in kept[a:b + 1] if x[0] == "other"]
        assert all(x[1] == separators[0][1] for x in separators), separators
        entries = sorted([x for x in kept[a:b + 1] if x[0] == "entry"], key=lambda x: int(where[("drift", x[2])]))
        assert len(entries) == len(idx)
        new = []
        for k, v in enumerate(entries):
            if k and separators:
                new.append(separators[0])
            place = where[("drift", v[2])]
            if place == "1" or v[2] == "1":
                assert place == v[2] == "1"
            new.append(("entry", "drift", place, [_renumber(v[3][0], "drift", v[2], place)] + v[3][1:]))
        kept = kept[:a] + new + kept[b + 1:]
    out = []
    for x in kept:
        out += x[3] if x[0] == "entry" else [x[1]]
    return "\n".join(out) + ("\n" if six.endswith("\n") else "")


def entries_by_class(text: str) -> dict:
    found = {}
    for x in blocks(text.splitlines()):
        if x[0] == "entry":
            found.setdefault(x[1], []).append(x[2])
    return found


def main_table(six: str, where: dict) -> str | None:
    """The main table (five entries per class) from the full one; None when only the sixth entry was in it."""
    five = _main_text(six, where)
    c5, c6 = entries_by_class(five), entries_by_class(six)
    if not c5:
        return None
    for mark, places in c6.items():
        assert sorted(c5.get(mark, [])) == sorted(where[(mark, p)] for p in places if where[(mark, p)] is not None), (mark, c5.get(mark), places)
    dropped = [r for x in blocks(six.splitlines()) if x[0] == "entry" and where[(x[1], x[2])] is None for r in x[3] if is_data_row(r)]
    assert sum(map(is_data_row, five.splitlines())) == sum(map(is_data_row, six.splitlines())) - len(dropped)
    return five


def drift_macro_name(name: str) -> str:
    """The name of a macro with the place of the main tables (only the Slow Drift places change)."""
    return _DRIFT_IN_NAME.sub(lambda m: DRIFT_MACRO_PLACE[m.group(1)], name)


def drift_macros_in_text(text: str) -> str:
    """The Slow Drift macros used in a text (\\name, or 'name' in a quoted list), with the place of the main tables."""
    return _DRIFT_IN_TEXT.sub(lambda m: m.group(1) + m.group(2) + DRIFT_MACRO_PLACE[m.group(3)] + m.group(4)
                              if m.group(4)[:1] in ("",) or m.group(4)[:1].isupper() else m.group(0), text)


def supplementary_text(written: set[str]) -> str:
    """The supplementary material: a float for each full table that has a main table, in the order of the paper."""
    out = []
    for t in SUPPLEMENTARY_TABLES:
        if t in NOT_IN_SUPPLEMENTARY_TEXT or t not in written:
            continue
        name = t.rsplit("/", 1)[1]
        out += [r"\begin{table*}[p]",
                r"\caption{Supplementary: " + name.replace("_", r"\_") + r", with the six entries of the shortlist of each class (the five of the main table and the sixth).}",
                r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}", r"\input{supplementary/" + t + "}", r"\end{table*}"]
    return "\n".join(out) + "\n"
