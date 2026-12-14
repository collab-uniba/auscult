"""The order of the names of the launch code, for the ties it broke by name.

The launch code sorted models, configurations, persistence rules, boots, folds and runs by their names, and some results
depend on that order where two values tie: of two equal areas the first one wins, the rows of a table follow it, and so
do the draws of a resampling. The public names sort in another order, so `configs/schema/order_<list>.tsv` keeps the
order of the launch: the public names of each list, ranked as the launch code ranked the names it wrote for them. The
tables hold public names only.

They are generated from the private name table (`AUSCULT_LEGACY_NAMES`), whose rows of kind `order_<list>` pair every
name the launch wrote with its public name: the public names sorted by those legacy names are the table
(`from_private_table`), and the tests regenerate the tables that way and compare them when the private table is there.

The selection of the launch also sorted keys `configuration|rule` as whole strings. The bar comes after every character
of a name, so there a configuration whose name is the start of another one comes after it, while the order of the
configurations puts it first. `order_configurations_joined.tsv` keeps that order: the same configurations, from the
same private rows, ranked by the legacy name followed by the bar. The order of the keys `configuration|rule` is then the
rank of the configuration in that table, then the rank of the rule.

Some draws of the launch were seeded with the name of the run: `[20261126, seed, 0, crc32(run key)]`, for example, in
the random controls of the Step and of the Broken Correlation. With the public run keys the draws would change, so
`configs/schema/run_seeds.tsv` gives for every public run key the crc32 of the key the launch wrote, as an integer
(`frozen_seed`); it is generated from the same private rows (`seeds_from_private_table`).
"""

from __future__ import annotations

import zlib
from functools import lru_cache
from pathlib import Path

from ros2_anomaly.config import CONFIGS_DIR
from ros2_anomaly.data import names

LISTS = ("models", "configurations", "rules", "boots", "folds", "runs", "configurations_joined")
# a list ranked from the private rows of another one, with a suffix after the legacy name
SAME_ROWS = {"configurations_joined": ("configurations", "|")}
SCHEMA_DIR = CONFIGS_DIR / "schema"
HEADER = "rank\tname"
SEEDS_FILE = SCHEMA_DIR / "run_seeds.tsv"
SEEDS_HEADER = "run\tseed"


class UnknownOrderName(KeyError):
    """A name that the order table of its list does not hold."""


def table_file(list_name: str) -> Path:
    if list_name not in LISTS:
        raise ValueError(f"no order table for {list_name!r}: the lists are {LISTS}")
    return SCHEMA_DIR / f"order_{list_name}.tsv"


def private_kind(list_name: str) -> str:
    """The kind of the rows of the private table that give the legacy names of a list."""
    table_file(list_name)
    return f"order_{SAME_ROWS.get(list_name, (list_name, ''))[0]}"


@lru_cache(maxsize=None)
def ranks(list_name: str) -> dict:
    """{public name: rank} of one list, rank 0 first; a name listed twice, or ranks with a gap, stop."""
    out: dict = {}
    for line in table_file(list_name).read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or line == HEADER:
            continue
        rank, name = line.split("\t")
        if name in out:
            raise ValueError(f"{table_file(list_name).name}: {name!r} listed twice")
        out[name] = int(rank)
    if sorted(out.values()) != list(range(len(out))):
        raise ValueError(f"{table_file(list_name).name}: the ranks are not 0 .. {len(out) - 1}")
    return out


def sort_key(list_name: str):
    """A key for sorted(): the rank of a public name in the order of the launch. A name the table does not hold
    raises UnknownOrderName, so that a tie is never broken by an order that was not the launch's."""
    r = ranks(list_name)

    def key(name: str) -> int:
        try:
            return r[name]
        except KeyError:
            raise UnknownOrderName(f"{name!r} is not in {table_file(list_name).name}") from None
    return key


def frozen_sorted(list_name: str, values) -> list:
    """The values sorted in the order of the launch."""
    return sorted(values, key=sort_key(list_name))


def from_private_table(list_name: str) -> list:
    """The public names of a list sorted by the names the launch wrote for them, from the rows of kind order_<list>
    of the private table (for configurations_joined the rows of the configurations, each legacy name followed by the
    bar). A legacy or a public name given twice stops."""
    kind = private_kind(list_name)
    suffix = SAME_ROWS.get(list_name, (list_name, ""))[1]
    pairs: dict = {}
    seen: set = set()
    for r in names.legacy_rows():
        if r["kind"] != kind:
            continue
        old, new = r["legacy_name"], r["public_name"]
        if old in pairs or new in seen:
            raise ValueError(f"private name table: {kind} {old!r} or {new!r} given twice")
        pairs[old] = new
        seen.add(new)
    return [pairs[old] for old in sorted(pairs, key=lambda old: old + suffix)]


def write(list_name: str, ordered, path: Path | None = None) -> Path:
    """Writes the order table of a list (the public names, rank 0 first)."""
    path = path or table_file(list_name)
    head = (f"# The {list_name} in the order of the launch code, rank 0 first: public names only, generated from the\n"
            "# private name table (ros2_anomaly.data.name_order.from_private_table).\n")
    if list_name == "configurations_joined":
        head = ("# The configurations as the launch code ranked them at the head of a key configuration|rule, rank 0 first: a\n"
                "# configuration whose name is the start of another one comes after it. Public names only, generated from the\n"
                "# private name table (ros2_anomaly.data.name_order.from_private_table).\n")
    path.write_text(head + HEADER + "\n" + "".join(f"{i}\t{n}\n" for i, n in enumerate(ordered)), encoding="utf-8")
    ranks.cache_clear()
    return path


# ---------------------------------------------------------------- the seeds of the draws keyed on the run
@lru_cache(maxsize=None)
def run_seeds() -> dict:
    """{public run key: crc32 of the run key the launch wrote}; a run listed twice stops."""
    out: dict = {}
    for line in SEEDS_FILE.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or line == SEEDS_HEADER:
            continue
        run, seed = line.split("\t")
        if run in out:
            raise ValueError(f"{SEEDS_FILE.name}: {run!r} listed twice")
        out[run] = int(seed)
    return out


def frozen_seed(run: str) -> int:
    """The crc32 of the run key the launch wrote for a public run key, for the draws the launch seeded with it."""
    try:
        return run_seeds()[run]
    except KeyError:
        raise UnknownOrderName(f"{run!r} is not in {SEEDS_FILE.name}") from None


def seeds_from_private_table() -> dict:
    """{public run key: crc32 of its legacy key}, from the rows of kind order_runs of the private table."""
    out: dict = {}
    for r in names.legacy_rows():
        if r["kind"] == private_kind("runs"):
            out[r["public_name"]] = zlib.crc32(r["legacy_name"].encode())
    return dict(sorted(out.items()))


def write_seeds(seeds: dict, path: Path | None = None) -> Path:
    """Writes the table of the run seeds (public run keys in alphabetical order)."""
    path = path or SEEDS_FILE
    head = ("# For every public run key, the crc32 of the run key the launch code wrote, as an integer: the seed of the\n"
            "# draws the launch keyed on the run. Generated from the private name table\n"
            "# (ros2_anomaly.data.name_order.seeds_from_private_table).\n")
    path.write_text(head + SEEDS_HEADER + "\n" + "".join(f"{r}\t{c}\n" for r, c in sorted(seeds.items())),
                    encoding="utf-8")
    run_seeds.cache_clear()
    return path
