"""Names of the data: the public names of the deposit, of the datasets built from it, of the models and of the paper.

`configs/schema/public_names.tsv` lists every public name with its kind (machine, run type, file, column, JSON key,
dataset key, model, ...). The code reads and writes only these names. For every kind of that table the vocabulary is
closed: a name of that kind which is not in the table stops the reading (`UnknownName`), so that data written with
other names is never read wrong in silence.

The raw recordings and the code of the final launch wrote other names for the same things; the export translated
them into the names of the deposit. The table that maps those names to the public ones is not part of this
repository: it is a local file named by the environment variable `AUSCULT_LEGACY_NAMES`, with the columns kind,
legacy_name, public_name, where, note. With it the readers also accept those names and turn them into the public
ones where data enters the code, and the parity tools translate the outputs of the launch code. Without it only public
names are accepted, with one exception: the few names that the collector writes in an aggregate and the deposit renames
(two columns and the tokens of `attribution_source`) are public too, in `configs/schema/collector_names.tsv`, so that
the aggregate of a session recorded by the collector is read without the private table (`collector_map`,
`collector_attribution_source`; ros2_anomaly.data.deposit.read_aggregate). Every other name maps to itself. The translation follows the rules of the export: a whole string value first, then a pattern, then
the identifiers inside the string; a JSON key from the key map, then the identifiers inside it.

A legacy name can mean two things in two outputs of the launch code (the same word is the class of a node in the
outputs of the identity lane and the fault class elsewhere). A row of the private table can therefore hold for one
output only:
its kind is `<kind>@<scope>`, where the scope names the module that writes that output (for example
`output_key@data/identity_lane.py`). A reader that passes the scope gets the rows of that scope before the rows of the
kind; a reader that passes none never sees them.
"""

from __future__ import annotations

import csv
import json
import os
import re
from functools import lru_cache
from pathlib import Path

from ros2_anomaly.config import CONFIGS_DIR

TABLE_FILE = CONFIGS_DIR / "schema" / "public_names.tsv"
COLLECTOR_TABLE_FILE = CONFIGS_DIR / "schema" / "collector_names.tsv"
COLLECTOR_FIELDS = ("kind", "collector_name", "public_name", "note")
LEGACY_ENV = "AUSCULT_LEGACY_NAMES"
SCOPE_SEP = "@"  # a kind of the private table limited to one output: <kind>@<module that writes it>
PUBLIC_FIELDS = ("kind", "name", "label", "where", "note")
LEGACY_FIELDS = ("kind", "legacy_name", "public_name", "where", "note")
# Kinds of the private table that are translation rules rather than names: their public side is a text, a pattern or a
# part of a name, so it is not looked up in the public table.
RULE_KINDS = frozenset({
    "value", "value_regex", "identifier", "identifier_regex", "tsv_comment_token", "json_field_dropped",
    "aggregate_withheld", "ctf_stream_prefix", "ctf_trace_name_regex", "node_name_same_length", "folder_regex",
    "machine_folder", "dataset_reason", "dataset_reason_regex",
    # the legacy names of the lists whose order the launch kept (ros2_anomaly/data/name_order.py)
    "order_configurations", "order_rules", "order_boots", "order_folds", "order_runs",
})
# Kinds of the private table whose public side is a public name of another kind: the order of the models pairs every
# legacy model name with a public model.
NAME_KIND_OF = {"order_models": "model"}

# A block folder of the deposit: <date>_block<N>. A run folder: NN_<run type>.
BLOCK_FOLDER_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_block(\d+)")
BLOCK_RE = re.compile(r"(?<![A-Za-z0-9])block(\d+)(?![0-9])")
RUN_FOLDER_RE = re.compile(r"(\d{2})_(.+)")
NUMBER_RE = re.compile(r"-?\d+(\.\d+)?([eE][-+]?\d+)?")
# the parts of a run key or session name of a dataset after the block folder that are not a run folder
RUN_KEY_PARTS = ("test", "pre", "baseline", "long_clean")


class UnknownName(ValueError):
    """A name of a closed kind that is neither a public name nor, with the private table, a legacy one."""


def _read(path: Path, fields: tuple[str, ...]) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        lines = [line for line in fh if not line.startswith("#")]
    out = [dict(r) for r in csv.DictReader(lines, delimiter="\t")]
    for r in out:
        missing = [f for f in fields if r.get(f) is None]
        if missing:
            raise ValueError(f"{path.name}: row {r} without {missing}")
    return out


@lru_cache(maxsize=None)
def public_rows() -> tuple[dict, ...]:
    """Every row of the public table, checked: one row per (kind, name)."""
    rows = _read(TABLE_FILE, PUBLIC_FIELDS)
    seen = set()
    for r in rows:
        key = (r["kind"], r["name"])
        if key in seen:
            raise ValueError(f"{TABLE_FILE.name}: {r['kind']} {r['name']!r} listed twice")
        seen.add(key)
    return tuple(rows)


def legacy_file() -> Path | None:
    """The private table, if the environment names one."""
    p = os.environ.get(LEGACY_ENV)
    if not p:
        return None
    path = Path(p)
    if not path.is_file():
        raise FileNotFoundError(f"{LEGACY_ENV}={p}: no such file")
    return path


@lru_cache(maxsize=None)
def legacy_rows() -> tuple[dict, ...]:
    """Every row of the private table, or none. The public side of a row of a name kind must be a public name."""
    path = legacy_file()
    if path is None:
        return ()
    rows = _read(path, LEGACY_FIELDS)
    vocab = {}
    for r in public_rows():
        vocab.setdefault(r["kind"], set()).add(r["name"])
    for r in rows:
        base = r["kind"].split(SCOPE_SEP, 1)[0]
        base = NAME_KIND_OF.get(base, base)
        if base not in RULE_KINDS and r["public_name"] not in vocab.get(base, set()):
            raise ValueError(f"{path.name}: {r['kind']} {r['legacy_name']!r} maps to {r['public_name']!r}, "
                             f"which is not a public name of that kind")
    return tuple(rows)


def clear_cache() -> None:
    """Forget the tables read so far (after AUSCULT_LEGACY_NAMES changes)."""
    for f in (public_rows, legacy_rows, public_names, legacy_map, _labels, _identifier_re, _key_map, _value_map,
              _value_patterns, _identifier_patterns, _reason_map, _reason_patterns, collector_rows, collector_map):
        f.cache_clear()


@lru_cache(maxsize=None)
def collector_rows() -> tuple[dict, ...]:
    """The public table of the names the collector writes where the deposit renames them; each public side must be a
    public name of its kind."""
    rows = _read(COLLECTOR_TABLE_FILE, COLLECTOR_FIELDS)
    for r in rows:
        if r["public_name"] not in public_names(r["kind"]):
            raise ValueError(f"{COLLECTOR_TABLE_FILE.name}: {r['kind']} {r['collector_name']!r} maps to "
                             f"{r['public_name']!r}, which is not a public name of that kind")
    return tuple(rows)


@lru_cache(maxsize=None)
def collector_map(kind: str) -> dict:
    """{name written by the collector: public name} for one kind (`column` or `attribution_token`)."""
    return {r["collector_name"]: r["public_name"] for r in collector_rows() if r["kind"] == kind}


def kinds() -> list[str]:
    """The closed kinds: the kinds of the public table."""
    return sorted({r["kind"] for r in public_rows()})


@lru_cache(maxsize=None)
def public_names(kind: str) -> frozenset:
    return frozenset(r["name"] for r in public_rows() if r["kind"] == kind)


@lru_cache(maxsize=None)
def _labels(kind: str) -> dict:
    return {r["name"]: (r["label"], r["note"]) for r in public_rows() if r["kind"] == kind}


def label(kind: str, name: str) -> str:
    """The label the paper prints for a public name (the name itself if it has none)."""
    lab = _labels(kind).get(name, ("", ""))[0]
    return lab or name


def note(kind: str, name: str) -> str:
    """The note of a public name: for a machine its class, for a run type its family, for a model its role."""
    if name not in _labels(kind):
        raise UnknownName(f"{kind} {name!r} is not in {TABLE_FILE.name}")
    return _labels(kind)[name][1]


@lru_cache(maxsize=None)
def legacy_map(kind: str, scope: str | None = None) -> dict:
    """{legacy name: public name} for one kind, in table order; empty without the private table. With a scope, the
    rows of `<kind>@<scope>` take the place of the rows of the kind for the names they list."""
    out: dict = {}
    for k in (kind,) + ((f"{kind}{SCOPE_SEP}{scope}",) if scope else ()):
        own: dict = {}
        for r in legacy_rows():
            if r["kind"] == k:
                old, new = r["legacy_name"], r["public_name"]
                if old in own and own[old] != new:
                    raise ValueError(f"private name table: {k} {old!r} has two public names")
                own[old] = new
        out.update(own)
    return out


def has_legacy_names() -> bool:
    return bool(legacy_rows())


def public(kind: str, name: str, *, strict: bool | None = None, scope: str | None = None) -> str:
    """The public name of `name`, a public name of `kind` or, with the private table, a legacy one.

    For a closed kind (a kind of the public table) a name that is neither raises UnknownName; strict=False returns it
    unchanged instead, for the callers that only translate. A scope selects the rows written for one output."""
    if name in public_names(kind):
        return name
    m = legacy_map(kind, scope)
    if name in m:
        return m[name]
    if strict is None:
        strict = kind in kinds()
    if strict:
        raise UnknownName(f"{kind} {name!r} is not a public name (configs/schema/{TABLE_FILE.name})"
                          + ("" if has_legacy_names() else f"; set {LEGACY_ENV} to read legacy names"))
    return name


def legacy(kind: str, name: str, scope: str | None = None) -> str:
    """The legacy name of a public name (the name itself if the private table has none)."""
    for old, new in legacy_map(kind, scope).items():
        if new == name:
            return old
    return name


def is_public(kind: str, name: str) -> bool:
    return name in public_names(kind)


# ---------------------------------------------------------------- shapes that need more than a lookup
def block_folder(name: str, *, strict: bool = True) -> str:
    """The public block folder `<date>_block<N>`; a legacy folder name is translated with the private rules."""
    name = str(name)
    if BLOCK_FOLDER_RE.fullmatch(name):
        return name
    for r in legacy_rows():
        if r["kind"] == "folder_regex" and re.fullmatch(r["legacy_name"], name):
            return re.sub(r["legacy_name"], r["public_name"], name)
    if strict:
        raise UnknownName(f"block folder {name!r} is not <date>_block<N>")
    return name


def block_number(name: str) -> int | None:
    """The block number in a block folder, a run key or a session name; None if there is none."""
    head = str(name).split("__", 1)[0]
    head = block_folder(head, strict=False)
    m = BLOCK_RE.search(head)
    return int(m.group(1)) if m else None


def run_type(name: str) -> str:
    return public("run_type", name)


def run_folder(name: str) -> str:
    """`NN_<run type>` with the public run type (strict)."""
    m = RUN_FOLDER_RE.fullmatch(str(name))
    if not m:
        raise UnknownName(f"run folder {name!r} is not NN_<run type>")
    return f"{m.group(1)}_{run_type(m.group(2))}"


def run_name(name: str) -> str:
    """Public form of a run key or session name of a dataset, `<block>__<NN>_<type>[__test|__pre]`,
    `<block>__baseline`, `<block>__long_clean[__test|__pre]`: block word, run type and the long clean name."""
    parts = str(name).split("__")
    out = [block_folder(parts[0], strict=False)]
    for p in parts[1:]:
        m = RUN_FOLDER_RE.fullmatch(p)
        if m:
            out.append(f"{m.group(1)}_{public('run_type', m.group(2), strict=False)}")
        elif p in RUN_KEY_PARTS:
            out.append(p)
        else:
            out.append(legacy_map("identifier").get(p, p))
    return "__".join(out)


def attribution_source(value: str) -> str:
    """Public form of an `attribution_source` cell: the legacy tokens replaced as substrings, in table order."""
    out = str(value)
    for old, new in legacy_map("attribution_token").items():
        out = out.replace(old, new)
    return out


_ATTRIBUTION_RE = re.compile(r"cb=([a-z_]+)\|sys=([a-z_]+)")


def check_attribution_source(value: str) -> str:
    """`cb=<token>|sys=<token><suffix>...` with public tokens only; UnknownName otherwise. Returns the value."""
    m = _ATTRIBUTION_RE.fullmatch(str(value))
    vocab = public_names("attribution_token")
    if not m:
        raise UnknownName(f"attribution_source {value!r} is not cb=<token>|sys=<token>")
    cb, sys_ = m.groups()
    if cb not in vocab:
        raise UnknownName(f"attribution_source {value!r}: token {cb!r} is not public")
    base = next((t for t in sorted(vocab, key=len, reverse=True) if not t.startswith("_") and sys_.startswith(t)), None)
    if base is None:
        raise UnknownName(f"attribution_source {value!r}: token {sys_!r} is not public")
    rest = sys_[len(base):]
    suffixes = sorted((t for t in vocab if t.startswith("_")), key=len, reverse=True)
    while rest:
        s = next((t for t in suffixes if rest.startswith(t)), None)
        if s is None:
            raise UnknownName(f"attribution_source {value!r}: suffix {rest!r} is not public")
        rest = rest[len(s):]
    return value


def collector_attribution_source(value: str) -> str:
    """Public form of an `attribution_source` cell written by the collector, token by token: `cb=<token>|sys=<token>`
    followed by its suffixes, each token translated by `collector_map("attribution_token")` and a public token kept.
    The three-field form of the publication observer (`cb=...|pub=...|sys=...`), which no recorded session used, is
    not a public form and raises UnknownName. Returns the checked public value."""
    m = _ATTRIBUTION_RE.fullmatch(str(value))
    if not m:
        raise UnknownName(f"attribution_source {value!r} is not cb=<token>|sys=<token>")
    tok = collector_map("attribution_token")
    known = set(tok) | set(public_names("attribution_token"))
    bases = sorted((t for t in known if not t.startswith("_")), key=len, reverse=True)
    suffixes = sorted((t for t in known if t.startswith("_")), key=len, reverse=True)
    cb, sys_ = m.groups()
    base = next((b for b in bases if sys_.startswith(b)), None)
    if base is None:
        raise UnknownName(f"attribution_source {value!r}: token {sys_!r} is neither public nor of the collector")
    out, rest = tok.get(base, base), sys_[len(base):]
    while rest:
        s = next((x for x in suffixes if rest.startswith(x)), None)
        if s is None:
            raise UnknownName(f"attribution_source {value!r}: suffix {rest!r} is neither public nor of the collector")
        out, rest = out + tok.get(s, s), rest[len(s):]
    return check_attribution_source(f"cb={tok.get(cb, cb)}|sys={out}")


def column(name: str) -> str:
    """Public column name of an aggregated CSV (strict)."""
    return public("column", name)


def columns(names_) -> list[str]:
    return [column(c) for c in names_]


def file_name(name: str) -> str:
    """Public name of a block or run file (strict)."""
    return public("file", name)


# ---------------------------------------------------------------- translation of content (private rules)
@lru_cache(maxsize=None)
def _identifier_re():
    ident = dict(legacy_map("identifier"))
    if not ident:
        return None, {}
    alts = sorted(ident, key=len, reverse=True)
    rx = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(re.escape(v) for v in alts) + r")(?![A-Za-z0-9])")
    return rx, ident


@lru_cache(maxsize=None)
def _identifier_patterns():
    return tuple((re.compile(r["legacy_name"]), r["public_name"]) for r in legacy_rows()
                 if r["kind"] == "identifier_regex")


@lru_cache(maxsize=None)
def _key_map():
    return dict(legacy_map("json_key"))


@lru_cache(maxsize=None)
def _value_map():
    return dict(legacy_map("value"))


@lru_cache(maxsize=None)
def _value_patterns():
    return tuple((re.compile(r["legacy_name"]), r["public_name"]) for r in legacy_rows() if r["kind"] == "value_regex")


def identifiers(s: str) -> str:
    """The legacy identifiers inside a string (run types, programs, files, folders, options, our node names),
    bounded by characters that are neither letters nor digits, longest first, then the identifier patterns."""
    rx, ident = _identifier_re()
    if rx is not None:
        s = rx.sub(lambda m: ident[m.group(1)], s)
    for prx, sub in _identifier_patterns():
        s = prx.sub(sub, s)
    return s


def value(s: str) -> str:
    """A string value: the whole value from the table, else the first pattern that matches it in full, and then the
    identifiers inside it. Without the private table the value comes back unchanged."""
    vm = _value_map()
    if s in vm:
        return vm[s]
    for rx, sub in _value_patterns():
        m = rx.fullmatch(s)
        if m:
            s = m.expand(sub)
            break
    return identifiers(s)


def key(k: str) -> str:
    """A JSON key: from the key map, else the identifiers inside it."""
    km = _key_map()
    if k in km:
        return km[k]
    return identifiers(k)


def node_name(s: str) -> str:
    """Our own node names renamed with the same length (they are also inside the binary trace)."""
    for old, new in legacy_map("node_name_same_length").items():
        if old in s:
            s = s.replace(old, new)
    return s


def json_dropped(file: str) -> frozenset:
    """Paths of fields that the deposit does not carry for a file (`anomalies[].stdout_tail`)."""
    out = set()
    for r in legacy_rows():
        if r["kind"] == "json_field_dropped":
            f, _, path = r["legacy_name"].partition(":")
            if f == file:
                out.add(path)
    return frozenset(out)


def translate_json(obj, file: str = ""):
    """A JSON document translated as the export translates it: fields the deposit drops removed, keys and string
    values translated. Without the private table it comes back unchanged."""
    if not has_legacy_names():
        return obj
    drop = json_dropped(file)

    def rec(o, path):
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                p = f"{path}.{k}" if path else k
                if p in drop:
                    continue
                k2 = key(k)
                if k2 in out:
                    raise ValueError(f"{file}: two keys become {k2!r} under {path or 'the root'}")
                out[k2] = rec(v, p)
            return out
        if isinstance(o, list):
            return [rec(x, path + "[]") for x in o]
        if isinstance(o, str):
            return value(o)
        return o

    return rec(obj, "")


def json_like(text: str, obj) -> str:
    """obj written in the form of the JSON text it was read from: the same indent, ASCII or not, and final newline, as
    the export of the deposit writes the files it translates."""
    m = re.search(r"\n( +)\S", text)
    kw = {"indent": len(m.group(1)) if m else None, "ensure_ascii": text.isascii()}
    if kw["indent"] is None and not ('": ' in text or '", "' in text or text.strip() in ("{}", "[]")):
        kw["separators"] = (",", ":")
    out = json.dumps(obj, **kw)
    return out + "\n" if text.endswith("\n") else out


def translate_json_text(text: str, file: str = "") -> str:
    """The text of a JSON file translated as translate_json translates the document, in the form of the source
    (json_like); the text itself when nothing changes (a file of the deposit, or no private table)."""
    obj = json.loads(text)
    out = translate_json(obj, file)
    return text if out == obj else json_like(text, out)


def check_json_keys(obj, where: str = ""):
    """Every key of the document, at any depth, is a public JSON key; UnknownName otherwise. Returns the document."""
    vocab = public_names("json_key")

    def rec(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                if k not in vocab:
                    raise UnknownName(f"{where}: key {k!r} under {path or 'the root'} is not a public JSON key"
                                      + ("" if has_legacy_names() else f"; set {LEGACY_ENV} to read legacy names"))
                rec(v, f"{path}.{k}" if path else k)
        elif isinstance(o, list):
            for x in o:
                rec(x, path + "[]")

    rec(obj, "")
    return obj


def json_keys(obj):
    """A JSON document with every legacy key replaced by its public name, at any depth (values untouched)."""
    km = _key_map()
    if isinstance(obj, dict):
        return {km.get(k, k) if isinstance(k, str) else k: json_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_keys(v) for v in obj]
    return obj


def field_value(name: str, where: str) -> str:
    """A value that the readers compare (a phase name stem, a saturation reason, an activation outcome), public or
    translated; UnknownName otherwise."""
    if name in public_names("field_value"):
        return name
    v = value(name)
    if v in public_names("field_value"):
        return v
    raise UnknownName(f"{where}: value {name!r} is not public")


# ---------------------------------------------------------------- the texts written by the launch code
@lru_cache(maxsize=None)
def _reason_map():
    return dict(legacy_map("dataset_reason"))


@lru_cache(maxsize=None)
def _reason_patterns():
    return tuple((re.compile(r["legacy_name"]), r["public_name"]) for r in legacy_rows()
                 if r["kind"] == "dataset_reason_regex")


def reason(text: str) -> str:
    """A text that the launch code wrote in a dataset (a discard reason, a rule, an error): the whole text, else the
    first pattern that matches it in full, with its groups translated as names; unchanged if none applies."""
    rm = _reason_map()
    if text in rm:
        return rm[text]
    for rx, sub in _reason_patterns():
        m = rx.fullmatch(text)
        if m:
            groups = [_name_in_text(g) for g in m.groups()]
            return rx.sub(lambda _m: _expand(sub, groups), text, count=1)
    return text


def _name_in_text(g: str | None) -> str | None:
    if g is None:
        return g
    for kind in ("machine", "run_type", "field_value"):
        if g in legacy_map(kind):
            return legacy_map(kind)[g]
    out = g
    for old, new in legacy_map("machine").items():
        out = out.replace(old, new)
    return identifiers(run_name(out))


def _expand(template: str, groups: list) -> str:
    return re.sub(r"\\(\d)", lambda m: groups[int(m.group(1)) - 1] or "", template)
