"""Every attribute that the launch code reads from its parsed arguments is the destination of one of the options of
the parsers of its module (an option renamed apart from the attribute that the code reads fails here)."""
import ast
from pathlib import Path

import ros2_anomaly

PACKAGES = ("orchestration", "bench", "detectors", "pipeline", "tracking", "stats", "evaluation")
NAMESPACE_PARAMETERS = {"args", "a", "ns", "opts", "arguments", "cli"}
ALWAYS = {"func"}
# read from a namespace whose options another module defines, or a defect the launch code already had
DECLARED = {
    "detectors/name_free/mechanisms/M15_light_adaptation.py": {"mode"},     # positional of M14.common_arguments
    "detectors/name_free/mechanisms/M16_two_phase.py": {"mode"},            # positional of M14.common_arguments
    "orchestration/launch/transfer.py": {"datasets", "families", "max_cells", "repeats"},  # the namespace of plan.py
}


def _destinations(tree) -> set[str]:
    out = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr == "add_argument":
            kw = {k.arg: k.value for k in node.keywords}
            if "dest" in kw and isinstance(kw["dest"], ast.Constant):
                out.add(kw["dest"].value)
                continue
            names = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            longs = [n for n in names if n.startswith("--")]
            if longs:
                out.add(longs[0][2:].replace("-", "_"))
            elif names and not names[0].startswith("-"):
                out.add(names[0])
            elif names:
                out.add(names[0].lstrip("-").replace("-", "_"))
        elif node.func.attr == "add_mutually_exclusive_group":
            pass
        elif node.func.attr == "add_subparsers":
            out |= {k.value.value for k in node.keywords if k.arg == "dest" and isinstance(k.value, ast.Constant)}
        elif node.func.attr == "set_defaults":
            out |= {k.arg for k in node.keywords if k.arg}
    for node in ast.walk(tree):         # options added in a loop over a tuple of option strings
        if isinstance(node, ast.For) and isinstance(node.iter, (ast.Tuple, ast.List)):
            for e in node.iter.elts:
                if isinstance(e, ast.Constant) and isinstance(e.value, str) and e.value.startswith("--"):
                    out.add(e.value[2:].replace("-", "_"))
    for node in ast.walk(tree):         # a namespace built by hand, SimpleNamespace(seeds=...) or Namespace(...)
        if (isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute))
                and (node.func.id if isinstance(node.func, ast.Name) else node.func.attr) in ("SimpleNamespace", "Namespace")):
            out |= {k.arg for k in node.keywords if k.arg}
    for node in ast.walk(tree):         # attributes set on the namespace after parsing are defined too
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            out.add(node.attr)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setattr"
                and len(node.args) > 1 and isinstance(node.args[1], ast.Constant)):
            out.add(node.args[1].value)
    return out


def _namespace_reads(tree) -> set[tuple[str, int]]:
    reads = set()
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        names = set()
        for arg in fn.args.args + fn.args.kwonlyargs:
            ann = ast.unparse(arg.annotation) if arg.annotation is not None else ""
            if "Namespace" in ann or (arg.arg in NAMESPACE_PARAMETERS and not ann):
                names.add(arg.arg)
        for node in ast.walk(fn):
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Attribute)
                    and node.value.func.attr in ("parse_args", "parse_known_args")):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        names.add(t.id)
                    elif isinstance(t, ast.Tuple) and t.elts and isinstance(t.elts[0], ast.Name):
                        names.add(t.elts[0].id)
        for node in ast.walk(fn):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in names
                    and isinstance(node.ctx, ast.Load)):
                reads.add((node.attr, node.lineno))
    return reads


def mismatches(source: str) -> list[tuple[str, int]]:
    tree = ast.parse(source)
    dests = _destinations(tree)
    if not dests:
        return []
    return sorted((name, line) for name, line in _namespace_reads(tree)
                  if name not in dests and name not in ALWAYS and not name.startswith("_"))


def test_the_check_finds_an_option_renamed_apart_from_its_attribute():
    source = ("import argparse\n"
              "def main(argv=None):\n"
              "    ap = argparse.ArgumentParser()\n"
              "    ap.add_argument('--judged-fold', nargs='*')\n"
              "    args = ap.parse_args(argv)\n"
              "    return list(args.judged_folds)\n")
    assert mismatches(source) == [("judged_folds", 6)]


def test_every_attribute_read_from_the_arguments_is_an_option():
    root = Path(ros2_anomaly.__file__).parent
    found = {}
    for package in PACKAGES:
        for f in sorted((root / package).rglob("*.py")):
            rel = str(f.relative_to(root))
            names = [(n, line) for n, line in mismatches(f.read_text()) if n not in DECLARED.get(rel, set())]
            if names:
                found[rel] = names
    assert not found, found
