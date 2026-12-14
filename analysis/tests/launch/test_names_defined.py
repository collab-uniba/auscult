"""Every global name that a function of the launch code reads is defined in its module (a renamed variable that kept
its old name in one place fails here, and not at the end of a cell)."""
import builtins
import symtable
from pathlib import Path

import ros2_anomaly

PACKAGES = ("orchestration", "bench", "detectors", "pipeline", "tracking", "stats", "evaluation")
KNOWN = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__builtins__"}


def undefined_names(source: str, name: str) -> list[tuple[str, str]]:
    top = symtable.symtable(source, name, "exec")
    defined = set(top.get_identifiers()) | KNOWN
    found = []

    def walk(table):
        for child in table.get_children():
            if child.get_type() == "function":
                found.extend((child.get_name(), s.get_name()) for s in child.get_symbols()
                             if s.is_global() and not s.is_declared_global() and s.get_name() not in defined)
            walk(child)
    walk(top)
    return found


def test_the_check_finds_an_undefined_name():
    source = "def f():\n    pool = [1]\n    return [r for r in training_pool]\n"
    assert undefined_names(source, "x") == [("f", "training_pool")]


def test_every_function_of_the_launch_code_reads_defined_names():
    root = Path(ros2_anomaly.__file__).parent
    found = {}
    for package in PACKAGES:
        for f in sorted((root / package).rglob("*.py")):
            source = f.read_text()
            if "import *" in source:
                continue
            names = undefined_names(source, str(f))
            if names:
                found[str(f.relative_to(root))] = names
    assert not found, found
