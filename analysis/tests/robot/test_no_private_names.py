"""No hostname, serial number or private path in the files of the robot side.

The names, hostnames and paths that belong to one laboratory live in the local file of the machines, outside the
repository (AUSCULT_ROBOT_ENV, example in robot/machine.example.env). This test reads every file of the robot
side and looks for them in two ways: generic forms that need no real value, always; and, when AUSCULT_ROBOT_ENV names
a file, the values written in it and the serial numbers of its MACHINE_SERIALS. The files of the robot side are those
of ROOTS; the check covers the whole repository once the packages are merged.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from ros2_anomaly.config import REPO_ROOT

ROOTS = ("robot", "ros2", "ros2_anomaly/injection", "configs/faults", "configs/robot", "tests/robot", "tests/injection")
THIS = Path(__file__).resolve()

# The forms a hostname, a serial number or a private path takes, written so that they do not match themselves.
GENERIC = {
    "hostname of a TIAGo": re.compile(r"\btiago-(?:pro-)?\d[\w-]*"),
    "robot name with a serial number": re.compile(r"\btiago_?\d{2,}"),
    "environment variable with a serial number": re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*_[1-9]\d{2}\b"),
    "IP address": re.compile(r"(?<![\d.])(?!127\.0\.0\.1(?![\d.]))(?!0\.0\.0\.0(?![\d.]))(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"),
    "home folder of a person": re.compile(r"/home/(?!user\b|pal\b)[a-z][\w.-]*"),
    "folder of documents of a person": re.compile(r"~/" + r"Documents/"),
}
# The exact names of the machines and folders of the authors are not written here: the local file of the machines
# (AUSCULT_ROBOT_ENV, below) and the file of private patterns (AUSCULT_PRIVATE_PATTERNS, one regular expression per
# line, read by tools/check_private_locations.py too) give them.


def tracked_files() -> list[Path]:
    """The files of ROOTS tracked by git; in a copy without git, such as an archive of the repository, all of them."""
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "--no-optional-locks", "ls-files", *ROOTS],
                             capture_output=True, text=True, check=True).stdout.split()
        files = [REPO_ROOT / f for f in out]
    except (OSError, subprocess.CalledProcessError):
        files = [f for root in ROOTS for f in sorted((REPO_ROOT / root).rglob("*"))
                 if "__pycache__" not in f.parts and f.suffix != ".pyc"]
    return [f for f in files if f.is_file() and f.resolve() != THIS]


def read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def local_file() -> dict[str, str]:
    """KEY=VALUE of the file named by AUSCULT_ROBOT_ENV, quotes removed; empty without the file."""
    name = os.environ.get("AUSCULT_ROBOT_ENV", "")
    if not name or not Path(name).is_file():
        return {}
    values = {}
    for line in Path(name).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("\"'")
    return values


def findings(patterns: dict[str, re.Pattern]) -> list[str]:
    found = []
    for path in tracked_files():
        text = read(path)
        if text is None:
            continue
        for n, line in enumerate(text.split("\n"), 1):
            for what, pattern in patterns.items():
                if pattern.search(line):
                    found.append(f"{path.relative_to(REPO_ROOT)}:{n}: {what}: {line.strip()[:120]}")
    return found


def test_the_robot_side_has_no_generic_form_of_a_private_name():
    found = findings(GENERIC)
    assert not found, "\n".join(found)


def test_the_robot_side_has_none_of_the_values_of_the_local_file():
    values = local_file()
    if not values:
        pytest.skip("AUSCULT_ROBOT_ENV does not name a local file of the machines: only the generic forms are checked")
    patterns = {}
    for key, value in values.items():
        if key == "MACHINE_SERIALS":
            for i, serial in enumerate(value.split(), 1):
                patterns[f"serial number {i} of MACHINE_SERIALS"] = re.compile(rf"(?<![\d.]){re.escape(serial)}(?!\d)")
        elif key == "ARCHIVE_ENVIRONMENTS":
            for i, folder in enumerate(value.split(), 1):
                patterns[f"value {i} of {key}"] = re.compile(re.escape(folder))
        elif len(value) >= 4:
            patterns[f"value of {key}"] = re.compile(re.escape(value))
    found = findings(patterns)
    assert not found, "\n".join(found)


def test_the_robot_side_has_none_of_the_private_patterns():
    name = os.environ.get("AUSCULT_PRIVATE_PATTERNS", "")
    if not name or not Path(name).is_file():
        pytest.skip("AUSCULT_PRIVATE_PATTERNS does not name a file of private patterns: only the generic forms are checked")
    lines = [x.strip() for x in Path(name).read_text(encoding="utf-8").splitlines()
             if x.strip() and not x.lstrip().startswith("#")]
    found = findings({f"private pattern {i}": re.compile(x) for i, x in enumerate(lines, 1)})
    assert not found, "\n".join(f.split(": ", 2)[0] + ": a private pattern" for f in found)


def test_the_example_of_the_local_file_has_no_value():
    example = REPO_ROOT / "robot" / "machine.example.env"
    filled = [line for line in example.read_text(encoding="utf-8").splitlines()
              if line and not line.startswith("#") and line.split("=", 1)[1].strip()]
    assert not filled, filled
