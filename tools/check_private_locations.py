#!/usr/bin/env python3
"""Check that no text file of the repository names a private location.

    python3 tools/check_private_locations.py                       # generic forms only (CI)
    AUSCULT_PRIVATE_PATTERNS=FILE python3 tools/check_private_locations.py   # plus the exact private names (release)

The repository does not say what it looks for. This file holds only generic forms, which need no private value: the
home folder of a person, a mounted storage path, a folder of documents of a person, the host name of a robot with a
serial number, an address of a private or shared network range, an e-mail address. The exact names (storage paths,
host names, network addresses of the authors' machines) live in a file outside the repository, one regular expression
per line (lines starting with # are comments), named by the environment variable AUSCULT_PRIVATE_PATTERNS; the authors
run the check with it before every release. Without the variable only the generic forms are checked.

The default users of the robots and of the simulation container (/home/pal, /home/user), placeholders such as
/home/<user>, version numbers (an address after "=") and the maintainer address of the ROS 2 package
manifests are allowed. Exit status 0 when nothing is found, 1 otherwise. Standard library only.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "site", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache"}
PRIVATE_PATTERNS_ENV = "AUSCULT_PRIVATE_PATTERNS"
GENERIC = {
    "home folder of a person": re.compile(r"/home/(?!user\b|pal\b|<)[a-z][\w.-]*"),
    "mounted storage": re.compile(r"(?<![\w.])/mnt/[A-Za-z]\w*"),
    "documents folder of a person": re.compile(r"~/" + r"Documents/"),
    "host name of a robot with a serial number": re.compile(r"\btiago-(?:pro-)?\d[\w-]*"),
    "address of a private or shared network": re.compile(
        r"(?<![\d.=])(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))"
        r"\.\d{1,3}\.\d{1,3}(?![\d.])"),
    "e-mail address": re.compile(r"[a-z0-9._%+-]+@(?!users\.noreply\.)[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}(?![\w.])"),
}
# The maintainer address that the manifests of the three ROS 2 packages must carry (REP 149) is the address the paper
# publishes for its corresponding author; it is allowed there and nowhere else.
MAINTAINER = ("michele.decarolis" + "@uniba.it", {"package.xml", "setup.py"})
TEXT = {".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".json", ".jsonl", ".tsv", ".csv", ".cfg", ".ini", ".sh",
        ".cff", ".launch", ".xml", ".rst", ".cpp", ".hpp", ".h", ".env", ".pth", ".tex", ""}


def private_patterns() -> dict:
    """The exact private names of AUSCULT_PRIVATE_PATTERNS, if the variable names a file; none otherwise."""
    name = os.environ.get(PRIVATE_PATTERNS_ENV)
    if not name:
        return {}
    lines = Path(name).read_text(encoding="utf-8").splitlines()
    return {f"private name {i}": re.compile(line.strip()) for i, line in enumerate(lines, 1)
            if line.strip() and not line.lstrip().startswith("#")}


def allowed(what: str, match: str, path: Path) -> bool:
    if what == "e-mail address":
        return match == MAINTAINER[0] and path.name in MAINTAINER[1]
    return False


def main() -> int:
    patterns = {**GENERIC, **private_patterns()}
    found = []
    files = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or set(p.relative_to(ROOT).parts) & SKIP_DIRS or p.suffix.lower() not in TEXT:
            continue
        if p.resolve() == Path(__file__).resolve():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        files += 1
        for n, line in enumerate(text.splitlines(), 1):
            for what, pat in patterns.items():
                for m in pat.finditer(line):
                    if not allowed(what, m.group(0), p):
                        # a private name is reported by its number, never spelled out
                        shown = m.group(0) if what in GENERIC else "(not shown)"
                        found.append(f"{p.relative_to(ROOT)}:{n}: {what}: {shown}")
    for f in found:
        print(f)
    extra = len(patterns) - len(GENERIC)
    print(f"{files} text files checked, {len(GENERIC)} generic forms"
          + (f" and {extra} private patterns of {PRIVATE_PATTERNS_ENV}" if extra else "")
          + f", {len(found)} private locations")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
