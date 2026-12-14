#!/usr/bin/env python3
"""Check that no text file of the repository names a private location: paths of the machines that recorded and
analysed the data, host names of the robots, private network addresses and e-mail addresses.

    python3 tools/check_private_locations.py      # from the root of the repository

The patterns are those of analysis/tests/launch/test_no_private_paths.py and analysis/tests/robot/
test_no_private_names.py, applied to the whole repository. The default users of the robots and of the simulation
container (/home/pal, /home/user), placeholders such as /home/<user>, and the maintainer address of the ROS 2 package
manifests are allowed. Exit status 0 when nothing is found, 1 otherwise. Standard library only.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "site", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache"}
# written in pieces, so that this file does not find itself
PATTERNS = {
    "storage of the authors": re.compile(r"/mnt/" + r"dati\b"),
    "home folder of a person": re.compile(r"/home/(?!user\b|pal\b|<)[a-z][\w.-]*"),
    "documents folder of a person": re.compile(r"~/" + r"Documents/"),
    "host name of a robot": re.compile(r"tiago-" + r"238c|tiago-pro-" + r"17c"),
    "host name of the simulation laptop": re.compile(r"sim_" + r"DeCarolis"),
    "private network address": re.compile(r"\b100\.64\.\d{1,3}\.\d{1,3}\b"),
    "e-mail address": re.compile(r"[a-z0-9._%+-]+@(?!users\.noreply\.)[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}(?![\w.])"),
}
# The maintainer address that the manifests of the three ROS 2 packages must carry (REP 149) is the address the paper
# publishes for its corresponding author; it is allowed there and nowhere else.
MAINTAINER = ("michele.decarolis" + "@uniba.it", {"package.xml", "setup.py"})
TEXT = {".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".json", ".jsonl", ".tsv", ".csv", ".cfg", ".ini", ".sh",
        ".cff", ".launch", ".xml", ".rst", ".cpp", ".hpp", ".h", ".env", ".pth", ""}


def main() -> int:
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
            for what, pat in PATTERNS.items():
                m = pat.search(line)
                if m and what == "e-mail address" and m.group(0) == MAINTAINER[0] and p.name in MAINTAINER[1]:
                    continue
                if m:
                    found.append(f"{p.relative_to(ROOT)}:{n}: {what}: {m.group(0)}")
    for f in found:
        print(f)
    print(f"{files} text files checked, {len(found)} private locations")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
