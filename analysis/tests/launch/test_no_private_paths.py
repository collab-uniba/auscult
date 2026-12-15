"""No private location in the analysis: paths of the machines that recorded and computed the data, host names of
the robots and private network addresses. A location the code needs is configured (environment variable or local
paths file, see configs/paths.example.toml) or written as «campaign:...» or «repo:...» in configs/launch.

The test does not say what it looks for: it checks generic forms (a home folder of a person, a mounted storage path, a
folder of documents, a robot host name with a serial number, a private network address) and, when
AUSCULT_PRIVATE_PATTERNS names a file outside the repository, the exact private names written in it, one regular
expression per line (tools/check_private_locations.py reads the same file)."""
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GENERIC = [r"(?<![\w.])/mnt/[A-Za-z]\w*", r"/home/[a-z][a-z0-9_-]*/", "~/" + "Documents/", r"\btiago-(?:pro-)?\d[\w-]*",
           r"(?<![\d.=])(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))"
           r"\.\d{1,3}\.\d{1,3}(?![\d.])"]


def _private_names() -> list[str]:
    name = os.environ.get("AUSCULT_PRIVATE_PATTERNS")
    if not name:
        return []
    return [line.strip() for line in Path(name).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


PRIVATE = re.compile("|".join(GENERIC + _private_names()))
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules", ".venv"}
TEXT = {".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".json", ".jsonl", ".tsv", ".csv", ".cfg", ".ini", ".sh",
        ".cff", ".launch", ".xml", ".rst", ""}


def _offenders(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or set(p.relative_to(REPO).parts) & SKIP_DIRS or p.suffix.lower() not in TEXT:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        hits = [n for n, line in enumerate(text.splitlines(), 1) if PRIVATE.search(line)]
        if hits:
            out[str(p.relative_to(REPO))] = hits
    return out


def test_the_launch_configuration_has_no_private_location():
    bad = {}
    for d in ("configs/launch", "configs/models"):
        bad.update(_offenders(REPO / d))
    assert not bad, bad


def test_the_repository_has_no_private_location():
    bad = _offenders(REPO)
    assert not bad, f"{len(bad)} files with a private location: " + "; ".join(
        f"{f}:{','.join(map(str, lines[:5]))}" for f, lines in list(bad.items())[:40])
