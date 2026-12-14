"""No private location in the repository: paths of the machines that recorded and computed the data, host names of
the robots and private network addresses. A location the code needs is configured (environment variable or local
paths file, see configs/paths.example.toml) or written as «campaign:...» or «repo:...» in configs/launch."""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# written in pieces, so that this file does not find itself
PRIVATE = re.compile("|".join([r"/mnt/" + r"dati\b", r"/home/[a-z][a-z0-9_-]*/", "~/" + "Documents/", "tiago-" + "238c",
                               "tiago-pro-" + "17c", "sim_" + "DeCarolis", r"\b100\.64\.\d{1,3}\.\d{1,3}\b"]))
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
