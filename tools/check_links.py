#!/usr/bin/env python3
"""Check that every relative link and anchor of the Markdown files of the repository resolves.

    python3 tools/check_links.py            # from the root of the repository

A relative link must name a file or folder that exists, and its anchor, if any, a heading of the target file (anchors as
GitHub writes them). Links to this repository on GitHub at the released tag (https://github.com/collab-uniba/auscult/
blob/v1.0.2/... or tree/v1.0.2/...), which the pages of the documentation site use for files outside docs/, are checked
against the working tree in the same way. Other absolute links are not checked. Links inside code are ignored.
Exit status 0 when every link resolves, 1 otherwise. Standard library only.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "site", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache"}
OWN = re.compile(r"^https://github\.com/collab-uniba/auscult/(?:blob|tree)/v1\.0\.2/(.*)$")
LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def markdown_files() -> list[Path]:
    return sorted(p for p in ROOT.rglob("*.md") if not (set(p.relative_to(ROOT).parts) & SKIP_DIRS))


def prose_lines(text: str, keep_code: bool = False):
    """(line number, line) outside fenced code blocks; inline code removed unless keep_code."""
    fenced = None
    for n, line in enumerate(text.split("\n"), 1):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            mark = stripped[:3]
            fenced = None if fenced == mark else (mark if fenced is None else fenced)
            continue
        if fenced is None and not line.startswith("    "):
            yield n, line if keep_code else re.sub(r"`[^`]*`", "", line)


def slug(text: str) -> str:
    """The anchor GitHub gives a heading."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)          # links keep their text
    text = text.replace("`", "")
    text = re.sub(r"<[^>]+>", "", text)
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(c for c in text if c.isalnum() or c in " -_")
    return text.replace(" ", "-")


def anchors(path: Path, cache: dict) -> set[str]:
    if path not in cache:
        seen, out = {}, set()
        for _, line in prose_lines(path.read_text(encoding="utf-8"), keep_code=True):
            m = HEADING.match(line)
            if m:
                s = slug(m.group(2))
                k = seen.get(s, 0)
                out.add(s if k == 0 else f"{s}-{k}")
                seen[s] = k + 1
        cache[path] = out
    return cache[path]


def main() -> int:
    cache, checked, bad = {}, 0, []
    for md in markdown_files():
        text = md.read_text(encoding="utf-8")
        for n, line in prose_lines(text):
            for target in LINK.findall(line):
                own = OWN.match(target)
                if own:
                    target, base = own.group(1), ROOT
                elif re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I):
                    continue
                else:
                    base = md.parent
                checked += 1
                path_part, _, anchor = target.partition("#")
                dest = (base / path_part).resolve() if path_part else md
                where = f"{md.relative_to(ROOT)}:{n}: {target}"
                if not dest.exists():
                    bad.append(f"{where}: no such file")
                    continue
                try:
                    dest.relative_to(ROOT)
                except ValueError:
                    bad.append(f"{where}: outside the repository")
                    continue
                if anchor and dest.is_file() and dest.suffix == ".md" and anchor not in anchors(dest, cache):
                    bad.append(f"{where}: no heading with this anchor")
    for b in bad:
        print(b)
    print(f"{checked} links checked in {len(markdown_files())} Markdown files, {len(bad)} broken")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
