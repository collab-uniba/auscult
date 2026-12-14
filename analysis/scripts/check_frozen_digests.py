#!/usr/bin/env python3
"""Recompute the logic digests of frozen/ (frozen/LOGIC_DIGESTS.tsv): for every file, the SHA256 of ast.dump (Python 3.12)
of its abstract syntax tree with every string constant replaced by the token "<S>". The digest is the same before and
after the placeholders of frozen/README.md, so it shows that the logic of a file did not change.

Usage: python scripts/check_frozen_digests.py [frozen folder]   (exit 0 when every digest matches)
"""
import ast
import csv
import hashlib
import sys
from pathlib import Path


class _Strings(ast.NodeTransformer):
    def visit_Constant(self, node):
        return ast.copy_location(ast.Constant("<S>"), node) if isinstance(node.value, str) else node


def digest(path: Path) -> str:
    tree = _Strings().visit(ast.parse(path.read_text(encoding="utf-8")))
    return hashlib.sha256(ast.dump(tree).encode("utf-8")).hexdigest()


def main(folder: Path) -> int:
    lines = [x for x in (folder / "LOGIC_DIGESTS.tsv").read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")]
    rows = [r for r in csv.reader(lines[1:], delimiter="\t")]          # file, logic_sha256
    bad = [f for f, d in rows if digest(folder / f) != d]
    print(f"{len(rows) - len(bad)} of {len(rows)} logic digests match" + (f"; different: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "frozen"))
