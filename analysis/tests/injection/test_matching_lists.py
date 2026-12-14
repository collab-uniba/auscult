"""The dummy node lists that must stay IN STEP, and a test that notices when they do not.

WHY IT EXISTS. The same concept, "this node is a dummy node of the protocol", is
written in THREE places, each in a different form because each serves a
different purpose:

  build_dataset.PROBE_PREFIXES         node NAME prefixes, for the anti-oracle
                                       presence check and for the p2 warning on
                                       the reference
  check_protocol                       the same prefixes; it
                                       imports them from build_dataset instead of
                                       keeping its own copy
  run_block.sh DUMMY_NODE_PATTERNS           COMMAND-LINE patterns, to stop the dummy nodes

The first two must coincide: they talk about nodes. The third does not, because
a binary is not named like the node it hosts, but it must COVER every existing
prober.

And the defect this test prevents raises no error when it happens. A dummy node
missing from the first list skips the anti-oracle check silently: it already
cost block 15, rejected because a dummy node was born 400-600 s before the onset. A
dummy node missing from the third survives the recording and ends up inside the next
injection, mixing the counts without saying anything.
"""
from __future__ import annotations

import re
from pathlib import Path

from ros2_anomaly.config import REPO_ROOT


def _tuple_literals(path: Path, name: str, quote: str) -> set[str]:
    """The literals inside the tuple `name`, comments excluded."""
    text = path.read_text()
    i = text.index(name)
    j, level = i, 0
    while True:
        if text[j] == "(":
            level += 1
        elif text[j] == ")":
            level -= 1
            if level == 0:
                break
        j += 1
    body = re.sub(r"#.*", "", text[i:j])
    return set(re.findall(rf"{quote}([^{quote}]+){quote}", body))


def test_probe_prefixes_shared_between_check_and_dataset():
    prefixes = _tuple_literals(REPO_ROOT / "ros2_anomaly/data/build_dataset.py",
                               "PROBE_PREFIXES = (", '"')
    assert prefixes, "PROBE_PREFIXES of build_dataset could not be read"
    check = (REPO_ROOT / "ros2_anomaly/data/check_protocol.py").read_text()
    assert "PROBE_PREFIXES = (" not in check, (
        "check_protocol keeps its own copy of the dummy node prefixes again: the two "
        "lists can diverge. Import PROBE_PREFIXES from build_dataset instead.")
    assert re.search(r"from ros2_anomaly\.data\.build_dataset import [^\n]*\bPROBE_PREFIXES\b",
                     check), (
        "check_protocol does not import PROBE_PREFIXES from build_dataset: whoever "
        "adds a dummy node would have to touch two lists.")


def test_every_prober_has_a_process_pattern():
    """Every dummy node file must appear in DUMMY_NODE_PATTERNS of run_block.sh.

    The lists are not compared with each other (they talk about different
    things); the test checks what matters: that no prober that was written has
    escaped the list of those to stop.
    """
    sh = (REPO_ROOT / "robot/run_block.sh").read_text()
    i = sh.index("DUMMY_NODE_PATTERNS=(")
    patterns = set(re.findall(r"'([^']+)'", sh[i:sh.index(")", i)]))
    dummy_nodes = {p.name for p in (REPO_ROOT / "ros2_anomaly/injection").glob("*.py")
              if any(s in p.name for s in ("probe", "flood", "leak", "sondatore"))}
    missing = {s for s in dummy_nodes if not any(s in p for p in patterns)}
    assert not missing, (
        f"probers without a pattern in DUMMY_NODE_PATTERNS: {sorted(missing)}. "
        "They would survive the recording and end up inside the next "
        "injection, mixing the counts silently.")
