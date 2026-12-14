"""Shared fixtures of the tests of the Step method: the synthetic bench of data/ unpacked in a temporary folder.

The synthetic bench has three machines, five folds, two recordings per machine and fold plus two long clean ones,
twelve nodes (one with a random identifier in its name), faults of the Step on one culprit node, a regime change on
eleven nodes in one recording, scores that are not finite, and three sham runs. The expected outputs in data/ were
computed on the same data by the code that produced the numbers of the paper."""
import gzip
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="session")
def bench_folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("bench")
    (d / "scores").mkdir()
    (d / "shams").mkdir()
    (d / "scores" / "synthetic__moving24.pkl").write_bytes(gzip.decompress((DATA / "synthetic__moving24.pkl.gz").read_bytes()))
    (d / "shams" / "synthetic__moving24.pkl").write_bytes(gzip.decompress((DATA / "synthetic_shams__moving24.pkl.gz").read_bytes()))
    (d / "boots.json").write_bytes((DATA / "boots.json").read_bytes())
    return d


@pytest.fixture(scope="session")
def step_data():
    return DATA


@pytest.fixture(scope="session")
def expected():
    """expected(name, file): the text of an expected output."""
    return lambda name, file: gzip.decompress((DATA / f"expected__{name}__{file}.gz").read_bytes()).decode()
