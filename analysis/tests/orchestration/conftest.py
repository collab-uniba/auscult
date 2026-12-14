"""The tests of this folder read the three historical campaign datasets through a stand-in root that opens no file of
a closed block (tests/orchestration/historical_datasets.py)."""
import pytest

from tests.orchestration import historical_datasets as H


@pytest.fixture(scope="session", autouse=True)
def historical_root(tmp_path_factory):
    source = H.source_root()
    if source is None:
        pytest.skip(f"{H.SOURCE_ENV} not set: the copy of the historical datasets is not available")
    root = H.build(source, tmp_path_factory.mktemp("historical_datasets"))
    with pytest.MonkeyPatch.context() as mp:
        H.install(root, mp)
        yield root
