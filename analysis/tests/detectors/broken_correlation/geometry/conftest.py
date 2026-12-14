"""Pytest conftest for the geometry tests: re-exports shared test data helpers.

The helpers live in ``_l2_testdata`` (a uniquely named module) so that running this suite together with the other suites does not create pytest module-name collisions. With ``--import-mode=importlib`` the test folder is not on ``sys.path``, so the module is loaded from this folder and registered under its own name, which lets the test files write ``from _l2_testdata import ...``.
"""

import importlib.util
import sys
from pathlib import Path

if "_l2_testdata" not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        "_l2_testdata", Path(__file__).with_name("_l2_testdata.py")
    )
    _module = importlib.util.module_from_spec(_spec)
    sys.modules["_l2_testdata"] = _module
    _spec.loader.exec_module(_module)

from _l2_testdata import *  # noqa: E402,F401,F403
