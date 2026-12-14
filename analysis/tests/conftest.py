"""Locations for the tests when this machine has none configured: the working folders of the campaign go to a
temporary folder, so that the tests that write a plan, a registry or a bench output never point at an unconfigured
location. A paths file (AUSCULT_PATHS) or AUSCULT_* variables set by the user take precedence."""
import os
import tempfile
from pathlib import Path

if not os.environ.get("AUSCULT_PATHS") and not os.environ.get("AUSCULT_CAMPAIGN_DIR"):
    _root = Path(tempfile.mkdtemp(prefix="auscult_tests_"))
    for key, sub in (("AUSCULT_CAMPAIGN_DIR", "campaign"), ("AUSCULT_RUNS_DIR", "runs"), ("AUSCULT_LAUNCH_DIR", "launch"),
                     ("AUSCULT_LAUNCH_MLFLOW_DIR", "mlflow")):
        os.environ.setdefault(key, str(_root / sub))
        (_root / sub).mkdir(parents=True, exist_ok=True)
    (_root / "runs" / "onde" / "screening_20261021" / "tabelle" / "classifica_20261022").mkdir(parents=True, exist_ok=True)
