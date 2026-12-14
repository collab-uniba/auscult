"""Locations for the tests when this machine has none configured: the working folders of the campaign go to a
temporary folder, so that the tests that write a plan, a registry or a bench output never point at an unconfigured
location. A paths file (AUSCULT_PATHS) or AUSCULT_* variables set by the user take precedence.

The robot scripts that some tests start (robot/run_block.sh and its helpers) call `python3`. In the tests it must be the
interpreter that runs them, whose environment holds the packages of the analysis (PyYAML among them), not the first
python3 on the PATH of the machine, which may lack them: the folder of the interpreter goes first on the PATH that the
subprocesses inherit."""
import os
import sys
import tempfile
from pathlib import Path

_interpreter_dir = str(Path(sys.executable).parent)
if os.environ.get("PATH", "").split(os.pathsep)[0] != _interpreter_dir:
    os.environ["PATH"] = os.pathsep.join([_interpreter_dir, *[d for d in os.environ.get("PATH", "").split(os.pathsep) if d]])

if not os.environ.get("AUSCULT_PATHS") and not os.environ.get("AUSCULT_CAMPAIGN_DIR"):
    _root = Path(tempfile.mkdtemp(prefix="auscult_tests_"))
    for key, sub in (("AUSCULT_CAMPAIGN_DIR", "campaign"), ("AUSCULT_RUNS_DIR", "runs"), ("AUSCULT_LAUNCH_DIR", "launch"),
                     ("AUSCULT_LAUNCH_MLFLOW_DIR", "mlflow")):
        os.environ.setdefault(key, str(_root / sub))
        (_root / sub).mkdir(parents=True, exist_ok=True)
    (_root / "runs" / "onde" / "screening_20261021" / "tabelle" / "classifica_20261022").mkdir(parents=True, exist_ok=True)
