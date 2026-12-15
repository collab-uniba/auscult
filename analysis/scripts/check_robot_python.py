"""Checks the robot side of the analysis with the interpreter that runs this script.

The robots ran Ubuntu 22.04 with ROS 2 Humble, whose python3 is 3.10, while the analysis needs Python 3.12. The robot
scripts start the injectors with that python3 and analysis/ on PYTHONPATH (robot/run_block.sh), so the code they reach
must work on 3.10. This script, run with the python3 of the robot (CI runs it with Python 3.10):

1. compiles every Python file of robot/, ros2/ and ros2_anomaly/injection/, and ros2_anomaly/config.py;
2. starts the two injectors as run_block.sh starts them, `python3 -m <module> --help` with analysis/ on PYTHONPATH, and
   checks that each prints its usage.

The modules that import rclpy are compiled, not imported: they need a ROS 2 installation. The packages the robot side
needs besides the standard library are in robot/requirements-robot.txt.

Use: python3 scripts/check_robot_python.py    (from analysis/ or from anywhere)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1]
COMPILED = ("robot", "ros2", "ros2_anomaly/injection")
SINGLE_FILES = ("ros2_anomaly/__init__.py", "ros2_anomaly/config.py")
INJECTORS = ("ros2_anomaly.injection.anomaly_injector", "ros2_anomaly.injection.real_node_degradation")


def python_files() -> list[Path]:
    files = [ANALYSIS / f for f in SINGLE_FILES]
    for folder in COMPILED:
        files += sorted(p for p in (ANALYSIS / folder).rglob("*.py") if "__pycache__" not in p.parts)
    return files


def compile_all(files: list[Path]) -> list[str]:
    errors = []
    for path in files:
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except SyntaxError as exc:
            errors.append(f"{path.relative_to(ANALYSIS)}:{exc.lineno}: {exc.msg}")
    return errors


def start_injectors() -> list[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ANALYSIS) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    errors = []
    for module in INJECTORS:
        done = subprocess.run([sys.executable, "-m", module, "--help"], env=env, cwd=ANALYSIS,
                              capture_output=True, text=True, timeout=120)
        if done.returncode != 0 or "usage:" not in done.stdout:
            tail = (done.stderr or done.stdout).strip().splitlines()[-3:]
            errors.append(f"{module} --help: exit {done.returncode}: " + " | ".join(tail))
    return errors


def main() -> int:
    files = python_files()
    errors = compile_all(files) + start_injectors()
    version = ".".join(map(str, sys.version_info[:3]))
    for e in errors:
        print(e)
    print(f"Python {version}: {len(files)} files compiled, {len(INJECTORS)} injectors started, "
          f"{len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
