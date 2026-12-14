#!/usr/bin/env python3
"""The MLflow server of the launch: SQLite on the local disk, artifacts in a folder. The Python of
the launch has mlflow-skinny, without sqlalchemy, so the cells talk to the server over http; the server runs with the full environment
(config.MLFLOW_VENV_DIR).
Measured: 16 processes together, about 7 complete runs per second, no lock of the database.
Usage: python -m ros2_anomaly.tracking.mlflow_server   starts the server if it does not answer and waits until it answers; exits 0 if
it is alive."""
import os
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from ros2_anomaly.config import LAUNCH_MLFLOW_DIR, MLFLOW_URI, MLFLOW_VENV_DIR

MLFLOW = str(MLFLOW_VENV_DIR / "bin" / "mlflow")
REAL_DIR, REAL_URI = LAUNCH_MLFLOW_DIR, MLFLOW_URI


def base() -> Path:
    return Path(os.environ.get("LAUNCH_MLFLOW_DIR") or REAL_DIR)


def uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI") or REAL_URI


def is_alive(wait=5.0) -> bool:
    try:
        return urllib.request.urlopen(uri() + "/health", timeout=wait).status == 200
    except Exception:                                          # noqa: BLE001
        return False


def start() -> None:
    b = base()
    (b / "artifacts").mkdir(parents=True, exist_ok=True)
    db = b / "mlflow.db"
    u = urlparse(uri())
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(MLFLOW_DISABLE_TELEMETRY="true", DO_NOT_TRACK="true")
    with open(b / "server.log", "a") as h:
        subprocess.Popen([MLFLOW, "server", "--backend-store-uri", f"sqlite:///{db}", "--default-artifact-root",
                          str(b / "artifacts"), "--no-serve-artifacts", "--host", u.hostname, "--port", str(u.port),
                          "--workers", "4"], stdout=h, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, env=env, cwd=b)


def ensure(timeout_s=300) -> bool:
    if is_alive():
        return True
    start()
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if is_alive():
            with sqlite3.connect(base() / "mlflow.db", timeout=30) as c:     # writing and reading together without locks
                c.execute("PRAGMA journal_mode=WAL")
            return True
        time.sleep(3)
    return False


if __name__ == "__main__":
    ok = ensure()
    print(f"MLflow server {uri()} {'alive' if ok else 'NOT RESPONDING'}, folder {base()}", flush=True)
    sys.exit(0 if ok else 2)
