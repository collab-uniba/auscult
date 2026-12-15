"""Filesystem locations used by the package.

No machine path is written in the code. Every location has a key (for example `campaign_dir`) and is read, in this order:

1. from the environment variable named after the key (`AUSCULT_CAMPAIGN_DIR` for `campaign_dir`, `AUSCULT_RAW_ARCHIVE` for `raw_archive`);
2. from the local paths file, a TOML file with a `[paths]` table: the file named by `AUSCULT_PATHS`, else `~/.config/ros2_anomaly/paths.toml`, else `configs/paths.local.toml` in the checkout (ignored by git);
3. from the default written below, which is either a location relative to another key or `/unconfigured/<key>`.

A location that nobody configured therefore shows up as `/unconfigured/<key>` in the error of the first file operation that needs it. `configs/paths.example.toml` lists every key with a short description; `python -m ros2_anomaly.config` prints the table as resolved on this machine and where each value came from.
"""

import os
import sys
from pathlib import Path

# tomllib is in the standard library from Python 3.11. The robot side (the injectors that robot/run_block.sh starts
# with the python3 of Ubuntu 22.04 and ROS 2 Humble, Python 3.10) imports this module too: there the same parser comes
# from the tomli package, and without it only reading a paths file fails, with the reason.
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None

# The analysis/ folder of the repository checkout (for configs/, robot/ and ros2/; never for data).
REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"

UNCONFIGURED_ROOT = Path("/unconfigured")


def _paths_file() -> Path | None:
    for cand in (os.environ.get("AUSCULT_PATHS"), Path.home() / ".config" / "ros2_anomaly" / "paths.toml",
                 CONFIGS_DIR / "paths.local.toml"):
        if cand and Path(cand).expanduser().is_file():
            return Path(cand).expanduser()
    return None


PATHS_FILE = _paths_file()


def _read_paths_file(path: Path | None) -> dict:
    if path is None:
        return {}
    if tomllib is None:
        raise ModuleNotFoundError(f"reading the paths file {path} needs tomllib (Python 3.11 or later) or the tomli "
                                  "package on Python 3.10: pip install tomli, or apt install python3-tomli")
    return tomllib.loads(path.read_text(encoding="utf-8")).get("paths", {})


_LOCAL = _read_paths_file(PATHS_FILE)
SOURCES: dict = {}


def _value(key: str, default):
    env = "AUSCULT_" + key.upper()
    if env in os.environ:
        SOURCES[key] = "environment " + env
        return os.environ[env]
    if key in _LOCAL:
        SOURCES[key] = f"local file {PATHS_FILE}"
        return str(_LOCAL[key])
    SOURCES[key] = "default"
    return str(default if default is not None else UNCONFIGURED_ROOT / key)


def _path(key: str, default: str | Path | None = None) -> Path:
    return Path(_value(key, default)).expanduser()


# Raw archive: collector sessions as recorded on the robots and in simulation.
RAW_ARCHIVE_DIR = _path("raw_archive")

# Versioned datasets (git + DVC data registry).
DATA_REGISTRY_DIR = _path("data_registry")

# Working directory of the model campaign started on 2026-10-17 (folder names below it are kept as written on disk).
CAMPAIGN_DIR = _path("campaign_dir")

# Run outputs of the campaign scheduler (waves, cell results, logs, launch registries).
RUNS_DIR = _path("runs_dir", CAMPAIGN_DIR / "orchestratore")

# Datasets built for the campaign, one folder per protocol.
CAMPAIGN_DATASETS_DIR = _path("campaign_datasets", CAMPAIGN_DIR / "datasets")

# Inputs and outputs of the shared bench of 22-24 October 2026 (the bench scripts of the launch read and write here).
BENCH_DIR = _path("bench_dir", RUNS_DIR / "onde" / "screening_20261021" / "tabelle" / "classifica_20261022")

# Datasets of the screening of 21 October 2026 (C1_sim, C2_robot, ...), read by the bench and by the meter.
SCREENING_DATASETS_DIR = _path("screening_datasets", CAMPAIGN_DIR / "datasets_screening_20261021")

# Cache folder of the bench of 22-24 October (pickles, intermediate tables), as copied on 27 October.
BENCH_SCRATCH_DIR = _path("bench_scratch", CAMPAIGN_DIR / "cache_banco")

# Cache and input root of the bench in the final launch (the launch's default of BANCO_RADICE): the October
# scratch content copied on 2 November, plus everything the launch cells cached since.
BENCH_CACHE_DIR = _path("bench_cache", CAMPAIGN_DIR / "banco_cache")

# Forecast cache of the A models of the bench (Chronos, Toto, MOMENT).
BENCH_FORECAST_CACHE_DIR = _path("bench_forecast_cache")

# Outputs of the name-free lane and of its mechanisms.
NAME_FREE_DIR = _path("name_free_dir", CAMPAIGN_DIR / "agnostico_N")

# Outputs of the Slow Drift arm.
SLOW_DRIFT_DIR = _path("slow_drift_dir", CAMPAIGN_DIR / "codice")

# MLflow store of the final launch.
MLFLOW_URI = _value("mlflow_uri", f"file:{CAMPAIGN_DIR / 'mlruns_lancio'}")

# Tracking deposit: dataset fingerprints, frozen declarations and the launch registry of the screening.
TRACKING_DIR = _path("tracking_dir")

# Long creep recordings used by the real-data tests of the evaluation metrics (absent: those tests are skipped).
CREEP_DATASET_DIR = _path("creep_dataset", REPO_ROOT / "experiments" / "dataset_creep")

# The old frozen dataset built inside the checkout by build_dataset, default of --ds-r2 / --ds-franchi in the
# positional-oracle and placebo-decider scripts.
LEGACY_DATASET_DIR = _path("legacy_dataset", REPO_ROOT / "experiments" / "dataset")

# ---------------------------------------------------------------- final launch (plan 2490851e5e9e)
# Output root of the final launch: plans, cell outputs, logs, state.
LAUNCH_DIR = _path("launch_dir", CAMPAIGN_DIR / "lancio_unico")

# Launch registry and boot perimeter of the final launch: by default the published copies in configs/launch (the
# launch code also honours the environment variables it always read for the two).
LAUNCH_REGISTRY_FILE = _path("launch_registry_file", CONFIGS_DIR / "launch" / "launch_registry.json")
BOOT_PERIMETER_FILE = _path("boot_perimeter_file", CONFIGS_DIR / "launch" / "boot_perimeter.json")

# Checkout of the code in the layout used up to the launch, and its virtual environment: the launch spawned its
# cells with that interpreter and read a few files of that checkout.
OLD_CHECKOUT_DIR = _path("old_checkout_dir")
# Without a configured checkout the cells run with the interpreter of this process.
LAUNCH_PYTHON = _path("launch_python", OLD_CHECKOUT_DIR / ".venv" / "bin" / "python3"
                      if not str(OLD_CHECKOUT_DIR).startswith(str(UNCONFIGURED_ROOT)) else sys.executable)

# Separate virtual environment of the Toto forecasting model (A6 of the bench).
TOTO_PYTHON = _path("toto_python")

# MLflow of the final launch: local store, server environment and periodic copies.
LAUNCH_MLFLOW_DIR = _path("launch_mlflow_dir")
MLFLOW_VENV_DIR = _path("mlflow_venv_dir", CAMPAIGN_DIR / ".venv_mlflow")


_KEYS = {"RAW_ARCHIVE_DIR": "raw_archive", "DATA_REGISTRY_DIR": "data_registry", "CAMPAIGN_DATASETS_DIR": "campaign_datasets",
         "SCREENING_DATASETS_DIR": "screening_datasets", "BENCH_SCRATCH_DIR": "bench_scratch",
         "BENCH_FORECAST_CACHE_DIR": "bench_forecast_cache", "CREEP_DATASET_DIR": "creep_dataset",
         "LEGACY_DATASET_DIR": "legacy_dataset"}


def table() -> list[tuple[str, str, str]]:
    """(name, value, source) for every location above."""
    out = []
    for name, value in globals().items():
        if name.isupper() and isinstance(value, (Path, str)) and name not in {"UNCONFIGURED_ROOT", "PATHS_FILE"}:
            key = _KEYS.get(name, name.lower())
            out.append((name, str(value), SOURCES.get(key, "derived from the checkout")))
    return out


def main() -> None:
    print(f"local paths file: {PATHS_FILE or 'none'}")
    for name, value, source in table():
        print(f"{name:28s} {value}  [{source}]")
    missing = [n for n, v, _ in table() if v.startswith(str(UNCONFIGURED_ROOT))]
    if missing:
        print("not configured:", ", ".join(missing), file=sys.stderr)


if __name__ == "__main__":
    main()
