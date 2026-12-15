# Contributing

The repository holds two components, each with its own environment: the collector in `collector/` and the analysis in `analysis/`. A change says which component it touches, and runs the tests of that component.

## Branches and tags

`main` holds only tested code. Nobody commits to `main` directly.

| branch | created from | merged into | purpose |
|---|---|---|---|
| `main` | | | tested code, tagged at every release |
| `feature/<topic>` | `main` | `main`, through a pull request | one self-contained change |
| `hotfix/<topic>` | `main` | `main` | an urgent fix |

Every version that runs on a robot or produces numbers for a paper gets an annotated tag `vMAJOR.MINOR.PATCH`, and `CHANGELOG.md` records it with the versions of the two components it contains.

## Commits

Commit messages are in English and follow [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:`, `perf:`, with the component as scope where there is one (`fix(collector): ...`). The subject line is in the imperative mood and under 72 characters.

## Code style and checks

- English for every identifier, comment, docstring, log message and document. The exceptions are the names written to disk by the collector and read by the recorded sessions (below), the identifiers of the robot side that the recorded manifests carry, and `analysis/frozen/`.
- The analysis: `make lint` (ruff check with the enforced rules of `pyproject.toml`, after `pip install --no-deps -r requirements-dev.txt`) and `make test` from `analysis/`; `python3 scripts/check_robot_python.py` with the `python3` of a robot (Python 3.10) for the robot side. The code keeps the layout it ran with: no formatter rewrites it.
- The collector: `make lint` (syntax errors and pyflakes) and `make test` from `collector/`; the tests need no ROS 2.
- The repository: `python3 tools/check_links.py` and `python3 tools/check_private_locations.py` from the root; `mkdocs build --strict` for the site. Before a release the maintainers run the private check with `AUSCULT_PRIVATE_PATTERNS` naming their file of exact private names, kept outside the repository; the repository itself holds only generic forms. `bash tools/ci_ros2_humble.sh` in the `ros:humble` image builds the ROS 2 packages and the C++ aggregator, as CI does.
- `pre-commit install` once, from the root, installs the hooks of `.pre-commit-config.yaml`.
- Data, models, traces and results never go into git: `.gitignore` of each component keeps them out.

## Files that do not change

- `analysis/frozen/` is the original code of the held-out runs, published as it ran. It is read, not run, and never edited: `SHA256SUMS` and `scripts/check_frozen_digests.py` check it, and the hooks of pre-commit skip it.
- `analysis/ros2_anomaly/evaluation/event_metrics.py` and `analysis/ros2_anomaly/data/build_dataset.py` are checked by md5 by the modules that run them (the meter of the launch and `data/build_launch_dataset.py`): a change to either, even of whitespace, stops those modules until the md5 they expect is updated with a reason. The hooks of pre-commit skip them, and `.gitattributes` keeps their bytes, and those of `frozen/`, on every checkout.
- `collector/tools/rclpy_tracing/rclpy_tracing.py` is checked by md5 by the scripts that install it on the robots: a change to it, even of whitespace, needs the new md5 in those scripts. The hooks of pre-commit skip it.

## The parity check of the collector

A change to `collector/src/` is merged only if it keeps the output: run `python3 -m ros2_collector.postprocess` of the branch and of `main` on two copies of the same recorded session (with its creation session in `--ponte` and the same `--jobs`), and compare `aggregated_000.csv`, `processi_senza_nodo.csv` and `ponte.json` byte for byte; in `ponte.json` only the `sessione` key, the path of the copy, may differ. A change that is meant to alter the output says so in its pull request, with the difference measured.

The names that output schema 2 writes (columns, tokens of `attribution_source`, keys of the JSON files, file names, the keys of `config.yaml` and the `--ponte` option, listed in `docs/collector/DOCUMENTATION.md`, section 11) are read by the recorded sessions, by the postprocess and by the robot scripts. They change only with a new output schema, never inside a recording campaign.

## The parity check of the analysis

A change to a module that computes numbers of the paper is merged only if the development chain and the reports stage of `REPRODUCE.md`, from the same inputs, give the same files byte for byte, or if the pull request says which numbers change and why.
