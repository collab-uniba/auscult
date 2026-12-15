#!/usr/bin/env bash
# Prepares the Python environment of the analysis as README.md describes it, in .venv of analysis/.
#
#   ./scripts/setup_env.sh              # PyTorch for the processor only (requirements-cpu.txt)
#   ./scripts/setup_env.sh --cuda126    # PyTorch built for CUDA 12.6 (requirements-cuda126.txt), the build of the paper
#   ./scripts/setup_env.sh --docs       # adds MkDocs (requirements-docs.txt), for make docs and make docs-build
#
# requirements-lock.txt is a complete freeze of the environment the numbers were computed with: it is installed with
# --no-deps, because some of its packages declare pins older than the versions they ran with (README.md). Then:
#   .venv/bin/python -m pytest
#   .venv/bin/python -m ros2_anomaly.reproduce list

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$REPO/.venv"
PY="${PYTHON:-python3.12}"
TORCH="requirements-cpu.txt"
WITH_DOCS=0

for arg in "$@"; do
    case "$arg" in
        --cuda126) TORCH="requirements-cuda126.txt" ;;
        --docs) WITH_DOCS=1 ;;
        -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

cd "$REPO"

echo "== environment in $VENV"
"$PY" -m venv "$VENV"
echo "== PyTorch ($TORCH)"
"$VENV/bin/pip" install --quiet --no-deps -r "$TORCH"
echo "== the environment of the paper (requirements-lock.txt)"
"$VENV/bin/pip" install --quiet --no-deps -r requirements-lock.txt
if [ "$WITH_DOCS" = 1 ]; then
    echo "== MkDocs (requirements-docs.txt)"
    "$VENV/bin/pip" install --quiet --no-deps -r requirements-docs.txt
fi
echo "== the ros2_anomaly package in editable mode"
"$VENV/bin/pip" install --quiet --no-deps -e .

echo
echo "== check"
"$VENV/bin/python" - <<'PYEOF'
import importlib
for m in ("numpy", "pandas", "scipy", "sklearn", "yaml", "pytest", "torch", "ros2_anomaly",
          "ros2_anomaly.evaluation", "ros2_anomaly.alarms.moving_reference", "ros2_anomaly.reproduce.step"):
    try:
        mod = importlib.import_module(m)
        print(f"   {m:45s} {getattr(mod, '__version__', 'ok')}")
    except Exception as exc:
        print(f"   {m:45s} MISSING ({type(exc).__name__}: {exc})")
PYEOF
