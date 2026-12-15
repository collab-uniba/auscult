#!/usr/bin/env bash
# The ROS 2 side of the repository in a ros:humble container (Ubuntu 22.04, ROS 2 Humble, Python 3.10), as root:
# the three colcon packages of the recordings built in a workspace of their own, the tests of the background
# scenario, the C++ aggregator of the collector built with its ctest, and the collector tests with the python3 of the
# image. CI runs it in the ros:humble image; locally:
#   docker run --rm -v "$PWD":/repo:ro ros:humble bash /repo/tools/ci_ros2_humble.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3-dev python3-pip python3-pytest python3-psutil python3-yaml \
    libbabeltrace2-dev babeltrace2 python3-bt2 > /dev/null
set +u; source /opt/ros/humble/setup.bash; set -u

echo "== colcon: the planted node, the HRI inference node and the background scenario"
mkdir -p "$WORK/ws/src"
for p in analysis/robot/degrading_node_cpp analysis/robot/hri_inference_cpp analysis/ros2/baseline_orchestrator; do
    cp -r "$ROOT/$p" "$WORK/ws/src/"
done
cd "$WORK/ws"
colcon build --event-handlers console_cohesion+
colcon test --packages-select baseline_orchestrator --event-handlers console_cohesion+
colcon test-result --verbose

echo "== the C++ aggregator of the collector (collector/native) and its ctest"
cmake -S "$ROOT/collector/native" -B "$WORK/native" -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build "$WORK/native" -j "$(nproc)"
(cd "$WORK/native" && ctest --output-on-failure)

echo "== the collector tests with the python3 of the image"
cp -r "$ROOT/collector" "$WORK/collector"
cp -r "$ROOT/docs" "$WORK/docs"
cd "$WORK/collector"
PYTHONPATH=src python3 -m pytest -q -p no:cacheprovider
echo "ROS 2 Humble side: OK"
