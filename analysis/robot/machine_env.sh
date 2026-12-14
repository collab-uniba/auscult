# shellcheck shell=bash
# The local file of the machines: the names, hostnames and paths that belong to one laboratory and stay outside
# the repository (the example, with empty values, is robot/machine.example.env). The scripts of robot/ read this
# piece with "."; it reads the file named by AUSCULT_ROBOT_ENV, or ~/.config/ros2_anomaly/robot.env if that file
# exists. Without either it reads nothing, and the scripts stop where they need one of its values. The values of
# the file win over the environment.
if [ -n "${AUSCULT_ROBOT_ENV:-}" ]; then
  if [ ! -f "$AUSCULT_ROBOT_ENV" ]; then
    echo "AUSCULT_ROBOT_ENV=$AUSCULT_ROBOT_ENV is not a file" >&2
    exit 2
  fi
  . "$AUSCULT_ROBOT_ENV"
elif [ -n "${HOME:-}" ] && [ -f "$HOME/.config/ros2_anomaly/robot.env" ]; then
  . "$HOME/.config/ros2_anomaly/robot.env"
fi
