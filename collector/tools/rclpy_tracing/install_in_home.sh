#!/usr/bin/env bash
# Installs, switches on, switches off or removes rclpy_tracing in the user site of whoever runs it (pal on the robot).
# No sudo, nothing outside HOME. It also works with HOME moved to /tmp (a trial in a container).
#   --install            copies rclpy_tracing.py and rclpy_tracing.pth into the user site (refuses if it finds
#                        usercustomize.py or a .pth that imports another tracing hook, rclpy_tracing_hook or
#                        auscult_rclpy_trace, which would trace the same callbacks twice)
#   --on [k=v ...]       creates ~/.rclpy_tracing_on with the given lines, or with the default content
#   --off                removes the flag file (the next restart is inert)
#   --uninstall          removes the two files from the user site
#   --check              python3 -m rclpy_tracing --check
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SITE="$(python3 -c 'import site; print(site.getusersitepackages())')" || { echo "python3 not found"; exit 3; }
SENT="$HOME/.rclpy_tracing_on"
case "${1:-}" in
  --install)
    if [ -e "$SITE/usercustomize.py" ]; then
      echo "REFUSED: $SITE/usercustomize.py exists (only one usercustomize counts, I do not shadow it)"; exit 2
    fi
    if ls "$SITE"/*.pth >/dev/null 2>&1 && grep -lE 'rclpy_tracing_hook|auscult_rclpy_trace' "$SITE"/*.pth 2>/dev/null | grep -q .; then
      echo "REFUSED: the site has a .pth that imports another tracing hook:"; grep -lE 'rclpy_tracing_hook|auscult_rclpy_trace' "$SITE"/*.pth; exit 2
    fi
    mkdir -p "$SITE" || { echo "cannot create $SITE"; exit 3; }
    cp "$HERE/rclpy_tracing.py" "$HERE/rclpy_tracing.pth" "$SITE"/ || { echo "copy failed"; exit 3; }
    echo "installed in $SITE:"; ls -l "$SITE/rclpy_tracing.py" "$SITE/rclpy_tracing.pth"
    ;;
  --on)
    shift
    if [ $# -gt 0 ]; then printf '%s\n' "$@" > "$SENT"
    else printf 'slots=1\nreemit=0\nlog=0\nsymbol=1\nskip_node_prefix=collector_,_ros2cli\n' > "$SENT"; fi
    echo "flag file $SENT:"; sed 's/^/  /' "$SENT"
    ;;
  --off)
    rm -f "$SENT" && echo "flag file $SENT removed"
    ;;
  --uninstall)
    rm -f "$SITE/rclpy_tracing.py" "$SITE/rclpy_tracing.pth" "$SITE"/__pycache__/rclpy_tracing.*.pyc 2>/dev/null
    echo "removed rclpy_tracing.py and rclpy_tracing.pth from $SITE"
    ;;
  --check)
    python3 -m rclpy_tracing --check 2>/dev/null || python3 "$HERE/rclpy_tracing.py" --check
    ;;
  *)
    sed -n '2,10p' "$0"; exit 2
    ;;
esac
