#!/usr/bin/env bash
# READ-ONLY checks to run as pal on the robot BEFORE copying anything. It writes nothing.
# It prints PASS/FAIL per item; the exit code is the number of failures among (a) and (b), the two
# items that decide whether the .pth route is feasible within the constraint (no fallback).
# EXPECTED_USER (default: the user running the script) is the user every Python process of (b) must run as.
set -u
FAILED=0
outcome() { if [ "$1" = 0 ]; then echo "PASS   $2"; else echo "FAIL   $2"; fi; }
USER_NAME="${EXPECTED_USER:-$(id -un)}"

echo "== (a) user site enabled and in sys.path"
A=$(python3 -c 'import site,sys; print(site.ENABLE_USER_SITE, site.getusersitepackages() in sys.path)' 2>&1)
echo "   python3 -c 'import site,sys; print(site.ENABLE_USER_SITE, site.getusersitepackages() in sys.path)' -> $A"
echo "   user site: $(python3 -c 'import site; print(site.getusersitepackages())')"
if [ "$A" = "True True" ]; then outcome 0 "(a)"; else outcome 1 "(a)"; FAILED=$((FAILED+1)); fi

echo "== (b) Python processes with librcl mapped: user, -s/-I flags, HOME, PYTHONNOUSERSITE"
PIDS=$(grep -ls librcl /proc/[0-9]*/maps 2>/dev/null | cut -d/ -f3)
NB=0; NP=0
for P in $PIDS; do
  CMD=$(tr '\0' ' ' </proc/$P/cmdline 2>/dev/null)
  case "$CMD" in *python*) ;; *) continue;; esac
  NP=$((NP+1))
  U=$(ps -o user= -p $P 2>/dev/null | tr -d ' ')
  ENV=$(tr '\0' '\n' </proc/$P/environ 2>/dev/null | grep -E '^(HOME|PYTHONNOUSERSITE|PYTHONPATH|RCLPY_TRACING)=' | tr '\n' ' ')
  FLAG=0
  for T in $CMD; do case "$T" in -s|-I) FLAG=1;; esac; done
  echo "   pid $P user=$U flag_s_I=$FLAG env: ${ENV:-(none)}"
  echo "      cmd: ${CMD:0:150}"
  if [ "$U" != "$USER_NAME" ] || [ $FLAG = 1 ] || echo "$ENV" | grep -q PYTHONNOUSERSITE || ! echo "$ENV" | grep -q "HOME=$HOME "; then NB=$((NB+1)); fi
done
echo "   Python processes with librcl: $NP, not compliant: $NB"
if [ $NP -gt 0 ] && [ $NB = 0 ]; then outcome 0 "(b)"; elif [ $NP = 0 ]; then echo "PASS   (b) (no live rclpy process: to be repeated with the robot running)"; else outcome 1 "(b)"; FAILED=$((FAILED+1)); fi

echo "== (c) libtracetools mapped only once per process, and instrumented"
NC=0
for P in $PIDS; do
  CMD=$(tr '\0' ' ' </proc/$P/cmdline 2>/dev/null); case "$CMD" in *python*) ;; *) continue;; esac
  LINES=$(grep libtracetools /proc/$P/maps 2>/dev/null | grep ' r-xp ' | awk '{print $NF}' | sort -u)
  N=$(echo "$LINES" | grep -c .)
  for L in $LINES; do
    CS=$(python3 -c 'import ctypes,sys; l=ctypes.CDLL(sys.argv[1]); l.ros_trace_compile_status.restype=ctypes.c_bool; print(l.ros_trace_compile_status())' "$L" 2>&1)
    echo "   pid $P executable maps=$N $L compile_status=$CS"
    [ "$N" = 1 ] && [ "$CS" = True ] || NC=$((NC+1))
  done
  [ "$N" = 0 ] && { echo "   pid $P: no libtracetools mapped"; NC=$((NC+1)); }
done
if [ -z "$PIDS" ]; then
  for L in ${LIBTRACETOOLS:-/opt/ros/humble/lib/libtracetools.so} $(ls "$HOME"/deployed_ws/install/tracetools/lib/libtracetools.so 2>/dev/null); do
    [ -e "$L" ] || continue
    CS=$(python3 -c 'import ctypes,sys; l=ctypes.CDLL(sys.argv[1]); l.ros_trace_compile_status.restype=ctypes.c_bool; print(l.ros_trace_compile_status())' "$L" 2>&1)
    echo "   (no live process) $L compile_status=$CS"; [ "$CS" = True ] || NC=$((NC+1))
  done
fi
outcome $([ $NC = 0 ] && echo 0 || echo 1) "(c)"

echo "== (d) user site without usercustomize.py and without .pth files of another tracing hook"
SITE=$(python3 -c 'import site; print(site.getusersitepackages())')
ND=0
[ -e "$SITE/usercustomize.py" ] && { echo "   found $SITE/usercustomize.py"; ND=1; }
ls "$SITE"/*.pth >/dev/null 2>&1 && grep -lE 'rclpy_tracing_hook|auscult_rclpy_trace' "$SITE"/*.pth 2>/dev/null | sed 's/^/   other hook .pth: /' | grep . && ND=1
echo "   content of $SITE: $(ls -A "$SITE" 2>/dev/null | tr '\n' ' ')"
outcome $ND "(d)"

echo "== (e) HOME writable"
if [ -w "$HOME" ]; then outcome 0 "(e) $HOME"; else outcome 1 "(e) $HOME not writable"; fi

echo "== (f) versions"
V=$(grep -m1 '<version>' /opt/ros/humble/share/rclpy/package.xml 2>/dev/null | sed -E 's/.*<version>([^<]*)<.*/\1/')
PV=$(python3 -V 2>&1)
echo "   rclpy $V (expected 3.3.16), $PV (expected 3.10)"
if [ "$V" = "3.3.16" ] && echo "$PV" | grep -q "3.10"; then outcome 0 "(f)"; else outcome 1 "(f) versions different from the expected ones: see Compatibility in the README"; fi

echo "== (g) live python3 processes (note them; the first recording counts the nodes per process)"
pgrep -af python3 | sed 's/^/   /' | cut -c1-160
echo "   total: $(pgrep -c python3), with librcl: $(echo $PIDS | wc -w)"
echo "== decisive failures (a)+(b): $FAILED"
exit $FAILED
