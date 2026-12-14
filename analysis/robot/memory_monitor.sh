# memory_monitor.sh: watches the memory during a block, in a second terminal.
#
# Why it exists. on the TIAGo Pro, after the hri_memory_leak run,
# PAL's metrics daemon `statsdcc` held 26 GB out of 31, with Available at 431
# MiB and swap at 88%. From that moment every latency measured was that of a
# swapping machine, not of the robot, and the following runs were contaminated
# without anything flagging it.
#
# It is not possible to say afterwards whether the injection triggered it or
# `statsdcc` leaked memory by itself: nobody was measuring. This script serves
# never to be in that position again.
#
# It writes a row every INTERVALLO seconds with the timestamp in nanoseconds,
# so it aligns with the collector windows with the same formula as the labels:
#   window_id = (t_ns - t0_ns) // (window_seconds * 1e9)
# remembering to truncate t0_ns to microseconds.
#
# Usage:
#   bash robot/memory_monitor.sh                 # on screen and to file
#   OUT=/tmp/mem.csv INTERVALLO=5 bash robot/memory_monitor.sh
#   SOGLIA_MB=2000 bash robot/memory_monitor.sh                  # warns below 2 GB
#
# It stops with Ctrl-C. The file stays.

set -uo pipefail

INTERVALLO="${INTERVALLO:-5}"
OUT="${OUT:-/tmp/monitor_memoria_$(date +%Y%m%d_%H%M%S).csv}"
SOGLIA_MB="${SOGLIA_MB:-1500}"
N_TOP="${N_TOP:-3}"

RED=$'\033[0;31m'; GRN=$'\033[0;32m'; YEL=$'\033[0;33m'; NC=$'\033[0m'

printf 't_ns,available_mb,swap_used_mb,cached_mb' > "$OUT"
for i in $(seq 1 "$N_TOP"); do printf ',top%d_nome,top%d_rss_mb' "$i" "$i" >> "$OUT"; done
printf '\n' >> "$OUT"

echo "memory monitor: one row every ${INTERVALLO}s in $OUT"
echo "warning below ${SOGLIA_MB} MB available. Ctrl-C to stop."
echo

trap 'echo; echo "stopped. data in $OUT"; exit 0' INT TERM

prima_avail=""
while true; do
  t_ns="$(date +%s%N)"

  # MemAvailable is the figure that matters: it is how much memory the kernel
  # can give without swapping. "used" in the monitors includes the cache,
  # which instead is released by itself and is not a problem.
  read -r avail cached swap_tot swap_free <<EOF
$(awk '/^MemAvailable:/ {a=$2} /^Cached:/ && !c {c=$2}
       /^SwapTotal:/ {st=$2} /^SwapFree:/ {sf=$2}
       END {printf "%d %d %d %d", a/1024, c/1024, st/1024, sf/1024}' /proc/meminfo)
EOF
  swap_used=$(( swap_tot - swap_free ))
  [ -z "$prima_avail" ] && prima_avail="$avail"

  riga="$t_ns,$avail,$swap_used,$cached"
  schermo=""
  while read -r rss nome; do
    riga="$riga,$nome,$(( rss / 1024 ))"
    schermo="$schermo  $nome $(( rss / 1024 ))MB"
  done <<EOF
$(ps -eo rss=,comm= --sort=-rss | head -"$N_TOP")
EOF
  printf '%s\n' "$riga" >> "$OUT"

  colore="$GRN"
  [ "$avail" -lt $(( SOGLIA_MB * 2 )) ] && colore="$YEL"
  [ "$avail" -lt "$SOGLIA_MB" ] && colore="$RED"
  delta=$(( avail - prima_avail ))
  printf "%s  %savail %6d MB%s  swap %5d MB  cache %5d MB  (since start %+d MB) %s\n" \
    "$(date +%H:%M:%S)" "$colore" "$avail" "$NC" "$swap_used" "$cached" "$delta" "$schermo"

  if [ "$avail" -lt "$SOGLIA_MB" ]; then
    echo "   ${RED}WARNING${NC} below ${SOGLIA_MB} MB: from here on the system swaps and"
    echo "   ${RED}       ${NC} the latencies measured are no longer the robot's."
  fi
  sleep "$INTERVALLO"
done
