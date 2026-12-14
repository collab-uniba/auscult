#!/usr/bin/env bash
# measure_machine_cost.sh <output.tsv> [interval_s]
#
# Sampler for the measurement of the cost of the instrument (
# 2026). Every interval it writes a row with: the total CPU of the machine
# (from /proc/stat, in per cent of ALL the cores and in equivalent cores), the
# CPU and the rss of the processes of the instrument (lttng-sessiond,
# lttng-consumerd, the collector python3 -m ros2_collector), the disk writes of
# the root volume (dm-0, MB per second) and MemAvailable. It reads the phase (A,
# B, A2, pause) from /tmp/fase_costo, written by whoever drives the test: this
# way the rows can be cut by phase afterwards. It touches nothing: it only
# reads /proc and /sys.
# Usage: bash measure_machine_cost.sh /path/campione_macchina.tsv 5 &
set -u
out="$1"; dt="${2:-5}"
clk=$(getconf CLK_TCK); ncpu=$(nproc)
dev=""; for d in dm-0 nvme0n1 sda; do [ -f "/sys/block/$d/stat" ] && { dev=$d; break; }; done
printf 't_ns\tfase\tcpu_tot_pct\tcpu_core_eq\tsessiond_pct\tconsumerd_pct\tcollector_pct\tsessiond_rss_mb\tconsumerd_rss_mb\tcollector_rss_mb\tdisk_wr_mb_s\tmem_avail_mb\tn_consumerd\n' > "$out"
read_cpu_total() { awk '/^cpu /{idle=$5+$6; tot=0; for(i=2;i<=NF;i++) tot+=$i; print tot, idle}' /proc/stat; }
read_procs() {  # sum of utime+stime (ticks) and rss (MB) of the given pids
  local s=0 r=0 p
  for p in "$@"; do
    [ -r "/proc/$p/stat" ] || continue
    s=$(( s + $(awk '{print $14+$15}' "/proc/$p/stat" 2>/dev/null || echo 0) ))
    r=$(( r + $(awk '/^VmRSS/{print int($2/1024)}' "/proc/$p/status" 2>/dev/null || echo 0) ))
  done
  echo "$s $r"
}
read_disk() { [ -n "$dev" ] && awk '{print $7*512}' "/sys/block/$dev/stat" || echo 0; }
read -r t0 i0 <<<"$(read_cpu_total)"
ps0=$(pgrep -x lttng-sessiond | tr '\n' ' '); pc0=$(pgrep -x lttng-consumerd | tr '\n' ' '); pk0=$(pgrep -f 'python3 -m ros2_collecto[r] ' | tr '\n' ' ')
read -r s0 _ <<<"$(read_procs $ps0)"; read -r c0 _ <<<"$(read_procs $pc0)"; read -r k0 _ <<<"$(read_procs $pk0)"
d0=$(read_disk)
while sleep "$dt"; do
  read -r t1 i1 <<<"$(read_cpu_total)"
  ps=$(pgrep -x lttng-sessiond | tr '\n' ' '); pc=$(pgrep -x lttng-consumerd | tr '\n' ' '); pk=$(pgrep -f 'python3 -m ros2_collecto[r] ' | tr '\n' ' ')
  read -r s1 sr <<<"$(read_procs $ps)"; read -r c1 cr <<<"$(read_procs $pc)"; read -r k1 kr <<<"$(read_procs $pk)"
  d1=$(read_disk)
  fase=$(cat /tmp/fase_costo 2>/dev/null || echo '-')
  dtot=$(( t1 - t0 )); didle=$(( i1 - i0 ))
  awk -v dtot="$dtot" -v didle="$didle" -v ncpu="$ncpu" -v clk="$clk" -v dt="$dt" \
      -v s="$(( s1 - s0 ))" -v c="$(( c1 - c0 ))" -v k="$(( k1 - k0 ))" -v sr="$sr" -v cr="$cr" -v kr="$kr" \
      -v dw="$(( d1 - d0 ))" -v fase="$fase" -v nc="$(echo $pc | wc -w)" \
      -v ma="$(awk '/^MemAvailable/{print int($2/1024)}' /proc/meminfo)" -v t="$(date +%s%N)" \
      'BEGIN { busy = (dtot > 0) ? 100.0 * (dtot - didle) / dtot : 0;
               printf "%s\t%s\t%.2f\t%.2f\t%.1f\t%.1f\t%.1f\t%d\t%d\t%d\t%.2f\t%d\t%d\n", t, fase, busy, busy/100.0*ncpu,
                      100.0*s/(clk*dt), 100.0*c/(clk*dt), 100.0*k/(clk*dt), sr, cr, kr, dw/1048576.0/dt, ma, nc }' >> "$out"
  t0=$t1; i0=$i1; s0=$s1; c0=$c1; k0=$k1; d0=$d1
  # if a process was reborn, the counters restart: the next row can be negative, it is discarded by hand
done
