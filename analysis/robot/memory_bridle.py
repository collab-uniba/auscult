#!/usr/bin/env python3
"""memory_bridle.py: a memory ceiling (cgroup v2, memory.max) on a stack process
that has already killed the machine, for the whole length of a block.

WHY (evening). On the TIAGo Pro PAL's metrics daemon,
/statsdcc (pal-alum-statsdcc 1.2.2), has a memory bug of its own: rss flat at
939 MB for hours, then inside a flush it either crashes (6 kernel segfaults
since, 5 at offset 0x85bf3) or starts at 90 MB/s and in about 8
minutes reaches 27 GB (blocks 23 and 26 of campaign 2; 101 and 105 of campaign
3; tcmalloc writes 'Attempt to free invalid pointer' with a piece of a string
of the program). Free memory goes below 300 MB and the kernel, to free some,
kills whatever it finds, including the laser drivers, the navigation and our
background (block 101: half a stack for two hours, no live check notices). The
daemon dies and comes back by itself every 30-50 minutes even in good blocks
(pal_startup restarts it), and its death is a real grey failure of the robot
that stays in the data; it was reported to PAL.

WHAT IT DOES. It puts the target process into a sibling cgroup of its own
(<parent of the process cgroup>/briglia_<name>) with memory.max at the given
ceiling (3 GB by default, three times its normal size of 0.9-1.5 GB and below
the 5 GB of the memory guard) and memory.swap.max at 0 (so when it overflows
the kernel kills IT, at once, instead of letting it crawl into swap). Every
interval it checks whether the process was reborn with another pid
(pal_startup restarts it) and puts it back inside. Everything that happens
goes into the log: pids seen, pids moved, deaths observed, with the time. It
touches no other process.

WHAT CHANGES IN THE DATA. The daemon dies at 3 GB instead of 27: its death and
rebirth stay in the data (like the 15 rebirths in 11 runs out of 36 of
campaign 2), but the machine does not run out of memory and the stack nodes
are not killed by the kernel. It must be DECLARED in the paper and in
the pre-registration: it is a remedy of the environment, decided after
four power-ons out of five were hit.

AUTOPSY (evening). The trigger of the runaway is not known and on the
robot there are neither symbols nor gdb. When the rss of the process exceeds
--autopsia-sopra (1500M by default, 0 turns it off), once per pid, the bridle
reads from /proc what can be read without ptrace: two snapshots 2 s apart of
the CPU ticks per thread (who is burning), the wchan of every thread (what it
is blocked on), RssAnon/RssShmem/Threads, the five largest anonymous mappings
(what is growing) and memory.current of the cgroup. It goes into the log as an
'autopsia' event. At 90 MB/s about 16 s pass between 1.5 and 3 GB: enough,
with --ogni 5.

Two more limits: memory.high (--alto, 2G) before the
ceiling, so the kernel throttles and counts a 'high' event before killing;
oom_score_adj 1000 on the process (--oom-adj), so if the runaway escaped the
enclosure the global OOM kills it and not the lasers; a sample every 60 s
(--campione-ogni) of memory.current, memory.events and rss, to lower the
ceiling with numbers. The ceiling stays 3G until the samples say otherwise.

The event names and the keys of the JSON log lines (briglia, morto, campione,
autopsia, ...) are read by run_block.sh and kept as they are.

USAGE: memory_bridle.py --processo statsdcc --tetto 3G --log <file> [--ogni 5]
       (in the background, for the whole length of the block; SIGTERM stops it cleanly)
       memory_bridle.py --processo statsdcc --dry-run  (says what it would do)
The process cgroup must be delegated to the user (the six chowns of
run_block.sh on pal_startup.service) and the memory controller must be
available to the children (cgroup.subtree_control of the parent); otherwise it
says so and exits with 3, and run_block.sh writes it as a warning.
"""
import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

CGROUP_ROOT = Path("/sys/fs/cgroup")


def pids_of(name):
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if (p / "comm").read_text().strip() == name:
                out.append(int(p.name))
        except OSError:
            continue
    return sorted(out)


def cgroup_of(pid):
    for r in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
        if r.startswith("0::"):
            return r.split("::", 1)[1]
    return None


def write_value(path, value):
    try:
        Path(path).write_text(str(value))
        return True
    except OSError:
        return False


def size_in_bytes(s):
    s = str(s).strip().upper()
    mult = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}
    if s[-1] in mult:
        return int(float(s[:-1]) * mult[s[-1]])
    return int(s)


def _status(pid):
    """VmRSS, RssAnon, RssShmem, Threads in kB (or count) from /proc/<pid>/status."""
    out = {}
    try:
        for r in Path(f"/proc/{pid}/status").read_text().splitlines():
            k, _, v = r.partition(":")
            if k in ("VmRSS", "RssAnon", "RssShmem", "RssFile", "Threads"):
                out[k] = int(v.split()[0])
    except (OSError, ValueError):
        pass
    return out


def _thread_ticks(pid):
    """For every thread: name, CPU ticks (utime+stime) and wchan."""
    res = {}
    base = Path(f"/proc/{pid}/task")
    try:
        tids = sorted(int(t) for t in os.listdir(base))
    except OSError:
        return res
    for tid in tids:
        try:
            comm = (base / str(tid) / "comm").read_text().strip()
            stat = (base / str(tid) / "stat").read_text()
            fields = stat[stat.rindex(")") + 2:].split()
            tick = int(fields[11]) + int(fields[12])   # utime + stime (fields 14 and 15)
            try:
                wchan = (base / str(tid) / "wchan").read_text().strip()
            except OSError:
                wchan = "?"
            res[tid] = (comm, tick, wchan)
        except (OSError, ValueError, IndexError):
            continue
    return res


def _largest_mappings(pid, n=5):
    """The n largest mappings of /proc/<pid>/maps: (MB, permissions, name)."""
    rows = []
    try:
        for r in Path(f"/proc/{pid}/maps").read_text().splitlines():
            c = r.split(None, 5)
            start, end = c[0].split("-")
            mb = (int(end, 16) - int(start, 16)) / 1048576.0
            rows.append((round(mb, 1), c[1], c[5] if len(c) > 5 else "[anon]"))
    except (OSError, ValueError):
        return []
    rows.sort(reverse=True)
    return rows[:n]


def autopsy(pid, cg):
    """What the process does while it swells: only reads from /proc, 2 s."""
    before = _thread_ticks(pid)
    time.sleep(2.0)
    after = _thread_ticks(pid)
    threads = []
    for tid, (comm, tick, wchan) in after.items():
        t0 = before.get(tid, (comm, tick, wchan))[1]
        threads.append({"tid": tid, "comm": comm, "tick_2s": tick - t0, "wchan": wchan,
                        "nuovo": tid not in before})
    threads.sort(key=lambda d: -d["tick_2s"])
    mem_cur = None
    if cg is not None:
        try:
            mem_cur = int((cg / "memory.current").read_text())
        except (OSError, ValueError):
            pass
    return {"status_kb": _status(pid), "thread": threads,
            "mappature_mb": _largest_mappings(pid), "memory_current": mem_cur}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processo", default="statsdcc")
    ap.add_argument("--tetto", default="3G")
    ap.add_argument("--ogni", type=float, default=10.0)
    ap.add_argument("--log", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--autopsia-sopra", default="1500M",
                    help="rss beyond which /proc is read once per pid (0 turns it off)")
    ap.add_argument("--alto", default="2G",
                    help="memory.high: above this the kernel throttles the process BEFORE killing it and counts a 'high' event (0 turns it off)")
    ap.add_argument("--oom-adj", type=int, default=1000,
                    help="oom_score_adj written on the process: 1000 makes it the first victim if it ever escapes the enclosure (-1 leaves it alone)")
    ap.add_argument("--campione-ogni", type=float, default=60.0,
                    help="every how many seconds to write a sample of memory.current, memory.events and rss (0 turns it off)")
    a = ap.parse_args()
    ceiling = size_in_bytes(a.tetto)
    high = size_in_bytes(a.alto) if a.alto not in ("0", "") else 0
    autopsy_threshold = size_in_bytes(a.autopsia_sopra) if a.autopsia_sopra not in ("0", "") else 0
    fh = open(a.log, "a") if a.log else sys.stdout

    def note(ev, **k):
        k.update({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "ev": ev})
        fh.write(json.dumps(k) + "\n"); fh.flush()

    running = {"yes": True}
    signal.signal(signal.SIGTERM, lambda *_: running.update(yes=False))
    signal.signal(signal.SIGINT, lambda *_: running.update(yes=False))

    inside = set()      # pids already put into the cgroup
    autopsied = set()   # pids already read from /proc above the threshold
    last_sample = 0.0
    cg = None
    first = True
    while running["yes"]:
        pids = pids_of(a.processo)
        for pid in pids:
            if pid in inside:
                continue
            rel = cgroup_of(pid)
            if rel is None:
                note("senza_cgroup_v2", pid=pid); inside.add(pid); continue
            origin = CGROUP_ROOT / rel.lstrip("/")
            if origin.name.startswith(f"briglia_{a.processo}"):
                inside.add(pid); continue
            # Like the degrader (fame_cpu_cgroup): the new cgroup is a SIBLING
            # of the process's one, child of the parent (on the Pro
            # system.slice, which has "cpuset cpu io memory" delegated to its
            # children), because a populated cgroup (pal_startup.service)
            # cannot enable controllers for its own children (cgroup v2 rule).
            parent = origin if rel == "/" else origin.parent
            new_cg = parent / f"briglia_{a.processo}"
            if a.dry_run:
                note("farei", pid=pid, cgroup=str(new_cg), memory_max=ceiling)
                inside.add(pid); continue
            try:
                new_cg.mkdir(exist_ok=True)
            except OSError as e:
                note("mkdir_fallita", pid=pid, cgroup=str(new_cg), errore=str(e))
                if first:
                    sys.exit(3)
                inside.add(pid); continue
            if not (new_cg / "memory.max").exists():
                if not write_value(parent / "cgroup.subtree_control", "+memory") or not (new_cg / "memory.max").exists():
                    note("memory_non_delegabile", pid=pid, genitore=str(parent))
                    if first:
                        sys.exit(3)
                    inside.add(pid); continue
            ok_max = write_value(new_cg / "memory.max", ceiling)
            ok_swap = write_value(new_cg / "memory.swap.max", 0)
            # memory.high (dossier, B2): above this threshold the kernel
            # throttles the process and counts 'high' in memory.events, a
            # signal observable BEFORE the kill; below the memory.max ceiling.
            ok_high = write_value(new_cg / "memory.high", high) if high else None
            ok_mv = write_value(new_cg / "cgroup.procs", pid)
            # oom_score_adj (dossier, C): if the runaway escaped the enclosure,
            # the global OOM must kill IT and not the lasers or the navigation.
            # Raising one's own score is allowed to the user of the process.
            ok_oom = write_value(Path(f"/proc/{pid}/oom_score_adj"), a.oom_adj) if a.oom_adj >= 0 else None
            note("briglia", pid=pid, cgroup=str(new_cg), memory_max=ceiling,
                 memory_high=high or None, oom_score_adj=a.oom_adj if a.oom_adj >= 0 else None,
                 scritto_max=ok_max, scritto_swap=ok_swap, scritto_high=ok_high,
                 scritto_oom=ok_oom, spostato=ok_mv, rinato=not first)
            if not ok_mv and first:
                sys.exit(3)
            inside.add(pid); cg = new_cg
        # Periodic sample (dossier, B1/B3): how loaded the enclosure is and how
        # many times the kernel throttled or killed; it serves to choose the
        # ceiling with numbers instead of by eye.
        if a.campione_ogni and cg is not None and time.monotonic() - last_sample >= a.campione_ogni:
            last_sample = time.monotonic()
            ev = {}
            try:
                for r in (cg / "memory.events").read_text().splitlines():
                    k, v = r.split(); ev[k] = int(v)
                cur = int((cg / "memory.current").read_text())
            except (OSError, ValueError):
                cur = None
            rss = {p: _status(p).get("VmRSS") for p in inside}
            note("campione", memory_current=cur, memory_events=ev, vmrss_kb=rss)
        if autopsy_threshold:
            for p in list(inside):
                if p in autopsied:
                    continue
                st = _status(p)
                if st.get("VmRSS", 0) * 1024 > autopsy_threshold:
                    autopsied.add(p)
                    note("autopsia", pid=p, soglia=autopsy_threshold, **autopsy(p, cg))
        dead = [p for p in inside if not Path(f"/proc/{p}").exists()]
        for p in dead:
            events = {}
            if cg is not None:
                try:
                    for r in (cg / "memory.events").read_text().splitlines():
                        k, v = r.split(); events[k] = int(v)
                except OSError:
                    pass
            note("morto", pid=p, memory_events=events)
            inside.discard(p)
        first = False
        # interruptible wait
        for _ in range(int(a.ogni * 10)):
            if not running["yes"]:
                break
            time.sleep(0.1)
    note("fine", pid_visti=sorted(inside))
    return 0


if __name__ == "__main__":
    sys.exit(main())
