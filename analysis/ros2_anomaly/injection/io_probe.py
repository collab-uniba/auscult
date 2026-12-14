"""
io_probe.py: disk I/O dummy node, in two modes: STEP (gradino) and slow DRIFT (deriva).

WHAT IT IS FOR.
    It is the only non-processor channel that the dataset already contains and
    that no anomaly of the archive moves in an attributable way: io_write_kbs.
    The known debt is that the deep model goes to 1/6 when that
    channel is switched off, that is io_write lights up ONLY in the dummy nodes and
    for that reason it is an oracle. This dummy node exists to take the objection
    off the table: it ALWAYS writes, in the clean phase too, and the fault is
    the INCREASE, not the switching on.

THE DOSE, which is the most delicate point of the whole file.
    The maximum io_write_kbs ever observed in the archive is 1233 KB/s. A
    dummy node at 20-40 MB/s, like the one of the old degrading_node --mode io,
    would be twenty times the natural maximum: anyone would see it, it would
    measure nothing, and on top of that it would fill a disk that is at 93%.
    Here the dose is between 0.5 and 2 MB/s and the cap is HARD (--tetto-kbs,
    2048 KB/s): beyond it the exit is 2, unless --consenti-dose-alta is given,
    which must be written in the NOTE.md of the block like all the other
    exemptions.

THE TWO MODES.
    gradino  oscillating base + a step of --gradino-kbs for the drawn
             duration, then back to the base alone. It is the overt fault:
             abrupt, short (60-180 s), and it serves L1.
    deriva   oscillating base + a linear ramp of --deriva-kbs-al-min that is
             added to the base for the whole duration of the degradation. It
             is the slow degradation (45-90 min, 4.4 KB/s per minute): it
             serves L3, and the slope stays below the band because the floor
             already oscillates.

THE OSCILLATING BASE IS NOT AN ORNAMENT (protocol constraint 4).
    If a channel sits at zero during the clean part and lights up on the
    label, its mere PRESENCE reveals the label: it is the oracle of block 15
    in a new form, and it holds both for the step and for the drift. So the
    dummy node writes 30-70 KB/s with a deterministic TRIANGULAR sweep (the same as
    degrading_node.cpp::tri) from the first second of recording to the last,
    degradation included, and in the sham.
    Triangular and not random for the reason measured: with few draws
    the MAD is a lottery, the L1 band narrows at random and the clean point
    falls out of it on its own.

EFFECTIVENESS CHECK AND DOWNGRADE (constraint 2).
    The write rate is measured FROM /proc/self/io, that is from the same
    counter the collector reads to fill io_write_kbs: if the dummy node said it by
    counting its own fwrites it would measure the intention, not the effect. A
    reference is taken in the last --secondi-riferimento seconds of clean data
    and a measurement at --frazione-misura of the degradation; if the increase
    does not reach half of the nominal one, or stays below
    --aumento-minimo-kbs, the injection did NOT bite and the process exits 3.
    The abort for a full disk and the sham recording also exit 3.

RESTORE (constraint 3).
    The work file is a single one, of fixed size (--finestra-file-mb),
    rewritten in a circle: the bytes written grow without limit but the
    occupation does not. Signal handler plus finally block: at the end the
    file is closed and deleted, and the deletion is VERIFIED (if it stays, the
    exit is 5).

WHY THE PROCESS DOES NOT RENAME ITSELF.
    hri_memory_leak.py and degrading_node.py call setproctitle, which
    REWRITES the command line. Not here, on purpose: run_block.sh stops the
    probers with `pgrep -f io_probe.py`, and a rewritten command line would no
    longer contain that string. The node stays hookable anyway, because the
    collector's /proc fallback looks for the node name INSIDE the command line
    and "io_probe" is inside "io_probe.py".

NAMES (constraint 5).
    The node name must contain "io_probe", which is already in PROBE_PREFIXES
    (ros2_anomaly/data/build_dataset.py, used by check_protocol.py) and in
    PATTERN_SONDE (robot/run_block.sh). A different name would skip the
    anti-oracle check silently, so here the exit is 2.

EXAMPLES.
    # preflight: writes nothing, only says whether recording is possible
    python3 io_probe.py --modo gradino --dir <folder> \\
        --dir-tracce <repository>/collector/traces --preflight

    # 1 MB/s step for 120 s, after 400 s of clean data, 300 s of tail
    python3 io_probe.py --modo gradino --dir <folder> \\
        --baseline-s 400 --degrado-s 120 --post-s 300 \\
        --gradino-kbs 1000 --log-file .../anomaly_log.json

    # slow drift: 90 minutes, +4.4 KB/s per minute above the base
    python3 io_probe.py --modo deriva --dir <folder> \\
        --baseline-s 600 --degrado-s 5400 --post-s 300 \\
        --deriva-kbs-al-min 4.4 --log-file .../anomaly_log.json

    # paired negative control: same base, same seed, no degradation
    python3 io_probe.py --modo gradino --dir <folder> --finta ...

EXIT CODES.
    0  it wrote and the effectiveness check says it bit
    2  preflight refusal or wrong usage: NOT a single byte was written
    3  it ran but did NOT bite: it counts as a sham control, not as a positive.
       The abort for a full disk and the sham recording exit here too, and
       they are told apart by degrado.abort_disco and degrado.finta, not by
       the code
    5  the work file was not deleted: to be looked at by hand, at once
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import sys
import time
from collections import deque
from pathlib import Path

# ── Constants that are NOT parameters ───────────────────────────────────────

# The maximum io_write_kbs ever recorded in the archive. It is not a
# technical limit: it is the yardstick for judging whether a dose is
# plausible, and it ends up in the log next to the chosen dose.
ARCHIVE_MAX_KBS = 1233.0

# Hard cap of the dose. 2 MB/s is the maximum of the plan; beyond it the exit is 2.
HARD_CAP_KBS = 2048.0

# Write granularity: below a filesystem block nothing is written and the
# remainder accumulates. 4 KiB is the page, that is the smallest amount that
# write_bytes can really count.
GRAIN_B = 4096
# Transfer block: 64 KiB keeps the number of calls low even at 2 MB/s
# (32 pwrite per second) without allocating large buffers.
BLOCK_B = 64 * 1024

# Filesystems on which write_bytes stays at zero whatever is written: the
# dummy node would run silent and the run would look clean. Rejected in the preflight.
DISKLESS_FS = {"tmpfs", "ramfs", "devtmpfs", "overlay", "squashfs"}


# ── Reading the real counters ───────────────────────────────────────────────


def kernel_written_bytes(pid: int = 0) -> int:
    """write_bytes from /proc/<pid>/io: the SAME line that feeds io_write_kbs.

    The kernel counter is read and not the sum of our own fwrites because what
    matters is what the collector will see: a write that stays in cache and
    does not reach the device is not an anomaly, it is an intention.
    """
    path = "/proc/self/io" if not pid else f"/proc/{pid}/io"
    try:
        with open(path) as fh:
            for line in fh:
                if line.startswith("write_bytes:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return -1


def filesystem_of(path: Path) -> tuple[str, str]:
    """(mount point, type) of the path, from /proc/mounts.

    It serves the preflight: on tmpfs write_bytes does not move and the dummy node
    would be silent without saying so, which is the easiest way to throw away
    a recording.
    """
    p = os.path.realpath(path)
    best = ("", "")
    try:
        with open("/proc/mounts") as fh:
            for line in fh:
                fields = line.split()
                if len(fields) < 3:
                    continue
                # /proc/mounts escapes spaces as \040: without this a mount
                # point with a space would never be recognised.
                point = fields[1].encode().decode("unicode_escape")
                if p == point or p.startswith(point.rstrip("/") + "/"):
                    if len(point) >= len(best[0]):
                        best = (point, fields[2])
    except OSError:
        pass
    return best


def free_mb(path: Path) -> float:
    try:
        return shutil.disk_usage(str(path)).free / (1024.0 * 1024.0)
    except OSError:
        return -1.0


# ── The shape of the load ───────────────────────────────────────────────────


def sweep(t_s: float, period_s: float) -> float:
    """Deterministic triangular sweep between 0 and 1, period 2*period_s.

    It is the same as degrading_node.cpp::tri, and for the same reason: with
    a random draw every period, a short baseline has few draws and the MAD
    depends on the luck of the sampling. The sweep covers the interval by
    construction, so the band is always full.
    """
    if period_s <= 0:
        return 0.0
    u = math.fmod(t_s / period_s, 2.0)
    return u if u < 1.0 else 2.0 - u


def rate_kbs(o: argparse.Namespace, t_s: float, into_degradation: float | None
             ) -> tuple[float, float, float]:
    """(base, fault addition, total) in KB/s at instant t_s.

    into_degradation is the seconds elapsed since the onset, or None in the
    clean phase. The addition is ADDED to the base and the base keeps
    oscillating during the degradation too: it is the way the channel stays
    the same channel, and the fault is the increase of its centre, not its
    appearance.
    """
    base = o.base_kbs_min + sweep(t_s, o.periodo_base_s) * (
        o.base_kbs_max - o.base_kbs_min)
    addition = 0.0
    if into_degradation is not None and not o.finta:
        if o.modo == "gradino":
            addition = o.gradino_kbs
        else:
            addition = min(o.deriva_kbs_massima,
                           o.deriva_kbs_al_min * (into_degradation / 60.0))
    return base, addition, min(o.tetto_kbs, base + addition)


def nominal_megabytes(o: argparse.Namespace) -> float:
    """Bytes the profile will write over the whole life of the dummy node, in MB.

    Numerical integration at one second instead of by hand: the shape changes
    with the mode and with the caps, and wrong algebra here would give a cap
    that is too tight, that is a degradation truncated halfway without anyone
    seeing it.
    """
    total_kb = 0.0
    end = o.baseline_s + o.degrado_s + o.post_s
    t = 0.0
    while t < end:
        inside = (t - o.baseline_s) if o.baseline_s <= t < o.baseline_s + o.degrado_s else None
        total_kb += rate_kbs(o, t, inside)[2]
        t += 1.0
    return total_kb / 1024.0


# ── The work file ───────────────────────────────────────────────────────────


class Writer:
    """Write at the requested rate inside a file of fixed size, in a circle.

    In a circle because the system disk is at 93%: a 90-minute drift at an
    average of 250 KB/s would write 1.3 GB, and they are not there. Rewriting
    the same offsets changes nothing for write_bytes, which counts the bytes
    sent to the device, and keeps the occupation at --finestra-file-mb. The
    texts appended to `fallbacks` go to the log and stay as they are.
    """

    def __init__(self, o: argparse.Namespace) -> None:
        self.o = o
        self.path = Path(o.dir) / f"{o.nome_nodo}_io.bin"
        self.fd: int | None = None
        self.effective = "scrittura_fsync"
        self.fallback = False
        self.fallbacks: list[str] = []
        self.block = b"\0" * BLOCK_B
        self.offset = 0
        self.remainder_b = 0.0
        self.requested_bytes = 0
        self.cap_b = int(o.tappo_mb * 1024 * 1024)
        self.window_b = int(o.finestra_file_mb * 1024 * 1024)
        self.cap_reached = False

    def open(self) -> None:
        self.fd = os.open(str(self.path),
                          os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)

    def _fsync(self) -> None:
        """Without fsync write_bytes can stay still: the write dies in cache
        and the dummy node runs silent. If fsync is not available on this
        filesystem it falls back to O_DSYNC, and the fallback ends up in the
        log."""
        if self.fd is None:
            return
        try:
            os.fsync(self.fd)
        except OSError as e:
            if self.fallback:
                return
            self.fallbacks.append(f"fsync fallito ({e}): riapertura con O_DSYNC")
            try:
                os.close(self.fd)
                self.fd = os.open(str(self.path),
                                  os.O_WRONLY | os.O_CREAT | os.O_DSYNC, 0o600)
                self.effective = "scrittura_o_dsync"
                self.fallback = True
            except OSError as e2:
                self.fallbacks.append(f"anche O_DSYNC fallito: {e2}")
                self.fd = None

    def write(self, kbs: float, dt_s: float) -> int:
        """Accumulate the bytes due and write an integer multiple of GRAIN_B.

        THE REMAINDER ACCUMULATOR IS THE REASON THIS DUMMY NODE EXISTS in Python
        instead of reusing --io-mb-per-s of the C++ one: there the rate is a
        long and int(0.05 MB/s * dt) truncates to zero below 1 MB/s, that is
        the minimum representable is twice the peak the plan asks for. Here
        the remainder is carried forward and 30 KB/s are 30 KB/s.
        """
        if self.fd is None or self.cap_reached:
            return 0
        self.remainder_b += max(0.0, kbs) * 1024.0 * dt_s
        how_many = int(self.remainder_b // GRAIN_B) * GRAIN_B
        if how_many <= 0:
            return 0
        left = self.cap_b - self.requested_bytes
        if how_many >= left:
            how_many = max(0, left)
            self.cap_reached = True
        if how_many <= 0:
            return 0
        self.remainder_b -= how_many
        written = 0
        while written < how_many:
            piece = min(BLOCK_B, how_many - written, self.window_b - self.offset)
            try:
                n = os.pwrite(self.fd, self.block[:piece], self.offset)
            except OSError as e:
                self.fallbacks.append(f"pwrite fallita a offset {self.offset}: {e}")
                break
            written += n
            self.offset = (self.offset + n) % self.window_b
        self.requested_bytes += written
        self._fsync()
        return written

    def close(self) -> tuple[list[str], bool]:
        """Close and delete. Return (actions, all_clean).

        all_clean is false if the file stays on the disk: on a machine at 93% a
        forgotten file is not a cosmetic detail, and the caller must exit 5.
        The action texts go to the log and stay as they are.
        """
        actions: list[str] = []
        if self.fd is not None:
            try:
                os.close(self.fd)
                actions.append("descrittore chiuso")
            except OSError as e:
                actions.append(f"chiusura fallita: {e}")
            self.fd = None
        try:
            self.path.unlink(missing_ok=True)
            actions.append(f"cancellato {self.path}")
        except OSError as e:
            actions.append(f"cancellazione fallita: {e}")
        return actions, not self.path.exists()


# ── Preflight ───────────────────────────────────────────────────────────────


def preflight(o: argparse.Namespace) -> tuple[list[str], dict]:
    """Everything that can be rejected BEFORE writing a byte.

    It is here and not scattered in the loop because a recording must be
    rejected before spending the power-on, not halfway: half an hour of
    machine time thrown away costs more than any check. The errors are
    printed (stderr, or the --preflight JSON on stdout); the keys of the
    summary dict stay as they are.
    """
    errors: list[str] = []
    folder = Path(o.dir)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        errors.append(f"cannot create {folder}: {e}")
    if not os.access(str(folder), os.W_OK):
        errors.append(f"{folder} is not writable")

    point, fs_type = filesystem_of(folder)
    if fs_type in DISKLESS_FS:
        errors.append(
            f"{folder} is on {fs_type} ({point}): write_bytes would stay at zero and "
            f"the dummy node would run silent. Choose a --dir on a real disk")

    # A device DIFFERENT from that of the traces: the collector writes the LTTng
    # trace continuously, and putting the dummy node on the same device means
    # measuring the contention with our own measuring instrument.
    device = None
    try:
        device = os.stat(str(folder)).st_dev
    except OSError as e:
        errors.append(f"stat of {folder} failed: {e}")
    if o.dir_tracce:
        try:
            traces_dev = os.stat(os.path.realpath(o.dir_tracce)).st_dev
            if device is not None and traces_dev == device:
                errors.append(
                    f"--dir and --dir-tracce are on the SAME device "
                    f"({filesystem_of(Path(o.dir_tracce))[0]}): the dummy node would contend "
                    f"the disk with the trace and the channel would measure the instrument. "
                    f"Pass --consenti-stesso-device only knowingly")
        except OSError as e:
            errors.append(f"stat of --dir-tracce failed: {e}")
    elif not o.consenti_stesso_device:
        errors.append("missing --dir-tracce: without it there is no way to check that the "
                      "dummy node writes to a device different from that of the LTTng trace")
    if o.consenti_stesso_device:
        errors = [e for e in errors if "SAME device" not in e and "missing --dir-tracce" not in e]

    # Space: the file window plus the margin is needed, not the total bytes,
    # because the file is rewritten in a circle.
    free = free_mb(folder)
    needed = o.finestra_file_mb + o.disco_minimo_mb
    if 0 <= free < needed:
        errors.append(f"not enough space on {point or folder}: {free:.0f} MB "
                      f"free, {needed:.0f} needed (window {o.finestra_file_mb} + "
                      f"margin {o.disco_minimo_mb})")

    # Dose: the cap of the plan is 2 MB/s, and the maximum ever seen in the
    # archive is 1233 KB/s. Above it the exit happens, and the exemption is
    # called by name.
    peak = rate_kbs(o, o.baseline_s + o.degrado_s, o.degrado_s)[2]
    requested_peak = o.base_kbs_max + (o.gradino_kbs if o.modo == "gradino"
                                       else min(o.deriva_kbs_massima,
                                                o.deriva_kbs_al_min * (o.degrado_s / 60.0)))
    if requested_peak > HARD_CAP_KBS and not o.consenti_dose_alta:
        errors.append(
            f"peak dose {requested_peak:.0f} KB/s above the hard cap "
            f"{HARD_CAP_KBS:.0f} (the maximum ever observed in the archive is "
            f"{ARCHIVE_MAX_KBS:.0f}): such a dummy node is detectable by anyone and "
            f"measures nothing. Use --consenti-dose-alta and write it in the NOTE.md")

    nominal = nominal_megabytes(o)
    if o.tappo_mb < nominal:
        errors.append(
            f"the cap of {o.tappo_mb:.0f} MB is below the {nominal:.0f} MB that the "
            f"profile will write: the degradation would stop halfway and the run would "
            f"look clean in the tail. Raise --tappo-mb or shorten --degrado-s")

    # rclpy is tried HERE and not at the first line of the loop: a dummy node that
    # writes without being a ROS node is not discovered by the collector, and
    # its bytes do not end up in any column of the dataset. Better to reject
    # first.
    if not o.senza_ros:
        try:
            import rclpy  # noqa: F401
        except ImportError as e:
            errors.append(
                f"rclpy not available ({e}): without a real ROS node the collector does "
                f"not discover the process and the writes would not end up in any column "
                f"of the dataset. Source ROS, or pass --senza-ros, which "
                f"serves only to test the dummy node on the bench")

    if "io_probe" not in o.nome_nodo:
        errors.append(
            f"the node name '{o.nome_nodo}' does not contain 'io_probe': e_sonda() in "
            f"check_protocol.py would not recognise it as a dummy node and the run "
            f"would skip the anti-oracle check silently")

    summary = {
        "dir": str(folder),
        "mount": point,
        "filesystem": fs_type,
        "device": device,
        "liberi_mb": round(free, 1),
        "serve_mb": needed,
        "picco_kbs": round(requested_peak, 1),
        "picco_effettivo_col_tetto_kbs": round(peak, 1),
        "massimo_archivio_kbs": ARCHIVE_MAX_KBS,
        "megabyte_nominali": round(nominal, 1),
        "tappo_mb": o.tappo_mb,
        "finestra_file_mb": o.finestra_file_mb,
        "nodo_ros": not o.senza_ros,
    }
    return errors, summary


# ── The loop ────────────────────────────────────────────────────────────────


class Samples:
    """History of (instant, write_bytes) to compute the rates afterwards."""

    def __init__(self, hold_s: float) -> None:
        self.data: deque[tuple[float, int]] = deque()
        self.hold_s = hold_s

    def add(self, t: float, wb: int) -> None:
        self.data.append((t, wb))
        while self.data and t - self.data[0][0] > self.hold_s:
            self.data.popleft()

    def rate_kbs(self, from_t: float, to_t: float) -> float | None:
        """Mean KB/s between two instants, measured by the kernel counter."""
        inside = [(t, wb) for t, wb in self.data if from_t <= t <= to_t and wb >= 0]
        if len(inside) < 2:
            return None
        (t0, w0), (t1, w1) = inside[0], inside[-1]
        if t1 - t0 <= 0:
            return None
        return (w1 - w0) / 1024.0 / (t1 - t0)


def run(o: argparse.Namespace) -> dict:
    """Run the dummy node and return the record to write in the log.

    The keys and the text values of the record (criteria, notes, fallbacks,
    restore actions) are on-disk content and stay as they are.
    """
    node = None
    rclpy = None
    ros_fallbacks: list[str] = []
    if not o.senza_ros:
        try:
            import rclpy as _rclpy
            from rclpy.node import Node
            from std_msgs.msg import Int64
            rclpy = _rclpy
        except ImportError as e:
            # The preflight has already rejected it: this is the second gate,
            # for whoever calls run() from the tests without going through main().
            print(f"[io_probe] REFUSED: rclpy not available ({e}): without a real ROS "
                  f"node the collector does not discover the process and the writes do "
                  f"not end up in any column of the dataset", file=sys.stderr)
            raise SystemExit(2) from e

    writer = Writer(o)
    samples = Samples(hold_s=max(120.0, o.secondi_riferimento * 4))
    state = {
        "fermati": False,
        "segnale": None,
        "abort_disco": False,
        "liberi_al_minimo_mb": None,
    }

    def _signal(sig, _frame):
        # The handler does NOT close the files itself: it raises a flag and
        # lets the loop leave through the finally. Closing a descriptor inside
        # a handler while a pwrite is in flight is the best way to leave half
        # a file on the system.
        state["fermati"] = True
        state["segnale"] = sig

    signal.signal(signal.SIGINT, _signal)
    signal.signal(signal.SIGTERM, _signal)

    if rclpy is not None:
        rclpy.init(args=[])

        class _IODummyNode(Node):
            def __init__(self) -> None:
                super().__init__(o.nome_nodo)
                self.pub = self.create_publisher(Int64, f"/{o.nome_nodo}/heartbeat", 10)
                self.beat_count = 0

            def beat(self) -> None:
                m = Int64()
                m.data = self.beat_count
                self.pub.publish(m)
                self.beat_count += 1

        node = _IODummyNode()

    t0 = time.time()
    onset_ns = 0
    degradation_end_ns = 0
    journal: list[list[float]] = []
    peak_seen_kbs = 0.0
    phase = "pulito"
    measure_before: float | None = None
    measure_during: float | None = None
    expected_at_measure = 0.0
    measure_instant = o.baseline_s + o.frazione_misura * o.degrado_s
    last_beat = 0.0
    last_journal = 0.0

    t_prev = 0.0
    try:
        try:
            writer.open()
        except OSError as e:
            # The preflight has already checked writability: if we get here
            # something happened between the check and the opening. Not a byte
            # has been written, so the right code is 2 and not 3: the
            # difference between "refused" and "did not bite" is a count.
            print(f"[io_probe] REFUSED: cannot open {writer.path}: {e}",
                  file=sys.stderr)
            raise SystemExit(2) from e
        while not state["fermati"]:
            t = time.time() - t0
            if t >= o.baseline_s + o.degrado_s + o.post_s:
                break

            inside = (t - o.baseline_s) if o.baseline_s <= t < o.baseline_s + o.degrado_s else None
            if inside is not None and phase == "pulito":
                phase = "degrado"
                onset_ns = time.time_ns()
                # The reference is closed HERE, on the last clean instant:
                # taking it later would soil it with the degradation itself.
                measure_before = samples.rate_kbs(max(0.0, t - o.secondi_riferimento), t)
            if inside is None and phase == "degrado":
                phase = "coda"
                degradation_end_ns = time.time_ns()
                # PROVISIONAL LOG, written here and not at the end. The dummy node
                # stays alive for the whole tail on purpose (its death must not
                # coincide with the label), and whoever stops it does so with a
                # pkill that can end in SIGKILL: that does not go through the
                # finally block and the ground truth would be lost. The code in
                # here is 3 on purpose: a partial log must never be readable as
                # a positive, and if the dummy node gets to the end it rewrites it
                # with the real verdict.
                if o.log_file:
                    write_log(Path(o.log_file), {
                        "anomaly_type": o.tipo_anomalia or f"io_{o.modo}_sonda",
                        "start_ns": onset_ns,
                        "end_ns": degradation_end_ns,
                        "duration_seconds": (degradation_end_ns - onset_ns) / 1e9,
                        "target": {"process_name": o.nome_nodo,
                                   "node_name": f"/{o.nome_nodo}",
                                   "pid": os.getpid()},
                        "return_code": 3,
                        "degrado": {"parziale": True,
                                    "meccanismo": "scrittura_disco",
                                    "meccanismo_effettivo": writer.effective,
                                    "ripiego": bool(writer.fallback),
                                    "finta": bool(o.finta),
                                    "modo": o.modo},
                        "note": ("registro PROVVISORIO scritto a fine degrado: la "
                                 "sonda e' ancora viva in coda. Se il file resta "
                                 "cosi', la sonda e' stata uccisa senza poter "
                                 "chiudere e il verdetto di efficacia NON e' stato "
                                 "calcolato."),
                    })

            # Free space: checked at every round and not once only, because
            # what fills the disk during the recording can be the trace, not
            # the dummy node.
            free = free_mb(Path(o.dir))
            if state["liberi_al_minimo_mb"] is None or 0 <= free < state["liberi_al_minimo_mb"]:
                state["liberi_al_minimo_mb"] = round(free, 1)
            if 0 <= free < o.disco_minimo_mb:
                state["abort_disco"] = True
                break

            base, addition, total = rate_kbs(o, t, inside)
            peak_seen_kbs = max(peak_seen_kbs, total)
            # The REAL step and not the nominal one: the fsync of a round can
            # last longer than the step, and using the nominal one would mean
            # writing less than the dose declares without noticing.
            writer.write(total, max(0.0, t - t_prev))
            t_prev = t
            samples.add(t, kernel_written_bytes())

            # The effectiveness measurement closes secondi_riferimento after
            # the measurement instant, and must be INSIDE the degradation: if
            # it is not, the criterion will say so and the run will exit 3
            # instead of stretching the degradation beyond the drawn duration.
            if (measure_during is None and phase in ("degrado", "coda")
                    and t >= measure_instant + o.secondi_riferimento):
                measure_during = samples.rate_kbs(measure_instant, t)
                expected_at_measure = rate_kbs(
                    o, measure_instant, o.frazione_misura * o.degrado_s)[1]

            if t - last_journal >= 10.0:
                journal.append([round(t, 1), round(base, 1), round(addition, 1),
                                round(total, 1)])
                last_journal = t

            if node is not None and rclpy is not None and rclpy.ok():
                if t - last_beat >= 1.0 / max(0.1, o.battito_hz):
                    node.beat()
                    last_beat = t
                rclpy.spin_once(node, timeout_sec=0.0)

            time.sleep(o.passo_s)
    finally:
        if phase == "degrado" and not degradation_end_ns:
            degradation_end_ns = time.time_ns()
        actions, clean = writer.close()
        if node is not None and rclpy is not None:
            try:
                node.destroy_node()
                rclpy.shutdown()
            except Exception as e:                      # noqa: BLE001
                ros_fallbacks.append(f"chiusura rclpy: {e}")

    if not onset_ns:
        onset_ns = time.time_ns()
    if not degradation_end_ns:
        degradation_end_ns = time.time_ns()

    # ── Verdict ─────────────────────────────────────────────────────────────
    if o.finta:
        code, criterion = 3, ("registrazione FINTA: la base ha oscillato come in un "
                              "positivo e nessun gradino e' stato aggiunto")
    elif state["abort_disco"]:
        code, criterion = 3, (f"ABORT disco: liberi {state['liberi_al_minimo_mb']} MB "
                              f"sotto il minimo di {o.disco_minimo_mb} MB")
    elif measure_before is None or measure_during is None:
        code, criterion = 3, ("misura di riferimento o di degrado mancante: il degrado "
                              "e' finito prima che la misura fosse chiusa")
    else:
        increase = measure_during - measure_before
        threshold = max(o.aumento_minimo_kbs, 0.5 * expected_at_measure)
        if increase >= threshold:
            code = 0
            criterion = (f"write_bytes: da {measure_before:.0f} a {measure_during:.0f} KB/s, "
                         f"aumento {increase:.0f} >= soglia {threshold:.0f} "
                         f"(meta' del nominale {expected_at_measure:.0f})")
        else:
            code = 3
            criterion = (f"NON ha morso: write_bytes da {measure_before:.0f} a "
                         f"{measure_during:.0f} KB/s, aumento {increase:.0f} sotto la "
                         f"soglia {threshold:.0f}")
    if not clean and code in (0, 3):
        code = 5

    degradation = {
        "meccanismo": "scrittura_disco",
        "meccanismo_effettivo": ("finta_nessuna_scrittura_aggiunta" if o.finta
                                 else writer.effective),
        "ripiego": bool(writer.fallback),
        "finta": bool(o.finta),
        "ripieghi_tentati": writer.fallbacks + ros_fallbacks,
        "modo": o.modo,
        "abort_disco": state["abort_disco"],
        "tappo_raggiunto": writer.cap_reached,
        "parametri": {
            "dir": str(Path(o.dir)),
            "file": str(writer.path),
            "base_kbs": [o.base_kbs_min, o.base_kbs_max],
            "periodo_base_s": o.periodo_base_s,
            "gradino_kbs": o.gradino_kbs if o.modo == "gradino" else None,
            "deriva_kbs_al_min": o.deriva_kbs_al_min if o.modo == "deriva" else None,
            "deriva_kbs_massima": o.deriva_kbs_massima if o.modo == "deriva" else None,
            "tetto_kbs": o.tetto_kbs,
            "tappo_mb": o.tappo_mb,
            "finestra_file_mb": o.finestra_file_mb,
            "disco_minimo_mb": o.disco_minimo_mb,
            "massimo_archivio_kbs": ARCHIVE_MAX_KBS,
            "baseline_s": o.baseline_s,
            "degrado_s": o.degrado_s,
            "post_s": o.post_s,
            "senza_ros": bool(o.senza_ros),
        },
        "profilo": {
            "picco_nominale_kbs": round(peak_seen_kbs, 1),
            "megabyte_chiesti": round(writer.requested_bytes / 1024 / 1024, 1),
            "punti": journal,
        },
        "efficacia": {
            "esito": ("finta_dichiarata" if o.finta else
                      "morde" if code == 0 else
                      "non_morde" if code == 3 else "non_valutata"),
            "criterio": criterion,
            "prima_kbs": None if measure_before is None else round(measure_before, 1),
            "durante_kbs": None if measure_during is None else round(measure_during, 1),
            "atteso_kbs": round(expected_at_measure, 1),
            "secondi_riferimento": o.secondi_riferimento,
            "frazione_misura": o.frazione_misura,
            "fonte": "/proc/self/io write_bytes, la stessa riga di io_write_kbs",
        },
        "ripristino": {"azioni": actions, "file_cancellato": clean},
        "ambiente": {
            "mount": filesystem_of(Path(o.dir))[0],
            "filesystem": filesystem_of(Path(o.dir))[1],
            "liberi_al_minimo_mb": state["liberi_al_minimo_mb"],
            "segnale_ricevuto": state["segnale"],
        },
    }

    protocol = {}
    if o.protocollo_file:
        # The plan of the three draws comes from outside (anomaly_injector
        # --piano-json) and must be copied as it is: it is from this field that
        # build_dataset takes it into the manifest, and without it the manifest
        # would say the run was collected with the position protocol off.
        try:
            protocol = json.loads(Path(o.protocollo_file).read_text())
        except (OSError, ValueError) as e:
            degradation["ripieghi_tentati"].append(f"piano di posizione illeggibile: {e}")

    return {
        "anomaly_type": o.tipo_anomalia or f"io_{o.modo}_sonda",
        "protocollo": protocol,
        "command": (f"io_probe --modo {o.modo} --degrado-s {o.degrado_s} "
                    f"[{degradation['meccanismo_effettivo']}]"),
        "start_ns": onset_ns,
        "end_ns": degradation_end_ns,
        "duration_seconds": (degradation_end_ns - onset_ns) / 1e9,
        "start_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(onset_ns / 1e9)),
        "end_iso": time.strftime("%Y-%m-%dT%H:%M:%S",
                                 time.localtime(degradation_end_ns / 1e9)),
        "target": {"process_name": o.nome_nodo,
                   "node_name": f"/{o.nome_nodo}",
                   "pid": os.getpid()},
        "return_code": code,
        "stdout_tail": criterion,
        "stderr_tail": "" if code == 0 else json.dumps(
            {"ripieghi": degradation["ripieghi_tentati"],
             "abort_disco": state["abort_disco"]}),
        "degrado": degradation,
        "note": ("start_ns/end_ns delimitano SOLO il degrado: la base di scrittura "
                 "oscilla anche prima e dopo, ed e' voluto. return_code diverso da "
                 "zero significa che il controllo di efficacia ha bocciato "
                 "l'iniezione, che a valle vale come controllo sham e non come "
                 "positivo."),
    }


def write_log(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"anomalies": [record]}, indent=2))


# ── CLI ─────────────────────────────────────────────────────────────────────


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modo", choices=["gradino", "deriva"], default="gradino")
    p.add_argument("--nome-nodo", default="io_probe",
                   help="must contain 'io_probe' (PROBE_PREFIXES/PATTERN_SONDE)")
    p.add_argument("--dir", required=True,
                   help="work folder: it MUST be on a device different from "
                        "that of the LTTng traces")
    p.add_argument("--dir-tracce", default=None,
                   help="folder of the collector's traces: it serves only to check "
                        "that the two devices are different")
    p.add_argument("--tipo-anomalia", default=None,
                   help="name to write in anomaly_type (default io_<modo>_sonda)")
    p.add_argument("--log-file", default=None, help="where to write anomaly_log.json")
    p.add_argument("--protocollo-file", default=None,
                   help="plan of the three draws, as printed by "
                        "anomaly_injector.py --piano-json: it ends up in the "
                        "'protocollo' field of the log and from there in the manifest")

    g = p.add_argument_group("times")
    g.add_argument("--baseline-s", type=float, default=400.0,
                   help="seconds of base only before the onset")
    g.add_argument("--degrado-s", type=float, default=120.0)
    g.add_argument("--post-s", type=float, default=300.0,
                   help="tail with base only: the dummy node does not die with the label")
    g.add_argument("--passo-s", type=float, default=0.5,
                   help="pace of the write loop")
    g.add_argument("--battito-hz", type=float, default=1.0)

    g = p.add_argument_group("oscillating base (constraint 4)")
    g.add_argument("--base-kbs-min", type=float, default=30.0)
    g.add_argument("--base-kbs-max", type=float, default=70.0)
    g.add_argument("--periodo-base-s", type=float, default=60.0,
                   help="half period of the triangular sweep")

    g = p.add_argument_group("dose")
    g.add_argument("--gradino-kbs", type=float, default=1000.0,
                   help="gradino mode: KB/s added to the base, 500-2000")
    g.add_argument("--deriva-kbs-al-min", type=float, default=4.4,
                   help="deriva mode: KB/s more every minute (50->450 in 90 min)")
    g.add_argument("--deriva-kbs-massima", type=float, default=400.0,
                   help="deriva mode: cap of the addition, beyond it the ramp is flat")
    g.add_argument("--tetto-kbs", type=float, default=HARD_CAP_KBS,
                   help="hard cap of the total rate, base included")
    g.add_argument("--consenti-dose-alta", action="store_true",
                   help="explicit exemption from the 2 MB/s cap: it must be written in the NOTE.md")

    g = p.add_argument_group("disk")
    g.add_argument("--tappo-mb", type=float, default=4096.0,
                   help="cap on the TOTAL bytes written (not on the occupation)")
    g.add_argument("--finestra-file-mb", type=float, default=64.0,
                   help="size of the work file: it is rewritten in a circle, "
                        "so this is the maximum occupation on the disk")
    g.add_argument("--disco-minimo-mb", type=float, default=2000.0,
                   help="below this free space the dummy node ABORTS and exits 3")
    g.add_argument("--consenti-stesso-device", action="store_true",
                   help="explicit exemption: dummy node and trace on the same device")

    g = p.add_argument_group("effectiveness")
    g.add_argument("--secondi-riferimento", type=float, default=30.0)
    g.add_argument("--frazione-misura", type=float, default=0.7,
                   help="at which point of the degradation the effect is measured")
    g.add_argument("--aumento-minimo-kbs", type=float, default=100.0,
                   help="absolute floor of the effectiveness check")

    g = p.add_argument_group("negative control")
    g.add_argument("--finta", action="store_true",
                   help="SHAM RECORDING: the base oscillates as in a positive and "
                        "no step is added. Always exits 3")

    p.add_argument("--senza-ros", action="store_true",
                   help="run without an rclpy node: the run will NOT be attributable "
                        "to a node and serves only to test the dummy node on the bench")
    p.add_argument("--preflight", action="store_true",
                   help="check and print, without writing a byte")
    return p


def main(argv: list[str] | None = None) -> int:
    o = _parser().parse_args(argv)

    errors, summary = preflight(o)
    if o.preflight:
        print(json.dumps({"quadro": summary, "errori": errors}, indent=2))
        return 2 if errors else 0
    if errors:
        for e in errors:
            print(f"[io_probe] REFUSED: {e}", file=sys.stderr)
        return 2

    record = run(o)
    if o.log_file:
        write_log(Path(o.log_file), record)
    d = record["degrado"]
    print(json.dumps({"return_code": record["return_code"],
                      "meccanismo_effettivo": d["meccanismo_effettivo"],
                      "efficacia": d["efficacia"]["esito"],
                      "criterio": d["efficacia"]["criterio"],
                      "megabyte_chiesti": d["profilo"]["megabyte_chiesti"]}, indent=2))
    return int(record["return_code"])


if __name__ == "__main__":
    sys.exit(main())
