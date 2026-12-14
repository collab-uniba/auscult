#!/usr/bin/env python3
"""The MLflow store of the launch lives on the local disk (3,000 small files: 0.08 s against 32.5 s on the network data
disk; one logging 0.6 s against 20-75 s). Here the backup copy: a single tar.zst archive on the network data disk, because millions
of small files on the network disk are exactly the defect being avoided. It is written alongside, checked with zstd -t and only then
takes its final name; the last KEEP copies stay. The MLflow store is never touched.
Usage: python -m ros2_anomaly.tracking.mlflow_copy --archive <mlruns folder> --dest <folder on the network data disk>
Restore: tar --zstd -xf <copy> -C <parent of the store>, then copy.db becomes mlflow.db: the paths inside the runs are absolute,
it goes back to the same place."""
import argparse
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

KEEP = 3


def copy_store(store: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    final = dest / f"{store.name}_{time.strftime('%Y%m%d_%H%M%S')}.tar.zst"
    tmp = final.with_name(final.name + ".tmp")
    t = time.time()
    if (store / "mlflow.db").is_file():              # The database is copied with its own backup, never hot with tar
        (store / "copy.db").unlink(missing_ok=True)
        with sqlite3.connect(store / "mlflow.db", timeout=60) as src, sqlite3.connect(store / "copy.db") as dst:
            src.backup(dst)
            dst.execute("PRAGMA journal_mode=DELETE")       # A single file, without -wal and -shm alongside
    tar = subprocess.Popen(["tar", "--warning=no-file-changed", "--warning=no-file-removed", "--ignore-failed-read",
                            "--exclude=mlflow.db*", "--exclude=copy.db-*", "--exclude=*.lock", "-cf", "-", "-C", str(store.parent),
                            store.name], stdout=subprocess.PIPE)
    with open(tmp, "wb") as h:
        zs = subprocess.run(["zstd", "-1", "-T4", "-c"], stdin=tar.stdout, stdout=h)
    tar.stdout.close()
    rc_tar = tar.wait()
    if rc_tar not in (0, 1) or zs.returncode != 0:         # tar 1: files changed while being read, the next copy tries again
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"MLflow copy failed: tar {rc_tar}, zstd {zs.returncode}")
    if subprocess.run(["zstd", "-q", "-t", str(tmp)]).returncode != 0:
        tmp.unlink(missing_ok=True)
        raise SystemExit("MLflow copy failed: zstd -t does not pass")
    tmp.rename(final)
    for old in sorted(dest.glob(f"{store.name}_*.tar.zst"))[:-KEEP]:
        old.unlink()
    print(f"MLflow copy {final} {final.stat().st_size / 1e9:.2f} GB in {time.time() - t:.0f} s", flush=True)
    return final


def main():
    p = argparse.ArgumentParser(description="backup copy of the MLflow store of the launch, as one tar.zst archive")
    p.add_argument("--archive", required=True, dest="store", help="folder of the MLflow store")
    p.add_argument("--dest", required=True, help="folder of the copies")
    a = p.parse_args()
    store = Path(a.store)
    if not store.is_dir():
        print(f"MLflow copy: {store} is not there yet", flush=True)
        return 0
    copy_store(store, Path(a.dest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
