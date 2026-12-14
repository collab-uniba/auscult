"""E13a: E12 with the operating points 1/3, 1/6 and 1 false alarms per hour; the meter (event_metrics) is not touched.
Usage: OMP_NUM_THREADS=1 python -m ros2_anomaly.bench.s_E13_low_points output.csv
"""
import os
import sys
from multiprocessing import Pool

import pandas as pd

from ros2_anomaly.bench import s_E12_single_meter as E

LOW_POINTS = (1 / 3, 1 / 6, 1.0)


def use_low_points():
    """Patch the operating points of the meter as seen by E12 (the old script did it at import time)."""
    E.meter.OPERATING_POINTS = LOW_POINTS


def init_worker():
    # the workers get the patch too, whatever the start method of the pool
    use_low_points()
    E.init_worker()


def main():
    use_low_points()
    files = E.file_list()
    print(len(files), "files", flush=True)
    with Pool(int(os.environ.get("E12_PROCESSES", "16")), initializer=init_worker) as p:
        rows = [x for r in p.imap_unordered(E.evaluate_one, files, chunksize=4) for x in r]
    pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
    print("written", sys.argv[1], len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
