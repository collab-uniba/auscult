"""The metrics of the Slow Drift bench and the finder of the aggregated CSVs of a folder.

METRICS are the thirteen metrics of the bench in THIS ORDER, because the models index them by position and not by name:
column 4 is pub_count, and the standard deviation of that column inside the window is the feature of the publication
deviation model in detectors/slow_drift/models.py. Changing the order changes the winner without any visible error.
build_campaign_bench checks the order at every build, and orchestration/floors.py takes the same list.
"""
from pathlib import Path

METRICS = ['cb_count', 'cb_mean_us', 'cb_p95_us', 'cb_std_us', 'pub_count', 'cpu_pct_mean',
           'cpu_pct_max', 'rss_mb_mean', 'vms_mb_mean', 'num_threads_mean',
           'vol_ctx_per_s', 'invol_ctx_per_s', 'io_write_kbs']


def csvs(d: Path):
    """The aggregated CSVs of a folder: those at its top (a dataset session), else those of traces/<session>/ (a run
    folder of the deposit), sorted."""
    return [c for c in sorted(d.glob('aggregated*.csv')) if c.suffix == '.csv'] or \
           [c for c in sorted(d.glob('traces/*/aggregated*.csv')) if c.suffix == '.csv']
