"""The output of the collector, read by the analysis without the private table of legacy names.

The collector writes two page-fault columns and the tokens of `attribution_source` under names that the deposit
renames; configs/schema/collector_names.tsv maps them to the public names, and every other name maps to itself. The
last test is the example of docs/analysis/own_system.md: two sessions in the format of the collector, a clean one and
one with a fault on one node, scored with the Mahalanobis model of the paper's baseline by the offline harness."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.data import deposit, names

COLLECTOR_CONFIG = Path(__file__).resolve().parents[3] / "collector" / "src" / "ros2_collector" / "config.py"


@pytest.fixture(autouse=True)
def _no_private_table(monkeypatch):
    monkeypatch.delenv(names.LEGACY_ENV, raising=False)
    names.clear_cache()
    yield
    names.clear_cache()


def collector_columns() -> list[str]:
    """AGG_COLUMNS_V2 of the collector, the 43 columns of output schema 2, read from its source."""
    spec = importlib.util.spec_from_file_location("collector_config", COLLECTOR_CONFIG)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return list(module.AGG_COLUMNS_V2)


def collector_session(folder: Path, windows: int, faulty: str | None = None, onset: int = 0, seed: int = 0) -> Path:
    """A session folder as the collector writes it: aggregated_000.csv with the 43 columns of schema 2."""
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(windows):
        for i, node in enumerate(("/planner", "/controller", "/camera")):
            cpu = 5.0 + 3 * i + rng.normal(0, 0.3)
            cb_mean = 200.0 + 50 * i + rng.normal(0, 5)
            if node == faulty and w >= onset:
                cpu, cb_mean = cpu + 40.0, cb_mean * 6
            row = {c: 0.0 for c in collector_columns()}
            row.update(window_start=f"2026-01-01T00:{w // 6:02d}:{(w % 6) * 10:02d}Z", window_end="", window_id=w,
                       node_name=node, pid=1000 + i, cb_count=100 + rng.integers(0, 5), cb_mean_us=cb_mean,
                       cb_std_us=10 + rng.normal(0, 1), cb_max_us=cb_mean * 2, cb_p95_us=cb_mean * 1.5,
                       cb_p99_us=cb_mean * 1.8, cb_cpu_share=1.0, pub_count=50 + rng.integers(0, 3), cpu_pct_mean=cpu,
                       cpu_pct_max=cpu + 2, rss_mb_mean=100 + 10 * i, num_threads_mean=8 + i,
                       vol_ctx_per_s=20 + rng.normal(0, 1), invol_ctx_per_s=2 + rng.normal(0, 0.2),
                       io_read_kbs=0.0, io_write_kbs=1 + rng.normal(0, 0.1), majflt_al_s=0.0, minflt_al_s=3.0,
                       attribution_source="cb=lttng_ust|sys=" + ("psutil_condiviso_ponte" if i == 2
                                                                  else "psutil_diretto"),
                       generation=1)
            rows.append(row)
    folder.mkdir(parents=True)
    pd.DataFrame(rows, columns=collector_columns()).to_csv(folder / "aggregated_000.csv", index=False)
    return folder


def test_the_table_maps_to_public_names():
    for r in names.collector_rows():
        assert names.is_public(r["kind"], r["public_name"])


def test_every_column_of_the_collector_is_public_once_mapped():
    mapped = [names.collector_map("column").get(c, c) for c in collector_columns()]
    assert len(mapped) == 43
    assert names.columns(mapped) == mapped


def test_collector_tokens():
    f = names.collector_attribution_source
    assert f("cb=lttng_ust|sys=psutil_diretto") == "cb=lttng_ust|sys=psutil_exclusive"
    assert f("cb=assente|sys=psutil_condiviso_ponte") == "cb=absent|sys=psutil_shared_creation_session"
    assert f("cb=assente|sys=psutil_diretto_sottostringa") == "cb=absent|sys=psutil_exclusive_substring"
    assert f("cb=lttng_ust|sys=psutil_diretto_tracciato") == "cb=lttng_ust|sys=psutil_exclusive_traced"
    assert f("cb=lttng_ust|sys=assente") == "cb=lttng_ust|sys=absent"
    assert f("cb=absent|sys=psutil_shared_creation_session") == "cb=absent|sys=psutil_shared_creation_session"
    with pytest.raises(names.UnknownName):
        f("cb=assente|pub=osservato|sys=psutil_diretto")
    with pytest.raises(names.UnknownName):
        f("cb=lttng_ust|sys=psutil_altro")


def test_read_aggregate_of_a_collector_session(tmp_path):
    session = collector_session(tmp_path / "session", windows=3)
    df = deposit.read_aggregate(session / "aggregated_000.csv")
    assert "majflt_per_s" in df.columns and "majflt_al_s" not in df.columns
    assert set(df["attribution_source"]) == {"cb=lttng_ust|sys=psutil_exclusive",
                                             "cb=lttng_ust|sys=psutil_shared_creation_session"}
    assert list(df["node_name"].unique()) == ["/planner", "/controller", "/camera"]


def test_read_aggregate_of_the_deposit_is_unchanged(tmp_path):
    """An aggregate with public names only, as the deposit has them, comes back as pandas reads it."""
    session = collector_session(tmp_path / "session", windows=3)
    raw = pd.read_csv(session / "aggregated_000.csv")
    raw = raw.rename(columns=names.collector_map("column"))
    raw["attribution_source"] = raw["attribution_source"].map(names.collector_attribution_source)
    raw.to_csv(tmp_path / "public.csv", index=False)
    read = deposit.read_aggregate(tmp_path / "public.csv")
    pd.testing.assert_frame_equal(read, pd.read_csv(tmp_path / "public.csv"))


def test_example_of_the_documentation(tmp_path):
    """docs/analysis/own_system.md: fit on a clean session, score a session with a fault on /controller."""
    from ros2_anomaly.detectors.broken_correlation.eval_harness import evaluate_run
    collector_session(tmp_path / "traces" / "clean", windows=90, seed=1)
    collector_session(tmp_path / "traces" / "fault", windows=90, faulty="/controller", onset=60, seed=2)
    run = tmp_path / "runs" / "controller_fault"
    run.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"baseline_session": "traces/clean", "input_session": "traces/fault",
                                               "window_size_s": 10, "anomaly": {"time_range_seconds": "600-890"}}))
    res = evaluate_run(run, "mahalanobis_node_ledoit_wolf", threshold="quantile", repo_root=tmp_path)
    assert res["top_node_overall"] == "/controller"
    assert res["n_predicted_anomaly_windows"] >= 25
    assert res["n_detected_segments"] >= 1 and res["fpr"] < 0.1
