"""The window stride of a Slow Drift score file: written under the key stride of the info and read from there.

A Slow Drift file carries one row every `stride` windows and the meter reads the stride from the info. A Slow Drift
file whose info has no stride, or gives it under another key, is refused instead of being read with a stride of one;
the files of the other arms keep a stride of one when they do not give it.
"""
import numpy as np
import pytest

from ros2_anomaly.evaluation import event_metrics
from ros2_anomaly.orchestration.launch import transfer
from tests.launch import synthetic_launch as S


def _segments(**info):
    rows, man = S.synthetic_run("run_a", "saturate_cpu", n=60, a=200.0, b=400.0, clean=0.1, fault=0.9)
    return event_metrics.segments(S.merge([rows]), dict(S.INFO, file="x", **info), {"run_a": man})


def test_slow_drift_rows_last_the_stride_of_the_info():
    seg = [s for s in _segments(arm="slow_drift", stride=5) if not s["base"]]
    assert seg and all(s["row_duration_s"] == 5 * event_metrics.WINDOW_S for s in seg)


def test_slow_drift_file_without_stride_is_refused():
    with pytest.raises(KeyError):
        _segments(arm="slow_drift")
    with pytest.raises(KeyError):
        _segments(arm="slow_drift", step=5)


def test_other_arms_keep_a_stride_of_one():
    seg = [s for s in _segments(arm="step") if not s["base"]]
    assert seg and all(s["row_duration_s"] == event_metrics.WINDOW_S for s in seg)


def test_transfer_keeps_the_stride(tmp_path):
    d = {"run": np.array(["r"] * 3), "window_id": np.arange(3), "score": np.zeros(3),
         "grid_alarms": np.zeros((3, 2), bool), "grid_thresholds": np.ones(2), "stride": 5}
    f = tmp_path / "sd.npz"
    transfer.save_sd(f, d)
    assert transfer.read_sd(f)["stride"] == 5
