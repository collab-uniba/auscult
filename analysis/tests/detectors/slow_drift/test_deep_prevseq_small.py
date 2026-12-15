"""The sequential forecaster on a training set smaller than one batch. Version 1.1.0 stopped there with a NameError at
the second epoch; it now stops with the reason. Any training set of at least one batch trains as before."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ros2_anomaly.detectors.slow_drift.deep_prevseq import SequentialForecast  # noqa: E402


def test_fewer_sequences_than_one_batch_stop_with_the_reason():
    model = SequentialForecast(epochs=2, batch=64)
    x = np.random.default_rng(0).normal(size=(8, 30, 13)).astype(np.float32)
    with pytest.raises(ValueError, match="fewer than one batch"):
        model.fit(x)
