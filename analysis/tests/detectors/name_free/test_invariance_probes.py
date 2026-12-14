"""The probe of the fit sampling of the invariance check runs on the namespace that its main builds."""
import types

from ros2_anomaly.detectors.name_free.invariance_check import probe_fit_sampling


def test_the_fit_sampling_probe_runs_and_finds_the_same_positions():
    out = probe_fit_sampling(types.SimpleNamespace(role="cascade", min_peers=10, max_rows_fit=50, seeds=[0]))
    assert out["ceiling"] == 50
    assert out["identical_positions_between_two_calls"] is True
