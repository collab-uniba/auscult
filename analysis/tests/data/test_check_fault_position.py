"""The position checker: its outputs carry public names, its manifest reading stops on a name that is not public, and
the names of the recording schema of the injector come only from the private table."""

import json

import numpy as np
import pytest

from ros2_anomaly.data import check_fault_position as cfp
from ros2_anomaly.data import names


@pytest.fixture(autouse=True)
def public_names_only(monkeypatch):
    monkeypatch.delenv(names.LEGACY_ENV, raising=False)
    names.clear_cache()
    yield
    names.clear_cache()


def _labels(n_runs=8, seed=3):
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n_runs):
        n = int(rng.integers(80, 200))
        a = int(rng.integers(10, n - 40))
        y = np.zeros(n, dtype=int)
        y[a:a + int(rng.integers(5, 30))] = 1
        out[f"00__{i:03d}_corr_broken_link"] = (y, f"block{i % 3:02d}")
    return out


def test_the_written_geometry_has_public_columns():
    outcome = cfp.judge(_labels(), cfp.ORACLE_THRESHOLD)
    vocab = names.public_names("output_key")
    for c in outcome["geometry"].columns:
        assert c in vocab, c
    assert [c["name"] for c in outcome["criteria"]][0] == "(1) position"
    assert set(outcome["floors"]) == {"stopwatch", "null", "fraction_oracle_loo", "tail_oracle_loo", "n_folds"}


def test_the_geometry_mode_writes_public_columns(tmp_path, capsys):
    rows = ["run_id,terreno,fold,n_finestre,onset_ordinale,fine_ordinale"]
    for i in range(6):
        rows.append(f"r{i},r1_corr,block{i % 3},{100 + 10 * i},{20 + 5 * i},{40 + 5 * i}")
    geometry = tmp_path / "posizione_segmenti.csv"
    geometry.write_text("\n".join(rows) + "\n")
    out = tmp_path / "geo.csv"
    cfp.main(["--geometry", str(geometry), "--csv", str(out)])
    header = out.read_text().splitlines()[0].split(",")
    assert header == ["key", "fold", "n_windows", "onset", "end", "segment_windows", "start_fraction",
                      "windows_after_end", "prevalence"]
    assert "position check" in capsys.readouterr().out


def test_the_negative_control_reads_the_manifest_by_public_names(tmp_path):
    sessions = {f"2026-01-01_block90{i}__baseline": {} for i in range(3)}
    sessions["2026-01-01_block900__baseline__pre"] = {}
    (tmp_path / "manifest.json").write_text(json.dumps({"sessions": sessions, "runs": {}}))
    assert cfp.negative_control(tmp_path).startswith("only 3 recordings without a fault (3 fixed-length baselines)")
    (tmp_path / "manifest.json").write_text(json.dumps({"not_a_dataset_key": {}}))
    with pytest.raises(names.UnknownName):
        cfp.negative_control(tmp_path)


def test_the_names_of_the_injector_need_the_private_table():
    with pytest.raises(names.UnknownName):
        cfp.schema2("value", "complete")
    with pytest.raises(names.UnknownName):
        cfp.overt_faults_from_catalog({"a_fault": {"famiglia": "franco_nodo_vero"}})
    assert set(cfp.POSITION_MODES) <= names.public_names("field_value")
    assert {label for label, _ in cfp.DIMENSIONS} <= names.public_names("seed_label")
