"""The lead of the warnings on the near death of the saturations, on synthetic extended tables, against the tables
written by the code that produced the numbers of the work: the lead per model, procedure, machine and point, and the
reading at equal false alarms."""
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation import saturation_lead as S
from ros2_anomaly.reproduce import drift as D

DATA = Path(__file__).resolve().parent / "data" / "lead"
MODELS = pd.DataFrame(dict(model_id=["m_b", "m_a"]))     # the order of the models of the stage


def test_lead_per_model_as_the_frozen_tables(reference):
    lead, equal = D.lead_tables(MODELS, DATA, D.PROCEDURES)
    # byte for byte on the reference machine, every number within the tolerance elsewhere (tests/conftest.py)
    reference.text("lead_expected.csv", lead.to_csv(index=False), (DATA / "lead_expected.csv").read_text())
    reference.text("lead_equal_expected.csv", equal.to_csv(index=False), (DATA / "lead_equal_expected.csv").read_text())
    assert tuple(lead.columns) == S.LEAD_COLUMNS


def test_machines_follow_the_frozen_order():
    lead, _ = D.lead_tables(MODELS, DATA, D.PROCEDURES)
    first = lead[(lead.model == "m_b") & (lead.procedure == "fixed_thresholds")].machine.drop_duplicates().tolist()
    assert first == ["tiago", "tiago_pro", "simulation"]


def test_a_lead_shorter_than_ten_minutes_is_not_warned_10min():
    e = pd.DataFrame(dict(repetition=[0, 0], machine=["tiago", "tiago"], event=[True, True], clean_rows=[36, 36],
                          start_s=[0.0, 0.0], t_near_death=[3000.0, 3000.0],
                          **{f"false_episodes_{p}": [0.0, 1.0] for p in S.POINT_LABELS},
                          **{f"lead_{p}": [599.0, 600.0] for p in S.POINT_LABELS},
                          **{f"calibration_rate_{p}": [1.0, np.nan] for p in S.POINT_LABELS}))
    rows = S.lead_rows(e, "m", "fixed_thresholds")
    assert [r["warned_10min"] for r in rows] == [1.0] * 4 and [r["warned_5min"] for r in rows] == [2.0] * 4
    assert rows[0]["median_lead_min"] == 10.0
    assert np.isclose(rows[0]["chance_warned_10min"], 1 - np.exp(-2400.0 / 3600.0))
    assert rows[0]["false_alarms_per_hour"] == 1.0 / (72 * 10.0 / 3600.0)


def test_rate_at_thresholds_of_the_fixed_thresholds():
    clean = [np.array([0.0, 1.0, 2.0, 3.0, 4.0]), np.array([1.0, 5.0])]
    rates = S.rate_at_thresholds(clean, "S", [2.5, np.inf, -1.0], 0.0)
    cand, rate = S.candidate_rates(clean, "S", 0.0)
    assert rates == [float(rate[np.searchsorted(cand, 2.5)]), 0.0, float(rate[0])]
