"""Reading the tables of the meter (launch_meter_per_run.csv, launch_meter_per_judgement.csv and their checked and
filtered copies).

The role of the null models and the null model itself are the word null, which pandas reads as a missing value by
default: the tables of the meter are read with NA_VALUES of evaluation/launch_extracts.py, the default missing values of
pandas without that word, the one list every reader of these tables uses.
"""
from __future__ import annotations

import pandas as pd

from ros2_anomaly.evaluation.launch_extracts import NA_VALUES


def read_table(source, **kwargs) -> pd.DataFrame:
    """pandas.read_csv with NA_VALUES as the only missing values, so that the word null stays a word."""
    return pd.read_csv(source, na_values=list(NA_VALUES), keep_default_na=False, **kwargs)
