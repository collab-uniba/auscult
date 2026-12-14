"""The word null in the tables of the meter (the role of the null models and the null model) stays a word for every
reader of those tables: selection.py, the family A filter and the checks before the selection."""
import pandas as pd

from ros2_anomaly.orchestration.launch import meter as LM
from ros2_anomaly.orchestration.launch import selection as S
from ros2_anomaly.orchestration.launch import selection_filters as F


def table(tmp_path):
    f = tmp_path / "launch_meter_per_judgement.csv"
    f.write_text("configuration,model,selection_role,cost_s,error\n"
                 "null,null,null,1.5,\n"
                 "zero,zero,null,,\n"
                 "cusum,cusum,candidate,nan,NULL\n")
    return f


def test_pandas_alone_loses_the_word(tmp_path):
    t = pd.read_csv(table(tmp_path))
    assert t.selection_role.isna().sum() == 2 and t.model.isna().sum() == 1


def test_the_readers_keep_the_word_and_the_missing_values(tmp_path):
    f = table(tmp_path)
    for t in (LM.read_table(f), S.read([f]), F.read([f])):
        assert list(t.selection_role) == ["null", "null", "candidate"]
        assert list(t.model) == ["null", "zero", "cusum"]
        assert t.cost_s.isna().tolist() == [False, True, True]
        assert t.error.isna().all()
