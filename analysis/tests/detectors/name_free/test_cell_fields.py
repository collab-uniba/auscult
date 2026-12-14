"""The fields that the rank of the culprit fills are columns of the cell file of the name-free executor."""
from ros2_anomaly.detectors.name_free.run_name_free import CELL_FIELDS, RANK_FIELDS


def test_every_rank_field_is_a_column_of_the_cell_file():
    filled = [name for names in RANK_FIELDS.values() for name in names]
    assert len(filled) == len(set(filled)) == 9
    assert set(filled) <= set(CELL_FIELDS), sorted(set(filled) - set(CELL_FIELDS))


def test_the_three_ranking_columns_are_node_columns():
    from ros2_anomaly.detectors.name_free.run_name_free import NODE_FIELDS
    assert list(RANK_FIELDS) == ["score", "delta", "anom_score"]
    assert set(RANK_FIELDS) <= set(NODE_FIELDS)
