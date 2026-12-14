"""The order of the launch code: machines, datasets and source sets sorted by the ranks of the names the launch
wrote, not by the public names."""
import pytest

from ros2_anomaly.orchestration.launch import perimeter as P
from ros2_anomaly.orchestration.launch import transfer as T


def test_machine_order_is_the_order_of_the_launch_and_of_the_evaluation_core():
    assert P.MACHINE_ORDER == ("tiago", "tiago_pro", "simulation")
    area = pytest.importorskip("ros2_anomaly.evaluation.area")
    assert tuple(area.MACHINES) == P.MACHINE_ORDER


def test_dataset_order_is_the_order_of_the_launch():
    assert sorted(P.LAUNCH_DATASETS, key=P.dataset_key) == ["tiago", "two_robots", "tiago_pro", "simulation", "all_three"]


def test_transfer_sources_in_the_order_of_the_launch():
    assert T.SOURCES == ["tiago", "tiago+tiago_pro", "tiago_pro", "simulation", "simulation+tiago",
                         "simulation+tiago_pro"]


def test_configurations_and_their_keys_with_the_rule_in_the_order_of_the_launch():
    # the launch sorted the keys configuration|rule as strings: a configuration whose name is the start of another
    # one comes after it there, and before it where the configurations are sorted alone
    plain = ["gradient_boosted_trees", "gradient_boosted_trees@two_robots", "gradient_boosted_trees@all_three"]
    assert sorted(reversed(plain), key=P.configuration_key) == plain
    keys = [c + "|" + r for c in plain for r in ("S", "K23")]
    assert sorted(keys, key=P.configuration_rule_key) == [
        "gradient_boosted_trees@two_robots|K23", "gradient_boosted_trees@two_robots|S",
        "gradient_boosted_trees@all_three|K23", "gradient_boosted_trees@all_three|S",
        "gradient_boosted_trees|K23", "gradient_boosted_trees|S"]


def test_the_joined_order_holds_the_same_configurations():
    from ros2_anomaly.data import name_order
    assert set(name_order.ranks("configurations_joined")) == set(name_order.ranks("configurations"))


def test_names_the_launch_did_not_have_sort_after_its_names_by_name():
    assert sorted(["zeta", "simulation", "alpha", "tiago"], key=P.machine_key) == ["tiago", "simulation", "alpha", "zeta"]
    assert sorted(["b|S", "gradient_boosted_trees|S", "a|S"], key=P.configuration_rule_key) == [
        "gradient_boosted_trees|S", "a|S", "b|S"]
    assert sorted(["new", "all_three", "tiago"], key=P.dataset_key) == ["tiago", "all_three", "new"]


def test_schemes_calibration_sources_and_score_files_in_the_order_of_the_launch():
    assert sorted(["inner", "outer"], key=P.scheme_key) == ["outer", "inner"]
    assert sorted(["source", "target_fcal", "target"], key=P.calibration_source_key) == [
        "target", "target_fcal", "source"]
    files = ["m__simulation__v1_launch.npz", "m__tiago_pro__v1_launch.npz", "m__tiago__fa0-1-2__v1_launch.npz",
             "m__tiago__fa0-1-2-3__v1_launch.npz", "m__tiago.npz"]
    assert sorted(files, key=P.score_file_key) == [
        "m__tiago.npz", "m__tiago__fa0-1-2-3__v1_launch.npz", "m__tiago__fa0-1-2__v1_launch.npz",
        "m__tiago_pro__v1_launch.npz", "m__simulation__v1_launch.npz"]


def test_groups_of_a_groupby_in_the_order_of_the_launch():
    pd = pytest.importorskip("pandas")
    d = pd.DataFrame(dict(conf=["gradient_boosted_trees|S", "gradient_boosted_trees@two_robots|S"] * 2,
                          machine=["simulation", "simulation", "tiago", "tiago"], v=[1, 2, 3, 4]))
    got = [k for k, _ in P.launch_order_groups(d.groupby(["conf", "machine"]), [P.configuration_rule_key, P.machine_key])]
    assert got == [("gradient_boosted_trees@two_robots|S", "tiago"), ("gradient_boosted_trees@two_robots|S", "simulation"),
                   ("gradient_boosted_trees|S", "tiago"), ("gradient_boosted_trees|S", "simulation")]
