"""The names of the detectors in the paper."""

from ros2_anomaly.reports import paper_names


def test_paper_names_of_the_detectors():
    assert paper_names.paper_name("ridge_cost_on_work_top5") == ("Ridge regression", "cost given work; top-5 nodes")
    assert paper_names.fitted_on("gradient_boosted_trees") == "labels" and paper_names.group("gradient_boosted_trees") == "Supervised"
    assert paper_names.name_free("name_free_quantile_depth_max") and not paper_names.name_free("dense_autoencoder")
    assert all(len(v) == 7 and v[2] in (None, *paper_names.GROUPS) for v in paper_names.DETECTORS.values())
    assert len({(v[0], v[1]) for v in paper_names.DETECTORS.values()}) == len(paper_names.DETECTORS)
