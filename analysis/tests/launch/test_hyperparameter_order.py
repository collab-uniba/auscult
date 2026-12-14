"""The order of the hyperparameters of each model: the table holds the hyperparameters of the catalogue, and the code
that writes or expands them sorts them with it."""
import yaml

from ros2_anomaly.config import CONFIGS_DIR
from ros2_anomaly.orchestration import plan
from ros2_anomaly.orchestration.launch import perimeter

CATALOGUE = yaml.safe_load((CONFIGS_DIR / "models" / "catalogue.yaml").read_text(encoding="utf-8"))["models"]


def _keys(entry: dict) -> list:
    out = []
    for section in ("grid", "fixed"):
        for k in entry.get(section) or {}:
            if k not in out:
                out.append(k)
    return out


def test_the_table_holds_the_hyperparameters_of_every_model_that_has_any():
    table = perimeter.hyperparameter_ranks()
    with_some = {e["id"]: set(_keys(e)) for e in CATALOGUE if _keys(e)}
    assert set(table) == set(with_some), sorted(set(table) ^ set(with_some))
    for model, ranks in table.items():
        assert set(ranks) == with_some[model], model


def test_the_key_puts_the_listed_names_first_by_rank_then_the_others_by_name():
    key = perimeter.hyperparameter_key("name_free_masked_autoencoder_shared")
    listed = sorted(perimeter.hyperparameter_ranks()["name_free_masked_autoencoder_shared"], key=key)
    assert listed.index("latent") < listed.index("lr") < listed.index("hidden")
    assert sorted(["zz", "hidden", "aa", "lr"], key=key) == ["lr", "hidden", "aa", "zz"]
    bare = perimeter.hyperparameter_key("masked_autoencoder_shared")
    assert sorted(listed, key=bare) == listed
    assert sorted(["b", "a"], key=perimeter.hyperparameter_key("no_such_model")) == ["a", "b"]
    # the meter placeholder of the plan: after the names that start with a capital letter, before the others
    assert sorted(["latent", "__meter", "L", "lr"], key=key) == ["L", "__meter", "latent", "lr"]
    deep = perimeter.hyperparameter_key("name_free_siamese_network")
    assert sorted(["dim", "approach", "__meter"], key=deep)[0] == "__meter"
    single = perimeter.hyperparameter_key("name_free_pca")
    assert sorted(["__meter", "VARIANCE_PCA"], key=single) == ["VARIANCE_PCA", "__meter"]


def test_the_items_of_the_command_line_follow_the_order_of_the_model():
    hyper = {"hidden": 64, "latent": 16, "lr": 0.001}
    items = perimeter.hyperparameter_items("name_free_masked_autoencoder_shared", hyper)
    assert [k for k, _ in items] == ["latent", "lr", "hidden"]


def test_the_plan_expands_the_grid_in_the_order_of_the_model():
    checked = 0
    for entry in CATALOGUE:
        grid = entry.get("grid") or {}
        if len(grid) < 2 or entry["id"] in plan.ALIAS:
            continue
        key = perimeter.hyperparameter_key(entry["id"])
        if entry["id"] not in plan.EXPANDERS:
            assert list(plan._expand_generic(grid, entry["id"])[0]) == sorted(grid, key=key), entry["id"]
        rows = plan.oat_combinations(entry)
        moved = [next(k for k in grid if k in r and k in rows[0] and r[k] != rows[0][k]) for r in rows[1:]
                 if any(k in r and k in rows[0] and r[k] != rows[0][k] for k in grid)]
        ranks = [key(k) for k in moved]
        assert ranks == sorted(ranks), entry["id"]
        checked += 1
    assert checked > 10
