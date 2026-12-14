"""The order tables of the names of the launch (configs/schema/order_<list>.tsv)."""

import random
import re

import pytest

from ros2_anomaly.data import name_order, names

FINGERPRINT_TAIL = re.compile(r"(.+?)(_[0-9a-f]{8,})")
CONFIGURATION = re.compile(r"(?P<model>[^#@]+?)(?P<fingerprint>#[0-9a-f]{6,})?(?P<at>@[A-Za-z0-9_]+)?"
                           r"(?P<variant>__[A-Za-z0-9]+)?")


@pytest.mark.parametrize("list_name", name_order.LISTS)
def test_every_table_ranks_distinct_ascii_names_from_zero(list_name):
    r = name_order.ranks(list_name)
    assert r and sorted(r.values()) == list(range(len(r)))
    assert all(n.isascii() and n == n.strip() and "\t" not in n for n in r)


def test_the_configurations_are_public_models_with_their_suffixes():
    models, datasets = names.public_names("model"), names.public_names("dataset")
    for n in name_order.ranks("configurations"):
        m = CONFIGURATION.fullmatch(n)
        assert m, n
        base = m["model"]
        if base not in models:
            t = FINGERPRINT_TAIL.fullmatch(base)
            assert t and t.group(1) in models, n
        if m["at"]:
            assert m["at"][1:] in datasets or m["at"][1:].isascii(), n


def test_the_models_are_the_public_models():
    """Every public model has a rank and nothing else has one, so a model outside the table stops the sort."""
    assert set(name_order.ranks("models")) == set(names.public_names("model"))


def test_an_order_row_of_a_model_must_map_to_a_public_model(tmp_path, monkeypatch):
    model = sorted(names.public_names("model"))[0]
    table = tmp_path / "legacy.tsv"
    table.write_text("kind\tlegacy_name\tpublic_name\twhere\tnote\n"
                     f"order_models\told_a\t{model}\tx\t\n"
                     "order_models\told_b\tnot_a_public_model\tx\t\n", encoding="utf-8")
    monkeypatch.setenv(names.LEGACY_ENV, str(table))
    names.clear_cache()
    try:
        with pytest.raises(ValueError, match="not a public name"):
            names.legacy_rows()
    finally:
        monkeypatch.delenv(names.LEGACY_ENV)
        names.clear_cache()


def test_runs_boots_folds_and_rules_have_the_public_form():
    for n in name_order.ranks("runs"):
        assert names.BLOCK_FOLDER_RE.fullmatch(n.split("__")[0]), n
        assert names.run_name(n) == n, n
    for list_name in ("boots", "folds"):
        assert all(re.fullmatch(r"boot_\d+", n) for n in name_order.ranks(list_name))
    assert all(re.fullmatch(r"[A-Z][A-Z0-9]*", n) for n in name_order.ranks("rules"))


@pytest.mark.parametrize("list_name", name_order.LISTS)
def test_frozen_sorted_gives_back_the_order_of_the_table(list_name):
    order = list(name_order.ranks(list_name))
    sample = random.Random(20261127).sample(order, min(40, len(order)))
    assert name_order.frozen_sorted(list_name, sample) == [n for n in order if n in set(sample)]


def test_a_name_outside_the_table_stops_the_sort():
    with pytest.raises(name_order.UnknownOrderName):
        name_order.frozen_sorted("configurations", ["no_such_configuration"])
    with pytest.raises(ValueError):
        name_order.table_file("no_such_list")


@pytest.mark.parametrize("list_name", name_order.LISTS)
def test_the_tables_come_back_from_the_private_name_table(list_name):
    if not names.has_legacy_names():
        pytest.skip("the private name table (AUSCULT_LEGACY_NAMES) is not here")
    assert name_order.from_private_table(list_name) == list(name_order.ranks(list_name))


def test_the_private_rows_rank_by_the_legacy_name(tmp_path, monkeypatch):
    table = tmp_path / "legacy.tsv"
    table.write_text("kind\tlegacy_name\tpublic_name\twhere\tnote\n"
                     "order_rules\tb\tz\tx\t\n"
                     "order_rules\ta\ty\tx\t\n", encoding="utf-8")
    monkeypatch.setenv(names.LEGACY_ENV, str(table))
    names.clear_cache()
    try:
        assert name_order.from_private_table("rules") == ["y", "z"]
    finally:
        monkeypatch.delenv(names.LEGACY_ENV)
        names.clear_cache()


def test_a_configuration_ranks_by_its_whole_legacy_string(tmp_path, monkeypatch):
    """The launch sorted the whole configuration string, so «abc2» comes before «abc@set_a» although the model «abc»
    comes before the model «abc2»: a rank per piece (model, fingerprint, training) would not give the same order."""
    rows = [("abc@set_b", "zz@all_three"), ("abc2", "zz_two"), ("abc", "zz"), ("abc@set_a", "zz@two_robots"),
            ("abc#0123456789", "zz#0123456789")]
    table = tmp_path / "legacy.tsv"
    table.write_text("kind\tlegacy_name\tpublic_name\twhere\tnote\n"
                     + "".join(f"order_configurations\t{old}\t{new}\tx\t\n" for old, new in rows), encoding="utf-8")
    monkeypatch.setenv(names.LEGACY_ENV, str(table))
    names.clear_cache()
    try:
        order = name_order.from_private_table("configurations")
    finally:
        monkeypatch.delenv(names.LEGACY_ENV)
        names.clear_cache()
    assert order == ["zz", "zz#0123456789", "zz_two", "zz@two_robots", "zz@all_three"]
    assert order != sorted(order)


def test_the_joined_configurations_rank_by_the_legacy_name_followed_by_the_bar(tmp_path, monkeypatch):
    """The selection sorted keys configuration|rule as whole strings: the bar comes after every character of a name,
    so «abc» comes after «abc2» and «abc@set_a» there, and before them in the order of the configurations."""
    rows = [("abc", "zz"), ("abc2", "zz_two"), ("abc@set_a", "zz@two_robots")]
    table = tmp_path / "legacy.tsv"
    table.write_text("kind\tlegacy_name\tpublic_name\twhere\tnote\n"
                     + "".join(f"order_configurations\t{old}\t{new}\tx\t\n" for old, new in rows), encoding="utf-8")
    monkeypatch.setenv(names.LEGACY_ENV, str(table))
    names.clear_cache()
    try:
        joined, plain = name_order.from_private_table("configurations_joined"), name_order.from_private_table("configurations")
    finally:
        monkeypatch.delenv(names.LEGACY_ENV)
        names.clear_cache()
    assert joined == ["zz_two", "zz@two_robots", "zz"]
    assert plain == ["zz", "zz_two", "zz@two_robots"]
    assert sorted(f"{old}|S" for old, _ in rows) == [f"{old}|S" for old in ("abc2", "abc@set_a", "abc")]


def test_the_joined_configurations_are_the_configurations():
    assert set(name_order.ranks("configurations_joined")) == set(name_order.ranks("configurations"))


def test_the_run_seeds_are_integers_for_the_runs_of_the_order_table():
    seeds = name_order.run_seeds()
    assert set(seeds) == set(name_order.ranks("runs"))
    assert all(isinstance(c, int) and 0 <= c < 2 ** 32 for c in seeds.values())
    run = next(iter(seeds))
    assert name_order.frozen_seed(run) == seeds[run]
    with pytest.raises(name_order.UnknownOrderName):
        name_order.frozen_seed("no_such_run")


def test_the_run_seeds_come_back_from_the_private_name_table():
    if not names.has_legacy_names():
        pytest.skip("the private name table (AUSCULT_LEGACY_NAMES) is not here")
    assert name_order.seeds_from_private_table() == name_order.run_seeds()


def test_a_seed_is_the_crc32_of_the_legacy_run_key(tmp_path, monkeypatch):
    import zlib
    table = tmp_path / "legacy.tsv"
    table.write_text("kind\tlegacy_name\tpublic_name\twhere\tnote\n"
                     "order_runs\told_key\tnew_key\tx\t\n", encoding="utf-8")
    monkeypatch.setenv(names.LEGACY_ENV, str(table))
    names.clear_cache()
    try:
        assert name_order.seeds_from_private_table() == {"new_key": zlib.crc32(b"old_key")}
    finally:
        monkeypatch.delenv(names.LEGACY_ENV)
        names.clear_cache()
