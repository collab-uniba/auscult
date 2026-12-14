#!/usr/bin/env python3
"""Tests of the ANTI-POSITION protocol of the injector (2026-08-17).

Why it exists. The protocol of 16/8 and its repeatability repair had been
checked by hand, launching the injector three times and comparing the JSONs: no
automatic test covered them, so the 581 tests of the suite passed identically
even with the defect inside. This file puts under test the three things that,
if they broke, would be found out after the campaign is over:

  1. the SAME seed gives the SAME plan, in all three modes, byte for byte.
     It is the repeatability the paper declares. The real defect, measured on
     16/8, lived only in economico and fisso, where the wait depends on the
     0-200 jitter nobody seeded: a test on completo mode alone would not have
     seen it, and that is why all three modes are here.
  2. DIFFERENT seeds give different plans. A pinned draw would pass point 1
     with full marks, and it is the easiest way to "repair" repeatability by
     breaking the experiment.
  3. the default mode comes from the CATALOGUE and from nowhere else, and a
     typo in the catalogue stops everything instead of silently falling back.

Run:
    .venv/bin/python3 -m pytest tests/data -q
"""

from __future__ import annotations

import copy
import json

import pytest
import yaml

from ros2_anomaly.config import CONFIGS_DIR
from ros2_anomaly.injection import anomaly_injector as ai  # noqa: E402

TARGETS_FILE = CONFIGS_DIR / "faults/tiago_pro.yaml"

# The six types of the probe family, that is those the three draws apply to.
# The two twins on a real node are not injector types: they inherit the plan of
# the probe they are paired with, so they are covered by these.
TYPES = ("callback_correlation", "corr_publish_ratio", "corr_cpu_per_message",
         "corr_thread_leak", "corr_broken_link", "cpu_creep")

MODES = ("completo", "economico", "fisso")


@pytest.fixture(scope="module")
def targets() -> dict:
    return yaml.safe_load(TARGETS_FILE.read_text())


def plan(targets: dict, kind: str, mode: str, seed: int,
         lead_s: float = 240.0) -> dict:
    """The plan of one run, as run_block.sh asks for it with --piano-json.

    The state of the draws and of the jitter is per process (one injector
    process = one run), so every call starts again from init_position: it is
    exactly what main() does at every invocation.
    """
    ai._JITTER.update({"seed": None, "u": None, "origine": "",
                       "esplicito": False})
    ai.init_position(mode, targets, kind, seme_master=seed)
    ai._LEAD["s"] = float(lead_s)
    return ai._probe_plan(targets.get(kind, {}) or {})


def fingerprint(p: dict) -> str:
    return json.dumps(p, sort_keys=True)


# ── 1. Repeatability ────────────────────────────────────────────────────────
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", TYPES)
def test_same_seed_same_plan(targets, kind, mode):
    """Three calls with the same seed: three plans identical byte for byte."""
    three = [fingerprint(plan(targets, kind, mode, 20260816)) for _ in range(3)]
    assert three[0] == three[1] == three[2]


@pytest.mark.parametrize("mode", MODES)
def test_wait_repeatable_even_with_jitter(targets, mode):
    """The wait is the same number, not only the plan as a whole.

    It is the defect of 16/8 in its narrowest form: in economico and fisso the
    wait contains the 0-200 jitter, which came from /dev/urandom, and three
    calls gave 704.8 / 668.0 / 803.7 seconds.
    """
    waits = {plan(targets, "corr_broken_link", mode, 4242)["attesa_s"]
             for _ in range(5)}
    assert len(waits) == 1


@pytest.mark.parametrize("mode", MODES)
def test_jitter_seed_comes_from_master(targets, mode):
    p = plan(targets, "corr_broken_link", mode, 4242)
    assert p["baseline_jitter_seed"] == ai._derived_seed(4242, "jitter")
    assert "derivato dal seme master" in p["baseline_jitter_seme_origine"]


def test_explicit_jitter_seed_wins(targets):
    """--jitter-seed keeps winning over the derived seed."""
    ai._JITTER.update({"seed": None, "u": None, "origine": "",
                       "esplicito": False})
    ai._init_jitter(42, esplicito=True)
    ai.init_position("fisso", targets, "corr_broken_link", seme_master=5)
    ai._LEAD["s"] = 240.0
    p = ai._probe_plan(targets.get("corr_broken_link") or {})
    assert p["baseline_jitter_seed"] == 42
    assert p["baseline_jitter_seme_origine"] == "esplicito (--jitter-seed)"


@pytest.mark.parametrize("mode", MODES)
def test_master_always_in_plan(targets, mode):
    """Even with the draws off: it is the only number the run is redone with."""
    p = plan(targets, "corr_broken_link", mode, 777)
    assert p["seme_posizione_master"] == 777


def test_master_written_even_with_protocol_off(targets):
    """Targets without protocollo_posizione: draws off, master anyway."""
    t = copy.deepcopy(targets)
    t.pop("protocollo_posizione", None)
    p = plan(t, "corr_broken_link", "completo", 777)
    assert p["modo_posizione"] == "fisso"
    assert p["posizione_spenta_perche"]
    assert p["seme_posizione_master"] == 777


def test_twins_inherit_the_same_three_draws(targets):
    """The twin on a real node asks for the plan OF THE PROBE with the same seed.

    It is what makes the comparison paired: between the two rows only one thing
    must change, who gets sick.
    """
    a = plan(targets, "cpu_creep", "completo", 20260823)
    b = plan(targets, "cpu_creep", "completo", 20260823)
    for k in ("attesa_s", "durata_degrado_s", "coda_s"):
        assert a[k] == b[k]


# ── 2. Randomness is not dead ───────────────────────────────────────────────
@pytest.mark.parametrize("mode", MODES)
def test_different_seeds_different_plans(targets, mode):
    """Twenty seeds, twenty distinct waits: the draw is not pinned."""
    waits = {plan(targets, "corr_broken_link", mode, s)["attesa_s"]
             for s in range(1, 21)}
    assert len(waits) == 20


def test_in_completo_all_three_move(targets):
    samples = [plan(targets, "corr_broken_link", "completo", s)
               for s in range(1, 21)]
    for key in ("attesa_s", "durata_degrado_s", "coda_s"):
        assert len({c[key] for c in samples}) == 20


def test_in_economico_only_the_tail_moves(targets):
    """The degradation duration stays the declared one: it is the recipe."""
    samples = [plan(targets, "corr_broken_link", "economico", s)
               for s in range(1, 21)]
    assert len({c["coda_s"] for c in samples}) == 20
    assert len({c["durata_degrado_s"] for c in samples}) == 1


def test_draws_stay_in_declared_intervals(targets):
    intervals = ai.position_intervals(targets, "corr_broken_link")
    for s in range(1, 201):
        p = plan(targets, "corr_broken_link", "completo", s)
        for name, key in (("attesa", "attesa_s"),
                          ("durata", "durata_degrado_s"),
                          ("coda", "coda_s")):
            lo, hi = intervals[name]
            assert lo <= p[key] <= hi, (name, s, p[key])


# ── 3. The default mode lives in ONE place only ─────────────────────────────
def test_catalog_declares_completo(targets):
    assert targets["protocollo_posizione"]["modo_predefinito"] == "completo"
    assert ai.default_mode(targets) == "completo"


def test_catalog_rules_even_when_it_says_otherwise(targets):
    t = copy.deepcopy(targets)
    t["protocollo_posizione"]["modo_predefinito"] = "economico"
    assert ai.default_mode(t) == "economico"


def test_typo_in_catalog_stops_everything(targets):
    """No silent choice in place of whoever wrote the yaml."""
    t = copy.deepcopy(targets)
    t["protocollo_posizione"]["modo_predefinito"] = "compelto"
    with pytest.raises(ValueError, match="compelto"):
        ai.default_mode(t)


def test_without_key_falls_back_to_completo(targets):
    t = copy.deepcopy(targets)
    t["protocollo_posizione"].pop("modo_predefinito", None)
    assert ai.default_mode(t) == ai.DEFAULT_POSITION_MODE == "completo"


def test_empty_targets_falls_back_without_exploding():
    assert ai.default_mode({}) == "completo"


# ── 4. The minimum constraints stay constraints ─────────────────────────────
def test_interval_below_minimum_is_rejected(targets):
    t = copy.deepcopy(targets)
    t["protocollo_posizione"]["attesa_s"] = [120, 1500]
    t.get("corr_broken_link", {}).pop("protocollo_posizione", None)
    with pytest.raises(ValueError, match="attesa_s"):
        ai.init_position("completo", t, "corr_broken_link", seme_master=1)


def test_tail_beyond_survival_is_rejected(targets):
    t = copy.deepcopy(targets)
    t["protocollo_posizione"]["coda_s"] = [60, 100000]
    t.get("corr_broken_link", {}).pop("protocollo_posizione", None)
    with pytest.raises(ValueError, match="coda_s"):
        ai.init_position("completo", t, "corr_broken_link", seme_master=1)
