#!/usr/bin/env python3
"""Tests of the OVERT FAULTS ON A REAL NODE.

Why it exists. The twin-arm work site had left it written, in black and white,
that no automatic test covered the position protocol and that the 581 tests of
the suite passed identically even with the jitter defect inside. Here the
things are put under test that, if they broke, would be found out at the end
of the campaign, that is after spending the machine time:

  1. the types exist in the catalogue, with a target, a mechanism and the
     three draw intervals, and the target is NOT in the list of the 23
     forbidden ones of the degrader (a type declared without a target keeps
     its placeholder, so that the preflight fails);
  2. the minimum duration of their family (15 s) holds ONLY for them: whoever
     lowers the duration of a probe keeps being stopped at 200 s;
  3. the three draws really arrive, are repeatable with the seed and fall
     inside the declared intervals;
  4. the plan of an overt fault can NOT be requested by mistake with a typo,
     and a type that the injector cannot inject cannot be injected;
  5. they do NOT have tipo_anomalia_nel_log, and it is on purpose: giving
     it to them would let them into the dataset mixed into the row of a probe;
  6. the efficacy measurement of the degrader fits INSIDE the shortest
     duration that can be drawn, otherwise the injection lasts longer than the
     manifest declares.

Run:
    .venv/bin/python3 -m pytest tests/data -q
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ros2_anomaly.config import CONFIGS_DIR
from ros2_anomaly.injection import anomaly_injector as ai  # noqa: E402

TARGETS_PATH = CONFIGS_DIR / "faults/tiago_pro.yaml"
DEGRADER_MECHANISMS = {"fame_cpu", "congelamenti", "pressione_memoria",
                       "declassamento_priorita", "ritardo_messaggi"}


@pytest.fixture(scope="module")
def targets() -> dict:
    return yaml.safe_load(TARGETS_PATH.read_text())


# The overt faults of the catalogue with a target: the four of the first block and the two added after it (memory
# pressure and priority demotion). The lifecycle type is declared without a target on purpose (DA_SCEGLIERE: the
# preflight fails until the census on the robot chooses the node), and no run of the campaign has it.
OVERT_WITH_TARGET = {"cpu_impulso_nodo_vero", "cpu_gradino_nodo_vero", "congelamento_nodo_vero",
                     "strozzatura_rete_nodo_vero", "pressione_memoria_nodo_vero", "declassamento_nodo_vero"}
DECLARED_WITHOUT_TARGET = {"ciclo_di_vita_disattivato"}
NO_TARGET_YET = "DA_SCEGLIERE"


@pytest.fixture(scope="module")
def overt(targets) -> list[str]:
    """The overt FAULTS with a target.

    The family `franco_nodo_vero` also contains the shams (`finta_nodo_vero` and
    `finta_pressione_memoria_nodo_vero`), which are recorded the same way but
    are not faults: they are the negative controls, they have no segment and do
    not enter these tests, which are about injections. Their tests are in
    test_first_block.py. A type declared without a target does not enter either.
    """
    return sorted(k for k, v in targets.items()
                  if isinstance(v, dict)
                  and v.get("famiglia") == "franco_nodo_vero"
                  and not v.get("finta")
                  and v.get("nodo") != NO_TARGET_YET)


# ── (1) the catalogue ──────────────────────────────────────────────────────

def test_the_overt_faults_with_a_target(overt):
    assert set(overt) == OVERT_WITH_TARGET, overt


def test_a_type_without_a_target_keeps_the_placeholder(targets):
    """The preflight must fail loudly on a type whose node is not chosen yet, instead of recording a silent target."""
    for t in DECLARED_WITHOUT_TARGET:
        assert targets[t]["famiglia"] == "franco_nodo_vero", t
        assert targets[t]["nodo"] == NO_TARGET_YET and targets[t]["nodo_riserva"] == NO_TARGET_YET, t


def test_every_overt_fault_has_target_mechanism_and_intervals(targets, overt):
    for t in overt:
        cfg = targets[t]
        assert cfg.get("nodo", "").startswith("/"), t
        assert cfg.get("nodo_riserva", "").startswith("/"), t
        assert cfg.get("meccanismo") in DEGRADER_MECHANISMS, t
        pp = cfg.get("protocollo_posizione") or {}
        for key in ("attesa_s", "durata_s", "coda_s"):
            assert key in pp, (t, key)
            a, b = pp[key]
            assert a < b, (t, key)


def test_the_target_is_not_among_the_forbidden(targets, overt):
    """The real defence is the dry run of the degrader in the preflight.

    This test is the second net and serves a precise case: someone changes the
    `nodo` key in the catalogue, the preflight rejects it only on the evening
    of the recording, and meanwhile the block has been planned.
    """
    origin = importlib.util.find_spec(
        "ros2_anomaly.injection.real_node_degradation").origin
    source = Path(origin).read_text()
    inside = source.split("VIETATI = (", 1)[1].split(")", 1)[0]
    forbidden = [r.strip().strip('",') for r in inside.splitlines()
                 if r.strip().startswith('"')]
    assert len(forbidden) >= 20, "the list of forbidden names was not read"
    for t in overt:
        for key in ("nodo", "nodo_riserva"):
            node = targets[t][key]
            hit = [v for v in forbidden if v in node]
            assert not hit, (t, key, node, hit)


def test_overt_faults_have_no_tipo_anomalia_nel_log(targets, overt):
    """It is the most delicate decision of this work site, and it must be defended.

    The two twins write in the log the name of the probe they are paired with,
    because they are the same anomaly on another arm. An overt fault does not:
    it would give a 30-second load the name of a twenty-minute slow
    degradation, and the cpu_creep row of the dataset would contain two
    different things. The price is that the dataset builder must list them
    in its simulation evaluation catalogue.
    """
    for t in overt:
        assert "tipo_anomalia_nel_log" not in targets[t], t


# ── (2) the minimum duration of the family ─────────────────────────────────

def test_minimum_duration_only_for_the_overt_family(targets, overt):
    for t in overt:
        m = ai.minimums_per_type(targets[t])
        assert m["durata"] == ai.MIN_OVERT_DURATION_S, t
        # the wait was NOT relaxed
        assert m["attesa"] == ai.MIN_WAIT_S, t
    for t in ("cpu_creep", "corr_broken_link"):
        assert ai.minimums_per_type(targets[t])["durata"] == ai.MIN_DURATION_S, t


def test_a_probe_with_a_short_duration_is_still_refused(targets):
    t = copy.deepcopy(targets)
    t["cpu_creep"]["protocollo_posizione"]["durata_s"] = [15, 90]
    with pytest.raises(ValueError, match="durata_s"):
        ai.init_position("completo", t, "cpu_creep", seme_master=1)


def test_an_overt_fault_with_a_short_duration_is_accepted(targets, overt):
    ai.init_position("completo", targets, overt[0], seme_master=1)
    assert ai._POSITION["attivo"]


def test_an_overt_fault_below_fifteen_seconds_is_refused(targets, overt):
    t = copy.deepcopy(targets)
    t[overt[0]]["protocollo_posizione"]["durata_s"] = [5, 40]
    with pytest.raises(ValueError, match="durata_s"):
        ai.init_position("completo", t, overt[0], seme_master=1)


def test_an_overt_fault_with_a_wait_below_the_minimum_is_refused(targets, overt):
    """The floor of the wait was NOT relaxed for this family."""
    t = copy.deepcopy(targets)
    t[overt[0]]["protocollo_posizione"]["attesa_s"] = [240, 1200]
    with pytest.raises(ValueError, match="attesa_s"):
        ai.init_position("completo", t, overt[0], seme_master=1)


# ── (3) the draws ──────────────────────────────────────────────────────────

def _plan(targets, kind, seed, mode="completo", lead=240.0):
    ai.init_position(mode, targets, kind, seme_master=seed)
    ai._LEAD["s"] = lead
    return ai._probe_plan(targets.get(kind, {}) or {})


def test_the_protocol_switches_on_for_overt_faults(targets, overt):
    for t in overt:
        p = _plan(targets, t, 4242)
        assert p["modo_posizione"] == "completo", t
        assert p["coda_s"] is not None, t
        assert p["posizione_spenta_perche"] == "", t


def test_a_classic_type_stays_without_draws(targets):
    """The new gate did not open the door to everyone."""
    p = _plan(targets, "cpu_burst_60s", 4242)
    assert p["modo_posizione"] == "fisso"
    assert "porta_il_protocollo_nel_log" in p["posizione_spenta_perche"]


@pytest.mark.parametrize("mode", ["completo", "economico", "fisso"])
def test_same_seed_same_plan(targets, overt, mode):
    for t in overt:
        a = json.dumps(_plan(targets, t, 777, mode), sort_keys=True)
        b = json.dumps(_plan(targets, t, 777, mode), sort_keys=True)
        assert a == b, t


def test_different_seeds_different_plans(targets, overt):
    for t in overt:
        values = {(_plan(targets, t, s)["attesa_s"],
                   _plan(targets, t, s)["durata_degrado_s"],
                   _plan(targets, t, s)["coda_s"]) for s in range(100, 120)}
        assert len(values) == 20, t


def test_draws_fall_inside_the_intervals(targets, overt):
    for t in overt:
        pp = targets[t]["protocollo_posizione"]
        for s in range(200):
            p = _plan(targets, t, 900000 + s)
            assert pp["attesa_s"][0] <= p["attesa_s"] <= pp["attesa_s"][1]
            assert (pp["durata_s"][0] <= p["durata_degrado_s"]
                    <= pp["durata_s"][1])
            assert pp["coda_s"][0] <= p["coda_s"] <= pp["coda_s"][1]


def test_in_economico_and_fisso_the_wait_stays_above_52_windows(targets,
                                                                overt):
    """The floor of the 52 reference windows also holds in the fallbacks.

    Without node_baseline_seconds in the catalogue the plan would use the
    default of _probe_plan (60 s) and with the lead the wait would be 300 s,
    that is 30 windows: SPOT would go back to its fallback precisely in the
    modes used when machine time is short, and it is the hole of the 23 old
    overt faults.
    """
    for mode in ("economico", "fisso"):
        for t in overt:
            for s in range(30):
                p = _plan(targets, t, 5000 + s, mode)
                assert p["attesa_s"] >= 520.0, (t, mode, p["attesa_s"])


# ── (4) who can ask for a plan and who can be injected ─────────────────────

def _injector(*args):
    return subprocess.run(
        [sys.executable, "-m", "ros2_anomaly.injection.anomaly_injector", *args],
        capture_output=True, text=True)


def test_the_plan_of_an_overt_fault_can_be_requested(overt):
    r = _injector("--type", overt[0], "--targets-yaml", str(TARGETS_PATH),
                  "--modo-posizione", "completo", "--seme-posizione", "5",
                  "--anticipo-s", "240", "--piano-json")
    assert r.returncode == 0, r.stderr
    p = json.loads([line for line in r.stdout.splitlines() if line.startswith("{")][0])
    assert p["tipo"] == overt[0]
    assert p["coda_s"] is not None


def test_an_overt_fault_cannot_be_injected_with_the_injector(overt, tmp_path):
    r = _injector("--type", overt[0], "--targets-yaml", str(TARGETS_PATH),
                  "--log-file", str(tmp_path / "x.json"))
    assert r.returncode == 2
    assert "real_node_degradation.py" in r.stderr


def test_a_typo_does_not_become_a_plan():
    r = _injector("--type", "cpu_impulso_nodo_ver", "--targets-yaml",
                  str(TARGETS_PATH), "--piano-json")
    assert r.returncode == 2
    assert "refuso" in r.stderr


# ── (6) the efficacy measurement fits inside the shortest duration ─────────

def test_the_efficacy_measurement_fits_the_minimum_duration(targets, overt):
    """duration * measurement_fraction + reference_seconds <= duration.

    If it does not hold, the pilot of the degrader does not close the
    measurement inside the cycle, falls back on a 3 s measurement taken AFTER,
    and the injection lasts longer than the manifest declares. Measured in the
    container on 17/8: with fraction 0.7 a 20 s injection lasted 23.04 s, with
    0.3 it lasted 20.04.
    """
    for t in overt:
        cfg = targets[t]
        d_min = cfg["protocollo_posizione"]["durata_s"][0]
        fraction = cfg.get("frazione_misura", 0.7)
        reference = cfg.get("secondi_riferimento", 10.0)
        assert d_min * fraction + reference <= d_min, (
            t, d_min, fraction, reference)
