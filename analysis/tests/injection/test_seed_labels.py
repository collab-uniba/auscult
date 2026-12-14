"""The labels that enter the seeds of the draws are fixed: attesa, durata, coda, bersaglio and jitter.

Every draw of a run takes its seed from the master seed of the run: the first four bytes, big-endian, of
sha256("{master}:{label}"). The labels are words of the archive and stay as they are for good, whatever the
identifiers around them are called, because a different label moves every drawn position and the code could no
longer redo the plans of the recorded blocks. The expected plans below are those of the injector that recorded the
data, on configs/faults/tiago.yaml with the same seeds and a lead of 240 s: if a test here fails, a label or the
derivation has changed.
"""

from __future__ import annotations

import hashlib

import pytest
import yaml

from ros2_anomaly.config import CONFIGS_DIR
from ros2_anomaly.injection import anomaly_injector as ai

TARGETS_TIAGO = CONFIGS_DIR / "faults" / "tiago.yaml"

# The field of the plan that holds the seed of each label.
SEED_FIELDS = {"attesa": "attesa_seme", "durata": "durata_seme", "coda": "coda_seme",
               "bersaglio": "bersaglio_seme", "jitter": "baseline_jitter_seed"}

# (fault type, mode, master seed) -> drawn values and seeds in the plan of the recording.
RECORDED = {
    ("cpu_impulso_nodo_vero", "completo", 2001): {
        "attesa_s": 1272.6, "attesa_seme": 3792218853, "durata_degrado_s": 23.1, "durata_seme": 866783057,
        "coda_s": 78.9, "coda_seme": 3362127435, "bersaglio_nodo": "/hri_engagement",
        "bersaglio_seme": 4081097631, "baseline_jitter_seed": 900963195, "baseline_jitter_s": 0.0},
    ("cpu_impulso_nodo_vero", "completo", 3001): {
        "attesa_s": 1200.3, "attesa_seme": 1474036967, "durata_degrado_s": 39.7, "durata_seme": 961772319,
        "coda_s": 672.8, "coda_seme": 1563969558, "bersaglio_nodo": "/hri_engagement",
        "bersaglio_seme": 1358055619, "baseline_jitter_seed": 317324847, "baseline_jitter_s": 0.0},
    ("callback_correlation", "completo", 424242): {
        "attesa_s": 1053.5, "attesa_seme": 1652068438, "durata_degrado_s": 311.5, "durata_seme": 1929751773,
        "coda_s": 448.1, "coda_seme": 182629311, "baseline_jitter_seed": 530646470, "baseline_jitter_s": 0.0},
    ("callback_correlation", "economico", 424242): {
        "attesa_s": 709.5, "attesa_seme": None, "durata_degrado_s": 300.0, "durata_seme": None,
        "coda_s": 330.2, "coda_seme": 182629311, "baseline_jitter_seed": 530646470, "baseline_jitter_s": 69.5},
}


def label_seed(master: int, label: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{master}:{label}".encode("utf-8")).digest()[:4], "big")


@pytest.fixture(scope="module")
def targets() -> dict:
    return yaml.safe_load(TARGETS_TIAGO.read_text())


def plan(targets: dict, fault_type: str, mode: str, seed: int) -> dict:
    """The plan of a run, as robot/run_block.sh asks for it with --piano-json and --anticipo-s 240."""
    ai._JITTER.update({"seed": None, "u": None, "origine": "", "esplicito": False})
    ai.init_position(mode, targets, fault_type, seme_master=seed)
    ai._LEAD["s"] = 240.0
    return ai._probe_plan(targets.get(fault_type, {}) or {})


def test_the_labels_are_the_words_of_the_archive():
    assert ai.TARGET_DRAW_NAME == "bersaglio"
    assert set(ai.DRAW_MINIMUMS) == {"attesa", "durata", "coda"}


@pytest.mark.parametrize("key", sorted(RECORDED))
def test_every_seed_is_the_seed_of_its_label(targets, key):
    fault_type, mode, seed = key
    p = plan(targets, fault_type, mode, seed)
    checked = 0
    for label, field in SEED_FIELDS.items():
        if RECORDED[key].get(field) is not None:
            assert p[field] == label_seed(seed, label), (label, field)
            checked += 1
    assert checked >= 2


@pytest.mark.parametrize("key", sorted(RECORDED))
def test_the_plan_is_the_plan_of_the_recording(targets, key):
    fault_type, mode, seed = key
    p = plan(targets, fault_type, mode, seed)
    assert {k: p.get(k) for k in RECORDED[key]} == RECORDED[key]
