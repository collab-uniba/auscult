"""A TEST seal for the tests: the launch registry copied into a temporary folder with the
sha256 of a fake selection, a consistent SEAL.json, PERIMETER_TEST_MODE=1. The perimeter is the real one (its sha256
matches the one of the copied registry). No file of the launch folders is written."""
import contextlib
import json
import os
from pathlib import Path

from ros2_anomaly.orchestration.launch import perimeter as P


@contextlib.contextmanager
def seal_for_tests(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sel = folder / "fixed_selection.json"
    sel.write_text(json.dumps({"whole_data": {}}))
    reg = json.loads(P.REGISTRY_FILE.read_text())
    reg["fixed_selection_sha256"] = P.sha256_file(sel)
    reg["fixed_selection_file"] = str(sel)
    freg = folder / "launch_registry.json"
    freg.write_text(json.dumps(reg))
    seal = folder / "SEAL.json"
    seal.write_text(json.dumps({"fixed_selection_sha256": P.sha256_file(sel),
                                "boot_perimeter_sha256": P.sha256(P.PERIMETER_FILE)}))
    old = {k: os.environ.get(k) for k in (P.ENV_TEST_MODE, P.ENV_REGISTRY, P.ENV_SEAL)}
    os.environ.update({P.ENV_TEST_MODE: "1", P.ENV_REGISTRY: str(freg), P.ENV_SEAL: str(seal)})
    P._CACHE.clear()
    try:
        yield seal
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        P._CACHE.clear()
