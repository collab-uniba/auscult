"""One single root for the caches and the input files of the bench.

Everything lives under ROOT, by default the bench cache folder of the launch (`config.BENCH_CACHE_DIR`; the variable BENCH_ROOT changes it), never in a scratch folder that disappears at reboot.

Cache keys. A cache indexed only by the name of the dataset would silently serve the old data to a new dataset with the same name. `dataset_key` puts into the key the root of the dataset, the md5 of its manifest.json, the md5 of the meta.json files of P0, the name of the metric set and the sha256 of its column list; for the historical datasets read with v1 (fingerprints registered below, those the existing caches were computed with) the key stays the bare name, so that those caches are still read. If a single one of these things changes (manifest, P0, root, metric set or its column list) the key changes and the cache is recomputed. `folder` does the same for the working folders of the networks and of the other steps.
"""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from ros2_anomaly.config import BENCH_CACHE_DIR, BENCH_FORECAST_CACHE_DIR, SCREENING_DATASETS_DIR
from ros2_anomaly.data import names

ROOT = Path(os.environ.get("BENCH_ROOT", BENCH_CACHE_DIR))

# input file
VALIDATION_RUNS = ROOT / "validation_run.json"
# caches and working folders of the steps
MEASUREMENT_BENCH = "measure_bench"
R_Z2 = "r_z2"
R3_TUNING = "r3_tuning"
NETWORK_A = "network_a"
NETWORK_B = "network_b"
I_MANY_STREAMS = "I"
J = "J"
K = "K"
L = "L"
# tables of E8 and ledger of the ranking: they do not depend on a dataset of the bench
E8 = ROOT / "e8"
RANKING = ROOT / "ranking"

HISTORICAL_METRIC_SET = "v1"
HISTORICAL_DATASET_ROOT = str(SCREENING_DATASETS_DIR)
# Fingerprints of the datasets the historical caches were computed with: md5 of manifest.json and md5 of the
# meta.json
# files of P0 (name of the run and content, in order), and sha256 of the column list of v1.
HISTORICAL_DATASETS = {
    (HISTORICAL_DATASET_ROOT, "C1_sim"): ("2329969b822df2874ebcac4839a82dfd", "0993ef52552618faa6599290d5fd6536"),
    (HISTORICAL_DATASET_ROOT, "C2_robot"): ("b4ca75b81c40266f3ae6adc0fec182fb", "9457b7caf3aeb35ed147bdda3f0d20fa"),
    (HISTORICAL_DATASET_ROOT, "C3_sim_robot"): ("723f48d63ac4dc2f674d9f45eab6a6e4",
                                                "7225c466a45687413f055f43d0a3ad91"),
}
V1_FINGERPRINT = "f045749cd915735683b7958bd4e0555630a807bb8ab300fe06fec1feb6269a22"
# the historical cache of family A, outside ROOT (s_A_common.py)
HISTORICAL_A_CACHE = BENCH_FORECAST_CACHE_DIR


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# The protocol of the bench. P0 (held-out reference: the first 60% of __pre) by default, as
# before; P1 (reference: the baseline of the block in the P1 meta, the P1 baseline rule) only on the launch
# datasets. Chosen with BENCH_PROTOCOL or --protocol (measurement_bench.options), read at every call.
BENCH_PROTOCOLS = ("P0", "P1")


def protocol():
    p = os.environ.get("BENCH_PROTOCOL") or "P0"
    if p not in BENCH_PROTOCOLS:
        raise SystemExit(f"STOP: BENCH_PROTOCOL={p!r}: the bench knows {BENCH_PROTOCOLS}")
    return p


@lru_cache(maxsize=None)
def _fingerprint(root, ds, proto="P0"):
    """(resolved root, md5 of the manifest, md5 of the meta.json files of the protocol, P0 by default)."""
    rad = str(Path(root).resolve())
    man = Path(rad) / ds / "manifest.json"
    if not man.exists():
        raise SystemExit(f"STOP: {man} does not exist, the bench cache has no key")
    h = hashlib.md5()
    for f in sorted((Path(rad) / ds / proto).glob("*/meta.json")):
        h.update(f.parent.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return rad, md5_file(man), h.hexdigest()


def column_fingerprint(columns):
    """sha256 of the list of the metrics of the metric set, ordered as given."""
    return hashlib.sha256(json.dumps(list(columns)).encode()).hexdigest()


def dataset_key(root, ds, metric_set, columns):
    """The bare name only for an intact historical dataset (manifest and P0) read with v1 (same column list);
    otherwise <ds>__<root 8>_<manifest 8>_<P0 8>_<metric set>_<columns 8>."""
    rad, m, p0 = _fingerprint(str(root), ds)
    ic = column_fingerprint(columns)
    pr = protocol()
    if pr != "P0":            # The key carries the protocol and the md5 of its meta.json files
        p1 = _fingerprint(str(root), ds, pr)[2]
        return f"{ds}__{hashlib.sha256(rad.encode()).hexdigest()[:8]}_{m[:8]}_{p0[:8]}_{metric_set}_{ic[:8]}__{pr}_{p1[:8]}"
    if metric_set == HISTORICAL_METRIC_SET and ic == V1_FINGERPRINT and HISTORICAL_DATASETS.get((rad, ds)) == (m, p0):
        return ds
    return f"{ds}__{hashlib.sha256(rad.encode()).hexdigest()[:8]}_{m[:8]}_{p0[:8]}_{metric_set}_{ic[:8]}"


def is_historical(root, datasets, metric_set, columns):
    return all(dataset_key(root, d, metric_set, columns) == d for d in datasets)


def folder(name, root, datasets, metric_set, columns):
    """The working folder of a step: ROOT/<name> for the historical datasets with v1 (the folders copied from an
    earlier working folder), otherwise ROOT/<name>__<fingerprint of the keys of the datasets>."""
    if is_historical(root, datasets, metric_set, columns):
        return ROOT / name
    keys = sorted(dataset_key(root, d, metric_set, columns) for d in datasets)
    return ROOT / f"{name}__{hashlib.sha256(json.dumps(keys).encode()).hexdigest()[:12]}"


def a_folder(name, root, ds, metric_set, columns):
    """Cache of family A for one model and one dataset: HISTORICAL_A_CACHE/<name>/<ds> for the historical dataset
    with v1, otherwise ROOT/cache_measures_A/<name>/<key of the dataset>."""
    k = dataset_key(root, ds, metric_set, columns)
    return HISTORICAL_A_CACHE / name / ds if k == ds else ROOT / "cache_measures_A" / name / k


def validation_runs():
    """The 18 P0 runs of the validation boots."""
    return json.loads(VALIDATION_RUNS.read_text())


class LazyRuns(dict):
    """A dict that fills itself from validation_run.json at the first access: whoever imports the module does not
    die if the file is missing, only whoever uses it does."""

    def _load(self):
        if not dict.__len__(self):
            dict.update(self, validation_runs())

    def __getitem__(self, k):
        self._load()
        return dict.__getitem__(self, k)

    def __iter__(self):
        self._load()
        return dict.__iter__(self)

    def __len__(self):
        self._load()
        return dict.__len__(self)

    def __contains__(self, k):
        self._load()
        return dict.__contains__(self, k)

    def items(self):
        self._load()
        return dict.items(self)

    def keys(self):
        self._load()
        return dict.keys(self)

    def values(self):
        self._load()
        return dict.values(self)

    def get(self, k, d=None):
        self._load()
        return dict.get(self, k, d)


# ---------------------------------------------------------------- the weights files the launch wrote
# The launch saved its networks under its own file names and with the attribute names of its own modules as the keys
# of the state_dict. They are read as they are, never renamed: the kinds weights_file and state_key of the name table
# give the public name of each.
WEIGHTS_FILE_KIND = "weights_file"
STATE_KEY_KIND = "state_key"


def weights_file(folder, name):
    """The weights file `name` of `folder`, or the file the launch wrote for it under its own name; None if neither
    is there."""
    folder = Path(folder)
    if (folder / name).is_file():
        return folder / name
    legacy = names.legacy(WEIGHTS_FILE_KIND, name)
    if legacy != name and (folder / legacy).is_file():
        return folder / legacy
    return None


def _public_key(key: str) -> str:
    return ".".join(names.public(STATE_KEY_KIND, part, strict=False) for part in key.split("."))


def public_state(state):
    """A state_dict with the public names of the submodules, its metadata included."""
    out = type(state)((_public_key(k), v) for k, v in state.items())
    meta = getattr(state, "_metadata", None)
    if meta is not None:
        out._metadata = type(meta)((_public_key(k), v) for k, v in meta.items())
    return out


def load_weights(folder, name, map_location=None):
    """The state_dict of the weights file `name` of `folder` (see weights_file), with the public submodule names."""
    import torch  # noqa: PLC0415  (only the networks need it)
    f = weights_file(folder, name)
    if f is None:
        raise FileNotFoundError(f"{Path(folder) / name}: no weights file")
    return public_state(torch.load(f, map_location=map_location))
