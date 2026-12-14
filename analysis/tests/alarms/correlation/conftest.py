"""Synthetic recordings for the tests of the two Broken Correlation detectors. The same generator, run through the code
that produced the published numbers, gave the expected digests written in the tests."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

GRAPH_METRICS = ("take_count", "pub_count", "cb_count", "cpu_pct_mean", "num_threads_mean", "cb_mean_us", "cb_p95_us",
                 "take_lat_p95_us")


def graph_recordings(seed=7, n_windows=90):
    """Three machines, three recordings each, five nodes: /src publishes /t1 and /t2, /sink_a and /sink_b subscribe to
    /t1 (siblings), /sink_c to /t2, /extra_55d9b16a4b60 is missing from the graph and listens to /src (found by the
    completion). Folds 0, 1, 2 inside every machine; the third recording of the TIAGo has a fault from window 60."""
    rng = np.random.default_rng(seed)
    nodes = ["/extra_55d9b16a4b60", "/sink_a", "/sink_b", "/sink_c", "/src"]
    topics = [dict(name="/t1", publishers=["/src"], subscribers=["/sink_a", "/sink_b"]),
              dict(name="/t2", publishers=["/src"], subscribers=["/sink_c"]),
              dict(name="/rosout", publishers=["/sink_a", "/sink_b", "/sink_c", "/src"], subscribers=[])]
    out = []
    for mi, machine in enumerate(("tiago", "tiago_pro", "simulation")):
        for i in range(3):
            W = np.arange(n_windows)
            X = np.full((n_windows, len(nodes), len(GRAPH_METRICS)), np.nan, np.float32)
            pub = 20 + 5 * np.sin(W / 7.0 + i) + rng.normal(0, 0.5, n_windows)
            for j, n in enumerate(nodes):
                take = pub * (1.0 + 0.05 * j) + rng.normal(0, 0.3, n_windows)
                if n == "/src":
                    take = rng.normal(5, 0.2, n_windows)
                cb = take + rng.normal(0, 0.2, n_windows)
                X[:, j, 0] = np.maximum(take, 0)
                X[:, j, 1] = pub if n == "/src" else np.maximum(0.5 * take + rng.normal(0, 0.2, n_windows), 0)
                X[:, j, 2] = np.maximum(cb, 0)
                X[:, j, 3] = 0.4 * cb + mi + rng.normal(0, 0.1, n_windows)
                X[:, j, 4] = 4 + rng.normal(0, 0.01, n_windows)
                X[:, j, 5] = 200 + 3 * cb + rng.normal(0, 2, n_windows)
                X[:, j, 6] = 1.5 * X[:, j, 5] + rng.normal(0, 2, n_windows)
                X[:, j, 7] = 900 + rng.normal(0, 20, n_windows)
            if machine == "tiago" and i == 2:
                X[60:, 1, 0] *= 0.2                     # /sink_a stops receiving
            X[rng.random(X.shape) < 0.02] = np.nan
            out.append(dict(run=f"{machine}_r{i}", machine=machine, windows=W, nodes=nodes, values=X, topics=topics,
                            fold=i, long_clean=i == 1, fault_start_s=600.0))
    return out


PAIR_COLUMNS = 23
MACHINE_COLUMNS = 5


def pair_cubes(seed=11, n_windows=110):
    """Three machines, four recordings each, four nodes with an address suffix; inside every node cb, pub and take move
    together, cpu follows the machine total. Folds 0 to 3; the clean rows are the windows before 80 (all of them in the
    second recording of every machine), the judged rows from 24."""
    rng = np.random.default_rng(seed)
    out = {}
    for mi, machine in enumerate(("tiago", "tiago_pro", "simulation")):
        for i in range(4):
            names = np.array(sorted([f"/node_{k}_{(seed + 7 * i + k) % 9}{'0' * 9}" for k in range(4)]))
            stable = np.array([n.rsplit("_", 1)[0] for n in names])
            W = np.arange(n_windows, dtype=np.int64)
            X = np.full((n_windows, len(names), PAIR_COLUMNS), np.nan, np.float32)
            T = np.full((n_windows, MACHINE_COLUMNS), np.nan, np.float32)
            load = 30 + 10 * np.sin(W / 9.0 + i) + rng.normal(0, 1, n_windows)
            T[:, 0] = load
            T[:, 1] = 40 + rng.normal(0, 0.5, n_windows)
            T[:, 2] = 5000 + rng.normal(0, 50, n_windows)
            T[:, 3] = 1.5 + 0.02 * load
            T[:, 4] = 1.4 + 0.02 * load
            for j in range(len(names)):
                act = 30 * np.exp(0.3 * np.sin(W / (5.0 + j) + i)) * (1 + 0.02 * rng.normal(size=n_windows))
                X[:, j, :] = rng.lognormal(1.0, 0.3, (n_windows, PAIR_COLUMNS))
                X[:, j, 0] = act
                X[:, j, 8] = act * 0.9 * (1 + 0.01 * rng.normal(size=n_windows))
                X[:, j, 9] = act * 1.1 * (1 + 0.01 * rng.normal(size=n_windows))
                X[:, j, 13] = 0.2 * load * (1 + 0.02 * rng.normal(size=n_windows))
            if i == 3:
                X[85:, 1, 8] *= 0.3                     # node 1 publishes less than it works
            clean = np.zeros(n_windows, bool)
            clean[2:80 if i != 1 else n_windows - 1] = True
            judged = W >= 24
            out[f"{machine}_c{i}"] = dict(first_window=100 + i, windows=W, names=names, stable=stable, X=X, T=T,
                                          judged=judged, clean=clean, fault=(W >= 85) & (i == 3), machine=machine, fold=i)
    return out


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


@pytest.fixture
def graph_data():
    return graph_recordings()


@pytest.fixture
def make_graph_recordings():
    return graph_recordings


@pytest.fixture
def cubes():
    return pair_cubes()


@pytest.fixture
def sha():
    return digest


# The learned column pairs go through linear algebra of OpenBLAS, whose kernels depend on the processor: the AVX-512
# kernels of the reference machine (the AMD EPYC 9555 that computed the published numbers, where OpenBLAS selects
# Cooperlake; SkylakeX gives the same bits) and the AVX2 kernels of other x86 processors (Haswell, Zen) round
# differently, by a few units in the last place of float32. The expected digests are those of the reference machine.
REFERENCE_KERNELS = ("Cooperlake", "SkylakeX")
REFERENCE_ARRAYS = Path(__file__).parent / "data" / "learned_pairs_reference.npz"
TOLERANCE = 1e-5


def blas_kernels():
    """The core type of the OpenBLAS that numpy uses (None if numpy uses another BLAS)."""
    from threadpoolctl import threadpool_info
    return next((i.get("architecture") for i in threadpool_info() if i.get("internal_api") == "openblas"), None)


@pytest.fixture
def same_as_reference():
    """check(case, arrays, expected_digest): the arrays are the reference ones bit for bit when their digest is the
    expected one. A different digest fails on the kernels of the reference machine. On other kernels the arrays are
    compared with those of the reference machine (data/learned_pairs_reference.npz, whose digests are the expected
    ones): same shapes, types, missing values and non-numeric content, numbers within TOLERANCE of the largest value
    of each array, relative and absolute."""
    reference = np.load(REFERENCE_ARRAYS)

    def check(case, arrays, expected):
        if digest(arrays) == expected:
            return "bit for bit"
        kernels = blas_kernels()
        assert kernels not in REFERENCE_KERNELS, f"{case}: not bit for bit on the kernels of the reference machine ({kernels})"
        keys = sorted((k for k in reference.files if k.rsplit("__", 1)[0] == case), key=lambda k: int(k.rsplit("__", 1)[1]))
        assert len(keys) == len(arrays), case
        for k, a in zip(keys, arrays):
            r, a = reference[k], np.asarray(a)
            assert a.shape == r.shape and a.dtype == r.dtype, k
            if r.dtype.kind in "fc":
                missing = np.isnan(r)
                assert np.array_equal(missing, np.isnan(a)), k
                scale = float(np.abs(r[~missing]).max()) if (~missing).any() else 0.0
                assert np.allclose(a[~missing], r[~missing], rtol=TOLERANCE, atol=TOLERANCE * scale), k
            else:
                assert np.array_equal(a, r), k
        return f"within {TOLERANCE} on {kernels}"
    return check
