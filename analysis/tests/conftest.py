"""Locations for the tests when this machine has none configured: the working folders of the campaign go to a
temporary folder, so that the tests that write a plan, a registry or a bench output never point at an unconfigured
location. A paths file (AUSCULT_PATHS) or AUSCULT_* variables set by the user take precedence.

The robot scripts that some tests start (robot/run_block.sh and its helpers) call `python3`. In the tests it must be the
interpreter that runs them, whose environment holds the packages of the analysis (PyYAML among them), not the first
python3 on the PATH of the machine, which may lack them: the folder of the interpreter goes first on the PATH that the
subprocesses inherit."""
import os
import sys
import tempfile
from pathlib import Path

_interpreter_dir = str(Path(sys.executable).parent)
if os.environ.get("PATH", "").split(os.pathsep)[0] != _interpreter_dir:
    os.environ["PATH"] = os.pathsep.join([_interpreter_dir, *[d for d in os.environ.get("PATH", "").split(os.pathsep) if d]])

if not os.environ.get("AUSCULT_PATHS") and not os.environ.get("AUSCULT_CAMPAIGN_DIR"):
    _root = Path(tempfile.mkdtemp(prefix="auscult_tests_"))
    for key, sub in (("AUSCULT_CAMPAIGN_DIR", "campaign"), ("AUSCULT_RUNS_DIR", "runs"), ("AUSCULT_LAUNCH_DIR", "launch"),
                     ("AUSCULT_LAUNCH_MLFLOW_DIR", "mlflow")):
        os.environ.setdefault(key, str(_root / sub))
        (_root / sub).mkdir(parents=True, exist_ok=True)
    (_root / "runs" / "onde" / "screening_20261021" / "tabelle" / "classifica_20261022").mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- bit for bit on the reference machine, a tolerance elsewhere
# The expected digests, values and files of the regression tests were written on the machine that computed the published
# numbers, an AMD EPYC 9555. There numpy 1.26.4 dispatches its AVX-512 code paths (up to AVX512_ICL) and the OpenBLAS of
# numpy selects its Cooperlake kernels. On another x86 processor numpy may dispatch other SIMD paths (AVX2 on processors
# without AVX-512: another order of the partial sums of a reduction, another sort behind argsort) and OpenBLAS other
# kernels, so floating-point results can differ in the last units. The regression tests therefore compare bit for bit on
# a machine with the reference dispatch and kernels, and elsewhere numerically, against the values of the reference
# machine, with the tolerances below (tests/README.md). AUSCULT_REFERENCE_MACHINE=0 or 1 forces the mode.
import hashlib as _hashlib
import json as _json
import math as _math
import re as _re

import pytest as _pytest

REFERENCE_NUMPY = "1.26.4"
REFERENCE_NUMPY_TARGETS = ("AVX512_SKX", "AVX512_CLX", "AVX512_CNL", "AVX512_ICL")
REFERENCE_BLAS_KERNELS = ("Cooperlake", "SkylakeX")
REFERENCE_ARRAYS_DIR = Path(__file__).parent / "reference_arrays"
TOLERANCE = {"float64": 1e-9, "float32": 1e-5}


def numpy_dispatch() -> tuple:
    """The SIMD targets that numpy dispatches on this machine (its runtime CPU features among its dispatch targets)."""
    try:
        from numpy._core._multiarray_umath import __cpu_dispatch__ as targets, __cpu_features__ as features
    except ImportError:
        from numpy.core._multiarray_umath import __cpu_dispatch__ as targets, __cpu_features__ as features
    return tuple(t for t in targets if features.get(t))


def blas_kernels():
    """The core type of the OpenBLAS that numpy uses (None if numpy uses another BLAS)."""
    from threadpoolctl import threadpool_info
    return next((i.get("architecture") for i in threadpool_info() if i.get("internal_api") == "openblas"), None)


def reference_machine() -> tuple[bool, str]:
    """(whether this machine computes like the reference machine, a description of it)."""
    import numpy as np
    targets, kernels = numpy_dispatch(), blas_kernels()
    where = f"numpy {np.__version__}, dispatch up to {targets[-1] if targets else 'baseline'}, OpenBLAS {kernels}"
    forced = os.environ.get("AUSCULT_REFERENCE_MACHINE")
    if forced in ("0", "1"):
        return forced == "1", where + f" (forced by AUSCULT_REFERENCE_MACHINE={forced})"
    same = (np.__version__ == REFERENCE_NUMPY and all(t in targets for t in REFERENCE_NUMPY_TARGETS)
            and kernels in REFERENCE_BLAS_KERNELS)
    return same, where


def _close(a: float, b: float, rel: float) -> bool:
    if _math.isnan(a) or _math.isnan(b):
        return _math.isnan(a) and _math.isnan(b)
    return a == b or _math.isclose(a, b, rel_tol=rel, abs_tol=rel)


def _same_values(actual, expected, rel: float, path: str = "") -> list:
    """The places where two nested structures of numbers, strings, lists and dicts differ beyond the tolerance."""
    import numpy as np
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            return [f"{path}: keys {sorted(map(str, actual)) if isinstance(actual, dict) else type(actual)}"]
        return [d for k in expected for d in _same_values(actual[k], expected[k], rel, f"{path}/{k}")]
    if isinstance(expected, (list, tuple, np.ndarray)):
        actual, expected = list(np.asarray(actual, dtype=object).ravel()) if isinstance(actual, np.ndarray) else list(actual), \
            list(np.asarray(expected, dtype=object).ravel()) if isinstance(expected, np.ndarray) else list(expected)
        if len(actual) != len(expected):
            return [f"{path}: length {len(actual)} instead of {len(expected)}"]
        return [d for i, (a, e) in enumerate(zip(actual, expected)) for d in _same_values(a, e, rel, f"{path}[{i}]")]
    if isinstance(expected, (bool, np.bool_)) or isinstance(actual, (bool, np.bool_)):
        return [] if actual == expected else [f"{path}: {actual!r} != {expected!r}"]
    if isinstance(expected, (int, float, np.integer, np.floating)) and isinstance(actual, (int, float, np.integer, np.floating)):
        return [] if _close(float(actual), float(expected), rel) else [f"{path}: {actual!r} != {expected!r}"]
    return [] if actual == expected else [f"{path}: {actual!r} != {expected!r}"]


_NUMBER = _re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|inf)")


def _tokens(text: str):
    """A text split into its numbers and the text between them."""
    out, pos = [], 0
    for m in _NUMBER.finditer(text):
        out.append(("t", text[pos:m.start()]))
        out.append(("n", m.group(0)))
        pos = m.end()
    out.append(("t", text[pos:]))
    return out


class Reference:
    """Checks that are bit for bit on the reference machine and numeric elsewhere (see above)."""

    def __init__(self):
        self.exact, self.where = reference_machine()

    def values(self, case, actual, expected, rel=TOLERANCE["float64"]):
        """Numbers, or lists and dicts of them: equal on the reference machine, within `rel` elsewhere."""
        if self.exact:
            assert actual == expected, f"{case}: not bit for bit on the reference machine ({self.where})"
        else:
            diff = _same_values(actual, expected, rel)
            assert not diff, f"{case}: beyond {rel} on {self.where}: {diff[:5]}"

    def text(self, case, actual: str, expected: str, rel=TOLERANCE["float64"]):
        """A text with numbers in it (a CSV file, a table): equal on the reference machine; elsewhere the same text
        around the numbers, and every number within `rel`."""
        if self.exact:
            assert actual == expected, f"{case}: not byte for byte on the reference machine ({self.where})"
            return
        a, e = _tokens(actual), _tokens(expected)
        assert [k for k, _ in a] == [k for k, _ in e] and len(a) == len(e), f"{case}: another layout on {self.where}"
        for (k, x), (_, y) in zip(a, e):
            if k == "t":
                assert x == y, f"{case}: {x!r} instead of {y!r} on {self.where}"
            else:
                assert _close(float(x), float(y), rel), f"{case}: {x} instead of {y} beyond {rel} on {self.where}"

    def arrays(self, case, arrays, digest, expected):
        """Arrays whose digest the test knows: the digest on the reference machine; elsewhere the arrays of the reference
        machine (reference_arrays/<case>.npz), with the same shapes, types, missing values and non-numeric content, and
        the numbers within the tolerance of their type, relative to the largest value of each array.
        AUSCULT_WRITE_REFERENCE_ARRAYS=1 on the reference machine writes that file when the digest is the expected one."""
        import numpy as np
        arrays = [np.asarray(a) for a in arrays]
        store = REFERENCE_ARRAYS_DIR / (_re.sub(r"[^\w.-]", "_", case) + ".npz")
        if digest(arrays) == expected:
            if self.exact and os.environ.get("AUSCULT_WRITE_REFERENCE_ARRAYS") == "1":
                REFERENCE_ARRAYS_DIR.mkdir(exist_ok=True)
                np.savez_compressed(store, **{f"a{i}": a for i, a in enumerate(arrays)})
            return "bit for bit"
        assert not self.exact, f"{case}: not bit for bit on the reference machine ({self.where})"
        reference = np.load(store, allow_pickle=False)
        assert len(reference.files) == len(arrays), case
        for i, a in enumerate(arrays):
            r = reference[f"a{i}"]
            assert a.shape == r.shape and a.dtype == r.dtype, f"{case}[{i}]: {a.shape} {a.dtype} for {r.shape} {r.dtype}"
            if r.dtype.kind in "fc":
                missing = np.isnan(r)
                assert np.array_equal(missing, np.isnan(a)), f"{case}[{i}]: other missing values"
                rel = TOLERANCE.get(str(r.dtype), TOLERANCE["float32"])
                scale = float(np.abs(r[~missing]).max()) if (~missing).any() else 0.0
                assert np.allclose(a[~missing], r[~missing], rtol=rel, atol=rel * scale), \
                    f"{case}[{i}]: beyond {rel} on {self.where}"
            else:
                assert np.array_equal(a, r), f"{case}[{i}]: other values"
        return f"within the tolerance on {self.where}"


@_pytest.fixture(scope="session")
def reference():
    return Reference()


def pytest_report_header(config):
    exact, where = reference_machine()
    return f"auscult reference machine: {'yes, bit for bit' if exact else 'no, within the tolerances'} ({where})"
