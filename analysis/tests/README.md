# The tests of the analysis

`python -m pytest` from `analysis/`, in the environment of [`../README.md`](../README.md#install). The suite uses synthetic data and the configuration files only; the tests that need data that is not published are skipped with their reason ([`../README.md`](../README.md#tests) lists them).

## Bit for bit on the reference machine, within a tolerance elsewhere

Many tests are regressions: they compare what the code computes on synthetic data with values, digests or files written by the code that produced the published numbers, on the machine that computed them, an AMD EPYC 9555. Floating-point results there depend on two things that change with the processor:

- the SIMD code that numpy dispatches at run time: numpy 1.26.4 has AVX-512 and AVX2 versions of its reductions (the partial sums of a sum or a mean are taken in another order) and of `sort` and `argsort` (equal values can come out in another order);
- the kernels that OpenBLAS selects: `Cooperlake` there, `SkylakeX` on other processors with AVX-512, `Haswell` or `Zen` on processors with AVX2 only.

On another processor the same code gives the same numbers up to the last units in the place, and the printed tables do not change; a digest of the bytes, or an exact comparison of floats, does change. So the regression tests are bit for bit on a machine that computes like the reference one, and numeric elsewhere. `tests/conftest.py` decides which machine this is, once per session (the `reference` fixture), from the version of numpy (1.26.4), the targets it dispatches (up to `AVX512_ICL`, as `numpy.show_runtime()` lists them) and the core type of OpenBLAS (`Cooperlake` or `SkylakeX`); `pytest` prints the decision in its header. `AUSCULT_REFERENCE_MACHINE=0` or `1` forces it.

| what the test compares | on the reference machine | elsewhere |
|---|---|---|
| a digest of arrays | the digest | the arrays of the reference machine, stored in `tests/reference_arrays/` (and `tests/alarms/correlation/data/learned_pairs_reference.npz`): same shapes, types and missing values, the numbers within 1e-9 (float64) or 1e-5 (float32) of the largest value of each array, relative and absolute |
| numbers, or lists and dicts of numbers | equality | within 1e-9, relative and absolute |
| a written file (CSV, table) | byte for byte | the same text around the numbers, and every number within 1e-9 |
| the stability of the shortlists (`test_shortlist_stability.py`) | equality | the shares and probabilities within one replicate in 200, because two units whose areas are equal up to the last bits can swap places in a replicate; the other numbers within 1e-9 |

The checks of this kind are in `tests/alarms/correlation/test_topic_graph.py`, `test_variants.py`, `tests/alarms/drift/test_betting.py`, `test_drift_stage.py`, `test_saturation_lead.py`, `tests/alarms/step/test_gate_and_scale.py`, `tests/evaluation/test_area.py`, `test_core.py`, `test_measures_public_check.py`, `test_shortlist_stability.py` and `test_verified_units.py`. On the reference machine, `AUSCULT_WRITE_REFERENCE_ARRAYS=1` writes the stored arrays again, when their digests are the expected ones.

One test depended on the order of equal values itself: the historical defect of `dilated_ap` with `l_max=16` (`tests/evaluation/test_metric_checks.py`) showed or not depending on the order that `argsort` gave to the ties of the perfect detector. The test now breaks the ties by position before calling the metric, and the defect shows on every processor.

The suite was run in full with numpy limited to its AVX2 dispatch (`NPY_DISABLE_CPU_FEATURES` with the AVX-512 targets) and OpenBLAS on `Haswell` and on `Zen` kernels, with numpy limited to `AVX512_SKX` and OpenBLAS on `SkylakeX`, and natively with the tolerances forced, as well as natively. CI prints the processor, `numpy.show_runtime()` and the BLAS before the tests.
