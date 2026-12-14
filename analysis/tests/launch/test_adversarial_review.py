"""Adversarial tests of the independent review (fixes after the dress rehearsal).
Every test asserts the behaviour WANTED by the specification of the launch: if it fails, the hole is there.
Synthetic data only, no real score."""
import json
import types

from ros2_anomaly.orchestration.launch import meter as ML
from ros2_anomaly.orchestration.launch import selection as SL
from ros2_anomaly.tracking import mlflow_tracking as TM
from tests.launch.test_fixes_20261103 import COMPOSITION, PRO, R238, SIM, THREE, _per_machine, tables


def _admitted_main(res):
    st = res["whole_data"]["Step"]
    return st, {c["conf"] for c in st["ranking"] if c["admitted"]}


# 1. main route: a pool 238+Pro stitched to the simulation per machine under the same name
def test_robot_pool_stitched_to_sim_does_not_enter_the_main_route():
    spec = {
        "random": _per_machine("random", 2, role="null"),
        "X": dict(_per_machine("X", 9), dataset={R238: "two_robots", PRO: "two_robots", SIM: "simulation"}),
    }
    pr, pg = tables(spec)
    res = SL.select(pr, pg, measure="catch", machines=list(THREE), composition=COMPOSITION)
    st, adm = _admitted_main(res)
    # specification, point 4: main route = per-machine datasets of the same configuration OR the pool of three
    assert "X|S" not in adm, f"X (pool 238+Pro plus sim per machine) admitted and chosen: {st['choice']}"


# 2. same configuration, different models on the machines (names of the list written by hand per dataset)
def test_same_conf_with_different_models_per_machine_is_an_error():
    spec = {"random": _per_machine("random", 2, role="null"), "A": _per_machine("A", 8)}
    pr, pg = tables(spec)
    for d in (pr, pg):
        d.loc[(d.configuration == "A") & (d.machine == SIM), "model"] = "another_model"
    try:
        res = SL.select(pr, pg, measure="catch", machines=list(THREE), composition=COMPOSITION)
    except SystemExit:
        return
    st, adm = _admitted_main(res)
    assert "A|S" not in adm, f"A stitches two different models and is admitted (choice {st['choice']}, model {st.get('model')})"


# 3. without --assignment and without the tables of the simulation, the main route becomes "238 + Pro"
def test_without_assignment_the_main_route_does_not_lose_the_simulation():
    spec = {"random": _per_machine("random", 2, role="null", machines=(R238, PRO)),
            "A": _per_machine("A", 8, machines=(R238, PRO))}
    pr, pg = tables(spec)
    try:
        res = SL.select(pr, pg, measure="catch")          # as main() without --assignment
    except SystemExit:
        return
    st, adm = _admitted_main(res)
    assert SIM in res["vie"]["main"]["machines"] or st["choice"] is None, (
        f"main route on {res['vie']['main']['machines']}, choice {st['choice']} (vie_da={res['vie_da']})")


# 4. find_run: two runs with the same signature and the same file, the most recent one FAILED (refused relaunch)
def _run(rid, status, t0, signature, file_npz, **tags):
    return types.SimpleNamespace(
        info=types.SimpleNamespace(run_id=rid, status=status, start_time=t0, experiment_id="1"),
        data=types.SimpleNamespace(tags=dict(signature=signature, score_file=file_npz, **tags)))


def test_find_run_does_not_choose_the_most_recent_failed_run(monkeypatch, tmp_path):
    f = tmp_path / "gradient_boosted_trees__tiago__f0123__v1_launch.npz"
    f.write_bytes(b"x")
    signature = "gradient_boosted_trees__tiago__f0123"
    common = dict(seed="0", repetition="0", fold="[4]")
    good = _run("good", "FINISHED", 1000, signature, str(f.resolve()), outcome="ok", **common)
    failed = _run("failed", "FAILED", 2000, signature, str(f.resolve()), outcome="failed", **common)

    class Client:
        def search_experiments(self):
            return [types.SimpleNamespace(experiment_id="1")]

        def search_runs(self, eids, filter_string, max_results, page_token=None):
            class L(list):
                token = None
            return L([good, failed])

    monkeypatch.setattr(TM, "client", lambda: Client())
    run = TM.find_run([signature], f)
    assert run.info.run_id == "good", "the metrics would go into the FAILED run of the refused relaunch"


# 5. PERIMETER_TEST_MODE=1 with complete anchors: no warning, the trace of the test stays only in a field
def test_test_mode_with_complete_anchors_leaves_a_warning(tmp_path):
    # The comparison is perimeter.check_assignment (decision 9), which verifies the fingerprint
    # of the assignment and the perimeter of the registry; the assertion stays the one of the review.
    from ros2_anomaly.orchestration.launch import fold_assignment as FA
    doc = dict(k=5, seed=42, machines={}, perimeter_sha256="p" * 64)
    doc["content_sha256"] = FA.fingerprint(doc)
    f = tmp_path / "fold.json"
    f.write_text(json.dumps(doc))
    r = ML.check_anchors(doc, f, perimeter_sha="p" * 64, test_mode=True,
                         registry={"perimeter": {"sha256": "p" * 64}, "assignment_sha256": doc["content_sha256"]})
    assert r["test_mode"] is True
    assert r["warnings"], "in test mode with complete anchors the launch meter prints nothing: the test goes unnoticed"


# 6. the selection does not look whether the tables of the meter come from a pass in test mode
def test_selection_refuses_or_declares_a_meter_in_test_mode():
    import inspect
    src = inspect.getsource(SL)
    assert "test_mode" in src.split("def main", 1)[1], "selection.main never reads ancore.prova of the meter"
