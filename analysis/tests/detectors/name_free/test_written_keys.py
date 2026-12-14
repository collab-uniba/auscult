"""The keys that the few-shot mechanisms read from their own dictionaries are keys that the code writes.

The calibration pool of a cell is built once in M12.cell_training_pool and read by the scoring of M12 and M13; the
trial runner of M14 fills a dictionary of rows. A key renamed where the dictionary is written and not where it is
read stops every judged run with a KeyError, which the executors record as a run without a score.
"""
import ast
from pathlib import Path

import ros2_anomaly.detectors.name_free.mechanisms as mechanisms

FOLDER = Path(mechanisms.__file__).parent


def _tree(name: str) -> ast.Module:
    return ast.parse((FOLDER / name).read_text(encoding="utf-8"))


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)


def _literal_keys(function: ast.FunctionDef, variable: str) -> set:
    """The keys of the dictionary literal assigned to a variable in a function."""
    for n in ast.walk(function):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict) and any(
                isinstance(t, ast.Name) and t.id == variable for t in n.targets):
            return {k.value for k in n.value.keys if isinstance(k, ast.Constant)}
    raise AssertionError(f"{function.name} does not assign a dictionary to {variable}")


def _read_keys(tree: ast.AST, variable: str) -> set:
    """The constant keys read as variable[key] anywhere in a tree."""
    return {n.slice.value for n in ast.walk(tree)
            if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load) and isinstance(n.value, ast.Name)
            and n.value.id == variable and isinstance(n.slice, ast.Constant)}


def test_the_scoring_of_m12_and_m13_reads_keys_of_the_calibration_pool():
    written = _literal_keys(_function(_tree("M12_few_shot.py"), "cell_training_pool"), "training_pool")
    assert "runs" in written
    for name in ("M12_few_shot.py", "M13_deep_few_shot.py"):
        read = _read_keys(_tree(name), "training_pool")
        assert read, name
        assert read <= written, (name, sorted(read - written))


def test_the_trial_runner_of_m14_appends_to_keys_that_it_wrote():
    function = _function(_tree("M14_shared_network.py"), "run_trial")
    written = _literal_keys(function, "rows")
    read = _read_keys(function, "rows")
    assert {"runs", "sessions"} <= read
    assert read <= written, sorted(read - written)
