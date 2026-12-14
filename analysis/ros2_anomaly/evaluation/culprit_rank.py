"""The culprit criterion of a catch: the limit on the rank of the culprit process.

A fault is caught with the right node when, at the row of the alarm, the pessimistic rank of the culprit process is at
most the limit (1 plus the live nodes of other processes with a score at least the best live node of the culprit). The
limit is read once per process from configs/alarms/culprit_rank.yaml; use() sets it for the current process and for the
worker processes it forks afterwards (a study of another limit, or a check against judgements written with one).

Two places read it: the judgement of a bench recording (right_node, from the rank of each row) and the readers of the
judgements of the launch, which carry one boolean column per limit (right_process_column).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

CONFIG_FILE = Path(__file__).resolve().parents[2] / "configs" / "alarms" / "culprit_rank.yaml"
KEY = "culprit_rank_limit"
_limit: int | None = None


def read_config(path: Path | str = CONFIG_FILE) -> int:
    """The limit written in a configuration file; a positive integer."""
    value = yaml.safe_load(Path(path).read_text())[KEY]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{KEY} must be a positive integer, not {value!r}")
    return value


def limit() -> int:
    """The limit of this process: the one set by use(), otherwise the one of the configuration file."""
    global _limit
    if _limit is None:
        _limit = read_config()
    return _limit


def use(value: int | None) -> None:
    """Set the limit of this process (None reads the configuration file again at the next call of limit())."""
    global _limit
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ValueError(f"the culprit rank limit must be a positive integer, not {value!r}")
    _limit = value


def right_node(rank, limit_value: int | None = None) -> np.ndarray:
    """Per row: the culprit process is ranked within the limit (a missing rank is not)."""
    k = limit() if limit_value is None else limit_value
    return np.nan_to_num(np.asarray(rank, float), nan=np.inf) <= k


def right_process_column(limit_value: int | None = None) -> str:
    """The column of the judgements of the launch that says, per run and point, whether the caught run had the culprit
    process within the limit."""
    return f"right_process_k{limit() if limit_value is None else limit_value}"
