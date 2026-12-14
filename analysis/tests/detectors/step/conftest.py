"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Iterator

import pytest


@pytest.fixture
def tmp_workdir() -> Iterator[Path]:
    """Provide an isolated temporary working directory for each test."""
    with tempfile.TemporaryDirectory() as td:
        yield Path(td)
