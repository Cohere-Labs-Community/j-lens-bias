"""Shared pytest fixtures for causal_lenses CPU test suite."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
BBQ_PINNED_DIR = Path(os.environ.get("CAUSAL_LENSES_BBQ_DIR", str(REPO_ROOT / "data/bbq_pinned")))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def bbq_pinned_dir() -> Path:
    return BBQ_PINNED_DIR
