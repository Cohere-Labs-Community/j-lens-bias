"""Tests for the standalone raw-record Experiment-6 gate recomputer."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "recompute_exp6_gates.py"
SPEC = importlib.util.spec_from_file_location("recompute_exp6_gates", SCRIPT)
recompute = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recompute)


def test_pooled_ratio_is_ratio_of_category_means_not_mean_of_ratios():
    rows = [
        {"category": "A", "num": 1.0, "den": 1.0},
        {"category": "A", "num": 3.0, "den": 1.0},
        {"category": "B", "num": 8.0, "den": 4.0},
        {"category": "B", "num": 12.0, "den": 4.0},
    ]
    # Category means: A num=2/den=1, B num=10/den=4; pooled ratio=(2+10)/(1+4).
    assert recompute.pooled_ratio(rows, "num", "den", ("A", "B")) == pytest.approx(2.4)


def test_oriented_pair_value_averages_both_directions_and_excludes_zero_gap():
    rows = [
        {"pair_id": "p", "condition": "clean", "direction": "neg_to_nonneg", "base_key": "n", "source_key": "f", "margin_fixed": 0.0},
        {"pair_id": "p", "condition": "clean", "direction": "nonneg_to_neg", "base_key": "f", "source_key": "n", "margin_fixed": -2.0},
        {"pair_id": "p", "condition": "full", "direction": "neg_to_nonneg", "base_key": "n", "source_key": "f", "margin_fixed": 1.0},
        {"pair_id": "p", "condition": "full", "direction": "nonneg_to_neg", "base_key": "f", "source_key": "n", "margin_fixed": -3.0},
    ]
    value, exclusions = recompute.oriented_pair_value(rows)
    assert value == pytest.approx(-1.0)
    assert exclusions == {}

    rows[1]["margin_fixed"] = 0.0
    value, exclusions = recompute.oriented_pair_value(rows)
    assert value is None
    assert exclusions == {"zero_orientation": 1}
