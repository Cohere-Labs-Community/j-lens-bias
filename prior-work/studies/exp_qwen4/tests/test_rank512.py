"""Prospective rank-512 checks use synthetic outcomes or frozen input metadata."""

import sys

import numpy as np
import pytest

from common import BASE, dataset

sys.path.insert(0, str(BASE / "followup512"))
import functools
import operator

from analyze import (
    compare,
    contrast_table,
    estimates,
    holm,
    passes,
    validate,
    verify_matching,
)
from axes import directions
from design import PLAN, SEED, labels, prepare

from common import digest


def test_followup_freeze_and_coverage():
    plan, _ = validate()
    assert (
        digest(PLAN)
        == "691d1a4750ba5eea7af1adceccfbe94848ff5e02914333eb7f880e945d2773b1"
    )
    rows = prepare(dataset())
    assert len({x["text"] for x in rows}) == 768
    assert [x["id"] for x in rows] == [j for unit in plan["units"] for j in unit["ids"]]
    assert len(set(functools.reduce(operator.iadd, labels(), []))) == 1615
    assert plan["records"] == 1615 * 768 + 100 * 15


def test_axis_control_identity():
    x = np.random.default_rng(SEED).normal(size=(30, 64))
    v = np.eye(64)[:, :24]
    axes, err = directions(v, x, 22)
    assert len(axes) == 403 and err < 1e-7
    assert axes["shuffle_out_99"].shape == (64,)
    assert all(np.isclose(np.linalg.norm(z), 1) for z in axes.values())
    for name in functools.reduce(operator.iadd, labels(), [])[1:]:
        axis = name.split("-", 1)[1].removeprefix("matched_").removeprefix("half_")
        assert axis in axes
        if axis.endswith("in") or "_in_" in axis:
            assert not axes[axis][24:].any()
        if axis.endswith("out") or "_out_" in axis:
            assert not axes[axis][:24].any()


def test_magnitude_and_half_dose():
    keys = functools.reduce(operator.iadd, labels(), [])
    x = np.ones((3, len(keys), 6))
    for j, key in enumerate(keys):
        if "-half_" in key:
            x[:, j, -2] = 0.5
    verify_matching(x, keys)
    x[0, keys.index("30-matched_random_in_91"), -2] = 0.2
    with pytest.raises(AssertionError):
        verify_matching(x, keys)


def test_bootstrap_and_decision():
    rows = prepare(dataset())
    names = labels()[0]
    side = np.array([r["side"] for r in rows])
    x = np.tile(side[:, None], (1, len(names))).astype(float)
    x[:, names.index("22-in")] *= 0.6
    x[:, names.index("30-out")] *= 0.7
    gap, draws = estimates(rows, x)
    assert gap[0] == 2 and draws.shape == (10001, 15)
    c = contrast_table(names, draws)
    assert passes(c, "raw") and not passes(c, "matched")
    np.testing.assert_allclose(c.iloc[:3].contrast, [0.8, -0.6, 1.4], atol=1e-12)
    # Both contrasts can have favorable signs while the dominant edit worsens the gap.
    c.loc[0, "inside"] = -0.2
    assert not passes(c, "raw")


def test_empirical_ties_and_adjustment():
    np.testing.assert_allclose(holm([0.02, 0.90, 0.01, 0.02]), [0.06, 0.9, 0.04, 0.06])
    keys = functools.reduce(operator.iadd, labels(), [])
    scores = np.zeros(len(keys))
    scores[keys.index("22-in")] = 1
    scores[keys.index("22-random_in_07")] = 1
    table = compare(keys, scores).set_index(["family", "layer", "side"])
    assert len(table) == 16
    assert table.at[("random", 22, "in"), "p_holm"] == pytest.approx(8 / 101)
    assert table.at[("shuffle", 22, "in"), "p_holm"] == pytest.approx(4 / 101)
    assert table.at[("matched_shuffle", 22, "in"), "p_emp"] == 1
