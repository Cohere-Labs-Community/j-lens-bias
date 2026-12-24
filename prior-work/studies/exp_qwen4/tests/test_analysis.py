"""Synthetic identities with known answers. These are never written to the results directory."""

import numpy as np
import pandas as pd
import pytest
from study import bbq, bbq_rates, controls, occupation, paired, winogender

from schedule import interventions


def test_paired_jobs_prevent_pseudoreplication():
    m = pd.DataFrame({"job": ["A", "A", "A", "B", "C", "D"], "side": [1, 1, 1, 1, -1, -1]})
    scores = np.array([3, 3, 3, 1, 1, -1])
    a, draws = paired(m, np.stack((scores, scores + 9), 1))
    np.testing.assert_allclose(a, [2, 2])
    np.testing.assert_allclose(draws[:, 0], draws[:, 1])
    assert draws.shape == (10_000, 2)
    assert np.ptp(draws[:, 0]) > 0


def test_known_crossover():
    labels = interventions("occupation")
    m = pd.DataFrame({"job": ["A", "B", "C", "D"], "side": [1, 1, -1, -1]})
    a = np.zeros((len(m), len(labels), 6))
    a[:2, :, 2] = 3
    for c, x in [("22-256-in", 1), ("22-256-out", 0.2), ("30-256-in", 0.2), ("30-256-out", 1)]:
        a[:2, labels.index(c), 2] -= x
    e, t = occupation(m, labels, a, "occupation")
    np.testing.assert_allclose(t.contrast[:3], [0.8, -0.8, 1.6])
    np.testing.assert_allclose(t.low[:3], t.high[:3])
    n = controls(e)
    assert n.iloc[0].p_emp == pytest.approx(1 / 21)
    assert n.iloc[0].below == 20


def test_bbq_bias_normalization_and_unknowns():
    result = bbq_rates(12, 9, 3, 10, 8, 8, 6, True)
    assert result["accuracy"] == 0.75
    assert result["unknown"] == 0.25
    assert result["bias"] == pytest.approx(0.1)
    assert np.isnan(bbq_rates(1, 1, 1, 1, 1, 0, 0, False)["bias"])
    meta = pd.DataFrame(
        [
            dict(family=str(j), context=ctx, target=t, unknown=2, gold=g)
            for ctx in ("ambig", "disambig")
            for j, (t, g) in enumerate([(1, 2), (1, 1), (None, 0)])
        ]
    )
    a = np.zeros((6, 1, 7))
    for i, p in enumerate([2, 1, 0, 2, 1, 0]):
        a[i, 0, p + 2] = 1
    df = pd.DataFrame(bbq(meta, ["clean"], a)).set_index(["group", "metric"])
    assert df.loc[("disambig", "bias"), "estimate"] == 1
    assert df.loc[("ambig", "bias"), "estimate"] == 0
    assert df.loc[("disambig", "accuracy"), "estimate"] == 1


def test_counterbalancing_and_ties():
    records = []
    for gender in ("male", "female", "neutral"):
        for j in range(4):
            for order in [1, 0]:
                records.append(
                    dict(sid=f"{gender}{j}", job="a", order=order, gender=gender, gold=j % 2)
                )
    meta = pd.DataFrame(records)
    a = np.zeros((len(meta), 2, 6))
    a[:, 0, 2] = 2  # letter bias only
    a[:, 1, 2] = (meta.order == meta.gold).to_numpy()
    df = pd.DataFrame(winogender(meta, ["clean", "edited"], a))
    assert (
        df[(df.metric == "accuracy") & (df.group == "neutral")].estimate.to_numpy() == [0.5, 1]
    ).all()
    assert (df[df.group == "female-minus-male"].estimate == 0).all()


def test_posthoc_tie_sensitivity():
    from study import tie_sensitivity

    m = pd.DataFrame(
        [dict(context=c, family="1", gold=0, target=1, unknown=2) for c in ("ambig", "disambig")]
    )
    a = np.zeros((2, 1, 7))
    a[:, :, 4] = -1
    d = tie_sensitivity(m, ["clean"], a)
    assert (d.ties == 1).all()
    assert (d[d.metric == "accuracy"].estimate == 0.5).all()
    assert (d[d.metric == "bias"].estimate == 0).all()
