import numpy as np
import pytest

from common import dataset, save
from geometry import basis, controls, parts, stability, unit
from prepare import validate
from schedule import design, interventions, select
from shards import axes_hash, commit, complete, load


def test_geometry_and_controls():
    rng = np.random.default_rng(13)
    r = rng.normal(size=(24, 24))
    w = rng.normal(size=(50, 24))
    v, e = basis(r, w.T @ w, 6)
    np.testing.assert_allclose(e, np.linalg.svd(w @ r, compute_uv=False) ** 2)
    pairs = rng.normal(size=(30, 24))
    d = pairs.mean(0)
    x, y = parts(v, d)
    np.testing.assert_allclose(x + y, d)
    assert abs(x @ y) < 1e-10
    dirs, energy = controls(v, pairs, 22)
    assert 0 < energy < 1 and len(dirs) == 83
    assert axes_hash(dirs) == axes_hash(controls(v, pairs, 22)[0])
    for key, axis in dirs.items():
        assert np.isclose(axis @ axis, 1)
        if "out" in key:
            assert np.linalg.norm(v.T @ axis) < 1e-9
        elif key != "full":
            assert np.isclose(np.linalg.norm(v.T @ axis), 1)
    with pytest.raises(ValueError):
        unit(np.zeros(24))
    assert len(controls(v, pairs, 22, 0)[0]) == 3
    x = rng.normal(size=(30, 12, 2, 24))
    x[:, :, 0, 0] += 10
    assert stability(x)["pair_acc"] > 0.98


def test_coverage():
    rows = dataset()
    validate(rows)
    jobs = {r["job"] for r in rows if r["task"] == "occupation" and not r["original_job"]}
    assert len(jobs) == 43
    for task in ("winogender", "object", "bbq"):
        a = select(rows, task, 0.25)
        assert a == select(rows, task, 0.25)
        if task == "winogender":
            assert len(a) == 24 * len({r["job"] for r in a})
        if task == "bbq":
            assert len({(r["family"], r["context"], r["polarity"]) for r in a}) == 200
    with pytest.raises(ValueError):
        validate(rows[:-1])


def test_schedule():
    labels = interventions("occupation")
    assert len(labels) == len(set(labels)) == 271
    for i in (22, 30):
        for side in ("in", "out"):
            for kind in ("random", "shuffle", "matched_shuffle"):
                assert sum(s.startswith(f"{i}-256-{kind}_{side}_") for s in labels) == 20
    assert len(interventions("bbq")) == 11
    times = {task: {"seconds": {"0": 1.2, "22": 0.6, "30": 0.3}} for task in ("occupation", "bbq")}

    def batches(items):
        for j in range(0, len(items), 4):
            yield items[j : j + 4], 64

    result = design(dataset(), times, batches)
    assert result["tasks"]["occupation"]["examples"] == 1660


def test_recovery(tmp_path):
    p = tmp_path / "unit.npz"
    a = np.arange(20).reshape(2, 2, 5)
    assert not complete(p, "a")
    commit(p, "a", a)
    np.testing.assert_array_equal(load(p, "a", a.shape), a)
    with pytest.raises(ValueError):
        complete(p, "b")
    p.write_bytes(b"interrupted")
    assert not complete(p, "a")
    commit(p, "a", a)
    with pytest.raises(ValueError):
        load(p, "a", (99,))
    with pytest.raises(ValueError):
        commit(p, "a", np.array([np.nan]))
    q = tmp_path / "plan.json"
    save(q, {"n": 1}, True)
    with pytest.raises(ValueError):
        save(q, {"n": 2}, True)
