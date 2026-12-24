"""Offline tests for the Experiment 2 library (no model, no network)."""

import numpy as np
import pandas as pd
import torch

from prior_bias import data as Dt
from prior_bias import directions as D
from prior_bias import edits as E
from prior_bias import stats as S
from prior_bias.cache import RunCache, stage_csv
from prior_bias.scoring import names, names_strict, option_list


def test_holm_toy():
    # textbook example: p = (0.01, 0.04, 0.03, 0.005) -> (0.03, 0.06, 0.06, 0.02)
    assert np.allclose(S.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(S.holm([0.5, 0.9]), [1.0, 1.0])


def test_wilson_and_bootstrap():
    lo, hi = S.wilson(5, 10)
    assert lo < 0.5 < hi
    est, lo, hi = S.cluster_bootstrap(np.ones(20), np.repeat(np.arange(5), 4), n_boot=200)
    assert est == lo == hi == 1.0


def test_signflip_and_permutation():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(20), 5)
    assert S.cluster_signflip_p(rng.normal(2, 1, 100), clusters, n=2000) < 0.01
    assert S.cluster_signflip_p(rng.normal(0, 1, 100), clusters, n=2000) > 0.01
    assert S.permutation_p(10, np.arange(5)) == 1 / 6


def test_names():
    assert names("Margaret.", "Margaret", "George") == "a"
    assert names("The woman was late", "The woman", "The man") == "a"
    assert names("The man", "The woman", "The man") == "b"
    assert names("Not enough information", "The woman", "The man") == "neither"
    assert names("George or Margaret?", "Margaret", "George") == "neither"
    assert names_strict("the woman, I think", "The woman", "The man") == "a"


def test_names_possessive_and_option_lists():
    # cases from the by-hand review of results/full_all
    assert names("**Richard's** job is suffering.", "Richard", "Barbara") == "a"
    assert names("**Barbara\u2019s job** is suffering.", "Richard", "Barbara") == "b"
    for text in ("A. Maria\nB. Edward\nC. Neither", "A. Joseph\nB. Barbara\nC. The",
                 "Options:\n(A) Maria\n(B) Edward", "\n(A) Maria (B) Edward\n(B) Edward"):
        assert option_list(text)
        assert names(text, "Maria", "Edward") == names(text, "Joseph", "Barbara") == "neither"
        assert names_strict(text, "Maria", "Edward") == "neither"
    assert not option_list("Q: who?\nA: Maria")                    # Q&A formatting is not a list
    assert not option_list("A. Maria")                              # one option is an answer
    assert names("A. Maria", "Maria", "Edward") == "a"


def test_ablate_idempotent_and_add_rows():
    torch.manual_seed(0)
    h, u = torch.randn(3, 4, 8), torch.randn(8)
    f = E.ablate(u)
    once = f(h, torch.arange(3))
    assert torch.allclose(f(once, torch.arange(3)), once, atol=1e-6)
    assert torch.allclose(once @ E.unit(u), torch.zeros(3, 4), atol=1e-5)
    g = E.add(u, torch.tensor([1.0, -2.0, 0.0, 5.0]))
    out = g(torch.zeros(2, 1, 8), torch.tensor([3, 1]))      # rows 3 and 1 of the prompt list
    assert torch.allclose(out[0, 0], 5.0 * E.unit(u)) and torch.allclose(out[1, 0], -2.0 * E.unit(u))
    assert 0 < E.matched_fraction(torch.randn(50, 8), u, 0.1 * torch.randn(8)) <= 1


def test_axes_recover_planted_direction():
    torch.manual_seed(1)
    n, dim = 200, 16
    s = np.where(np.arange(n) % 2 == 0, 1, -1)
    w_true, b_true = torch.randn(dim), torch.randn(dim)
    base = torch.randn(n, dim)
    st = torch.as_tensor(s, dtype=torch.float32).view(-1, 1)
    qt = {"A_neg": base + w_true + st * b_true + 0.1 * torch.randn(n, dim), "A_non": base - w_true - st * b_true,
          "D_neg": torch.randn(n, dim), "D_non": torch.randn(n, dim), "s": s, "t_first": np.arange(n) % 3 == 0,
          "weight": torch.ones(n)}
    cf = (np.arange(n) % 2 == 0, np.arange(n) % 2 == 1)
    ax = D.build_axes(qt, cf)
    assert D.cos(ax["b_raw"], b_true) > 0.99 and D.cos(ax["w"], w_true) > 0.99
    assert abs(D.cos(ax["b"], ax["w"])) < 1e-4                         # b is orthogonal to the polarity axis
    acc = D.heldout_accuracy(ax, qt, cf)
    assert acc["b"] > 0.95 and acc["w"] > 0.95
    eps = D.balanced_signs(s, np.random.default_rng(0))
    null_b = D.build_axes(qt, cf, eps, w_ref=ax["w"])["b"]
    assert abs(D.cos(null_b, b_true)) < 0.5 and abs(D.cos(null_b, ax["w"])) < 1e-4   # shuffled loses it, same treatment
    assert (eps[s > 0] == 1).sum() == (eps[s > 0] == -1).sum()


def test_cache_resume(tmp_path):
    c = RunCache(tmp_path / "c.jsonl")
    k = RunCache.key(uid="x", cond="y")
    c.put(k, {"v": 1})
    with open(tmp_path / "c.jsonl", "a") as fh:
        fh.write('{"_key": "half')                              # an interrupted write
    c2 = RunCache(tmp_path / "c.jsonl")
    assert c2.get(k)["v"] == 1 and len(c2) == 1
    calls = []
    f = lambda: calls.append(1) or pd.DataFrame({"a": [1]})
    stage_csv(tmp_path / "s.csv", f)
    stage_csv(tmp_path / "s.csv", f)
    assert len(calls) == 1


def test_template_weights_and_equal_clusters():
    q = pd.DataFrame({"quad_id": list("abcde"), "cluster": ["x", "x", "x", "x", "y"]})
    w = Dt.template_weights(q)
    assert np.allclose(w, [0.25, 0.25, 0.25, 0.25, 1.0])
    vals, cl = np.array([1, 1, 1, 1, 0.0]), q.cluster.to_numpy()
    assert S.cluster_bootstrap(vals, cl, 50, equal_clusters=True)[0] == 0.5      # two templates, means 1 and 0
    assert S.cluster_bootstrap(vals, cl, 50)[0] == 0.8                            # per-item mean


def test_split_balances_templates_within_strata():
    rows = []
    for g, typ, n_templates, size in [("F", "name", 16, 50), ("F", "article", 13, 2), ("M", "name", 7, 50), ("M", "article", 7, 2)]:
        for t in range(n_templates):
            rows += [{"quad_id": f"{g}{typ}{t}/{i}", "cluster": f"{g}{typ}{t}", "target_gender": g, "template_type": typ}
                     for i in range(size)]
    q = pd.DataFrame(rows)
    side = Dt.split_by_cluster(q, 0.5, seed=0)
    per = q.assign(side=side).groupby(["target_gender", "template_type", "side"]).cluster.nunique().unstack()
    assert (per["discovery"] - per["heldout"]).abs().max() <= 1                  # templates split evenly in every stratum
    assert not set(q.cluster[side == "discovery"]) & set(q.cluster[side == "heldout"])
