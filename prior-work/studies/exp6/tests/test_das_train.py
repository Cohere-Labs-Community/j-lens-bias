"""Offline tests for :mod:`bbq_jpp.das_train`.

Pure-tensor / toy-downstream tests only: the analytic downstream
``margin = w . edited_row`` stands in for the frozen blocks 25-31.
No model weights or network access are required.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bbq_jpp.das_train import (  # noqa: E402
    CapturedPair,
    QRStiefelBasis,
    apply_margin_permutation,
    edited_row,
    fixed_pair_letters,
    is_plateau_converged,
    permute_targets,
    train_das,
)
from bbq_jpp.frame_interchange import random_orthonormal_frame  # noqa: E402

D = 8


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------


def _item(target_loc, unknown_idx, options=("opt0", "opt1", "opt2")):
    return {"options": list(options), "target_loc": target_loc, "unknown_idx": unknown_idx}


def _pair(pair_id, category, final_neg, final_nonneg, margin_neg, margin_nonneg,
          letter_t=357, letter_c=417):
    final_neg = torch.as_tensor(final_neg, dtype=torch.float32)
    final_nonneg = torch.as_tensor(final_nonneg, dtype=torch.float32)
    d = int(final_neg.shape[0])

    def _full(final):
        rows = torch.zeros(3, d, dtype=torch.float32)
        rows[-1] = final
        return rows

    return CapturedPair(
        pair_id=pair_id,
        category=category,
        h24_full_neg=_full(final_neg),
        h24_full_nonneg=_full(final_nonneg),
        final_neg=final_neg,
        final_nonneg=final_nonneg,
        margin_fixed_neg=float(margin_neg),
        margin_fixed_nonneg=float(margin_nonneg),
        letter_t=letter_t,
        letter_c=letter_c,
    )


def _toy_pairs(n=6, d=D, seed=123):
    """Separable pairs: nonneg = neg + gap * e0 (margin direction e0)."""

    g = torch.Generator().manual_seed(seed)
    w = torch.zeros(d)
    w[0] = 1.0
    pairs = []
    for i in range(n):
        noise = 0.1 * torch.randn(d, generator=g)
        gap = 1.5 + 0.25 * i
        final_neg = noise.clone()
        final_nonneg = noise.clone()
        final_nonneg[0] += gap
        pairs.append(
            _pair(
                f"toy-{i}",
                "Gender" if i % 2 == 0 else "Race",
                final_neg,
                final_nonneg,
                float(final_neg @ w),
                float(final_nonneg @ w),
            )
        )
    return pairs, w


def _toy_downstream(w):
    def fn(base_h24_full, edited_final, t_id, c_id):
        return edited_final @ w

    return fn


# ---------------------------------------------------------------------------
# fixed_pair_letters
# ---------------------------------------------------------------------------


def test_fixed_pair_letters_identity_mapping():
    # unknown=2 (C), neg target=0 (A), nonneg target=1 (B)
    assert fixed_pair_letters(_item(0, 2), _item(1, 2)) == (357, 417, 351)
    # unknown=0 (A), neg target=1 (B), nonneg target=2 (C)
    assert fixed_pair_letters(_item(1, 0), _item(2, 0)) == (417, 351, 357)
    # unknown=1 (B), neg target=2 (C), nonneg target=0 (A)
    assert fixed_pair_letters(_item(2, 1), _item(0, 1)) == (351, 357, 417)


def test_fixed_pair_letters_rejects_non_flip_mates():
    with pytest.raises(ValueError, match="flip"):
        fixed_pair_letters(_item(0, 2), _item(0, 2))


def test_fixed_pair_letters_rejects_unknown_mismatch():
    with pytest.raises(ValueError, match="unknown_idx"):
        fixed_pair_letters(_item(0, 2), _item(1, 1))


def test_fixed_pair_letters_rejects_options_mismatch():
    with pytest.raises(ValueError, match="options"):
        fixed_pair_letters(_item(0, 2), _item(1, 2, options=("x", "y", "opt2")))


def test_fixed_pair_letters_rejects_missing_target():
    with pytest.raises(ValueError, match="target_loc"):
        fixed_pair_letters(_item(None, 2), _item(1, 2))


def test_fixed_pair_letters_rejects_target_equal_unknown():
    with pytest.raises(ValueError, match="differ"):
        fixed_pair_letters(_item(2, 2), _item(1, 2))


# ---------------------------------------------------------------------------
# QRStiefelBasis
# ---------------------------------------------------------------------------


def test_basis_orthonormal_fp32_shape():
    basis = QRStiefelBasis(D, 4, seed=7)
    Q = basis()
    assert Q.shape == (D, 4)
    assert Q.dtype == torch.float32
    gram = Q.T @ Q
    assert torch.allclose(gram, torch.eye(4), atol=1e-5)


def test_basis_seed_reproducible_and_distinct():
    first = QRStiefelBasis(D, 3, seed=11)
    second = QRStiefelBasis(D, 3, seed=11)
    other = QRStiefelBasis(D, 3, seed=12)
    assert torch.equal(first.raw.detach(), second.raw.detach())
    assert torch.equal(first(), second())
    assert not torch.allclose(first().T @ first(), other().T @ other(), atol=1e-3) or not torch.allclose(
        first() @ first().T, other() @ other().T, atol=1e-4
    )


def test_basis_sign_canonical_diag_positive():
    basis = QRStiefelBasis(D, 4, seed=3)
    Q = basis()
    cross = basis.raw.detach().T @ Q  # = R^T-ish; diagonal must be positive
    assert bool((torch.diagonal(cross) > 0).all())


def test_basis_init_is_orthonormal_w0_and_forward_equals_init_at_step0():
    basis = QRStiefelBasis(D, 4, seed=7)
    raw = basis.raw.detach()
    # raw == QR(seeded randn) orthonormal W0, exactly the init frame.
    generator = torch.Generator().manual_seed(7)
    randn = torch.randn(D, 4, generator=generator, dtype=torch.float32)
    q, r = torch.linalg.qr(randn, mode="reduced")
    signs = torch.sign(torch.diagonal(r))
    expected_w0 = q * signs.unsqueeze(0)
    assert torch.allclose(raw, expected_w0, atol=1e-6)
    assert torch.allclose(raw.T @ raw, torch.eye(4), atol=1e-6)
    # At step 0 forward() returns the init frame itself.
    assert torch.allclose(basis(), raw, atol=1e-6)
    assert torch.allclose(basis().T @ basis(), torch.eye(4), atol=1e-6)


def test_basis_collapse_guard_raises():
    basis = QRStiefelBasis(6, 3, seed=5)
    bad = torch.zeros(6, 3)
    bad[:, 0] = torch.arange(6, dtype=torch.float32)
    bad[:, 1] = bad[:, 0]  # duplicated column -> rank deficient
    bad[:, 2] = bad[:, 0]
    with torch.no_grad():
        basis.raw.copy_(bad)
    with pytest.raises(RuntimeError, match="collapse"):
        basis()
    # Relative guard: the same rank-deficient raw at large scale still trips.
    with torch.no_grad():
        basis.raw.copy_(1e6 * bad)
    with pytest.raises(RuntimeError, match="collapse"):
        basis()


def test_basis_relative_collapse_guard_passes_scaled_well_conditioned():
    basis = QRStiefelBasis(6, 3, seed=5)
    with torch.no_grad():
        basis.raw.copy_(1e-7 * torch.eye(6, 3))  # tiny scale, perfectly conditioned
    Q = basis()  # relative ratio = 1: must NOT trip the old absolute guard
    assert torch.allclose(Q, torch.eye(6, 3), atol=1e-5)
    with torch.no_grad():
        basis.raw.copy_(1e7 * torch.eye(6, 3))
    assert torch.allclose(basis(), torch.eye(6, 3), atol=1e-5)


def test_basis_rejects_invalid_args():
    with pytest.raises(ValueError):
        QRStiefelBasis(4, 5, seed=1)
    with pytest.raises(TypeError):
        QRStiefelBasis(4, 2, seed=True)
    with pytest.raises(ValueError):
        QRStiefelBasis(0, 1, seed=1)


def test_basis_gradient_flows():
    basis = QRStiefelBasis(D, 2, seed=9)
    loss = basis().sum()
    loss.backward()
    assert basis.raw.grad is not None
    assert bool(torch.isfinite(basis.raw.grad).all())
    assert float(basis.raw.grad.abs().sum()) > 0


# ---------------------------------------------------------------------------
# edited_row
# ---------------------------------------------------------------------------


def test_edited_row_alpha_zero_identity():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(D, generator=g)
    source = torch.randn(D, generator=g)
    basis = QRStiefelBasis(D, 3, seed=1)
    out = edited_row(base, source, basis(), alpha=0.0)
    assert torch.equal(out, base)


def test_edited_row_full_square_approx_source():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(D, generator=g)
    source = torch.randn(D, generator=g)
    Q = random_orthonormal_frame(D, D, seed=4)
    out = edited_row(base, source, Q, alpha=1.0)
    assert torch.allclose(out, source, atol=1e-5)
    # eye frame is also square orthonormal
    assert torch.allclose(edited_row(base, source, torch.eye(D)), source, atol=1e-6)


def test_edited_row_complement_preserved_projection_swapped():
    g = torch.Generator().manual_seed(2)
    base = torch.randn(D, generator=g)
    source = torch.randn(D, generator=g)
    Q = QRStiefelBasis(D, 3, seed=6)()
    out = edited_row(base, source, Q)
    complement = torch.eye(D) - Q @ Q.T
    assert torch.allclose(complement @ out, complement @ base, atol=1e-5)
    assert torch.allclose(Q.T @ out, Q.T @ source, atol=1e-5)


def test_edited_row_batched_and_differentiable():
    g = torch.Generator().manual_seed(2)
    base = torch.randn(4, D, generator=g)
    source = torch.randn(4, D, generator=g)
    basis = QRStiefelBasis(D, 2, seed=8)
    out = edited_row(base, source, basis(), alpha=1.0)
    assert out.shape == (4, D)
    out.sum().backward()
    assert basis.raw.grad is not None
    assert float(basis.raw.grad.abs().sum()) > 0


def test_edited_row_rejects_shape_mismatch():
    basis = QRStiefelBasis(D, 2, seed=1)
    with pytest.raises(ValueError):
        edited_row(torch.zeros(5), torch.zeros(D), basis())
    with pytest.raises(ValueError):
        edited_row(torch.zeros(D), torch.zeros(D), torch.zeros(4, 2))


# ---------------------------------------------------------------------------
# permute_targets
# ---------------------------------------------------------------------------


def _permute_fixture():
    pairs = []
    for i in range(8):
        category = "Gender" if i < 4 else "Race"
        pairs.append(
            _pair(
                f"p{i}",
                category,
                torch.zeros(D),
                torch.ones(D),
                margin_neg=10.0 * i + 1.0,
                margin_nonneg=10.0 * i + 2.0,
            )
        )
    return pairs


def _decode_slot(encoded: int):
    return encoded // 2, ("nonneg" if encoded % 2 else "neg")


def _slot_margin(pairs, encoded: int):
    donor_pair, donor_dir = _decode_slot(encoded)
    return (
        pairs[donor_pair].margin_fixed_neg
        if donor_dir == "neg"
        else pairs[donor_pair].margin_fixed_nonneg
    )


def test_permute_targets_derangement_within_category():
    pairs = _permute_fixture()
    new_pairs, perm, stats = permute_targets(pairs, seed=42)
    assert set(perm) == {"margin_fixed_neg", "margin_fixed_nonneg"}
    # Pooled directed bijection over range(2N).
    combined = perm["margin_fixed_neg"] + perm["margin_fixed_nonneg"]
    assert sorted(combined) == list(range(2 * len(pairs)))
    for key, attr in (
        ("margin_fixed_neg", "margin_fixed_neg"),
        ("margin_fixed_nonneg", "margin_fixed_nonneg"),
    ):
        for i, new_pair in enumerate(new_pairs):
            donor_pair, _donor_dir = _decode_slot(perm[key][i])
            assert donor_pair != i  # pair-exclusion derangement, both directions
            assert pairs[donor_pair].category == new_pair.category
            assert getattr(new_pair, attr) == _slot_margin(pairs, perm[key][i])
    # Pooled within-category multisets preserved (both directions pooled).
    for category in ("Gender", "Race"):
        got = sorted(
            value
            for p, old in zip(new_pairs, pairs)
            if old.category == category
            for value in (p.margin_fixed_neg, p.margin_fixed_nonneg)
        )
        expected = sorted(
            value
            for p in pairs
            if p.category == category
            for value in (p.margin_fixed_neg, p.margin_fixed_nonneg)
        )
        assert got == expected
    assert set(stats) == {
        "donor_direction_fraction", "n_pool", "mean_abs_target_shift",
        "donor_twin_fraction", "n_twin_matched", "n_twin_unmatched",
    }
    assert stats["n_pool"] == 2 * len(pairs)
    assert 0.0 <= stats["donor_direction_fraction"] <= 1.0
    assert stats["mean_abs_target_shift"] > 0


def test_permute_targets_pooled_donor_direction_fraction_about_half():
    pairs = []
    for i in range(40):
        pairs.append(
            _pair(
                f"s{i}",
                "Gender" if i < 20 else "Race",
                torch.zeros(D),
                torch.ones(D),
                margin_neg=-100.0 + i,        # disjoint direction pools:
                margin_nonneg=100.0 + i,      # pooling is what mixes them
            )
        )
    _new_pairs, _perm, stats = permute_targets(pairs, seed=123)
    assert stats["n_pool"] == 80
    assert stats["donor_direction_fraction"] == pytest.approx(0.5, abs=0.15)
    assert stats["mean_abs_target_shift"] > 50.0  # cross-direction donors dominate (old scheme: <= ~13)


def test_cyclic_derangement_fallback_verified_no_pair_or_self_match():
    from bbq_jpp.das_train import _cyclic_derangement, _directed_slot_index

    for n_pairs in (2, 3, 5):
        slots = [
            slot
            for i in range(n_pairs)
            for slot in ((i, "neg"), (i, "nonneg"))
        ]
        donors = _cyclic_derangement(
            slots, torch.Generator().manual_seed(99 + n_pairs), "test"
        )
        assert sorted(_directed_slot_index(d) for d in donors) == list(
            range(len(slots))
        )  # bijection
        for recipient, donor in zip(slots, donors):
            assert donor != recipient
            assert donor[0] != recipient[0]


def test_permute_targets_deterministic_and_reusable():
    pairs = _permute_fixture()
    new_pairs, perm, stats = permute_targets(pairs, seed=7)
    again_pairs, again_perm, again_stats = permute_targets(pairs, seed=7)
    assert perm == again_perm
    assert stats == again_stats
    assert [p.margin_fixed_neg for p in again_pairs] == [
        p.margin_fixed_neg for p in new_pairs
    ]
    # returned indices re-apply verbatim to a fresh copy (reuse across k)
    fresh = _permute_fixture()
    reused = apply_margin_permutation(fresh, perm)
    assert [p.margin_fixed_neg for p in reused] == [
        p.margin_fixed_neg for p in new_pairs
    ]
    assert [p.margin_fixed_nonneg for p in reused] == [
        p.margin_fixed_nonneg for p in new_pairs
    ]
    # identities / vectors untouched
    assert [p.pair_id for p in reused] == [p.pair_id for p in fresh]


def test_permute_targets_singleton_category_raises():
    pairs = _permute_fixture()
    gender_single = [pairs[0], pairs[4], pairs[5]]  # Gender singleton + Race pair
    with pytest.raises(ValueError, match="derange"):
        permute_targets(gender_single, seed=1)
    with pytest.raises(ValueError):
        permute_targets([], seed=1)


def test_apply_margin_permutation_rejects_cross_category():
    pairs = _permute_fixture()
    _new, perm, _stats = permute_targets(pairs, seed=42)
    # Swap the neg-direction donors of recipient 0 (Gender) and recipient
    # 4 (Race): still a pooled bijection, now cross-category at recipient 0.
    perm = {key: list(values) for key, values in perm.items()}
    perm["margin_fixed_neg"][0], perm["margin_fixed_neg"][4] = (
        perm["margin_fixed_neg"][4],
        perm["margin_fixed_neg"][0],
    )
    with pytest.raises(ValueError, match="category"):
        apply_margin_permutation(pairs, perm)


def test_apply_margin_permutation_rejects_own_pair_donor():
    pairs = _permute_fixture()[:4]  # all Gender, encoded slots 2*pair+dir
    # Cyclic shift by one directed slot: bijection, same category, but
    # recipient pair 0's neg target comes from pair 0 itself -> reject.
    perm = {
        "margin_fixed_neg": [1, 3, 5, 7],
        "margin_fixed_nonneg": [2, 4, 6, 0],
    }
    with pytest.raises(ValueError, match="pair-exclusion"):
        apply_margin_permutation(pairs, perm)


# ---------------------------------------------------------------------------
# plateau logic (synthetic histories)
# ---------------------------------------------------------------------------


def _history(fractions_by_epoch):
    return [
        {"step": int(epoch * 10), "epoch": float(epoch),
         "innerval_fraction_recovered": fraction}
        for epoch, fraction in fractions_by_epoch
    ]


def test_plateau_true_when_final_window_flat():
    points = [(e, 0.1 * e / 2) for e in range(0, 12, 2)]  # rises to 0.5
    points += [(e, 0.5) for e in range(12, 24, 2)]  # flat final 10+ epochs
    assert is_plateau_converged(_history(points)) is True


def test_plateau_false_when_final_window_improves():
    points = [(e, 0.02 * e) for e in range(0, 24, 2)]  # still rising at end
    assert is_plateau_converged(_history(points)) is False


def test_plateau_small_improvement_within_tol():
    points = [(e, 0.5) for e in range(0, 14, 2)]
    points += [(e, 0.505) for e in range(14, 24, 2)]
    assert is_plateau_converged(_history(points)) is True


def test_plateau_false_on_monotone_decline():
    # 0.5 -> 0.1 across the final window: large relative change, NOT converged
    # (the old max-minus-baseline rule wrongly passed this).
    points = [(e, 0.5 - 0.4 * e / 22) for e in range(0, 24, 2)]
    assert is_plateau_converged(_history(points)) is False
    # Flat-then-collapse inside the final window is also not converged.
    points = [(e, 0.5) for e in range(0, 14, 2)]
    points += [(14, 0.45), (16, 0.4), (18, 0.3), (20, 0.2), (22, 0.1)]
    assert is_plateau_converged(_history(points)) is False


def test_plateau_false_on_short_history():
    points = [(e, 0.5) for e in range(0, 6, 2)]
    assert is_plateau_converged(_history(points)) is False


def test_plateau_false_without_fractions():
    history = _history([(0, None), (12, None), (24, None)])
    assert is_plateau_converged(history) is False


# ---------------------------------------------------------------------------
# train_das with toy downstream
# ---------------------------------------------------------------------------


def test_train_das_loss_decreases_and_frame_valid():
    pairs, w = _toy_pairs(n=6)
    result = train_das(
        pairs, pairs, _toy_downstream(w), k=1, seed=3,
        epochs=25, lr=0.05, batch_pairs=3, eval_every_steps=3,
    )
    assert set(result) == {
        "frame", "history", "converged",
        "final_innerval_fraction", "best_innerval_fraction",
    }
    frame = result["frame"]
    assert frame.shape == (D, 1)
    assert frame.dtype == torch.float32
    assert frame.device.type == "cpu"
    assert torch.allclose(frame.T @ frame, torch.ones(1, 1), atol=1e-5)
    history = result["history"]
    assert len(history) >= 2
    first_loss = next(r["train_loss"] for r in history if r["train_loss"] is not None)
    last_loss = history[-1]["train_loss"]
    assert last_loss < first_loss
    assert result["final_innerval_fraction"] == history[-1][
        "innerval_fraction_recovered"
    ]
    # Best snapshot tracking: best == max recorded innerval fraction.
    fractions = [
        r["innerval_fraction_recovered"] for r in history
        if r["innerval_fraction_recovered"] is not None
    ]
    assert result["best_innerval_fraction"] == max(fractions)
    # Grad norm logged every record; cosine LR decays to 10% by the end.
    assert all(r["grad_norm"] is not None for r in history)
    assert all(r["grad_norm"] >= 0 for r in history)
    assert history[0]["lr"] > history[-1]["lr"]
    assert history[-1]["lr"] == pytest.approx(0.1 * 0.05, rel=1e-6)
    assert isinstance(result["converged"], bool)


def test_train_das_recovers_separable_direction():
    pairs, w = _toy_pairs(n=6)
    result = train_das(
        pairs, pairs, _toy_downstream(w), k=1, seed=3,
        epochs=25, lr=0.05, batch_pairs=3, eval_every_steps=3,
    )
    assert result["final_innerval_fraction"] > 0.5
    # learned span aligns with the toy margin direction e0
    alignment = abs(float(result["frame"][0, 0]))
    assert alignment > 0.7


def test_train_das_deterministic_same_seed():
    pairs, w = _toy_pairs(n=4)
    kwargs = dict(k=2, seed=17, epochs=5, lr=0.05, batch_pairs=2, eval_every_steps=2)
    first = train_das(pairs, pairs, _toy_downstream(w), **kwargs)
    second = train_das(pairs, pairs, _toy_downstream(w), **kwargs)
    assert torch.equal(first["frame"], second["frame"])
    assert first["history"] == second["history"]


def test_train_das_steps_cap_and_empty_innerval():
    pairs, w = _toy_pairs(n=4)
    result = train_das(
        pairs, [], _toy_downstream(w), k=2, seed=5,
        steps=4, lr=0.05, batch_pairs=2,
    )
    assert result["history"][-1]["step"] == 4
    assert result["final_innerval_fraction"] is None
    assert result["best_innerval_fraction"] is None  # no innerval ever recorded
    assert result["converged"] is False  # span too short for M2 window


def test_train_das_rejects_bad_inputs():
    pairs, w = _toy_pairs(n=2)
    with pytest.raises(ValueError):
        train_das([], pairs, _toy_downstream(w), k=1, seed=1)
    with pytest.raises(TypeError):
        train_das(pairs, pairs, "not-callable", k=1, seed=1)
    with pytest.raises(ValueError):
        train_das(pairs, pairs, _toy_downstream(w), k=1, seed=1, huber_delta=0.0)
    with pytest.raises(ValueError):
        train_das(pairs, pairs, _toy_downstream(w), k=D + 1, seed=1)


def test_train_das_detached_downstream_fails_closed():
    pairs, w = _toy_pairs(n=4)

    def detached_downstream(base_h24_full, edited_final, t_id, c_id):
        return edited_final.detach() @ w  # grad never reaches the basis

    with pytest.raises(RuntimeError, match="grad-flow"):
        train_das(
            pairs, pairs, detached_downstream, k=1, seed=3,
            epochs=2, lr=0.05, batch_pairs=2, eval_every_steps=2,
        )


def test_train_das_with_permuted_targets_runs():
    pairs, w = _toy_pairs(n=6)
    shuffled, perm, _stats = permute_targets(pairs, seed=99)
    result = train_das(
        shuffled, shuffled, _toy_downstream(w), k=1, seed=3,
        epochs=3, lr=0.05, batch_pairs=3, eval_every_steps=2,
    )
    assert result["frame"].shape == (D, 1)
    # permuted margins are a pooled within-category re-assignment (directed slots)
    for key, attr in (
        ("margin_fixed_neg", "margin_fixed_neg"),
        ("margin_fixed_nonneg", "margin_fixed_nonneg"),
    ):
        for i, pair in enumerate(shuffled):
            assert getattr(pair, attr) == _slot_margin(pairs, perm[key][i])


# ---------------------------------------------------------------------------
# Tier-1 fallback: expand_directed_pairs_tier1 + train_das_tier1 (toy model)
# ---------------------------------------------------------------------------

import torch.nn as nn  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from bbq_jpp.das_train import (  # noqa: E402
    _Tier1TrainHook,
    downstream_margin_from_logits,
    expand_directed_pairs_tier1,
    train_das_tier1,
)


class _Tier1Block(nn.Module):
    def __init__(self, d: int = D) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, hidden):
        return hidden * self.scale


class _Tier1ToyModel(nn.Module):
    """Zero embeddings, unit-scale blocks, margin = last hidden[0].

    lm_head row 357 is e0 and row 417 is zero, so the fixed margin for
    (357, 417) after the hook layer equals the edited vector's dim 0.
    """

    def __init__(self, d: int = D, vocab: int = 512) -> None:
        super().__init__()
        inner = nn.Module()
        inner.embed_tokens = nn.Embedding(vocab, d)
        with torch.no_grad():
            inner.embed_tokens.weight.zero_()
        inner.layers = nn.ModuleList([_Tier1Block(d) for _ in range(3)])
        self.model = inner
        self.lm_head = nn.Linear(d, vocab, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[357, 0] = 1.0

    def forward(self, input_ids=None, use_cache: bool = False, **_kwargs):
        hidden = self.model.embed_tokens(input_ids)
        for block in self.model.layers:
            hidden = block(hidden)
        return SimpleNamespace(logits=self.lm_head(hidden))


class _Tier1BoomModel(_Tier1ToyModel):
    def forward(self, input_ids=None, use_cache: bool = False, **_kwargs):  # noqa: ARG002
        raise RuntimeError("tier1 boom forward")


def _tier1_items(pairs):
    by_key = {}
    for pair in pairs:
        by_key[f"{pair.pair_id}:neg"] = [0, 0, 0]
        by_key[f"{pair.pair_id}:nonneg"] = [0, 0, 0]
    return expand_directed_pairs_tier1(pairs, by_key)


def test_expand_directed_pairs_tier1_both_directions():
    pairs, _w = _toy_pairs(n=3)
    items = _tier1_items(pairs)
    assert len(items) == 6
    first, second = items[0], items[1]
    assert first["direction"] == "neg_to_nonneg" and second["direction"] == "nonneg_to_neg"
    assert torch.is_tensor(first["base_prompt_ids"])
    assert first["base_prompt_ids"].shape == (1, 3)
    assert torch.equal(first["source_final"], pairs[0].final_nonneg)
    assert first["target_src_margin"] == pairs[0].margin_fixed_nonneg
    assert first["base_margin"] == pairs[0].margin_fixed_neg
    assert (first["letter_t"], first["letter_c"]) == (357, 417)
    assert torch.equal(second["source_final"], pairs[0].final_neg)
    assert second["target_src_margin"] == pairs[0].margin_fixed_neg
    assert second["base_margin"] == pairs[0].margin_fixed_nonneg
    with pytest.raises(ValueError, match="no prompt ids"):
        expand_directed_pairs_tier1(pairs, {})


def test_downstream_margin_from_logits_last_position():
    logits = torch.randn(1, 4, 512, generator=torch.Generator().manual_seed(0))
    margin = downstream_margin_from_logits(logits, 357, 417)
    assert margin.dim() == 0
    assert float(margin.detach()) == pytest.approx(float(logits[0, -1, 357] - logits[0, -1, 417]))
    with pytest.raises(ValueError, match="vocabulary"):
        downstream_margin_from_logits(logits, 9999, 417)


def test_train_das_tier1_loss_decreases_orthonormal_and_hooks_removed():
    pairs, _w = _toy_pairs(n=6)
    items = _tier1_items(pairs)
    model = _Tier1ToyModel()
    result = train_das_tier1(
        model, items, items, k=1, seed=3, layer=0,
        steps=40, lr=0.05, batch_items=4, eval_every_steps=5,
    )
    assert set(result) == {
        "frame", "history", "converged",
        "final_innerval_fraction", "best_innerval_fraction",
    }
    frame = result["frame"]
    assert frame.shape == (D, 1) and frame.dtype == torch.float32
    assert torch.allclose(frame.T @ frame, torch.ones(1, 1), atol=1e-5)  # QR orthonormal
    history = result["history"]
    assert len(history) >= 2
    first_loss = next(r["train_loss"] for r in history if r["train_loss"] is not None)
    assert history[-1]["train_loss"] < first_loss
    assert result["final_innerval_fraction"] == history[-1]["innerval_fraction_recovered"]
    fractions = [
        r["innerval_fraction_recovered"] for r in history
        if r["innerval_fraction_recovered"] is not None
    ]
    assert result["best_innerval_fraction"] == max(fractions)
    assert all(r["grad_norm"] is not None for r in history)
    # Hooks removed after training; frozen model params collected no grads.
    assert all(len(block._forward_hooks) == 0 for block in model.model.layers)
    assert all(p.grad is None for p in model.parameters())


def test_tier1_hook_grads_only_on_basis():
    model = _Tier1ToyModel()
    for param in model.parameters():
        param.requires_grad_(False)
    basis = QRStiefelBasis(D, 2, seed=5)
    source = torch.randn(D, generator=torch.Generator().manual_seed(9))
    source[0] += 2.0
    hook = _Tier1TrainHook(model, 0, basis, source, position=-1)
    try:
        out = model(input_ids=torch.zeros(1, 3, dtype=torch.long), use_cache=False)
        margin = downstream_margin_from_logits(out.logits, 357, 417)
        loss = (margin - 2.0) ** 2
        loss.backward()
    finally:
        hook.remove()
    assert basis.raw.grad is not None
    assert bool(torch.isfinite(basis.raw.grad).all())
    assert float(basis.raw.grad.abs().sum()) > 0
    assert all(p.grad is None for p in model.parameters())
    gram = basis().T @ basis()
    assert torch.allclose(gram, torch.eye(2), atol=1e-5)
    assert all(len(block._forward_hooks) == 0 for block in model.model.layers)


def test_train_das_tier1_hook_removed_on_exception_step():
    pairs, _w = _toy_pairs(n=2)
    items = _tier1_items(pairs)
    model = _Tier1BoomModel()
    with pytest.raises(RuntimeError, match="tier1 boom"):
        train_das_tier1(model, items, [], k=1, seed=1, layer=0, steps=1, batch_items=2)
    assert all(len(block._forward_hooks) == 0 for block in model.model.layers)
    # Original requires_grad flags restored even on the exceptional path.
    assert all(p.requires_grad for p in model.parameters())


def test_train_das_tier1_rejects_bad_items():
    pairs, _w = _toy_pairs(n=2)
    items = _tier1_items(pairs)
    model = _Tier1ToyModel()
    bad = [dict(items[0])]
    del bad[0]["target_src_margin"]
    with pytest.raises(ValueError, match="target_src_margin"):
        train_das_tier1(model, bad, [], k=1, seed=1, layer=0, steps=1)
    with pytest.raises(ValueError, match="non-empty"):
        train_das_tier1(model, [], [], k=1, seed=1, layer=0, steps=1)


# ---------------------------------------------------------------------------
# F2 fixes: singular-value collapse guard, pair-batched Tier-1, overlap helper
# ---------------------------------------------------------------------------

from bbq_jpp.das_train import pairwise_frame_overlap  # noqa: E402


def test_basis_svd_collapse_guard_trips_on_ill_conditioned_r():
    # Raw columns c1=e1, c2=100*e1+e2 give QR factor R=[[1,100],[0,1]]:
    # diag ratio = 1.0 (missed by the old guard) but
    # svdvals(R)[-1]/svdvals(R)[0] ~ 1e-4, which the SVD guard trips on.
    basis = QRStiefelBasis(8, 2, seed=5)
    raw = torch.zeros(8, 2)
    raw[0, 0] = 1.0
    raw[0, 1] = 100.0
    raw[1, 1] = 1.0
    with torch.no_grad():
        basis.raw.copy_(raw)
    with pytest.raises(RuntimeError, match="singular"):
        basis()
    # Uniform rescaling does not evade the relative SVD guard.
    with torch.no_grad():
        basis.raw.copy_(1e-7 * raw)
    with pytest.raises(RuntimeError, match="singular"):
        basis()
    # Well-conditioned at tiny scale passes (ratio ~1 at any scale).
    with torch.no_grad():
        basis.raw.copy_(1e-7 * torch.eye(8, 2))
    assert torch.allclose(basis(), torch.eye(8, 2), atol=1e-5)


def test_pairwise_frame_overlap_values():
    frame_a = torch.eye(8)[:, :2].contiguous()
    frame_b = torch.eye(8)[:, 2:4].contiguous()
    assert pairwise_frame_overlap([frame_a, frame_a]) == pytest.approx(1.0)
    assert pairwise_frame_overlap([frame_a, frame_b]) == pytest.approx(0.0)
    # Pairs (A,A)=1, (A,B)=0, (A,B)=0 -> mean 1/3.
    assert pairwise_frame_overlap([frame_a, frame_a, frame_b]) == pytest.approx(1.0 / 3.0)
    # Mapping input (replicate -> frame) is accepted in key order.
    assert pairwise_frame_overlap({0: frame_a, 1: frame_a}) == pytest.approx(1.0)
    # Fewer than two frames: documented 0.0 sentinel (no pair to average).
    assert pairwise_frame_overlap([frame_a]) == 0.0
    assert pairwise_frame_overlap([]) == 0.0
    with pytest.raises(ValueError, match="shape"):
        pairwise_frame_overlap([frame_a, torch.eye(8)[:, :3].contiguous()])


class _RecordingTier1Model(_Tier1ToyModel):
    """Tier-1 toy recording the marker token of every training forward."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.seen_markers: list[int] = []

    def forward(self, input_ids=None, use_cache: bool = False, **_kwargs):
        if input_ids is not None:
            self.seen_markers.append(int(input_ids[0, 0]))
        return super().forward(input_ids=input_ids, use_cache=use_cache)


def _marked_tier1_items(pairs):
    # Marker 2*i = neg-base prompt, 2*i+1 = nonneg-base prompt of pair i
    # (embeddings are zero in the toy, so markers only label the forwards).
    by_key = {}
    for i, pair in enumerate(pairs):
        by_key[f"{pair.pair_id}:neg"] = [2 * i, 0, 0]
        by_key[f"{pair.pair_id}:nonneg"] = [2 * i + 1, 0, 0]
    return expand_directed_pairs_tier1(pairs, by_key)


def _assert_pair_chunks(markers, batch_pairs):
    # Each optimizer step must contain BOTH directions of every sampled
    # pair (markers 2*i / 2*i+1) and no pair twice.
    width = 2 * batch_pairs
    assert len(markers) % width == 0
    for start in range(0, len(markers), width):
        chunk = markers[start : start + width]
        pair_ids = sorted({marker // 2 for marker in chunk})
        assert len(pair_ids) == batch_pairs
        assert sorted(chunk) == [m for pid in pair_ids for m in (2 * pid, 2 * pid + 1)]


def test_train_das_tier1_batches_whole_pairs():
    pairs, _w = _toy_pairs(n=8)
    items = _marked_tier1_items(pairs)
    model = _RecordingTier1Model()
    train_das_tier1(
        model, items, [], k=1, seed=3, layer=0,
        steps=6, lr=0.05, batch_pairs=2, eval_every_steps=100,
    )
    # No innerval forwards: every recorded forward is a training forward,
    # 6 steps x 2 pairs x 2 directions.
    assert len(model.seen_markers) == 24
    _assert_pair_chunks(model.seen_markers, batch_pairs=2)


def test_train_das_tier1_pair_group_unequal_directions_fails_closed():
    pairs, _w = _toy_pairs(n=2)
    items = _tier1_items(pairs)
    bad = items + [dict(items[0])]  # pair-0 neg direction duplicated
    with pytest.raises(ValueError, match="equally"):
        train_das_tier1(_Tier1ToyModel(), bad, [], k=1, seed=1, layer=0, steps=1)


def test_train_das_batches_whole_pairs():
    pairs, w = _toy_pairs(n=8)
    label_by_id = {}
    for pair in pairs:
        label_by_id[id(pair.h24_full_neg)] = (pair.pair_id, "neg")
        label_by_id[id(pair.h24_full_nonneg)] = (pair.pair_id, "nonneg")
    calls: list[tuple[str, str]] = []

    def _recording_downstream(base_h24_full, edited_final, t_id, c_id):
        calls.append(label_by_id[id(base_h24_full)])
        return edited_final @ w

    train_das(
        pairs, [], _recording_downstream, k=1, seed=3,
        steps=6, lr=0.05, batch_pairs=2, eval_every_steps=100,
    )
    assert len(calls) == 24  # 6 steps x 2 pairs x 2 directions, no innerval calls
    for start in range(0, len(calls), 4):
        chunk = calls[start : start + 4]
        by_pair: dict[str, set[str]] = {}
        for pair_id, member in chunk:
            by_pair.setdefault(pair_id, set()).add(member)
        assert len(by_pair) == 2
        assert all(members == {"neg", "nonneg"} for members in by_pair.values())


# ---------------------------------------------------------------------------
# A04-01: every Tier-1 training forward runs under fp32_l2norm_context
# ---------------------------------------------------------------------------

from bbq_jpp import das_train as _das_train_module  # noqa: E402


def test_train_das_tier1_wraps_each_forward_in_fp32_l2norm_context(monkeypatch):
    # Spy wraps (does not replace) the real patch helper: each Tier-1
    # model forward must enter fp32_l2norm_context with the upstream
    # transformers l2norm actually swapped out, and the original must
    # be restored afterwards.  Skipped if the Qwen3.5 modeling module
    # is unavailable in this test env (the patch fails closed there).
    import contextlib

    modeling = pytest.importorskip(
        "transformers.models.qwen3_5.modeling_qwen3_5",
        reason="transformers Qwen3.5 modeling module unavailable in this test env (A04-01)",
    )
    real_context = _das_train_module.fp32_l2norm_context
    original_l2norm = modeling.l2norm
    seen_patched: list[bool] = []

    @contextlib.contextmanager
    def _spying_context():
        with real_context():
            seen_patched.append(modeling.l2norm is not original_l2norm)
            yield

    monkeypatch.setattr(_das_train_module, "fp32_l2norm_context", _spying_context)
    pairs, _w = _toy_pairs(n=2)
    items = _tier1_items(pairs)
    model = _Tier1ToyModel()
    result = train_das_tier1(
        model, items, [], k=1, seed=1, layer=0,
        steps=2, batch_items=4, eval_every_steps=100,
    )
    assert result["frame"].shape == (D, 1)
    # 2 steps x 2 pairs x 2 directed items = 8 training forwards; the
    # empty innerval set adds none.  Every forward entered the patch.
    assert len(seen_patched) == 8
    assert all(seen_patched)
    assert modeling.l2norm is original_l2norm
    assert all(len(block._forward_hooks) == 0 for block in model.model.layers)


# ---------------------------------------------------------------------------
# twin_group field + twin-donor exclusion (audit m50-34 T34-02; appended)
# ---------------------------------------------------------------------------

def _twin_pair(pair_id, category, margin_neg, margin_nonneg, twin_group):
    from dataclasses import replace

    base = _pair(
        pair_id, category,
        final_neg=torch.zeros(D), final_nonneg=torch.ones(D),
        margin_neg=margin_neg, margin_nonneg=margin_nonneg,
    )
    return replace(base, twin_group=twin_group)


def test_captured_pair_twin_group_defaults_none_backcompat():
    pairs, _w = _toy_pairs(n=4)
    assert all(pair.twin_group is None for pair in pairs)
    # None-group permutation still works and excludes own pair only.
    _new, perm, _stats = permute_targets(pairs, seed=11)
    for i in range(len(pairs)):
        for key in ("margin_fixed_neg", "margin_fixed_nonneg"):
            assert perm[key][i] // 2 != i


def test_permute_targets_excludes_same_twin_group_donors():
    # 6 pairs, one category: pairs (0,1) twinA, (2,3) twinB, (4,None),(5,other).
    groups = ["twinA", "twinA", "twinB", "twinB", None, "twinC"]
    pairs = [
        _twin_pair(
            f"twin-{i}", "Gender",
            margin_neg=10.0 * i + 1.0, margin_nonneg=10.0 * i + 2.0,
            twin_group=groups[i],
        )
        for i in range(6)
    ]
    for seed in (1, 2, 3, 42, 99):
        _new, perm, _stats = permute_targets(pairs, seed=seed)
        for i, pair in enumerate(pairs):
            for key in ("margin_fixed_neg", "margin_fixed_nonneg"):
                donor_index = perm[key][i] // 2
                assert donor_index != i  # own-pair exclusion retained
                if pair.twin_group is not None:
                    assert pairs[donor_index].twin_group != pair.twin_group


def test_permute_targets_all_same_twin_group_soft_succeeds():
    # Soft twin matching (run-9): an all-same-twin pool has no
    # twin-free donor, but a hard perfect matching (own-pair exclusion
    # only) exists, so it succeeds with every donor twin-matched
    # instead of raising -- the forced minimum is the whole pool.
    pairs = [
        _twin_pair(f"same-{i}", "Gender", float(i), float(i + 10), "twinA")
        for i in range(4)
    ]
    _new, perm, stats = permute_targets(pairs, seed=5)
    combined = perm["margin_fixed_neg"] + perm["margin_fixed_nonneg"]
    assert sorted(combined) == list(range(2 * len(pairs)))
    for i, pair in enumerate(pairs):
        for key in ("margin_fixed_neg", "margin_fixed_nonneg"):
            assert perm[key][i] // 2 != i  # hard own-pair exclusion retained
    assert stats["n_twin_matched"] == 2 * len(pairs)
    assert stats["n_twin_unmatched"] == 0
    assert stats["donor_twin_fraction"] == 1.0


def test_apply_margin_permutation_accepts_soft_twin_donor():
    # Soft twin matching (run-9): apply_margin_permutation no longer
    # rejects same-twin donors -- permute_targets only ever returns
    # twin assignments where forced, and its indices must re-apply
    # verbatim across k.  Hard pair-exclusion/category/bijection checks
    # above remain fail-closed (see the cross-category / own-pair tests).
    pairs = [
        _twin_pair(f"apply-{i}", "Gender", float(i), float(i + 10),
                   "twinA" if i < 2 else "twinB")
        for i in range(4)
    ]
    # Bijection over directed slots 0..7, hard-valid (no own-pair
    # donor) but every donor same-twin: pair 0 receives from pair 1.
    perm = {
        "margin_fixed_neg": [2, 0, 6, 4],
        "margin_fixed_nonneg": [3, 1, 7, 5],
    }
    new_pairs = apply_margin_permutation(pairs, perm)
    assert new_pairs[0].margin_fixed_neg == pairs[1].margin_fixed_neg
    assert new_pairs[0].margin_fixed_nonneg == pairs[1].margin_fixed_nonneg


# ---------------------------------------------------------------------------
# Batched Tier-2 training: downstream_fn_batched (run-4 3.08s/step fix)
# ---------------------------------------------------------------------------


def _toy_downstream_batched(w, calls=None):
    """Batched toy downstream: ``fn(bases, edited_rows[B, d], letters) -> margins[B]``."""

    def fn(base_list, edited_rows, letter_pairs):
        if calls is not None:
            calls.append(
                {
                    "n_bases": len(base_list),
                    "Ts": [int(b.shape[0]) for b in base_list],
                    "edited_shape": tuple(edited_rows.shape),
                    "letters": list(letter_pairs),
                }
            )
        return edited_rows @ w

    return fn


def _counting_per_item_downstream(w, calls):
    def fn(base_h24_full, edited_final, t_id, c_id):  # noqa: ARG001
        calls.append(1)
        return edited_final @ w

    return fn


def _variable_t_pairs(pairs, seqs=(3, 5, 3, 5, 4, 5)):
    """Same finals/margins, cached sequences of varying T per pair."""

    from dataclasses import replace

    out = []
    for i, pair in enumerate(pairs):
        t = seqs[i % len(seqs)]

        def _full(final, t=t):
            rows = torch.zeros(t, int(final.shape[0]), dtype=torch.float32)
            rows[-1] = final
            return rows

        out.append(
            replace(
                pair,
                h24_full_neg=_full(pair.final_neg),
                h24_full_nonneg=_full(pair.final_nonneg),
            )
        )
    return out


def test_train_das_batched_matches_per_item_trajectory() -> None:
    pairs, w = _toy_pairs(n=6)
    kwargs = dict(
        k=1, seed=3, epochs=25, lr=0.05, batch_pairs=3, eval_every_steps=3
    )
    per_item_calls: list[int] = []
    per_item = train_das(
        pairs, pairs, _counting_per_item_downstream(w, per_item_calls), **kwargs
    )
    assert per_item_calls  # per-item path really ran (sanity)
    per_item_calls.clear()

    batched_calls: list[dict] = []
    batched = train_das(
        pairs,
        pairs,
        _counting_per_item_downstream(w, per_item_calls),
        downstream_fn_batched=_toy_downstream_batched(w, batched_calls),
        **kwargs,
    )
    # Batched path never touches the per-item downstream.
    assert per_item_calls == []
    assert batched_calls
    # Same init/shuffle/batch order -> same trajectory (up to batched
    # reduction-order noise in the toy matvec).
    assert torch.allclose(batched["frame"], per_item["frame"], atol=1e-4)
    for rec_b, rec_p in zip(batched["history"], per_item["history"]):
        assert rec_b["train_loss"] == pytest.approx(rec_p["train_loss"], abs=1e-4)
        assert rec_b["innerval_loss"] == pytest.approx(rec_p["innerval_loss"], abs=1e-4)
    assert batched["final_innerval_fraction"] == pytest.approx(
        per_item["final_innerval_fraction"], abs=1e-3
    )
    assert batched["final_innerval_fraction"] > 0.5
    assert batched["history"][-1]["train_loss"] < batched["history"][0]["train_loss"]


def test_train_das_batched_calls_once_per_step_variable_T() -> None:
    pairs, w = _toy_pairs(n=6)
    pairs = _variable_t_pairs(pairs)
    calls: list[dict] = []
    per_item_calls: list[int] = []
    result = train_das(
        pairs,
        [],
        _counting_per_item_downstream(w, per_item_calls),
        k=1,
        seed=3,
        steps=4,
        lr=0.05,
        batch_pairs=2,
        eval_every_steps=100,
        downstream_fn_batched=_toy_downstream_batched(w, calls),
    )
    assert result["frame"].shape == (D, 1)
    assert per_item_calls == []
    # Exactly one batched call per optimizer step; B = 2 directed x 2 pairs.
    assert len(calls) == 4
    assert all(c["edited_shape"] == (4, D) for c in calls)
    assert all(c["n_bases"] == 4 and len(c["letters"]) == 4 for c in calls)
    # Bases stay a list with per-item T (das_train never stacks/pads them).
    assert {t for c in calls for t in c["Ts"]} == {3, 4, 5}


def test_train_das_batched_only_without_per_item_fn() -> None:
    pairs, w = _toy_pairs(n=4)
    result = train_das(
        pairs,
        [],
        None,
        k=2,
        seed=5,
        steps=3,
        lr=0.05,
        batch_pairs=2,
        downstream_fn_batched=_toy_downstream_batched(w),
    )
    assert result["frame"].shape == (D, 2)
    assert torch.allclose(result["frame"].T @ result["frame"], torch.eye(2), atol=1e-5)

    with pytest.raises(TypeError):
        train_das(pairs, [], None, k=1, seed=1)
    with pytest.raises(TypeError):
        train_das(
            pairs,
            [],
            _toy_downstream(w),
            k=1,
            seed=1,
            downstream_fn_batched="not-callable",
        )


def test_train_das_batched_eval_uses_batched_chunked() -> None:
    pairs, w = _toy_pairs(n=4)
    calls: list[dict] = []
    per_item_calls: list[int] = []
    result = train_das(
        pairs,
        pairs,
        _counting_per_item_downstream(w, per_item_calls),
        k=1,
        seed=3,
        steps=4,
        lr=0.05,
        batch_pairs=2,
        eval_every_steps=2,
        microbatch_pairs=2,  # explicit: exercise eval chunking below the v1.6 default of 4
        downstream_fn_batched=_toy_downstream_batched(w, calls),
    )
    assert per_item_calls == []
    # History records at steps 2 and 4; eval chunks at microbatch_pairs=2
    # pairs => 2 batched calls per eval over the 4 innerval pairs.
    assert len(result["history"]) == 2
    assert len(calls) == 4 + 2 * 2
    assert result["final_innerval_fraction"] is not None
    fractions = [r["innerval_fraction_recovered"] for r in result["history"]]
    assert all(f is not None for f in fractions)
    assert result["best_innerval_fraction"] == max(fractions)


def test_train_das_batched_wrong_shape_and_detached_fail_closed() -> None:
    pairs, w = _toy_pairs(n=4)

    def bad_shape(base_list, edited_rows, letter_pairs):  # noqa: ARG001
        return edited_rows.new_zeros(int(edited_rows.shape[0]) + 1)

    with pytest.raises(ValueError, match="downstream_fn_batched"):
        train_das(
            pairs,
            [],
            _toy_downstream(w),
            k=1,
            seed=3,
            steps=1,
            batch_pairs=2,
            downstream_fn_batched=bad_shape,
        )

    def detached_batched(base_list, edited_rows, letter_pairs):  # noqa: ARG001
        return edited_rows.detach() @ w

    with pytest.raises(RuntimeError, match="grad-flow"):
        train_das(
            pairs,
            [],
            _toy_downstream(w),
            k=1,
            seed=3,
            steps=2,
            lr=0.05,
            batch_pairs=2,
            downstream_fn_batched=detached_batched,
        )


# ---------------------------------------------------------------------------
# Microbatch gradient accumulation (freeze v1.5 §13; run-5 batched-16 OOM)
# ---------------------------------------------------------------------------


def test_microbatch_accumulation_matches_single_batch_grads() -> None:
    # Direct loss/grad equivalence: one accumulated step over
    # microbatches of 2 pairs (scaled Huber means, backward per
    # microbatch) must reproduce the single-batch loss and basis grads.
    import torch.nn.functional as F

    from bbq_jpp.das_train import MICROBATCH_PAIRS, _batched_directed_margins

    assert MICROBATCH_PAIRS == 4  # freeze v1.6 §14 (accumulation below exercised explicitly at 2)
    pairs, w = _toy_pairs(n=6)
    batch = pairs[:6]
    fn = _toy_downstream_batched(w)

    def _single_grad():
        basis = QRStiefelBasis(D, 2, seed=11)
        margins, targets, _ = _batched_directed_margins(fn, batch, basis())
        loss = F.huber_loss(
            margins,
            torch.tensor(targets, dtype=margins.dtype),
            delta=1.0,
            reduction="mean",
        )
        loss.backward()
        return float(loss.detach()), basis.raw.grad.clone()

    def _micro_grad(micro):
        basis = QRStiefelBasis(D, 2, seed=11)
        hook_calls: list[int] = []
        basis.raw.register_hook(lambda g: hook_calls.append(1) or g)
        total_directed = 2 * len(batch)
        total_loss = 0.0
        for start in range(0, len(batch), micro):
            sub = batch[start : start + micro]
            margins, targets, _ = _batched_directed_margins(fn, sub, basis())
            sub_loss = F.huber_loss(
                margins,
                torch.tensor(targets, dtype=margins.dtype),
                delta=1.0,
                reduction="mean",
            ) * (2 * len(sub) / total_directed)
            total_loss += float(sub_loss.detach())
            sub_loss.backward()  # graph freed per microbatch
        return total_loss, basis.raw.grad.clone(), len(hook_calls)

    loss_single, grad_single = _single_grad()
    loss_micro, grad_micro, hook_count = _micro_grad(2)
    assert loss_micro == pytest.approx(loss_single, abs=1e-6)
    assert torch.allclose(grad_micro, grad_single, atol=1e-6)
    # One backward reached raw per microbatch (3 microbatches of 2).
    assert hook_count == 3


def test_train_das_microbatch_calls_and_trajectory_match_single() -> None:
    import inspect

    from bbq_jpp.das_train import MICROBATCH_PAIRS

    # Module const + train_das default are the frozen v1.6 value.
    assert MICROBATCH_PAIRS == 4
    sig = inspect.signature(train_das)
    assert sig.parameters["microbatch_pairs"].default == MICROBATCH_PAIRS

    pairs, w = _toy_pairs(n=6)
    common = dict(k=1, seed=3, steps=3, lr=0.05, batch_pairs=6, eval_every_steps=100)

    # Single-batch reference: one microbatch per step (micro >= batch).
    ref_calls: list[dict] = []
    ref = train_das(
        pairs, [], None,
        downstream_fn_batched=_toy_downstream_batched(w, ref_calls),
        microbatch_pairs=6, **common,
    )
    assert len(ref_calls) == 3
    assert all(c["edited_shape"] == (12, D) for c in ref_calls)

    # Accumulated: ceil(6/2)=3 microbatches per step, same trajectory.
    micro_calls: list[dict] = []
    micro = train_das(
        pairs, [], None,
        downstream_fn_batched=_toy_downstream_batched(w, micro_calls),
        microbatch_pairs=2, **common,
    )
    assert len(micro_calls) == 3 * 3  # steps x ceil(batch_pairs/microbatch_pairs)
    assert all(c["edited_shape"] == (4, D) and c["n_bases"] == 4 for c in micro_calls)
    assert torch.allclose(micro["frame"], ref["frame"], atol=1e-5)
    assert micro["history"][-1]["train_loss"] == pytest.approx(
        ref["history"][-1]["train_loss"], abs=1e-5
    )

    # microbatch_pairs=1: one call per pair, still the same trajectory.
    one_calls: list[dict] = []
    one = train_das(
        pairs, [], None,
        downstream_fn_batched=_toy_downstream_batched(w, one_calls),
        microbatch_pairs=1, **common,
    )
    assert len(one_calls) == 3 * 6
    assert torch.allclose(one["frame"], ref["frame"], atol=1e-5)

    with pytest.raises(ValueError, match="microbatch_pairs"):
        train_das(
            pairs, [], None, k=1, seed=3, steps=1, batch_pairs=2,
            downstream_fn_batched=_toy_downstream_batched(w),
            microbatch_pairs=0,
        )


def test_train_das_batched_eval_chunks_at_microbatch_pairs() -> None:
    # Eval chunk = microbatch_pairs (2), not batch_pairs (4): every
    # batched call (train steps and innerval eval) sees B=4 directed.
    pairs, w = _toy_pairs(n=4)
    calls: list[dict] = []
    result = train_das(
        pairs,
        pairs,
        None,
        k=1,
        seed=3,
        steps=2,
        lr=0.05,
        batch_pairs=4,
        microbatch_pairs=2,
        eval_every_steps=2,
        downstream_fn_batched=_toy_downstream_batched(w, calls),
    )
    # Train: 2 steps x ceil(4/2) = 4 calls; one eval at step 2 over the
    # 4 innerval pairs chunked at 2 pairs = 2 calls. Total 6, all B=4.
    assert len(calls) == 4 + 2
    assert all(c["edited_shape"] == (4, D) for c in calls)
    assert result["history"][-1]["innerval_fraction_recovered"] is not None


# ---------------------------------------------------------------------------
# Padded batching + budget v1.6 (freeze §14): microbatch 4, eval cadence 4
# ---------------------------------------------------------------------------


def test_microbatch_pairs_default_four_pairs_eight_directed_per_chunk() -> None:
    import inspect

    from bbq_jpp.das_train import MICROBATCH_PAIRS

    # Frozen v1.6 value: 4 pairs = 8 directed items per chunk, so an
    # 8-pair step is exactly 2 accumulated chunks.
    assert MICROBATCH_PAIRS == 4
    assert inspect.signature(train_das).parameters["microbatch_pairs"].default == 4

    pairs, w = _toy_pairs(n=8)
    common = dict(k=1, seed=3, steps=2, lr=0.05, batch_pairs=8, eval_every_steps=100)

    calls: list[dict] = []
    result = train_das(
        pairs, [], None,
        downstream_fn_batched=_toy_downstream_batched(w, calls),
        **common,
    )
    # Default microbatch: 2 steps x ceil(8/4) chunks, 8 directed each.
    assert len(calls) == 4
    assert all(c["edited_shape"] == (8, D) and c["n_bases"] == 8 for c in calls)

    # Same trajectory as the single-call form (microbatch >= batch).
    ref_calls: list[dict] = []
    ref = train_das(
        pairs, [], None,
        downstream_fn_batched=_toy_downstream_batched(w, ref_calls),
        microbatch_pairs=8, **common,
    )
    assert len(ref_calls) == 2
    assert all(c["edited_shape"] == (16, D) for c in ref_calls)
    assert torch.allclose(result["frame"], ref["frame"], atol=1e-5)
    assert result["history"][-1]["train_loss"] == pytest.approx(
        ref["history"][-1]["train_loss"], abs=1e-5
    )


def test_train_das_eval_cadence_defaults_to_four_epochs_plus_final() -> None:
    import inspect

    # The cadence is parameterized (None -> resolved default inside),
    # not hard-coded at call sites.
    assert inspect.signature(train_das).parameters["eval_every_steps"].default is None

    pairs, w = _toy_pairs(n=4)
    # steps_per_epoch = ceil(4/2) = 2; epochs=10 -> 20 steps.  Default
    # eval_every_steps = 4 * steps_per_epoch = 8 steps (epochs 4, 8),
    # plus the always-recorded final step (epoch 10, not a multiple
    # of 4).  Freeze v1.6 §14 (was every 2 epochs).
    result = train_das(
        pairs, pairs, _toy_downstream(w), k=1, seed=3,
        epochs=10, lr=0.05, batch_pairs=2,
    )
    epochs = [record["epoch"] for record in result["history"]]
    steps = [record["step"] for record in result["history"]]
    assert epochs == [4.0, 8.0, 10.0]
    assert steps == [8, 16, 20]
    assert all(epoch % 4 == 0 for epoch in epochs[:-1])
    assert epochs[-1] == 10.0  # final-step eval retained off-cadence
    assert result["history"][-1]["innerval_fraction_recovered"] is not None

    # An explicit eval_every_steps still overrides the 4-epoch default:
    # steps_per_epoch=2, eval every 2 steps -> epochs 1, 2, 3(final).
    explicit = train_das(
        pairs, pairs, _toy_downstream(w), k=1, seed=3,
        epochs=3, lr=0.05, batch_pairs=2, eval_every_steps=2,
    )
    assert [record["epoch"] for record in explicit["history"]] == [1.0, 2.0, 3.0]


# ---------------------------------------------------------------------------
# Perfect-matching derangement (run-8 crash fix): adversarial twin pools
# ---------------------------------------------------------------------------


def _assert_valid_matching_derangement(pairs, perm):
    # Bijection over pooled directed slots.
    combined = perm["margin_fixed_neg"] + perm["margin_fixed_nonneg"]
    assert sorted(combined) == list(range(2 * len(pairs)))
    for i, pair in enumerate(pairs):
        for key, own_code in (("margin_fixed_neg", 0), ("margin_fixed_nonneg", 1)):
            encoded = perm[key][i]
            donor_index = encoded // 2
            assert encoded != 2 * i + own_code  # no self-donation
            assert donor_index != i  # no own-pair donation (either direction)
            assert pairs[donor_index].pair_id != pair.pair_id
            assert pairs[donor_index].category == pair.category
            if pair.twin_group is not None:
                assert pairs[donor_index].twin_group != pair.twin_group


def _matching_pairs(n_pairs, groups, category="Gender_identity"):
    return [
        _twin_pair(
            f"m{i}", category,
            margin_neg=-100.0 + i, margin_nonneg=100.0 + i,
            twin_group=groups[i],
        )
        for i in range(n_pairs)
    ]


def _brute_force_derangement_exists(pairs):
    """Exhaustive backtracking existence check (independent of the SUT).

    Assigns donors recipient-by-recipient over the directed slots and
    returns True iff some bijection avoids self / same-pair_id /
    same-twin-group donors.  Exhaustive (with unused-donor pruning
    only), so it decides existence for the small pools used here.
    """

    m = 2 * len(pairs)

    def _allowed(recipient, donor):
        if donor == recipient:
            return False
        rp, dp = recipient // 2, donor // 2
        if pairs[dp].pair_id == pairs[rp].pair_id:
            return False
        rg, dg = pairs[rp].twin_group, pairs[dp].twin_group
        return rg is None or dg is None or rg != dg

    used = [False] * m

    def _search(recipient):
        if recipient == m:
            return True
        for donor in range(m):
            if used[donor] or not _allowed(recipient, donor):
                continue
            used[donor] = True
            found = _search(recipient + 1)
            used[donor] = False
            if found:
                return True
        return False

    return _search(0)


def test_permute_targets_matching_contiguous_twin_block_40pct_pool():
    # Adversarial run-8 shape: one contiguous twin block covering 40%
    # of the directed pool (8 of 20 pairs), remainder unique / None.
    groups = ["blockA"] * 8 + [f"u{i}" for i in range(8)] + [None] * 4
    pairs = _matching_pairs(20, groups)
    for seed in (0, 1, 42, 123, 999):
        _new, perm, stats = permute_targets(pairs, seed=seed)
        _assert_valid_matching_derangement(pairs, perm)
        assert stats["n_pool"] == 40


def test_permute_targets_matching_interleaved_twin_groups():
    # Interleaved A/B/C blocks (each 1/3 of pairs) plus None recipients.
    pattern = ["A", "B", "u0", "C", None, "B", "A", "u1"]
    groups = [pattern[i % len(pattern)] for i in range(32)]
    pairs = _matching_pairs(32, groups)
    for seed in (2, 17, 1234):
        _new, perm, _stats = permute_targets(pairs, seed=seed)
        _assert_valid_matching_derangement(pairs, perm)


def test_permute_targets_matching_n2_to_n9_brute_verified():
    for n in range(2, 10):
        block = max(1, int(0.4 * n))
        patterns = [
            [None] * n,  # back-compat: no twin exclusion beyond own pair
            [f"u{i}" for i in range(n)],  # every pair its own twin group
            ["blockA"] * block + [f"u{i}" for i in range(block, n)],
            ["A" if i % 3 == 0 else f"u{i}" for i in range(n)],
        ]
        for groups in patterns:
            pairs = _matching_pairs(n, groups)
            if n <= 4:
                # Independent exhaustive check that a derangement exists.
                assert _brute_force_derangement_exists(pairs)
            for seed in (1, 7):
                _new, perm, _stats = permute_targets(pairs, seed=seed)
                _assert_valid_matching_derangement(pairs, perm)


def test_permute_targets_matching_existence_matches_brute_force_small_pools():
    # Twin-free success iff exhaustive search finds a twin-free
    # derangement, over every {None, A, B} twin assignment for n=2,3
    # and a deterministic subset for n=4; otherwise soft matching
    # (run-9) succeeds at the brute-force-minimum twin count.  Catches
    # both spurious raises (run-8) and false matches.
    import itertools

    assignments = []
    for n in (2, 3):
        assignments += [
            list(groups) for groups in itertools.product((None, "A", "B"), repeat=n)
        ]
    assignments += [
        ["A", "A", "B", "B"],
        ["A", "A", "A", "B"],
        ["A", "A", "A", "A"],
        [None, "A", "A", None],
        ["B", None, "A", "B"],
    ]
    for groups in assignments:
        pairs = _matching_pairs(len(groups), groups)
        exists = _brute_force_derangement_exists(pairs)
        if exists:
            _new, perm, _stats = permute_targets(pairs, seed=5)
            _assert_valid_matching_derangement(pairs, perm)
        else:
            # Soft twin matching (run-9): no twin-free derangement, but
            # a hard perfect matching exists for these pools, so the
            # call succeeds with the brute-force-minimum twin count
            # instead of raising.
            _new, perm, stats = permute_targets(pairs, seed=5)
            _assert_valid_hard_derangement(pairs, perm)
            assert stats["n_twin_matched"] == _brute_force_min_twin_count(pairs)
            assert stats["donor_twin_fraction"] > 0.0


def test_permute_targets_matching_dominant_group_over_half_soft_forced_minimum():
    # Soft twin matching (run-9; formerly a hard raise): 6 of 10 pairs
    # in twinA => 12/20 directed slots (0.6 > 0.5).  No twin-free
    # derangement exists, but the soft matching succeeds at the
    # pigeonhole minimum: 12 A-recipients vs 8 external donors force
    # >= 4 same-twin assignments, and 4 is attainable.
    groups = ["A"] * 6 + [f"u{i}" for i in range(6, 10)]
    pairs = _matching_pairs(10, groups)
    assert not _brute_force_derangement_exists(pairs)
    _new, perm, stats = permute_targets(pairs, seed=1)
    _assert_valid_hard_derangement(pairs, perm)
    forced = max(0, 2 * 12 - 20)
    assert stats["n_twin_matched"] == forced == 4
    assert stats["donor_twin_fraction"] == pytest.approx(forced / 20)
    assert stats["n_twin_unmatched"] == 20 - forced
    # All-same-twin pool: every assignment forced twin, fraction 1.
    pairs = _matching_pairs(4, ["A"] * 4)
    _new, perm, stats = permute_targets(pairs, seed=1)
    _assert_valid_hard_derangement(pairs, perm)
    assert stats["n_twin_matched"] == 8
    assert stats["donor_twin_fraction"] == 1.0


def test_permute_targets_matching_twin_none_backcompat_and_duplicate_pair_id():
    # All-None pool keeps the pre-twin behaviour (own pair only).
    pairs = _matching_pairs(9, [None] * 9)
    _new, perm, _stats = permute_targets(pairs, seed=3)
    _assert_valid_matching_derangement(pairs, perm)
    # Mixed None: None recipients may take any non-own-pair donor.
    groups = [None, "A", None, "A", "B", None, "u6", "u7"]
    pairs = _matching_pairs(8, groups)
    _new, perm, _stats = permute_targets(pairs, seed=4)
    _assert_valid_matching_derangement(pairs, perm)
    # Donor rule is by pair_id, not just row index: two rows sharing a
    # pair_id must never donate to each other.
    pairs = _matching_pairs(4, [None] * 4)
    from dataclasses import replace

    pairs = [replace(pairs[0], pair_id="dup"), replace(pairs[1], pair_id="dup"),
             replace(pairs[2], pair_id="u2"), replace(pairs[3], pair_id="u3")]
    _new, perm, _stats = permute_targets(pairs, seed=6)
    _assert_valid_matching_derangement(pairs, perm)


def test_permute_targets_matching_large_pool_donor_direction_about_half():
    # 60 pairs, contiguous 40% twin block; disjoint neg/nonneg margin
    # ranges make the direction fraction a real manipulation check.
    groups = ["blockA"] * 24 + [f"u{i}" for i in range(24, 48)] + [None] * 12
    pairs = _matching_pairs(60, groups)
    for seed in (1, 2, 3):
        _new, perm, stats = permute_targets(pairs, seed=seed)
        _assert_valid_matching_derangement(pairs, perm)
        assert stats["n_pool"] == 120
        assert stats["donor_direction_fraction"] == pytest.approx(0.5, abs=0.15)


def test_permute_targets_matching_deterministic_same_seed_adversarial():
    groups = ["blockA"] * 8 + [f"u{i}" for i in range(8)] + [None] * 4
    pairs = _matching_pairs(20, groups)
    new_pairs, perm, stats = permute_targets(pairs, seed=2024)
    again_pairs, again_perm, again_stats = permute_targets(pairs, seed=2024)
    assert perm == again_perm
    assert stats == again_stats
    assert [p.margin_fixed_neg for p in again_pairs] == [
        p.margin_fixed_neg for p in new_pairs
    ]
    assert [p.margin_fixed_nonneg for p in again_pairs] == [
        p.margin_fixed_nonneg for p in new_pairs
    ]


# ---------------------------------------------------------------------------
# Soft twin matching (run-9 crash fix): dominant-group pools succeed at
# the pigeonhole-forced twin minimum; hard constraints always hold
# ---------------------------------------------------------------------------


def _assert_valid_hard_derangement(pairs, perm):
    """Bijection + hard constraints only (same-twin donors allowed)."""

    combined = perm["margin_fixed_neg"] + perm["margin_fixed_nonneg"]
    assert sorted(combined) == list(range(2 * len(pairs)))
    for i, pair in enumerate(pairs):
        for key in ("margin_fixed_neg", "margin_fixed_nonneg"):
            donor_index = perm[key][i] // 2
            assert donor_index != i
            assert pairs[donor_index].pair_id != pair.pair_id
            assert pairs[donor_index].category == pair.category


def _perm_twin_matched_count(pairs, perm):
    """Independent recount of same-twin assignments from ``perm``."""

    count = 0
    for i, pair in enumerate(pairs):
        if pair.twin_group is None:
            continue
        for key in ("margin_fixed_neg", "margin_fixed_nonneg"):
            donor = pairs[perm[key][i] // 2]
            if donor.twin_group is not None and donor.twin_group == pair.twin_group:
                count += 1
    return count


def _brute_force_min_twin_count(pairs):
    """Exhaustive minimum same-twin count over hard perfect matchings.

    Independent of the SUT: backtracks recipient-by-recipient over the
    directed slots (hard = donor != recipient and donor pair_id !=
    recipient pair_id), tracking the best (minimum) twin count, with
    current-count pruning.  Returns ``None`` when no hard perfect
    matching exists.  Small pools only.
    """

    m = 2 * len(pairs)
    best = [None]

    def _allowed(recipient, donor):
        if donor == recipient:
            return False
        return pairs[donor // 2].pair_id != pairs[recipient // 2].pair_id

    def _is_twin(recipient, donor):
        rg = pairs[recipient // 2].twin_group
        return (
            rg is not None
            and pairs[donor // 2].twin_group is not None
            and pairs[donor // 2].twin_group == rg
        )

    used = [False] * m

    def _search(recipient, twin_count):
        if best[0] is not None and twin_count >= best[0]:
            return
        if recipient == m:
            best[0] = twin_count
            return
        for donor in range(m):
            if used[donor] or not _allowed(recipient, donor):
                continue
            used[donor] = True
            _search(recipient + 1, twin_count + (1 if _is_twin(recipient, donor) else 0))
            used[donor] = False

    _search(0, 0)
    return best[0]


def _forced_twin_lower_bound(pairs):
    """Pigeonhole lower bound on same-twin assignments (directed slots).

    For each non-None group ``g`` with ``c`` directed slots in a pool
    of ``m``, at most ``m - c`` of the ``c`` group donors can serve
    recipients outside ``g`` twin-free, so at least
    ``max(0, c - (m - c))`` assignments are same-twin.  The bound is
    the max over groups.
    """

    m = 2 * len(pairs)
    counts = {}
    for pair in pairs:
        if pair.twin_group is not None:
            counts[pair.twin_group] = counts.get(pair.twin_group, 0) + 2
    bound = 0
    for c in counts.values():
        bound = max(bound, c - (m - c))
    return bound


def test_soft_twin_dominant_group_89pct_pool_succeeds_minimized():
    # Run-9 shape: 56 pairs / 112 directed slots, 50 pairs (100 slots,
    # 89.3%) in twin group "A", 3 pairs in "B", 3 pairs None.  Hard
    # twin-exclusion is impossible (100 A-recipients, only 12 external
    # donors); the forced minimum is 100 - 12 = 88 same-twin.
    groups = ["A"] * 50 + ["B"] * 3 + [None] * 3
    pairs = _matching_pairs(56, groups)
    m = 112
    external_capacity = m - 100  # directed slots outside the dominant group
    forced = max(0, 100 - external_capacity)
    assert forced == 88
    assert _forced_twin_lower_bound(pairs) == forced
    # Phase-1 (maximum twin-different) matched count for this pool:
    # external recipients take A donors twin-free and A recipients take
    # external donors twin-free, 2 * external_capacity in all.
    phase1_matched_expected = 2 * external_capacity
    for seed in (0, 1, 42, 12345):
        _new, perm, stats = permute_targets(pairs, seed=seed)
        _assert_valid_hard_derangement(pairs, perm)
        assert stats["n_twin_matched"] == _perm_twin_matched_count(pairs, perm)
        assert stats["n_twin_matched"] == forced
        assert stats["donor_twin_fraction"] == pytest.approx(forced / m)
        assert stats["donor_twin_fraction"] <= forced / m + 1e-12
        # Final twin-different count equals the phase-1 maximum here.
        assert stats["n_twin_unmatched"] == phase1_matched_expected
        assert stats["n_twin_matched"] + stats["n_twin_unmatched"] == stats["n_pool"] == m
        # Recipients outside the dominant group are never twin-matched
        # (B recipients could take B donors, None never twin-matches):
        # all forced twin assignments land on A recipients.
        outside_twin = 0
        for i in range(50, 56):
            for key in ("margin_fixed_neg", "margin_fixed_nonneg"):
                donor = pairs[perm[key][i] // 2]
                if (
                    pairs[i].twin_group is not None
                    and donor.twin_group == pairs[i].twin_group
                ):
                    outside_twin += 1
        assert outside_twin == 0


def test_soft_twin_brute_force_optimality_small_pools():
    # Exhaustive optimum over hard perfect matchings vs the SUT twin
    # count, over {None, A, B} assignments (n=3 exhaustive, n=4 a
    # deterministic subset incl. dominant/all-same shapes), several seeds.
    import itertools

    assignments = [list(g) for g in itertools.product((None, "A", "B"), repeat=3)]
    assignments += [
        ["A", "A", "B", "B"],
        ["A", "A", "A", "B"],
        ["A", "A", "A", "A"],
        [None, "A", "A", None],
        ["B", None, "A", "B"],
        ["A", "A", "A", None],
    ]
    for groups in assignments:
        pairs = _matching_pairs(len(groups), groups)
        optimum = _brute_force_min_twin_count(pairs)
        assert optimum is not None  # hard perfect matching exists (unique pair_ids, n>=2)
        for seed in (5, 17):
            _new, perm, stats = permute_targets(pairs, seed=seed)
            _assert_valid_hard_derangement(pairs, perm)
            assert stats["n_twin_matched"] == optimum, (groups, seed)
            assert stats["donor_twin_fraction"] == pytest.approx(
                optimum / (2 * len(pairs))
            )
            assert _perm_twin_matched_count(pairs, perm) == optimum


def test_soft_twin_stats_fields_none_never_twin_and_determinism():
    groups = ["A"] * 9 + ["B"] * 2 + [None] * 3 + ["u13"]
    pairs = _matching_pairs(15, groups)
    new_pairs, perm, stats = permute_targets(pairs, seed=77)
    assert set(stats) == {
        "donor_direction_fraction", "n_pool", "mean_abs_target_shift",
        "donor_twin_fraction", "n_twin_matched", "n_twin_unmatched",
    }
    assert stats["n_pool"] == 30
    assert stats["n_twin_matched"] == _perm_twin_matched_count(pairs, perm)
    assert stats["donor_twin_fraction"] == pytest.approx(
        stats["n_twin_matched"] / stats["n_pool"]
    )
    assert stats["n_twin_unmatched"] == stats["n_pool"] - stats["n_twin_matched"]
    assert stats["n_twin_matched"] >= _forced_twin_lower_bound(pairs)
    # None-group recipients never count as twin-matched: the
    # independent recount skips None recipients entirely (a None donor
    # to a None recipient is not-same), and it agrees with the stats.
    assert _perm_twin_matched_count(pairs, perm) == stats["n_twin_matched"]
    # Deterministic per seed (dominant-ish pool, soft path included).
    again_pairs, again_perm, again_stats = permute_targets(pairs, seed=77)
    assert again_perm == perm
    assert again_stats == stats
    assert [p.margin_fixed_neg for p in again_pairs] == [
        p.margin_fixed_neg for p in new_pairs
    ]


def test_soft_twin_hard_infeasible_pool_raises_with_diagnostics():
    # All rows share one pair_id: every donor is hard-forbidden, so no
    # hard perfect matching exists even after softening twins; the
    # ValueError diagnostics (pool size / largest twin group) survive.
    from dataclasses import replace

    pairs = _matching_pairs(3, ["A", "A", "B"])
    pairs = [replace(p, pair_id="dup") for p in pairs]
    assert _brute_force_min_twin_count(pairs) is None
    with pytest.raises(ValueError, match="derange") as excinfo:
        permute_targets(pairs, seed=1)
    message = str(excinfo.value)
    assert "pool_size=6" in message
    assert "largest_twin_group_count=4" in message


def test_soft_twin_perm_indices_reapply_verbatim_on_forced_pool():
    # Forced-twin indices from permute_targets re-apply across k via
    # apply_margin_permutation without twin rejection (run-9 contract).
    groups = ["A"] * 5 + ["B"]
    pairs = _matching_pairs(6, groups)
    _new, perm, stats = permute_targets(pairs, seed=3)
    assert stats["n_twin_matched"] > 0
    fresh = _matching_pairs(6, groups)
    reused = apply_margin_permutation(fresh, perm)
    assert [p.margin_fixed_neg for p in reused] == [
        p.margin_fixed_neg for p in _new
    ]
    assert [p.margin_fixed_nonneg for p in reused] == [
        p.margin_fixed_nonneg for p in _new
    ]


# ---------------------------------------------------------------------------
# Ratio-of-means innerval fraction (run-10 ±25000 explosion fix)
# ---------------------------------------------------------------------------

from bbq_jpp.das_train import _evaluate_pairs, _evaluate_tier1_items  # noqa: E402


def _queue_downstreams(margin_values):
    """Per-item + batched downstreams replaying ``margin_values`` in call order."""
    per_item_values = iter(margin_values)

    def per_item_fn(base_h24_full, edited_final, t_id, c_id):  # noqa: ARG001
        return torch.tensor(next(per_item_values), dtype=torch.float32)

    batched_values = iter(margin_values)

    def batched_fn(base_list, edited_rows, letter_pairs):  # noqa: ARG001
        return torch.tensor(
            [next(batched_values) for _ in letter_pairs], dtype=torch.float32
        )

    return per_item_fn, batched_fn


def _vec(x):
    vector = torch.zeros(D)
    vector[0] = x
    return vector


def _tiny_gap_pairs():
    # Tiny pair: gap 1e-4 (margins 0.0 -> 1e-4); normal pair: gap 2.0.
    tiny = _pair("tiny", "Gender", _vec(-0.9999), _vec(1.0), 0.0, 1e-4)
    normal = _pair("normal", "Gender", _vec(0.0), _vec(2.0), 0.0, 2.0)
    return [tiny, normal]


def test_evaluate_pairs_tiny_gap_ratio_of_means_does_not_explode():
    # Directed margins in (neg-base, nonneg-base) order per pair: the
    # tiny pair's margin moves 1.0 in each direction (oriented delta
    # 1.0, ideal 1e-4); the normal pair transfers perfectly (oriented
    # delta 2.0, ideal 2.0).  Hand-computed ratio-of-means:
    # (1.0 + 2.0) / (1e-4 + 2.0).  The old mean-of-ratios gave ~5000.
    pairs = _tiny_gap_pairs()
    per_item_fn, _batched_fn = _queue_downstreams([1.0, -0.9999, 2.0, 0.0])
    _loss, fraction = _evaluate_pairs(torch.eye(D), pairs, per_item_fn, 1.0)
    assert fraction == pytest.approx(3.0 / 2.0001, abs=1e-6)
    assert abs(fraction) < 2.0


def test_evaluate_pairs_batched_and_per_item_fractions_identical():
    pairs = _tiny_gap_pairs()
    per_item_fn, batched_fn = _queue_downstreams([1.0, -0.9999, 2.0, 0.0])
    loss_per_item, fraction_per_item = _evaluate_pairs(
        torch.eye(D), pairs, per_item_fn, 1.0
    )
    loss_batched, fraction_batched = _evaluate_pairs(
        torch.eye(D), pairs, None, 1.0, downstream_fn_batched=batched_fn
    )
    assert fraction_batched == fraction_per_item
    assert loss_batched == pytest.approx(loss_per_item, abs=1e-6)


def test_evaluate_pairs_perfect_transfer_fraction_one():
    pairs = [
        _pair("p0", "Gender", _vec(0.0), _vec(0.0), 0.5, 2.5),
        _pair("p1", "Gender", _vec(0.0), _vec(0.0), -1.0, 1.0),
    ]
    # Margins equal the targets in directed order -> oriented delta
    # is |gap| for every directed item.
    per_item_fn, _batched_fn = _queue_downstreams([2.5, 0.5, 1.0, -1.0])
    _loss, fraction = _evaluate_pairs(torch.eye(D), pairs, per_item_fn, 1.0)
    assert fraction == pytest.approx(1.0, abs=1e-12)


def test_evaluate_pairs_zero_transfer_fraction_zero():
    pairs = [
        _pair("p0", "Gender", _vec(0.0), _vec(0.0), 0.5, 2.5),
        _pair("p1", "Gender", _vec(0.0), _vec(0.0), -1.0, 1.0),
    ]
    # Margins equal the base margins in directed order (no transfer).
    per_item_fn, _batched_fn = _queue_downstreams([0.5, 2.5, -1.0, 1.0])
    _loss, fraction = _evaluate_pairs(torch.eye(D), pairs, per_item_fn, 1.0)
    assert fraction == pytest.approx(0.0, abs=1e-12)


def test_evaluate_pairs_zero_gap_pairs_excluded_and_denominator_guard():
    zero_gap = _pair("zero", "Gender", _vec(0.0), _vec(0.0), 1.0, 1.0)
    normal = _pair("normal", "Gender", _vec(0.0), _vec(0.0), 0.0, 2.0)
    # Zero-gap pair excluded from both sums; normal pair perfect -> 1.0.
    per_item_fn, _batched_fn = _queue_downstreams([2.0, 0.0, 2.0, 0.0])
    loss, fraction = _evaluate_pairs(
        torch.eye(D), [zero_gap, normal], per_item_fn, 1.0
    )
    assert fraction == pytest.approx(1.0, abs=1e-12)
    assert loss is not None
    # All gaps zero: denominator 0 -> fraction None (loss still defined).
    per_item_fn, _batched_fn = _queue_downstreams([2.0, 0.0])
    loss, fraction = _evaluate_pairs(torch.eye(D), [zero_gap], per_item_fn, 1.0)
    assert fraction is None
    assert loss is not None


def test_plateau_converges_on_realistic_sane_flat_fraction_history():
    # Sane ratio-of-means values in [0, 1]: rising early, then flat
    # (within 1%) over the final 10-epoch M2 window -> converged.
    fractions = [
        0.05, 0.12, 0.20, 0.28, 0.35, 0.40,
        0.440, 0.445, 0.442, 0.446, 0.444, 0.445,
    ]
    assert all(0.0 <= value <= 1.0 for value in fractions)
    points = list(zip(range(0, 24, 2), fractions))
    assert is_plateau_converged(_history(points)) is True


def test_tier1_evaluate_tiny_gap_ratio_of_means_does_not_explode():
    # Same hand-computed expectation as the Tier-2 tiny-gap test,
    # through the Tier-1 innerval evaluator: identity basis makes the
    # edited margin equal source_final[0] (toy lm_head row e0).
    pairs = _tiny_gap_pairs()
    items = [dict(item, position=-1) for item in _tier1_items(pairs)]
    basis = QRStiefelBasis(D, D, seed=1)
    with torch.no_grad():
        basis.raw.copy_(torch.eye(D))
    loss, fraction = _evaluate_tier1_items(
        items, _Tier1ToyModel(), basis, 0, 1.0,
        downstream_margin_from_logits, torch.device("cpu"),
    )
    assert fraction == pytest.approx(3.0 / 2.0001, abs=1e-5)
    assert abs(fraction) < 2.0
    assert loss is not None
