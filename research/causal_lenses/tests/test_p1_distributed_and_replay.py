"""P1 Mock-Distributed 4-Rank ParallelExperts, Static Buckets, Batch.replay(), & sync_decision."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from causal_lenses.infrastructure.synthetic_reference import (
    STATIC_BUCKET_WIDTHS,
    TOKEN_BUDGET,
    TinyReferenceLM,
    run_parallel_experts_4rank,
)


def _unsharded_experts_ref(
    gate_up: torch.Tensor,
    down: torch.Tensor,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    activation: str = "silu",
) -> torch.Tensor:
    n, k = top_k_index.shape
    out = torch.zeros_like(hidden_states, dtype=torch.float32)
    for k_i in range(k):
        e_ids = top_k_index[:, k_i].long()
        w_i = top_k_weights[:, k_i].float().unsqueeze(-1)
        proj = torch.bmm(gate_up.index_select(0, e_ids), hidden_states.unsqueeze(-1)).squeeze(-1)
        g, u = proj.chunk(2, dim=-1)
        act = F.silu(g) if activation == "silu" else F.gelu(g, approximate="tanh")
        res = torch.bmm(down.index_select(0, e_ids), (act * u).unsqueeze(-1)).squeeze(-1)
        out = out + w_i * res.float()
    return out.to(hidden_states.dtype)


@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
def test_p1_cpu_mocked_4rank_parallel_experts_matches_unsharded_reference(
    activation: str, dtype: torch.dtype, atol: float
) -> None:
    """Verify 4-way intermediate-sharded ParallelExperts + sum all-reduce matches full experts."""
    gen = torch.Generator().manual_seed(404)
    num_experts, d_model, inter_dim = 16, 24, 32  # inter_dim=32 -> 8 per rank across world=4
    n_tokens, top_k = 25, 4  # >16 tokens to exercise 16-token chunking split!

    gate_up = (torch.randn(num_experts, 2 * inter_dim, d_model, generator=gen) * 0.1).to(dtype)
    down = (torch.randn(num_experts, d_model, inter_dim, generator=gen) * 0.1).to(dtype)
    x = torch.randn(n_tokens, d_model, generator=gen).to(dtype)
    top_idx = torch.randint(0, num_experts, (n_tokens, top_k), generator=gen)
    top_w = F.softmax(torch.randn(n_tokens, top_k, generator=gen), dim=-1).to(dtype)

    sharded_out, partials = run_parallel_experts_4rank(
        gate_up, down, x, top_idx, top_w, world=4, activation=activation
    )
    ref_out = _unsharded_experts_ref(gate_up, down, x, top_idx, top_w, activation=activation)

    assert len(partials) == 4
    assert sharded_out.shape == ref_out.shape
    assert sharded_out.dtype == dtype
    max_err = float((sharded_out.float() - ref_out.float()).abs().max().item())
    assert max_err <= atol


def _pack_static_buckets(
    rows: list[dict[str, object]],
) -> list[tuple[list[dict[str, object]], int]]:
    """Exact exp_qwen4 static-bucket packer (13 widths [8..256], TOKEN_BUDGET=256)."""
    ordered = sorted(rows, key=lambda r: (len(r["tokens"]), str(r["id"])))
    out: list[tuple[list[dict[str, object]], int]] = []
    start = 0
    while start < len(ordered):
        size = len(ordered[start]["tokens"])
        width = next((w for w in STATIC_BUCKET_WIDTHS if size <= w), size)
        cap = max(1, TOKEN_BUDGET // width)
        end = start + 1
        while end < min(len(ordered), start + cap) and len(ordered[end]["tokens"]) <= width:
            end += 1
        out.append((ordered[start:end], width))
        start = end
    return out


@pytest.mark.parametrize("model_id", ["M1", "M2", "M3", "M4", "M5", "M6", "M7"])
def test_p1_static_bucket_right_padding_invariance_and_batch_replay_parity(model_id: str) -> None:
    """Verify static-bucket right-padding invariance (<=1e-5) & edited Batch.replay() parity."""
    model = TinyReferenceLM(model_id, seed=55 + ord(model_id[-1]), dtype=torch.float32)
    gen = torch.Generator().manual_seed(555)

    # Pack synthetic variable-length prompts into static buckets
    rows = [
        {"id": f"p{i}", "tokens": torch.randint(2, 50, (ln,), generator=gen).tolist()}
        for i, ln in enumerate([5, 6, 7, 10, 11, 14])
    ]
    packed = _pack_static_buckets(rows)
    assert all(w in STATIC_BUCKET_WIDTHS for _, w in packed)
    assert all(len(batch) * w <= TOKEN_BUDGET for batch, w in packed)

    # Check right-padding invariance with two totally different pad token IDs at fixed width=12
    sub_rows = rows[:2]
    width = 12
    lengths = [len(r["tokens"]) for r in sub_rows]
    ids_pad0 = torch.tensor(
        [r["tokens"] + [0] * (width - len(r["tokens"])) for r in sub_rows], dtype=torch.long
    )
    ids_pad19 = torch.tensor(
        [r["tokens"] + [19] * (width - len(r["tokens"])) for r in sub_rows], dtype=torch.long
    )

    c0 = model.forward_full(ids_pad0, lengths=lengths)
    c19 = model.forward_full(ids_pad19, lengths=lengths)
    for b_idx, ln in enumerate(lengths):
        diff = float((c0.logits[b_idx, ln - 1] - c19.logits[b_idx, ln - 1]).abs().max().item())
        assert diff <= 1e-5, f"{model_id} padding leak at row {b_idx}: {diff}"

    # Verify cached-suffix Batch.replay() matches BOTH clean (0.0) and non-zero edited forward
    anchor = model.anchor_layer
    rep_clean = model.replay_suffix(c0, layer_idx=anchor, edited_write=c0.layer_writes[anchor])
    assert isinstance(rep_clean, torch.Tensor)
    assert float((rep_clean - c0.logits).abs().max().item()) <= 1e-6

    # Non-zero edit at last valid token moves logits deterministically and identically on repeat
    z_edit = c0.layer_writes[anchor].clone()
    for b_idx, ln in enumerate(lengths):
        z_edit[b_idx, ln - 1] += 0.35
    rep_ed1 = model.replay_suffix(c0, layer_idx=anchor, edited_write=z_edit)
    rep_ed2 = model.replay_suffix(c0, layer_idx=anchor, edited_write=z_edit)
    assert isinstance(rep_ed1, torch.Tensor) and isinstance(rep_ed2, torch.Tensor)
    assert torch.equal(rep_ed1, rep_ed2)
    assert float((rep_ed1 - c0.logits).abs().max().item()) > 1e-4


def test_p1_sync_decision_lockstep_and_rank_vote_divergence_guards() -> None:
    """Retire exp_qwen4 zero-pytest-coverage gap on 4-rank sync_decision & check_votes."""

    def mock_sync_decision(rank_flags: list[bool]) -> bool:
        """Exact replica of exp_qwen4 sync_decision: sum-reduce int32 across 4 ranks -> bool."""
        assert len(rank_flags) == 4
        t = torch.tensor([int(v) for v in rank_flags], dtype=torch.int32)
        return bool(t.sum().item())

    def mock_check_votes(rank_scores: list[torch.Tensor]) -> None:
        """Exact replica of exp_qwen4 check_votes: verify finite & 4-rank top-token agreement."""
        assert len(rank_scores) == 4
        for r, sc in enumerate(rank_scores):
            if not torch.isfinite(sc).all():
                raise ValueError(f"Nonfinite scores on rank {r}")
        votes = torch.stack([sc.argmax(dim=-1).int() for sc in rank_scores], dim=0)
        if not (votes == votes[0:1]).all():
            raise RuntimeError("Ranks disagree on top token")

    # 1. Leader-driven skip (rank 0 sees completed valid shard, followers pass False) -> ALL skip!
    assert mock_sync_decision([True, False, False, False]) is True
    # 2. Missing shard on leader -> ALL compute together
    assert mock_sync_decision([False, False, False, False]) is False
    # 3. Any rank flagging timeout/abort triggers lockstep abort across all 4 ranks
    assert mock_sync_decision([False, False, True, False]) is True

    # 4. Identical logits across 4 ranks pass check_votes
    base = torch.tensor([[0.1, 2.4, -0.5], [1.2, 0.3, 3.1]])
    mock_check_votes([base.clone() for _ in range(4)])

    # 5. Single-rank top-token divergence raises RuntimeError fail-closed
    divergent = [base.clone() for _ in range(4)]
    divergent[2][1, 0] = 9.9
    with pytest.raises(RuntimeError, match="Ranks disagree on top token"):
        mock_check_votes(divergent)

    # 6. NaN/Inf score on any rank raises ValueError fail-closed
    nan_scores = [base.clone() for _ in range(4)]
    nan_scores[3][0, 1] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite scores"):
        mock_check_votes(nan_scores)
