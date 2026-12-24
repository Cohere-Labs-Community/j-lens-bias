"""Concrete §10 LocalExpertRecorder evaluating the union of recipient and donor experts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from causal_lenses.experts.base import ExpertRecorder, ExpertSelectionRecord


class LocalExpertRecorder(ExpertRecorder):
    """Concrete Interface #6 (§10, §15): union-of-experts local evaluation for MoE adapters.

    Wraps Qwen35MoEAdapter (M3), Qwen4MoEAdapter (M4), or Gemma4MoEAdapter (M7).
    Always evaluates the UNION of recipient and donor selected experts at BOTH clean inputs
    (evaluating previously inactive experts cleanly; never truncating to intersection-only).
    """

    def __init__(self, adapter: Any) -> None:
        if not adapter.model_spec.is_moe:
            raise ValueError(
                f"LocalExpertRecorder requires an MoE adapter, got dense model "
                f"{adapter.model_spec.model_id!r}."
            )
        self.adapter = adapter

    def record_union_experts(
        self,
        *,
        recipient_state: np.ndarray,
        donor_state: np.ndarray,
        layer: int,
        recipient_routing: dict[str, Any] | None = None,
        donor_routing: dict[str, Any] | None = None,
        recipient_dense_state: np.ndarray | None = None,
        donor_dense_state: np.ndarray | None = None,
        recipient_write_z: np.ndarray | None = None,
        donor_write_z: np.ndarray | None = None,
    ) -> tuple[ExpertSelectionRecord, ExpertSelectionRecord]:
        """Evaluate union of recipient & donor selected experts at both clean states."""
        if recipient_routing is None or donor_routing is None:
            raise ValueError(
                "recipient_routing and donor_routing must be supplied; "
                "use record_pair_from_tokens(...) to capture directly from prompt tokens."
            )

        r_sel = tuple(int(e) for e in recipient_routing["selected_experts"])
        d_sel = tuple(int(e) for e in donor_routing["selected_experts"])
        union_experts = tuple(sorted(set(r_sel) | set(d_sel)))

        r_weights = {int(k): float(v) for k, v in recipient_routing["routing_weights"].items()}
        d_weights = {int(k): float(v) for k, v in donor_routing["routing_weights"].items()}

        r_exp_evals = self.adapter.evaluate_union_experts(
            recipient_state, union_experts, layer=layer
        )
        d_exp_evals = self.adapter.evaluate_union_experts(donor_state, union_experts, layer=layer)

        r_shared_in = recipient_state if recipient_dense_state is None else recipient_dense_state
        d_shared_in = donor_state if donor_dense_state is None else donor_dense_state
        r_shared_eval = self.adapter.evaluate_shared_path(r_shared_in, layer=layer)
        d_shared_eval = self.adapter.evaluate_shared_path(d_shared_in, layer=layer)

        separate_norms = bool(self.adapter.model_spec.site.separate_routed_shared_norms)
        # For M7 (separate_routed_shared_norms=True), shared_eval["raw_output"] is passed to
        # shared_norm_fn (post_feedforward_layernorm_1) during factorial construction, while
        # Qwen M3/M4 shared_eval["output"] already incorporates sigmoid(shared_expert_gate).
        r_shared_vec = r_shared_eval["raw_output"] if separate_norms else r_shared_eval["output"]
        d_shared_vec = d_shared_eval["raw_output"] if separate_norms else d_shared_eval["output"]

        r_meta: dict[str, Any] = {
            "union_experts": union_experts,
            "inactive_union_experts": tuple(sorted(set(union_experts) - set(r_sel))),
            "shared_gate": float(r_shared_eval["shared_gate"]),
            "shared_eval": r_shared_eval,
            "expert_evals": r_exp_evals,
            "separate_routed_shared_norms": separate_norms,
            "post_ffn_norm": bool(self.adapter.model_spec.site.post_ffn_norm),
            "routing_metadata": {
                k: v for k, v in recipient_routing.items() if k not in {"router_probs"}
            },
        }
        if recipient_write_z is not None:
            r_meta["clean_write_z"] = np.asarray(recipient_write_z, dtype=np.float64)

        d_meta: dict[str, Any] = {
            "union_experts": union_experts,
            "inactive_union_experts": tuple(sorted(set(union_experts) - set(d_sel))),
            "shared_gate": float(d_shared_eval["shared_gate"]),
            "shared_eval": d_shared_eval,
            "expert_evals": d_exp_evals,
            "separate_routed_shared_norms": separate_norms,
            "post_ffn_norm": bool(self.adapter.model_spec.site.post_ffn_norm),
            "routing_metadata": {
                k: v for k, v in donor_routing.items() if k not in {"router_probs"}
            },
        }
        if donor_write_z is not None:
            d_meta["clean_write_z"] = np.asarray(donor_write_z, dtype=np.float64)

        rec_r = ExpertSelectionRecord(
            model_id=self.adapter.model_spec.model_id,
            layer=layer,
            selected_experts=r_sel,
            routing_weights=r_weights,
            expert_outputs={eid: ev["output"] for eid, ev in r_exp_evals.items()},
            shared_output=np.asarray(r_shared_vec, dtype=np.float64),
            metadata=r_meta,
        )
        rec_d = ExpertSelectionRecord(
            model_id=self.adapter.model_spec.model_id,
            layer=layer,
            selected_experts=d_sel,
            routing_weights=d_weights,
            expert_outputs={eid: ev["output"] for eid, ev in d_exp_evals.items()},
            shared_output=np.asarray(d_shared_vec, dtype=np.float64),
            metadata=d_meta,
        )
        return rec_r, rec_d

    def record_pair_from_tokens(
        self,
        recipient_tokens: list[int],
        donor_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> tuple[ExpertSelectionRecord, ExpertSelectionRecord]:
        """Run clean local captures on recipient & donor prompts and evaluate union experts."""
        cap_r = self.adapter.capture_site(
            recipient_tokens, layer=layer, token_position=token_position
        )
        cap_d = self.adapter.capture_site(donor_tokens, layer=layer, token_position=token_position)
        rt_r = self.adapter.native_routing(
            recipient_tokens, layer=layer, token_position=token_position
        )
        rt_d = self.adapter.native_routing(donor_tokens, layer=layer, token_position=token_position)

        # Gemma 4 M7 uses separate pre_feedforward_layernorm (dense) vs pre_feedforward_layernorm_2
        if "pre_routed_x" in cap_r and "pre_dense_x" in cap_r:
            r_routed_in, d_routed_in = cap_r["pre_routed_x"], cap_d["pre_routed_x"]
            r_dense_in, d_dense_in = cap_r["pre_dense_x"], cap_d["pre_dense_x"]
        else:
            r_routed_in, d_routed_in = cap_r["pre_site_x"], cap_d["pre_site_x"]
            r_dense_in, d_dense_in = None, None

        return self.record_union_experts(
            recipient_state=r_routed_in,
            donor_state=d_routed_in,
            layer=layer,
            recipient_routing=rt_r,
            donor_routing=rt_d,
            recipient_dense_state=r_dense_in,
            donor_dense_state=d_dense_in,
            recipient_write_z=cap_r["write_z"],
            donor_write_z=cap_d["write_z"],
        )

    def branch_norm_functions(
        self, *, layer: int
    ) -> tuple[
        Callable[[np.ndarray], np.ndarray] | None, Callable[[np.ndarray], np.ndarray] | None
    ]:
        """Return (routed_norm_fn, shared_norm_fn) matching native §5.2 semantics."""
        if not self.adapter.model_spec.site.separate_routed_shared_norms:
            return None, None

        def _routed_norm(v: np.ndarray) -> np.ndarray:
            return self.adapter.apply_native_normalization(v, layer=layer, branch="routed")

        def _shared_norm(v: np.ndarray) -> np.ndarray:
            return self.adapter.apply_native_normalization(v, layer=layer, branch="shared")

        return _routed_norm, _shared_norm
