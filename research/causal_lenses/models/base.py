"""Core ModelAdapter interface (§5.2, §5.3, §15)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class InterventionSiteSpec:
    """Architecture-specific §5.2 write-site and normalization contract."""

    site_name: str
    preserves_residual_branches: int = 1
    separate_routed_shared_norms: bool = False
    post_ffn_norm: bool = False
    has_per_layer_embeddings: bool = False
    logit_softcap: float | None = None
    notes: str = ""
    has_layer_scalar: bool = False
    has_final_rms_norm: bool = True
    rms_norm_eps_attr: str = "eps"
    zero_centered_rms_norm: bool = True
    deltanet_output_gate: str | None = None
    attention_k_eq_v_on_full: bool = False
    attention_scaling: float | None = None
    kv_shared_layers_start: int | None = None
    dead_kv_checkpoint_keys: int = 0
    host_ngram_ple_layer: int | None = None


@dataclass(frozen=True)
class ModelSpec:
    """Immutable metadata for a core or secondary checkpoint (§3, §5.2, §5.3)."""

    model_id: str
    hf_repo: str
    family: str
    architecture: str
    is_moe: bool
    num_layers: int
    hidden_width: int
    num_routed_experts: int | None
    top_k_experts: int | None
    early_anchor_layer: int
    late_anchor_layer: int
    site: InterventionSiteSpec
    is_base_checkpoint: bool = False
    matched_core_id: str | None = None
    pinned_revision: str = "UNPINNED_OFFLINE"
    disk_gib: float | None = None
    text_hbm_gib: float | None = None
    recommended_sharding: str = "1chip_dp4"
    diagnostic_anchor_layers: tuple[int, ...] = ()


class ModelAdapter(ABC):
    """Interface #1 (§15): loading, activation capture, native routing, norms, suffix replay."""

    @property
    @abstractmethod
    def model_spec(self) -> ModelSpec:
        """Return the immutable ModelSpec for this checkpoint."""

    @abstractmethod
    def attest_revision(self) -> dict[str, Any]:
        """Return pinned revision, tokenizer revision, precision, and weight checksum manifest."""

    @abstractmethod
    def capture_site(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, np.ndarray]:
        """Capture clean write z_L, pre-site input x_L, and post-block residual at (layer, pos)."""

    @abstractmethod
    def native_routing(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, Any]:
        """Return native router selections, weights, scales, and shared gate (None for dense)."""

    @abstractmethod
    def apply_native_normalization(
        self,
        write_vector: np.ndarray,
        *,
        layer: int,
        branch: str = "combined",
    ) -> np.ndarray:
        """Apply architecture-native normalization (e.g., Gemma 4 dual-path or post-FFN norm)."""

    @abstractmethod
    def replay_suffix(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int,
        edited_write: np.ndarray,
        replay_cache: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Run layers after layer with edited_write and return final vocabulary logits."""

    def verify_noop_parity(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
        atol: float = 1e-4,
    ) -> float:
        """Verify §5.2/§16 clean no-op write replay matches full clean logits within atol."""
        captured = self.capture_site(prompt_tokens, layer=layer, token_position=token_position)
        clean_logits = captured["clean_logits"]
        replayed = self.replay_suffix(
            prompt_tokens,
            layer=layer,
            token_position=token_position,
            edited_write=captured["write_z"],
        )
        diff_mask = replayed != clean_logits
        max_diff = (
            float(np.max(np.abs(replayed[diff_mask] - clean_logits[diff_mask])))
            if np.any(diff_mask)
            else 0.0
        )
        if max_diff > atol:
            raise AssertionError(
                f"No-op suffix replay parity failed for {self.model_spec.model_id} L{layer}: "
                f"max_diff={max_diff:.3e} > {atol:.3e}"
            )
        return max_diff
