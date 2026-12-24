"""Core LensAdapter interface (§6, §15)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import numpy as np

from causal_lenses.configs.preregistration_lock import (
    OPTION_L4_BRIDGE_MODELS,
    OPTION_L4_BRIDGE_N_DOCS,
    OPTION_L4_BRIDGE_SEQ_LEN,
    OPTION_L4_BRIDGE_SKIP_FIRST,
    OPTION_L4_CORPUS_CONFIG,
    OPTION_L4_CORPUS_MANIFEST_SHA256,
    OPTION_L4_CORPUS_MIN_WORDS,
    OPTION_L4_CORPUS_REPO,
    OPTION_L4_CORPUS_REVISION,
    OPTION_L4_CORPUS_SEED,
    OPTION_L4_CORPUS_TEXTS_SHA256,
    OPTION_L4_N_DOCS,
    OPTION_L4_POLICY_NAME,
    OPTION_L4_SEQ_LEN,
    OPTION_L4_SKIP_FIRST,
)

if TYPE_CHECKING:
    from causal_lenses.models.base import ModelSpec


@dataclass(frozen=True)
class LensFittingConfig:
    """§13.4 Addendum A1 Option L4 harmonized lens-fitting defaults (§6.3).

    Defaults to S=128, n=1000, skip_first=16 on the frozen >=600-word wikitext-103-raw-v1
    corpus, paired with S=512, n=64 parity bridges on flagship MoE checkpoints (M4, M7).
    BF16 TP4 remains permitted for 1,000-doc linear lens fitting (W = E[J]).
    """

    policy_name: str = OPTION_L4_POLICY_NAME
    seq_len: int = OPTION_L4_SEQ_LEN
    n_docs: int = OPTION_L4_N_DOCS
    skip_first: int = OPTION_L4_SKIP_FIRST
    bridge_seq_len: int = OPTION_L4_BRIDGE_SEQ_LEN
    bridge_n_docs: int = OPTION_L4_BRIDGE_N_DOCS
    bridge_skip_first: int = OPTION_L4_BRIDGE_SKIP_FIRST
    bridge_models: tuple[str, ...] = OPTION_L4_BRIDGE_MODELS
    allow_bf16_tp4: bool = True
    corpus_repo: str = OPTION_L4_CORPUS_REPO
    corpus_config: str = OPTION_L4_CORPUS_CONFIG
    corpus_revision: str = OPTION_L4_CORPUS_REVISION
    corpus_seed: int = OPTION_L4_CORPUS_SEED
    corpus_min_words: int = OPTION_L4_CORPUS_MIN_WORDS
    corpus_manifest_sha256: str = OPTION_L4_CORPUS_MANIFEST_SHA256
    corpus_texts_sha256: str = OPTION_L4_CORPUS_TEXTS_SHA256

    def __post_init__(self) -> None:
        if self.seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {self.seq_len}")
        if self.n_docs < 1:
            raise ValueError(f"n_docs must be >= 1, got {self.n_docs}")
        if not (0 <= self.skip_first < self.seq_len):
            raise ValueError(
                f"skip_first must satisfy 0 <= skip_first < seq_len, "
                f"got skip_first={self.skip_first}, seq_len={self.seq_len}"
            )
        if self.bridge_seq_len < 1:
            raise ValueError(f"bridge_seq_len must be >= 1, got {self.bridge_seq_len}")
        if self.bridge_n_docs < 1:
            raise ValueError(f"bridge_n_docs must be >= 1, got {self.bridge_n_docs}")
        if not (0 <= self.bridge_skip_first < self.bridge_seq_len):
            raise ValueError(
                f"bridge_skip_first must satisfy 0 <= bridge_skip_first < bridge_seq_len, "
                f"got bridge_skip_first={self.bridge_skip_first}, "
                f"bridge_seq_len={self.bridge_seq_len}"
            )

    def for_parity_bridge(self) -> LensFittingConfig:
        """Return the S=512, n=64 MoE flagship parity-bridge configuration."""
        return LensFittingConfig(
            policy_name="option_l4_parity_bridge",
            seq_len=self.bridge_seq_len,
            n_docs=self.bridge_n_docs,
            skip_first=self.bridge_skip_first,
            bridge_seq_len=self.bridge_seq_len,
            bridge_n_docs=self.bridge_n_docs,
            bridge_skip_first=self.bridge_skip_first,
            bridge_models=self.bridge_models,
            allow_bf16_tp4=self.allow_bf16_tp4,
            corpus_repo=self.corpus_repo,
            corpus_config=self.corpus_config,
            corpus_revision=self.corpus_revision,
            corpus_seed=self.corpus_seed,
            corpus_min_words=self.corpus_min_words,
            corpus_manifest_sha256=self.corpus_manifest_sha256,
            corpus_texts_sha256=self.corpus_texts_sha256,
        )

    def requires_parity_bridge(self, model_id: str) -> bool:
        """Return True iff model_id requires the S=512, n=64 parity bridge (M4, M7)."""
        return model_id.strip().upper() in {m.upper() for m in self.bridge_models}

    def valid_positions(self, seq_len: int | None = None) -> tuple[int, ...]:
        """Return valid token position indices [skip_first, seq_len) for lens accumulation."""
        length = self.seq_len if seq_len is None else int(seq_len)
        if length <= self.skip_first:
            raise ValueError(f"Sequence length {length} must exceed skip_first={self.skip_first}.")
        return tuple(range(self.skip_first, length))


DEFAULT_OPTION_L4_LENS_FITTING_CONFIG = LensFittingConfig()


class LensCompatibilityError(ValueError):
    """Raised fail-closed when a lens violates base/IT, endpoint, orientation, or site rules."""


class LensFamily(StrEnum):
    """Supported workspace-lens and baseline families (§6.1)."""

    LOGIT = "logit"
    CENTERED_LOGIT = "centered_logit"
    TUNED = "tuned"
    J = "J"
    R = "R"
    JPP = "J++"
    S = "S"
    DIFF_MEANS = "diff_means"
    LOGISTIC_PROBE = "logistic_probe"
    LEACE = "leace"
    DAS = "das"
    RANDOM = "random"


@dataclass(frozen=True)
class LensSpec:
    """Provenance and geometry attestation for a workspace transport matrix (§6.2-6.3)."""

    family: LensFamily
    model_id: str
    layer: int
    source_site: str
    target_endpoint: str
    revision: str
    fitting_corpus_sha256: str
    supervised: bool = False
    is_pretrained_asset: bool = False
    asset_sha256: str | None = None
    is_base_model_lens: bool = False
    endpoint_kind: str = "final_block"
    matrix_shape: tuple[int, int] | None = None
    matrix_orientation: str = "d_out_by_d_in"
    requires_site_transport: bool = False

    def validate_for_model(
        self,
        model_spec: ModelSpec,
        *,
        required_endpoint_kind: str | None = None,
        allow_site_transport: bool = False,
    ) -> dict[str, Any]:
        """Validate model identity, base/IT match, endpoint, orientation, and matrix shape."""
        if self.is_base_model_lens != model_spec.is_base_checkpoint:
            raise LensCompatibilityError(
                f"Base-vs-IT mismatch: lens {self.family.value!r} "
                f"(is_base_model_lens={self.is_base_model_lens}) cannot be applied to "
                f"{model_spec.model_id} ({model_spec.hf_repo}, "
                f"is_base_checkpoint={model_spec.is_base_checkpoint})."
            )
        if self.model_id != model_spec.model_id:
            raise LensCompatibilityError(
                f"Model ID mismatch: lens targets {self.model_id!r}, got {model_spec.model_id!r}."
            )
        if self.matrix_orientation != "d_out_by_d_in":
            raise LensCompatibilityError(
                f"Unsupported matrix_orientation={self.matrix_orientation!r}; "
                "all workspace lenses must be stored as [d_out, d_in] (J @ v / h @ J.T)."
            )
        if self.endpoint_kind not in {"final_block", "penultimate_block"}:
            raise LensCompatibilityError(
                f"Invalid endpoint_kind={self.endpoint_kind!r}; "
                "must be 'final_block' or 'penultimate_block'."
            )
        if required_endpoint_kind is not None and self.endpoint_kind != required_endpoint_kind:
            raise LensCompatibilityError(
                f"Endpoint mismatch: lens uses {self.endpoint_kind!r} ({self.target_endpoint!r}), "
                f"but caller requires {required_endpoint_kind!r}."
            )
        d = model_spec.hidden_width
        branches = model_spec.site.preserves_residual_branches
        if self.matrix_shape is not None:
            d_out, d_in = self.matrix_shape
            if (d_out, d_in) == (d, d):
                pass
            elif (d_out, d_in) == (d, d * branches) and branches > 1:
                if not (self.requires_site_transport and allow_site_transport):
                    raise LensCompatibilityError(
                        f"Rectangular residual lens shape {self.matrix_shape} on "
                        f"{model_spec.model_id} requires explicit local {branches}-branch "
                        "injection_weights site transport (requires_site_transport=True and "
                        "allow_site_transport=True)."
                    )
            else:
                raise LensCompatibilityError(
                    f"Lens matrix_shape {self.matrix_shape} incompatible with "
                    f"{model_spec.model_id} width={d} (branches={branches})."
                )
        return {
            "passed": True,
            "model_id": model_spec.model_id,
            "family": self.family.value,
            "endpoint_kind": self.endpoint_kind,
            "target_endpoint": self.target_endpoint,
            "matrix_shape": self.matrix_shape,
            "requires_site_transport": self.requires_site_transport,
        }


class LensAdapter(ABC):
    """Interface #2 (§15): fit, load, validate, and apply workspace transport matrices."""

    @property
    @abstractmethod
    def lens_spec(self) -> LensSpec:
        """Return immutable LensSpec attesting source, endpoint, corpus, and supervision."""

    @abstractmethod
    def load(self, path_or_revision: str) -> None:
        """Load a validated lens transport artifact."""

    @abstractmethod
    def fit(self, corpus_manifest: dict[str, Any]) -> LensSpec:
        """Fit a harmonized lens on the frozen 1,000-document general-text corpus."""

    @abstractmethod
    def validate_orientation(
        self,
        probe_deltas: np.ndarray,
        reference_outputs: np.ndarray,
        *,
        atol: float = 1e-4,
    ) -> dict[str, float]:
        """Validate transport orientation against held-out VJPs or finite differences (§6.3)."""

    @abstractmethod
    def project(self, delta_z: np.ndarray, answer_contrast: np.ndarray) -> np.ndarray:
        """Compute local answer-margin projection u^T A_L delta_z."""
