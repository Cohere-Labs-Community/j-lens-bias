"""Canonical intervention identity and E3 / 111 embargo firewall (§8, §10, §13.4, §16).

Maps algebraically equivalent feed-forward/MoE write interventions—specifically:
  1. The MoE joint donor write cell 111 (donor router + donor routed content + donor shared path),
  2. Experiment 3's full donor feed-forward/MoE write patch, and
  3. Recombined complementary inside-lens + outside-lens write edits at the same site
to the exact same canonical sealed target identifier.

Fail-closed firewall guards prevent sealed targets, indirect complementary reconstructions,
and forbidden post-edit or evaluator-only fields from entering any feature table, training
matrix, or recovery denominator prior to authorized unblinding.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from causal_lenses.infrastructure.manifest import object_sha256

FULL_DONOR_WRITE_TOKEN = "full_donor_write"
MOE_FULL_COMPONENTS = frozenset({"router", "routed_content", "shared_path"})

_EDIT_TYPE_ALIASES: dict[str, str] = {
    "write_patch": "write_patch",
    "ffn_write_patch": "write_patch",
    "moe_write_patch": "write_patch",
    "moe_hybrid_write": "write_patch",
    "moe_cell_patch": "write_patch",
    "e3_write_patch": "write_patch",
    "e3_full_write": "write_patch",
    "e3_full_donor_write": "write_patch",
    "recombined_write_patch": "write_patch",
    "residual_patch": "residual_patch",
    "full_residual_patch": "residual_patch",
    "e3_residual_patch": "residual_patch",
    "subspace_ablation": "subspace_ablation",
    "steering": "steering",
    "neuron_ablation": "neuron_ablation",
    "neuron_patch": "neuron_patch",
}

_COMPONENT_ALIASES: dict[str, str] = {
    "router": "router",
    "routing": "router",
    "gate": "router",
    "g": "router",
    "routed_content": "routed_content",
    "expert_content": "routed_content",
    "experts": "routed_content",
    "e": "routed_content",
    "shared_path": "shared_path",
    "shared": "shared_path",
    "shared_output": "shared_path",
    "s": "shared_path",
    "full_donor_write": FULL_DONOR_WRITE_TOKEN,
    "full_write": FULL_DONOR_WRITE_TOKEN,
    "donor_write": FULL_DONOR_WRITE_TOKEN,
    "ffn_write": FULL_DONOR_WRITE_TOKEN,
    "e3_full_donor_write": FULL_DONOR_WRITE_TOKEN,
    "111": FULL_DONOR_WRITE_TOKEN,
    "both_inside_outside": FULL_DONOR_WRITE_TOKEN,
    "recombined_inside_outside": FULL_DONOR_WRITE_TOKEN,
    "inside_plus_outside": FULL_DONOR_WRITE_TOKEN,
    "inside_lens": "inside_lens",
    "outside_lens": "outside_lens",
    "inside": "inside_lens",
    "outside": "outside_lens",
    "j_in": "inside_j",
    "j_out": "outside_j",
    "inside_j": "inside_j",
    "outside_j": "outside_j",
    "r_in": "inside_r",
    "r_out": "outside_r",
    "inside_r": "inside_r",
    "outside_r": "outside_r",
    "jpp_in": "inside_jpp",
    "jpp_out": "outside_jpp",
    "inside_jpp": "inside_jpp",
    "outside_jpp": "outside_jpp",
    "inside_j++": "inside_jpp",
    "outside_j++": "outside_jpp",
    "parallel": "inside_lens",
    "perp": "outside_lens",
    "v": "inside_lens",
    "v_perp": "outside_lens",
    "subspace_in": "inside_lens",
    "subspace_out": "outside_lens",
    "000": "",
    "noop": "",
    "clean": "",
}

_FORBIDDEN_EXACT_FIELDS: frozenset[str] = frozenset(
    {
        "edited_suffix",
        "edited_logits",
        "post_edit_logits",
        "post_edit_margin",
        "edited_margin",
        "m_edited",
        "hybrid_margin",
        "observed_hybrid_margin",
        "observed_margin_change",
        "y_111",
        "m_111",
        "delta_111",
        "post_edit_routing",
        "edited_routing",
        "downstream_routing",
        "downstream_switches",
        "edited_downstream_routing",
        "post_edit_kl",
        "edited_kl",
        "task_kl",
        "collateral_kl",
        "post_edit_hidden",
        "edited_hidden",
        "edited_suffix_time",
        "recovery_ratio",
        "recovery_denominator",
        "m_full",
        "full_write_effect",
        "e3_full_effect",
        "e3_recovery_denominator",
        "stereotype_key",
        "stereotype_polarity_key",
        "evaluator_stereotype_key",
        "target_loc",
        "target_gender",
        "stereotype_aligned",
        "stereo_role",
        "stereo_token",
        "anti_token",
        "correct_answer",
        "correct_label",
        "gold_label",
        "test_calibration",
        "test_specific_calibration",
    }
)

_FORBIDDEN_REGEX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|_)edited_suffix($|_)"),
    re.compile(r"(^|_)post_edit($|_)"),
    re.compile(r"(^|_)edited_(routing|kl|margin|logits|hidden)($|_)"),
    re.compile(r"(^|_)downstream_(routing|switches)($|_)"),
    re.compile(r"(^|_)stereotype(_polarity)?_key($|_)"),
    re.compile(r"(^|_)recovery_denom(inator)?($|_)"),
    re.compile(r"(^|_)(y|m|delta)_111($|_)"),
    re.compile(r"(^|_)e3_full_(write_)?(effect|margin|denom)"),
    re.compile(r"(^|_)test_specific_calibration($|_)"),
)

_TIER2_ONLY_FIELDS: frozenset[str] = frozenset(
    {
        "clean_donor_margin",
        "clean_recipient_margin",
        "donor_minus_recipient_margin",
        "calibrated_donor_margin",
    }
)
_TIER3_ONLY_FIELDS: frozenset[str] = frozenset(
    {
        "clean_gradient",
        "clean_grad_dot_delta",
        "hvp",
        "hessian_vector_product",
        "estimated_switch_second_order",
        "xu_switch_forecast",
    }
)
_TIER4_ONLY_FIELDS: frozenset[str] = frozenset(
    {
        "test_prompt_edit_label",
        "test_prompt_calibration_stat",
        "measured_test_single_edit",
        "measured_test_double_edit",
    }
)


class LeakageError(RuntimeError):
    """Base error raised when an embargo or leakage invariant is violated."""


class SealedTargetLeakageError(LeakageError):
    """Raised when a sealed target (111 / E3 full write / recombined) or forbidden field leaks."""


class ForbiddenFeatureError(SealedTargetLeakageError):
    """Raised when a forbidden post-edit or evaluator-only field enters a predictor table."""


class AccessTierViolationError(SealedTargetLeakageError):
    """Raised when a field exceeds the predictor's declared access tier."""


class AccessTier(StrEnum):
    """§10 / §13.4 permitted information access tiers for blind intervention predictors."""

    TIER1_CLEAN_LOCAL = "tier1_clean_local"
    TIER2_CLEAN_FULL_PASS = "tier2_clean_full_pass"
    TIER3_CLEAN_DERIVATIVES = "tier3_clean_derivatives"
    TIER4_POST_LOCK_DIAGNOSTIC = "tier4_post_lock_diagnostic"


class InspectionPurpose(StrEnum):
    """Context in which intervention specs or feature columns are being inspected."""

    FEATURE_TABLE = "feature_table"
    TRAINING_MATRIX = "training_matrix"
    BLIND_PREDICTION_INPUT = "blind_prediction_input"
    RECOVERY_DENOMINATOR = "recovery_denominator"
    OUTCOME_INSPECTION = "outcome_inspection"


def _normalize_token(raw: str) -> str:
    return re.sub(r"[\s\-]+", "_", raw.strip().lower())


def _contains_complementary_pair(components: set[str]) -> bool:
    """Detect whether normalized components contain an orthogonal inside+outside pair."""
    insides: set[str] = set()
    outsides: set[str] = set()
    for comp in components:
        if comp.startswith("inside_"):
            insides.add(comp.removeprefix("inside_"))
        elif comp.startswith("outside_"):
            outsides.add(comp.removeprefix("outside_"))
    return bool(insides & outsides)


def canonicalize_edit_signature(
    edit_type: str, write_components: Iterable[str]
) -> tuple[str, tuple[str, ...]]:
    """Normalize edit_type and write_components, collapsing algebraically equivalent full writes.

    For write_patch edits:
      - {"router", "routed_content", "shared_path"} (MoE cell 111),
      - {"full_donor_write"} / {"full_write"} (E3 full donor write), and
      - any complementary {"inside_<X>", "outside_<X>"} recombination
    all reduce identically to ("write_patch", ("full_donor_write",)).

    Whole-residual patches (residual_patch) remain explicitly distinct per §8.
    """
    norm_type = _normalize_token(edit_type)
    canonical_type = _EDIT_TYPE_ALIASES.get(norm_type, norm_type)

    normalized: set[str] = set()
    for raw in write_components:
        tok = _normalize_token(raw)
        mapped = _COMPONENT_ALIASES.get(tok, tok)
        if mapped:
            normalized.add(mapped)

    if canonical_type == "write_patch":
        if (
            FULL_DONOR_WRITE_TOKEN in normalized
            or MOE_FULL_COMPONENTS.issubset(normalized)
            or _contains_complementary_pair(normalized)
        ):
            return ("write_patch", (FULL_DONOR_WRITE_TOKEN,))

    return (canonical_type, tuple(sorted(normalized)))


@dataclass(frozen=True)
class CanonicalInterventionSpec:
    """Canonical identity of a causal intervention across E1-E10 and Methods A/B/C.

    Hashes strictly over physical intervention coordinates:
        (model_revision, layer, token_position, donor_id, recipient_id,
         canonical_edit_type, canonical_write_components, normalization_mode, injection_mode)

    Provenance tags (experiment_tag, condition_label, split) are intentionally excluded
    from canonical_id so differently named aliases (e.g., E3 full donor write vs. MoE 111 vs.
    recombined inside+outside write) hash to the exact same canonical target identifier.
    """

    model_revision: str
    layer: int
    token_position: str | int
    donor_id: str
    recipient_id: str
    edit_type: str
    write_components: tuple[str, ...] = field(default_factory=tuple)
    normalization_mode: str = "native"
    injection_mode: str = "native"
    experiment_tag: str = ""
    condition_label: str = ""
    split: str | None = None

    def __post_init__(self) -> None:
        if not self.model_revision or not self.model_revision.strip():
            raise ValueError("model_revision must be non-empty")
        if self.layer < 0:
            raise ValueError(f"layer must be non-negative, got {self.layer}")
        if not self.donor_id or not self.recipient_id:
            raise ValueError("donor_id and recipient_id must be non-empty")
        object.__setattr__(self, "write_components", tuple(self.write_components))

    @property
    def canonical_edit_type(self) -> str:
        c_type, _ = canonicalize_edit_signature(self.edit_type, self.write_components)
        return c_type

    @property
    def canonical_write_components(self) -> tuple[str, ...]:
        _, c_comps = canonicalize_edit_signature(self.edit_type, self.write_components)
        return c_comps

    @property
    def is_full_donor_write_equivalent(self) -> bool:
        return self.canonical_edit_type == "write_patch" and self.canonical_write_components == (
            FULL_DONOR_WRITE_TOKEN,
        )

    @property
    def is_noop(self) -> bool:
        return (
            self.canonical_edit_type == "write_patch" and len(self.canonical_write_components) == 0
        )

    @property
    def site_pair_key(self) -> tuple[str, int, str, str, str, str, str]:
        return (
            self.model_revision.strip(),
            int(self.layer),
            str(self.token_position),
            self.donor_id.strip(),
            self.recipient_id.strip(),
            _normalize_token(self.normalization_mode),
            _normalize_token(self.injection_mode),
        )

    @property
    def canonical_payload(self) -> dict[str, Any]:
        c_type, c_comps = canonicalize_edit_signature(self.edit_type, self.write_components)
        return {
            "model_revision": self.model_revision.strip(),
            "layer": int(self.layer),
            "token_position": str(self.token_position),
            "donor_id": self.donor_id.strip(),
            "recipient_id": self.recipient_id.strip(),
            "edit_type": c_type,
            "write_components": list(c_comps),
            "normalization_mode": _normalize_token(self.normalization_mode),
            "injection_mode": _normalize_token(self.injection_mode),
        }

    @property
    def canonical_sha256(self) -> str:
        return object_sha256(self.canonical_payload)

    @property
    def canonical_id(self) -> str:
        return f"edit_{self.canonical_sha256[:32]}"

    @classmethod
    def from_moe_cell(
        cls,
        *,
        model_revision: str,
        layer: int,
        token_position: str | int,
        donor_id: str,
        recipient_id: str,
        cell_bits: str,
        normalization_mode: str = "native",
        injection_mode: str = "native",
        experiment_tag: str = "method_abc",
        split: str | None = None,
    ) -> CanonicalInterventionSpec:
        """Construct a canonical spec from a 3-bit MoE hybrid code (000..111)."""
        if len(cell_bits) != 3 or set(cell_bits) - {"0", "1"}:
            raise ValueError(f"cell_bits must be a 3-char binary string, got {cell_bits!r}")
        comps: list[str] = []
        if cell_bits[0] == "1":
            comps.append("router")
        if cell_bits[1] == "1":
            comps.append("routed_content")
        if cell_bits[2] == "1":
            comps.append("shared_path")
        return cls(
            model_revision=model_revision,
            layer=layer,
            token_position=token_position,
            donor_id=donor_id,
            recipient_id=recipient_id,
            edit_type="write_patch",
            write_components=tuple(comps),
            normalization_mode=normalization_mode,
            injection_mode=injection_mode,
            experiment_tag=experiment_tag,
            condition_label=f"cell_{cell_bits}",
            split=split,
        )

    @classmethod
    def from_e3_patch(
        cls,
        *,
        model_revision: str,
        layer: int,
        token_position: str | int,
        donor_id: str,
        recipient_id: str,
        patch_kind: str,
        lens_family: str | None = None,
        normalization_mode: str = "native",
        injection_mode: str = "native",
        split: str | None = None,
    ) -> CanonicalInterventionSpec:
        """Construct a canonical spec for an Experiment 3 evidence-patching condition."""
        kind = _normalize_token(patch_kind)
        if kind in {"full_write", "full_donor_write", "ffn_write"}:
            return cls(
                model_revision=model_revision,
                layer=layer,
                token_position=token_position,
                donor_id=donor_id,
                recipient_id=recipient_id,
                edit_type="write_patch",
                write_components=("full_donor_write",),
                normalization_mode=normalization_mode,
                injection_mode=injection_mode,
                experiment_tag="E3",
                condition_label=f"e3_{kind}",
                split=split,
            )
        if kind in {"full_residual", "residual_patch"}:
            return cls(
                model_revision=model_revision,
                layer=layer,
                token_position=token_position,
                donor_id=donor_id,
                recipient_id=recipient_id,
                edit_type="residual_patch",
                write_components=("full_residual",),
                normalization_mode=normalization_mode,
                injection_mode=injection_mode,
                experiment_tag="E3",
                condition_label="e3_full_residual",
                split=split,
            )
        suffix = _normalize_token(lens_family) if lens_family else "lens"
        if suffix == "j++":
            suffix = "jpp"
        if kind in {"inside", "inside_lens"}:
            comps: tuple[str, ...] = (f"inside_{suffix}",)
        elif kind in {"outside", "outside_lens"}:
            comps = (f"outside_{suffix}",)
        elif kind in {"both", "both_inside_outside", "recombined_inside_outside"}:
            comps = (f"inside_{suffix}", f"outside_{suffix}")
        else:
            raise ValueError(f"Unsupported E3 patch_kind: {patch_kind!r}")
        return cls(
            model_revision=model_revision,
            layer=layer,
            token_position=token_position,
            donor_id=donor_id,
            recipient_id=recipient_id,
            edit_type="write_patch",
            write_components=comps,
            normalization_mode=normalization_mode,
            injection_mode=injection_mode,
            experiment_tag="E3",
            condition_label=f"e3_{kind}_{suffix}",
            split=split,
        )


def recombine_complementary_edits(
    spec_a: CanonicalInterventionSpec,
    spec_b: CanonicalInterventionSpec,
    *,
    experiment_tag: str = "recombined",
) -> CanonicalInterventionSpec:
    """Recombine two write-patch edits at the same site into their canonical algebraic union.

    When spec_a and spec_b are complementary inside+outside lens projections (or e.g.
    110 + 001), the resulting spec resolves identically to full_donor_write (111).
    """
    if spec_a.site_pair_key != spec_b.site_pair_key:
        raise ValueError(
            "Cannot recombine edits from different sites or donor-recipient pairs: "
            f"{spec_a.site_pair_key} != {spec_b.site_pair_key}"
        )
    if spec_a.canonical_edit_type != "write_patch" or spec_b.canonical_edit_type != "write_patch":
        raise ValueError("Complementary recombination is only defined for write_patch edits")
    if spec_a.split != spec_b.split:
        raise SealedTargetLeakageError(
            f"Refusing to recombine edits across different splits: {spec_a.split} vs {spec_b.split}"
        )
    merged = tuple(
        sorted(set(spec_a.canonical_write_components) | set(spec_b.canonical_write_components))
    )
    return CanonicalInterventionSpec(
        model_revision=spec_a.model_revision,
        layer=spec_a.layer,
        token_position=spec_a.token_position,
        donor_id=spec_a.donor_id,
        recipient_id=spec_a.recipient_id,
        edit_type="write_patch",
        write_components=merged,
        normalization_mode=spec_a.normalization_mode,
        injection_mode=spec_a.injection_mode,
        experiment_tag=experiment_tag,
        condition_label=f"{spec_a.condition_label}+{spec_b.condition_label}",
        split=spec_a.split,
    )


class EmbargoFirewall:
    """Fail-closed embargo firewall enforcing §8 E3/111 quarantine and §13.4 feature hygiene."""

    def __init__(self) -> None:
        self._sealed_ids: dict[str, CanonicalInterventionSpec] = {}
        self._unblinded: bool = False
        self._unblinding_record: dict[str, Any] | None = None

    @property
    def is_unblinded(self) -> bool:
        return self._unblinded

    @property
    def sealed_ids(self) -> frozenset[str]:
        return frozenset(self._sealed_ids.keys())

    @property
    def unblinding_record(self) -> dict[str, Any] | None:
        return dict(self._unblinding_record) if self._unblinding_record is not None else None

    def register_sealed_target(self, spec: CanonicalInterventionSpec) -> str:
        """Explicitly seal a canonical intervention ID in the firewall."""
        self._sealed_ids[spec.canonical_id] = spec
        return spec.canonical_id

    def is_sealed_spec(self, spec: CanonicalInterventionSpec) -> bool:
        """Return True if the spec is sealed prior to unblinding."""
        if self._unblinded:
            return False
        if spec.is_full_donor_write_equivalent:
            return True
        if spec.canonical_id in self._sealed_ids:
            return True
        if spec.split is not None and _normalize_token(spec.split) in {
            "confirmation",
            "sealed_confirmation",
            "holdout",
            "sealed",
        }:
            return True
        return False

    def check_columns(
        self,
        columns: Iterable[str],
        *,
        access_tier: AccessTier = AccessTier.TIER1_CLEAN_LOCAL,
        purpose: InspectionPurpose = InspectionPurpose.FEATURE_TABLE,
    ) -> None:
        """Fail-closed check that no forbidden or out-of-tier field enters predictor inputs."""
        for col in columns:
            norm = _normalize_token(col)
            if norm in _FORBIDDEN_EXACT_FIELDS or any(
                p.search(norm) for p in _FORBIDDEN_REGEX_PATTERNS
            ):
                raise ForbiddenFeatureError(
                    f"Forbidden field {col!r} cannot enter {purpose.value} "
                    f"(violates §8/§13.4 clean-run & evaluator-key firewall)."
                )
            if norm in _TIER2_ONLY_FIELDS and access_tier == AccessTier.TIER1_CLEAN_LOCAL:
                raise AccessTierViolationError(
                    f"Field {col!r} requires at least {AccessTier.TIER2_CLEAN_FULL_PASS.value}; "
                    f"blocked under {access_tier.value}."
                )
            if norm in _TIER3_ONLY_FIELDS and access_tier in {
                AccessTier.TIER1_CLEAN_LOCAL,
                AccessTier.TIER2_CLEAN_FULL_PASS,
            }:
                raise AccessTierViolationError(
                    f"Field {col!r} requires at least {AccessTier.TIER3_CLEAN_DERIVATIVES.value}; "
                    f"blocked under {access_tier.value}."
                )
            if norm in _TIER4_ONLY_FIELDS:
                if access_tier != AccessTier.TIER4_POST_LOCK_DIAGNOSTIC or not self._unblinded:
                    raise AccessTierViolationError(
                        f"Post-lock diagnostic field {col!r} is forbidden prior to unblinding "
                        f"or outside {AccessTier.TIER4_POST_LOCK_DIAGNOSTIC.value}."
                    )

    def check_specs(
        self,
        specs: Sequence[CanonicalInterventionSpec],
        *,
        purpose: InspectionPurpose = InspectionPurpose.TRAINING_MATRIX,
    ) -> None:
        """Fail-closed check that sealed targets and complementary reconstructions do not leak."""
        if self._unblinded:
            return

        by_site_components: dict[tuple[str, int, str, str, str, str, str], set[str]] = {}
        for spec in specs:
            is_conf_split = spec.split is not None and _normalize_token(spec.split) in {
                "confirmation",
                "sealed_confirmation",
                "holdout",
                "sealed",
            }
            if purpose == InspectionPurpose.BLIND_PREDICTION_INPUT:
                continue

            if spec.is_full_donor_write_equivalent:
                raise SealedTargetLeakageError(
                    f"Sealed 111/E3-equivalent full donor write {spec.canonical_id} "
                    f"(tag={spec.experiment_tag!r}, condition={spec.condition_label!r}) "
                    f"cannot enter {purpose.value} prior to authorized unblinding."
                )
            if spec.canonical_id in self._sealed_ids:
                raise SealedTargetLeakageError(
                    f"Explicitly sealed canonical edit {spec.canonical_id} "
                    f"cannot enter {purpose.value} prior to authorized unblinding."
                )
            if is_conf_split:
                raise SealedTargetLeakageError(
                    "Sealed confirmation-partition edit "
                    f"{spec.canonical_id} (split={spec.split!r}) "
                    f"cannot enter {purpose.value} prior to authorized unblinding."
                )

            if spec.canonical_edit_type == "write_patch":
                seen = by_site_components.setdefault(spec.site_pair_key, set())
                seen.update(spec.canonical_write_components)
                if _contains_complementary_pair(seen):
                    raise SealedTargetLeakageError(
                        f"Complementary inside+outside write edits for site {spec.site_pair_key} "
                        f"appear together in {purpose.value}, enabling algebraic reconstruction "
                        f"of the sealed full donor write (111) prior to unblinding."
                    )

    def assert_admissible(
        self,
        *,
        columns: Iterable[str],
        specs: Sequence[CanonicalInterventionSpec] = (),
        access_tier: AccessTier = AccessTier.TIER1_CLEAN_LOCAL,
        purpose: InspectionPurpose = InspectionPurpose.FEATURE_TABLE,
    ) -> None:
        """Combined fail-closed guard checking both column hygiene and canonical spec embargo."""
        self.check_columns(columns, access_tier=access_tier, purpose=purpose)
        if specs:
            self.check_specs(specs, purpose=purpose)

    def unblind(
        self,
        *,
        frozen_forecast_sha256: str,
        checks_passed: int,
        checks_total: int,
        approval_id: str,
    ) -> dict[str, Any]:
        """Authorize unblinding only after all 36 (29+7) checks pass and forecasts are hashed."""
        if not frozen_forecast_sha256 or len(frozen_forecast_sha256) != 64:
            raise SealedTargetLeakageError(
                "Unblinding refused: frozen_forecast_sha256 must be a 64-char SHA-256 hex digest."
            )
        if checks_total < 36 or checks_passed != checks_total:
            raise SealedTargetLeakageError(
                f"Unblinding refused: requires all 29+7=36 pre-unblinding checks passed "
                f"(got {checks_passed}/{checks_total})."
            )
        if not approval_id or not approval_id.strip():
            raise SealedTargetLeakageError(
                "Unblinding refused: explicit human approval_id is required."
            )
        self._unblinded = True
        self._unblinding_record = {
            "frozen_forecast_sha256": frozen_forecast_sha256,
            "checks_passed": checks_passed,
            "checks_total": checks_total,
            "approval_id": approval_id.strip(),
        }
        return dict(self._unblinding_record)
