"""§10 8-Cell Local Counterfactual Engine (Methods A, B, C) & Embargo-Guarded Suffix Evaluator.

Strictly enforces the fail-closed E3 / 111 embargo firewall (interventions/identity.py):
  - LocalCounterfactualEngine emits LOCAL FEATURES ONLY (never invokes edited suffix replay).
  - Discovery feature tables cover ('000', '100', '010', '001', '110', '101', '011') by default;
    local features for '111' are isolated into an explicit blind_111 slot only when requested
    for BLIND_PREDICTION_INPUT (and never mixed into training matrices).
  - GuardedSuffixEvaluator is the sole path to evaluate edited suffix logits and refuses any
    111, E3 full-write, recombined inside+outside, or confirmation-split edit unless its
    evaluator-only EmbargoFirewall has been explicitly unblinded after all 36 (29+7) checks pass.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from causal_lenses.experts.base import ExpertSelectionRecord
from causal_lenses.experts.hybrids import (
    ALL_CELL_BITS,
    DISCOVERY_TRAIN_CELL_BITS,
    MoEFactorialWrites,
    build_moe_factorial_writes,
)
from causal_lenses.experts.recorder import LocalExpertRecorder
from causal_lenses.infrastructure.torchtpu_runtime import (
    DEFAULT_CAUSAL_REPLAY_CONFIG,
    CausalReplayPrecisionConfig,
    causal_replay_precision_context,
)
from causal_lenses.interventions.identity import (
    AccessTier,
    CanonicalInterventionSpec,
    EmbargoFirewall,
    InspectionPurpose,
    SealedTargetLeakageError,
)
from causal_lenses.predictors.design_checks import (
    LENS_ORDER,
    BoundaryCrossingEvent,
    MethodBExtractResult,
    MethodCComparisonReport,
    build_method_a_12_features,
    build_method_a_39_features,
    build_method_b_fixed_quota_features,
    build_method_b_pooled_features,
    build_method_c_24_and_21,
    log_boundary_crossings,
)

DISCOVERY_LOCAL_CELL_BITS: tuple[str, ...] = ("000", *DISCOVERY_TRAIN_CELL_BITS)


@dataclass(frozen=True)
class LocalCounterfactualBundle:
    """Clean-local 8-cell counterfactual writes & Method A/B/C features (zero suffix outcomes)."""

    model_id: str
    layer: int
    lenses: tuple[str, ...]
    union_experts: tuple[int, ...]
    discovery_cell_order: tuple[str, ...]
    discovery_writes: dict[str, np.ndarray]
    noop_write_err: float
    delta_g: np.ndarray
    delta_e: np.ndarray
    delta_s: np.ndarray
    delta_ge: np.ndarray
    additive_face_residual_gs: float
    additive_face_residual_es: float
    third_difference_norm: float
    # Gemma 4 M7 outer-RMS coupling diagnostic (None for Qwen3.5 / Qwen4)
    outer_rms_coupling: dict[str, Any] | None
    # Method A (12 linear + 39 interaction) on discovery cells (000..011)
    method_a_12: np.ndarray
    method_a_12_cols: tuple[str, ...]
    method_a_39: np.ndarray
    method_a_39_cols: tuple[str, ...]
    # Method B (12 signed features) in BOTH global pooled top-K and fixed per-path quotas
    method_b_pooled_12: np.ndarray
    method_b_pooled_cols: tuple[str, ...]
    method_b_fixed_quota_12: np.ndarray
    method_b_fixed_quota_cols: tuple[str, ...]
    method_b_pooled_extracts: dict[str, dict[str, MethodBExtractResult]]
    method_b_fixed_quota_extracts: dict[str, dict[str, MethodBExtractResult]]
    boundary_crossings_by_lens: dict[str, list[BoundaryCrossingEvent]]
    # Method C (24-col raw vs 21-col de-duplicated, exact rank & P/N/rem reconstruction)
    method_c_pooled_report: MethodCComparisonReport
    method_c_fixed_quota_report: MethodCComparisonReport
    max_neuron_projection_residual_by_lens: dict[str, float]
    # Isolated local-only 111 features (populated ONLY when include_111_blind_features=True)
    blind_111_local_write: np.ndarray | None = None
    blind_111_method_a_12: np.ndarray | None = None
    blind_111_method_b_pooled_12: np.ndarray | None = None
    blind_111_method_b_fixed_quota_12: np.ndarray | None = None
    blind_111_method_c_24: np.ndarray | None = None
    blind_111_method_c_21: np.ndarray | None = None


def _m7_inner_norm_diag_scale(
    adapter: Any, raw_vec: np.ndarray, *, layer: int, branch: str
) -> np.ndarray:
    """Compute realized diagonal scale w_eff / rms(raw_vec) for M7 inner branch norm."""
    import torch  # noqa: PLC0415

    from causal_lenses.models.adapters import _rms_linear_diagonal_scale  # noqa: PLC0415

    blk = adapter.layers[layer]
    norm_mod = (
        blk.post_feedforward_layernorm_1 if branch == "shared" else blk.post_feedforward_layernorm_2
    )
    t = torch.as_tensor(raw_vec, dtype=adapter.dtype, device=adapter.device)
    return _rms_linear_diagonal_scale(t, norm_mod).cpu().numpy().astype(np.float64)


class LocalCounterfactualEngine:
    """§10 Method A/B/C 8-cell local counterfactual builder over union of selected experts."""

    def __init__(
        self,
        adapter: Any,
        *,
        firewall: EmbargoFirewall | None = None,
        top_k_neurons: int = 8,
        routed_pos_quota: int = 6,
        shared_pos_quota: int = 2,
        routed_neg_quota: int = 6,
        shared_neg_quota: int = 2,
    ) -> None:
        self.adapter = adapter
        self.expert_recorder = LocalExpertRecorder(adapter)
        self.firewall = firewall if firewall is not None else EmbargoFirewall()
        self.top_k_neurons = int(top_k_neurons)
        self.routed_pos_quota = int(routed_pos_quota)
        self.shared_pos_quota = int(shared_pos_quota)
        self.routed_neg_quota = int(routed_neg_quota)
        self.shared_neg_quota = int(shared_neg_quota)

    def _compute_cell_neuron_vectors(
        self,
        *,
        cell_bits: str,
        rec_r: ExpertSelectionRecord,
        rec_d: ExpertSelectionRecord,
        union_experts: tuple[int, ...],
        layer: int,
    ) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...]]:
        """Build exact per-neuron contribution matrix C [d_model, n_neurons] for one cell.

        Returns (effective_activations, effective_down_proj, path_labels, neuron_ids)
        whose product effective_down_proj @ effective_activations equals z_abc identically,
        accounting for M7's recomputed inner branch norms when separate_routed_shared_norms=True.
        """
        a, b, c = int(cell_bits[0]), int(cell_bits[1]), int(cell_bits[2])
        weights = rec_d.routing_weights if a else rec_r.routing_weights
        exp_evals = (rec_d.metadata if b else rec_r.metadata)["expert_evals"]
        shared_eval = (rec_d.metadata if c else rec_r.metadata)["shared_eval"]
        separate_norms = bool(rec_r.metadata.get("separate_routed_shared_norms", False))

        routed_diag: np.ndarray | None = None
        shared_diag: np.ndarray | None = None
        if separate_norms:
            # Recompute exact realized inner norm diagonal factors for this hybrid cell (a, b, c)
            first_out = next(iter(exp_evals.values()))["output"]
            routed_raw = np.zeros_like(first_out, dtype=np.float64)
            for eid, w_e in weights.items():
                if w_e != 0.0:
                    routed_raw = routed_raw + float(w_e) * np.asarray(
                        exp_evals[eid]["output"], dtype=np.float64
                    )
            routed_diag = _m7_inner_norm_diag_scale(
                self.adapter, routed_raw, layer=layer, branch="routed"
            )
            shared_diag = _m7_inner_norm_diag_scale(
                self.adapter, shared_eval["raw_output"], layer=layer, branch="shared"
            )

        eff_acts: list[np.ndarray] = []
        down_cols: list[np.ndarray] = []
        paths: list[str] = []
        nids: list[str] = []

        for eid in union_experts:
            w_e = float(weights.get(eid, 0.0))
            ev = exp_evals[eid]
            g_act = np.asarray(ev["gated_activations"], dtype=np.float64)
            w_down = np.asarray(ev["down_proj"], dtype=np.float64)
            eff_acts.append(w_e * g_act)
            down_cols.append(routed_diag[:, None] * w_down if routed_diag is not None else w_down)
            n_u = g_act.shape[0]
            paths.extend(["routed"] * n_u)
            nids.extend(f"L{layer}:expert_{eid}:{j}" for j in range(n_u))

        s_gate = 1.0 if separate_norms else float(shared_eval["shared_gate"])
        s_act = np.asarray(shared_eval["gated_activations"], dtype=np.float64)
        s_down = np.asarray(shared_eval["down_proj"], dtype=np.float64)
        eff_acts.append(s_gate * s_act)
        down_cols.append(shared_diag[:, None] * s_down if shared_diag is not None else s_down)
        n_s = s_act.shape[0]
        paths.extend(["shared"] * n_s)
        nids.extend(f"L{layer}:shared:{j}" for j in range(n_s))

        return (
            np.concatenate(eff_acts, axis=0),
            np.concatenate(down_cols, axis=1),
            tuple(paths),
            tuple(nids),
        )

    def build_local_bundle(
        self,
        recipient_tokens: list[int],
        donor_tokens: list[int],
        *,
        layer: int,
        lens_matrices: Mapping[str, np.ndarray],
        answer_contrast: np.ndarray,
        token_position: int = -1,
        lenses: tuple[str, ...] = LENS_ORDER,
        include_111_blind_features: bool = False,
        noop_atol: float = 1e-4,
        recon_atol: float = 1e-5,
    ) -> LocalCounterfactualBundle:
        """Build 8-cell local writes and Method A/B/C clean-local features (zero suffix eval).

        When include_111_blind_features=False (default), only discovery/clean cells (000..011)
        are exposed; setting include_111_blind_features=True populates isolated blind_111_*
        fields strictly for BLIND_PREDICTION_INPUT (still zero suffix execution!).
        """
        missing_lenses = [lf for lf in lenses if lf not in lens_matrices]
        if missing_lenses:
            raise KeyError(f"Missing lens matrices for {missing_lenses}")

        rec_r, rec_d = self.expert_recorder.record_pair_from_tokens(
            recipient_tokens, donor_tokens, layer=layer, token_position=token_position
        )
        routed_norm_fn, shared_norm_fn = self.expert_recorder.branch_norm_functions(layer=layer)

        factorial: MoEFactorialWrites = build_moe_factorial_writes(
            recipient_weights=rec_r.routing_weights,
            donor_weights=rec_d.routing_weights,
            recipient_expert_outputs=rec_r.expert_outputs,
            donor_expert_outputs=rec_d.expert_outputs,
            recipient_shared=rec_r.shared_output,
            donor_shared=rec_d.shared_output,
            routed_norm_fn=routed_norm_fn,
            shared_norm_fn=shared_norm_fn,
        )

        # Verify 000 identity no-op matches clean captured write_z
        clean_z = rec_r.metadata.get("clean_write_z")
        noop_err = (
            float(np.max(np.abs(factorial.writes["000"] - clean_z))) if clean_z is not None else 0.0
        )
        if noop_err > noop_atol:
            raise AssertionError(
                f"Cell 000 write failed clean no-op identity on {self.adapter.model_spec.model_id} "
                f"L{layer}: max_abs={noop_err:.3e} > {noop_atol:.3e}"
            )

        # Gemma 4 M7 outer-RMS coupling diagnostic across cells
        outer_rms_coupling: dict[str, Any] | None = None
        if hasattr(self.adapter, "outer_rms_coupling_diagnostics"):
            cells_for_outer = (
                dict(factorial.writes)
                if include_111_blind_features
                else {k: factorial.writes[k] for k in DISCOVERY_LOCAL_CELL_BITS}
            )
            outer_rms_coupling = self.adapter.outer_rms_coupling_diagnostics(
                cells_for_outer, layer=layer
            )

        # Project Method A finite differences delta_G, delta_E, delta_S, delta_GE through each lens
        u = np.asarray(answer_contrast, dtype=np.float64).ravel()
        lens_answer_vecs: dict[str, np.ndarray] = {}
        for lf in lenses:
            a_mat = np.asarray(lens_matrices[lf], dtype=np.float64)
            # Standard [d_out, d_in] convention: u^T A_L = u @ A_L
            if a_mat.ndim != 2 or a_mat.shape[0] != u.shape[0]:
                raise ValueError(
                    f"Lens {lf!r} matrix shape {a_mat.shape} incompatible with answer_contrast "
                    f"len {u.shape[0]} (expected [d_out, d_in])."
                )
            lens_answer_vecs[lf] = u @ a_mat

        all_cells_to_extract = (
            ALL_CELL_BITS if include_111_blind_features else DISCOVERY_LOCAL_CELL_BITS
        )
        disc_bits_tuples = [(int(c[0]), int(c[1]), int(c[2])) for c in DISCOVERY_LOCAL_CELL_BITS]
        n_disc = len(DISCOVERY_LOCAL_CELL_BITS)

        proj_disc: dict[str, dict[str, np.ndarray]] = {}
        proj_111: dict[str, dict[str, np.ndarray]] = {}
        for lf in lenses:
            u_a = lens_answer_vecs[lf]
            g_s = float(u_a @ factorial.delta_g)
            e_s = float(u_a @ factorial.delta_e)
            s_s = float(u_a @ factorial.delta_s)
            ge_s = float(u_a @ factorial.delta_ge)
            proj_disc[lf] = {
                "G": np.full(n_disc, g_s, dtype=np.float64),
                "E": np.full(n_disc, e_s, dtype=np.float64),
                "S": np.full(n_disc, s_s, dtype=np.float64),
                "GE": np.full(n_disc, ge_s, dtype=np.float64),
            }
            proj_111[lf] = {
                "G": np.array([g_s], dtype=np.float64),
                "E": np.array([e_s], dtype=np.float64),
                "S": np.array([s_s], dtype=np.float64),
                "GE": np.array([ge_s], dtype=np.float64),
            }

        x_a12, a12_cols = build_method_a_12_features(disc_bits_tuples, proj_disc, lenses=lenses)
        x_a39, a39_cols = build_method_a_39_features(disc_bits_tuples, proj_disc, lenses=lenses)

        # Compute exact per-neuron signed scores for 000 and delta scores for every requested cell
        union_experts = tuple(rec_r.metadata["union_experts"])
        eff0, w0, paths0, nids0 = self._compute_cell_neuron_vectors(
            cell_bits="000", rec_r=rec_r, rec_d=rec_d, union_experts=union_experts, layer=layer
        )
        base_scores_by_lens: dict[str, np.ndarray] = {
            lf: eff0 * (lens_answer_vecs[lf] @ w0) for lf in lenses
        }

        pooled_extracts: dict[str, dict[str, MethodBExtractResult]] = {lf: {} for lf in lenses}
        quota_extracts: dict[str, dict[str, MethodBExtractResult]] = {lf: {} for lf in lenses}
        max_proj_res_by_lens: dict[str, float] = {lf: 0.0 for lf in lenses}

        for code in all_cells_to_extract:
            if code == "000":
                eff_c, w_c, paths_c, nids_c = eff0, w0, paths0, nids0
            else:
                eff_c, w_c, paths_c, nids_c = self._compute_cell_neuron_vectors(
                    cell_bits=code,
                    rec_r=rec_r,
                    rec_d=rec_d,
                    union_experts=union_experts,
                    layer=layer,
                )
            for lf in lenses:
                u_a = lens_answer_vecs[lf]
                cell_scores = eff_c * (u_a @ w_c)
                delta_scores = cell_scores - base_scores_by_lens[lf]
                target_delta_proj = float(u_a @ (factorial.writes[code] - factorial.writes["000"]))
                proj_res = abs(float(np.sum(delta_scores)) - target_delta_proj)
                max_proj_res_by_lens[lf] = max(max_proj_res_by_lens[lf], proj_res)

                pooled_extracts[lf][code] = build_method_b_pooled_features(
                    delta_scores, paths_c, nids_c, k=self.top_k_neurons
                )
                quota_extracts[lf][code] = build_method_b_fixed_quota_features(
                    delta_scores,
                    paths_c,
                    nids_c,
                    routed_pos_quota=self.routed_pos_quota,
                    shared_pos_quota=self.shared_pos_quota,
                    routed_neg_quota=self.routed_neg_quota,
                    shared_neg_quota=self.shared_neg_quota,
                )

        def _assemble_b_matrix(
            extract_map: Mapping[str, Mapping[str, MethodBExtractResult]],
            cell_codes: Sequence[str],
        ) -> tuple[np.ndarray, tuple[str, ...]]:
            rows: list[np.ndarray] = []
            for code in cell_codes:
                row_parts = [extract_map[lf][code].feature_vector for lf in lenses]
                rows.append(np.concatenate(row_parts, axis=0))
            cols = tuple(
                f"B:{lf}:{bin_name}"
                for lf in lenses
                for bin_name in ("pos_top", "pos_rem", "neg_top", "neg_rem")
            )
            return np.vstack(rows), cols

        x_b_pooled, b_pooled_cols = _assemble_b_matrix(pooled_extracts, DISCOVERY_LOCAL_CELL_BITS)
        x_b_quota, b_quota_cols = _assemble_b_matrix(quota_extracts, DISCOVERY_LOCAL_CELL_BITS)

        # Log rank-K boundary crossings across discovery transitions (or all 8 if 111 blind enabled)
        boundary_crossings: dict[str, list[BoundaryCrossingEvent]] = {}
        for lf in lenses:
            disc_transitions = (
                ("000", "001"),
                ("100", "101"),
                ("010", "011"),
                ("001", "101"),
                ("001", "011"),
                ("100", "110"),
                ("010", "110"),
            )
            transitions = None if include_111_blind_features else disc_transitions
            boundary_crossings[lf] = log_boundary_crossings(
                pooled_extracts[lf], transitions=transitions
            )

        # Method C 24-col & de-duplicated 21-col reports on discovery cells
        c_pooled_rep = build_method_c_24_and_21(
            x_a12, x_b_pooled, lenses=lenses, recon_atol=recon_atol
        )
        c_quota_rep = build_method_c_24_and_21(
            x_a12, x_b_quota, lenses=lenses, recon_atol=recon_atol
        )

        # Fail-closed firewall check on ALL emitted local feature column names (Tier 1 local only!)
        all_emitted_cols = (
            list(a12_cols)
            + list(a39_cols)
            + list(b_pooled_cols)
            + list(c_pooled_rep.cols_24)
            + list(c_pooled_rep.cols_21)
        )
        self.firewall.check_columns(
            all_emitted_cols,
            access_tier=AccessTier.TIER1_CLEAN_LOCAL,
            purpose=InspectionPurpose.FEATURE_TABLE,
        )

        # Isolated local-only 111 features (never placed in discovery_writes / method_a_12)
        blind_write: np.ndarray | None = None
        blind_a12: np.ndarray | None = None
        blind_b_pooled: np.ndarray | None = None
        blind_b_quota: np.ndarray | None = None
        blind_c24: np.ndarray | None = None
        blind_c21: np.ndarray | None = None
        if include_111_blind_features:
            blind_write = factorial.writes["111"]
            blind_a12, _ = build_method_a_12_features([(1, 1, 1)], proj_111, lenses=lenses)
            blind_b_pooled, _ = _assemble_b_matrix(pooled_extracts, ("111",))
            blind_b_quota, _ = _assemble_b_matrix(quota_extracts, ("111",))
            c_111_rep = build_method_c_24_and_21(
                blind_a12, blind_b_pooled, lenses=lenses, recon_atol=recon_atol
            )
            blind_c24 = c_111_rep.x_24
            blind_c21 = c_111_rep.x_21

        disc_writes = {code: factorial.writes[code] for code in DISCOVERY_LOCAL_CELL_BITS}
        return LocalCounterfactualBundle(
            model_id=self.adapter.model_spec.model_id,
            layer=layer,
            lenses=lenses,
            union_experts=union_experts,
            discovery_cell_order=DISCOVERY_LOCAL_CELL_BITS,
            discovery_writes=disc_writes,
            noop_write_err=noop_err,
            delta_g=factorial.delta_g,
            delta_e=factorial.delta_e,
            delta_s=factorial.delta_s,
            delta_ge=factorial.delta_ge,
            additive_face_residual_gs=factorial.additive_face_residual_gs,
            additive_face_residual_es=factorial.additive_face_residual_es,
            third_difference_norm=factorial.third_difference_norm,
            outer_rms_coupling=outer_rms_coupling,
            method_a_12=x_a12,
            method_a_12_cols=a12_cols,
            method_a_39=x_a39,
            method_a_39_cols=a39_cols,
            method_b_pooled_12=x_b_pooled,
            method_b_pooled_cols=b_pooled_cols,
            method_b_fixed_quota_12=x_b_quota,
            method_b_fixed_quota_cols=b_quota_cols,
            method_b_pooled_extracts=pooled_extracts,
            method_b_fixed_quota_extracts=quota_extracts,
            boundary_crossings_by_lens=boundary_crossings,
            method_c_pooled_report=c_pooled_rep,
            method_c_fixed_quota_report=c_quota_rep,
            max_neuron_projection_residual_by_lens=max_proj_res_by_lens,
            blind_111_local_write=blind_write,
            blind_111_method_a_12=blind_a12,
            blind_111_method_b_pooled_12=blind_b_pooled,
            blind_111_method_b_fixed_quota_12=blind_b_quota,
            blind_111_method_c_24=blind_c24,
            blind_111_method_c_21=blind_c21,
        )


class GuardedSuffixEvaluator:
    """Evaluator-only suffix runner enforcing E3/111 EmbargoFirewall & Addendum A1 FP32 precision.

    Defaults to CLOSED embargo and Addendum A1 FP32 (highest) replay precision:
      - Any 111 cell, E3 full-write patch, recombined inside+outside write, or confirmation-split
        edit raises SealedTargetLeakageError until evaluator_firewall.unblind() succeeds.
      - Pure BF16 suffix replay raises CausalReplayPrecisionError unless allow_diagnostic_bf16=True
        is explicitly enabled (e.g. for W1A-0 diagnostics).
    """

    def __init__(
        self,
        adapter: Any,
        *,
        evaluator_firewall: EmbargoFirewall | None = None,
        causal_replay_precision: CausalReplayPrecisionConfig | None = None,
        allow_diagnostic_bf16: bool = False,
    ) -> None:
        self.adapter = adapter
        self.evaluator_firewall = (
            evaluator_firewall if evaluator_firewall is not None else EmbargoFirewall()
        )
        if causal_replay_precision is not None:
            self.causal_replay_precision = causal_replay_precision
        elif allow_diagnostic_bf16:
            self.causal_replay_precision = CausalReplayPrecisionConfig.diagnostic_bf16()
        else:
            self.causal_replay_precision = DEFAULT_CAUSAL_REPLAY_CONFIG

    @property
    def is_unblinded(self) -> bool:
        return self.evaluator_firewall.is_unblinded

    def evaluate_cell_suffix(
        self,
        recipient_tokens: list[int],
        *,
        layer: int,
        token_position: int,
        edited_write: np.ndarray,
        donor_id: str,
        recipient_id: str,
        cell_bits: str,
        split: str = "discovery",
        experiment_tag: str = "method_abc",
        replay_cache: dict[str, Any] | None = None,
        allow_diagnostic_bf16: bool | None = None,
    ) -> np.ndarray:
        """Evaluate edited suffix logits for a 3-bit MoE cell under embargo & FP32 precision."""
        spec = CanonicalInterventionSpec.from_moe_cell(
            model_revision=self.adapter.model_spec.pinned_revision,
            layer=layer,
            token_position=token_position,
            donor_id=donor_id,
            recipient_id=recipient_id,
            cell_bits=cell_bits,
            experiment_tag=experiment_tag,
            split=split,
        )
        return self.evaluate_spec_suffix(
            recipient_tokens,
            layer=layer,
            token_position=token_position,
            edited_write=edited_write,
            spec=spec,
            replay_cache=replay_cache,
            allow_diagnostic_bf16=allow_diagnostic_bf16,
        )

    def evaluate_spec_suffix(
        self,
        recipient_tokens: list[int],
        *,
        layer: int,
        token_position: int,
        edited_write: np.ndarray,
        spec: CanonicalInterventionSpec,
        replay_cache: dict[str, Any] | None = None,
        allow_diagnostic_bf16: bool | None = None,
    ) -> np.ndarray:
        """Evaluate suffix logits for any CanonicalInterventionSpec (fail-closed 111/E3 & BF16)."""
        if not self.evaluator_firewall.is_unblinded and self.evaluator_firewall.is_sealed_spec(
            spec
        ):
            raise SealedTargetLeakageError(
                f"Evaluator embargo CLOSED: refusing suffix evaluation for sealed target "
                f"{spec.canonical_id} (tag={spec.experiment_tag!r}, "
                f"condition={spec.condition_label!r}, split={spec.split!r})."
            )
        self.evaluator_firewall.check_specs([spec], purpose=InspectionPurpose.OUTCOME_INSPECTION)
        effective_diag_bf16 = (
            self.causal_replay_precision.allow_diagnostic_bf16
            if allow_diagnostic_bf16 is None
            else bool(allow_diagnostic_bf16)
        )
        kwargs: dict[str, Any] = {
            "layer": layer,
            "token_position": token_position,
            "edited_write": edited_write,
            "intervention_spec": spec,
            "firewall": self.evaluator_firewall,
        }
        if replay_cache is not None:
            kwargs["replay_cache"] = replay_cache
        if hasattr(self.adapter, "_enter_causal_replay_precision"):
            if allow_diagnostic_bf16 is False:
                self.adapter._resolve_replay_dtype(
                    layer,
                    uses_replay_cache=replay_cache is not None,
                    allow_diagnostic_bf16=False,
                    config_override=DEFAULT_CAUSAL_REPLAY_CONFIG,
                )
            kwargs["allow_diagnostic_bf16"] = effective_diag_bf16
            return self.adapter.replay_suffix(recipient_tokens, **kwargs)
        adapter_dtype = getattr(self.adapter, "dtype", "float32")
        with causal_replay_precision_context(
            adapter_dtype,
            config=self.causal_replay_precision,
            allow_diagnostic_bf16=effective_diag_bf16,
        ):
            return self.adapter.replay_suffix(recipient_tokens, **kwargs)
