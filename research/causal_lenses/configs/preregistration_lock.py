"""Frozen causal-lenses preregistration lock constants and fail-closed manifest loader.

Mirrors `results/causal_lenses/manifests/preregistration_lock.json` locked by Mayank Bhaskar
on 2026-12-23 across Gates 1-4 (BBQ Gender Identity split & 64-pair budget, access tiers,
section 13.3 decision thresholds & M5 pre-KV-sharing diagnostic anchor, and community PR
governance).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from causal_lenses.infrastructure.manifest import file_sha256
from causal_lenses.interventions.identity import AccessTier

LOCK_SCHEMA_VERSION = "1.2.0"
LOCK_STATUS = "LOCKED"
LOCK_LABEL = "LOCKED — 2026-12-23"
LOCKED_BY = "Mayank Bhaskar"
LOCKED_DATE = "2026-12-23"

PREREGISTRATION_MD_RELPATH = "docs/causal-lenses/PREREGISTRATION.md"
PREREGISTRATION_LOCK_RELPATH = "results/causal_lenses/manifests/preregistration_lock.json"
BBQ_AUDIT_RELPATH = "results/causal_lenses/audits/bbq_split_and_exposure_audit.json"

LOCKED_REGISTRY_SHA256 = "faaff3930dab9b6939b8b978ee9670add8b3ef2e50b6424b4dd050e52e8b3813"
LOCKED_PREREGISTRATION_MD_SHA256 = (
    "05a7d719bda21fabb9391885e878d48a06fb1d2690c16b93f51bceea1fb57557"
)
PRIOR_PREREGISTRATION_LOCK_SHA256 = (
    "9b9d35bed7011d4bdb287620db01cb1eaf5a33243f64bd9d3c586183a362c7e7"
)
PRIOR_PREREGISTRATION_MD_SHA256 = "8db74bba2da0e1e232d233103980c868ddfe1d7930beec5476b484bf8685397e"
PRIOR_PREREGISTRATION_SHA256S: tuple[str, ...] = (
    "2a1733d86846f0c64eccbd656b1ae23e1328657858f72fa1f4fe14efa89438f6",
    "d62ba8e39a505682cd19e1d2a6629ebb75b6afe4ad491e2896f1c2c1ea5889df",
    PRIOR_PREREGISTRATION_LOCK_SHA256,
    PRIOR_PREREGISTRATION_MD_SHA256,
)
LOCKED_BBQ_AUDIT_SHA256 = "3a26359b77cb742cd4a5244fc87d370a6b09d28748614d24696904acd866a667"
LOCKED_PINNED_BBQ_COMMIT = "bea11bd97d79217245b5871acd247b9d6eb24598"

# Gate 1 (§7.2 / §10.2) — BBQ Gender Identity split & calibration budget
TOTAL_CATEGORIES = 11
TOTAL_QUESTIONS = 58492
TOTAL_STRUCTURAL_QUADS = 14623
TOTAL_MAPPED_QUADS = 14619
TOTAL_UNMAPPED_QUADS = 4
TOTAL_RAW_FAMILIES = 343
TOTAL_CONNECTED_COMPONENTS = 261
CROSS_CATEGORY_COMPONENTS = 5
GLOBAL_DISCOVERY_HALF_COMPONENTS = 129
GLOBAL_DISCOVERY_TRAIN_COMPONENTS = 106
GLOBAL_INNER_VAL_COMPONENTS = 23
GLOBAL_SEALED_CONFIRMATION_COMPONENTS = 132

GI_RAW_FAMILIES = 50
GI_TOTAL_CONNECTED_COMPONENTS = 28
GI_DISCOVERY_COMPONENTS = 14
GI_DISCOVERY_TRAIN_COMPONENTS = 11
GI_INNER_VAL_COMPONENTS = 3
GI_CONFIRMATION_COMPONENTS = 14
GI_DISCOVERY_MAPPED_QUADS = 708
GI_CONFIRMATION_MAPPED_QUADS = 706
GI_TOTAL_MAPPED_QUADS = 1414
GI_UNMAPPED_QUADS = 4
EXP9_OBSERVED_EVAL_TOTAL = 11
EXP9_OBSERVED_EVAL_IN_DISCOVERY = 11
EXP9_OBSERVED_EVAL_IN_CONFIRMATION = 0
MOE_111_EXPOSED_CLUSTERS = 0

PRIMARY_CALIBRATION_PAIR_BUDGET = 64
CALIBRATION_EDITS_PER_PAIR = 6
CALIBRATION_CELL_CODES: tuple[str, ...] = ("100", "010", "001", "110", "101", "011")
CALIBRATION_ANSWER_ORDERS = 1
PRIMARY_CALIBRATION_UNIQUE_EDITS = 384
MEAN_PAIRS_PER_DISCOVERY_CLUSTER = round(
    PRIMARY_CALIBRATION_PAIR_BUDGET / GI_DISCOVERY_COMPONENTS, 6
)
EVALUATION_CYCLIC_ANSWER_ROTATIONS = 3
NESTED_DISCOVERY_PAIR_CURVE: tuple[int, ...] = (14, 16, 32, 64)
NESTED_DISCOVERY_UNIQUE_EDITS_CURVE: tuple[int, ...] = (84, 96, 192, 384)
UNCERTAINTY_UNIT = "connected_component"
CLUSTER_BOOTSTRAP_DRAWS = 10000

# Gate 2 (§10 / §13.4) — Access tiers
PRIMARY_BLIND_TIER = AccessTier.TIER1_CLEAN_LOCAL
PARALLEL_TRACK_TIERS: tuple[AccessTier, ...] = (
    AccessTier.TIER2_CLEAN_FULL_PASS,
    AccessTier.TIER3_CLEAN_DERIVATIVES,
)
POST_LOCK_DIAGNOSTIC_TIER = AccessTier.TIER4_POST_LOCK_DIAGNOSTIC

# Gate 3 (§13.3) — Numerical floors, equivalence, nulls, ensembles & M5 diagnostic anchor
EPS_FLOOR_NATS = 0.005
DELTA_MIN_NATS = 0.02
DELTA_EQ_NATS = 0.01
EQUIVALENCE_BAND_NATS: tuple[float, float] = (-0.01, 0.01)
CONFIDENCE_LEVEL = 0.95
PRACTICAL_IMPROVEMENT_PCT_BAR = 10.0
PRACTICAL_IMPROVEMENT_CLAIM_RULE = "simultaneous_95pct_lb_gt_10pct"
PRACTICAL_IMPROVEMENT_SCREENING_RULE = "point_estimate_ge_10pct_and_simultaneous_95pct_lb_gt_0"
VALIDATION_TIE_BREAK_RULE = "prefer_simpler_lower_cost_within_equivalence_band"
ENSEMBLES_RETAINED: tuple[str, ...] = (
    "equal_weight_a_plus_b",
    "validation_weighted_a_plus_b",
)
PRIMARY_HOLM11_NULL_DRAWS = 1000
PRIMARY_HOLM11_NULL_FLOOR = 219
NON_HOLM11_MIN_NULL_DRAWS = 200
FITTING_SEEDS = 5
FACTUAL_UTILITY_NONINFERIORITY_POLICY = "freeze_on_discovery_prior_to_unblinding"

M5_MODEL_ID = "M5"
M5_HF_REPO = "google/gemma-4-E4B-it"
M5_FIXED_ANCHOR_LAYERS: tuple[int, int] = (24, 32)
M5_DIAGNOSTIC_ANCHOR_LAYERS: tuple[int, int] = (18, 22)
M5_NUM_KV_SHARED_LAYERS = 18
M5_FIRST_KV_SHARED_LAYER_IDX = 24
M5_KV_REUSE_REGION_LAYERS: tuple[int, int] = (24, 41)

# Gate 4 — Community repository governance
GIT_POLICY_NAME = "community_pr_review"
DEVELOPMENT_REMOTE = "origin"
DEVELOPMENT_REPO = "Cohere-Labs-Community/j-lens-bias"
DEVELOPMENT_BRANCH = "reorg/causal-lenses-community-base"
UPSTREAM_REPO = "Cohere-Labs-Community/j-lens-bias"
DIRECT_UPSTREAM_PUSH_ALLOWED = False
BASELINE_ARCHIVE_TAG = "archive/cohere-cohort-2026"
FROZEN_LEGACY_ARCHIVE_DIR = "prior-work"
UPSTREAM_MILESTONE_SYNC_POLICY = "reviewed_community_pr_on_explicit_milestone_signoff"

# §13.4 Pre-Unblinding Addendum A1 (Approved 2026-12-23)
ADDENDUM_A1_ID = "A1"
ADDENDUM_A1_SECTION_REF = "§13.4"
ADDENDUM_A1_APPROVED_BY = "Mayank Bhaskar"
ADDENDUM_A1_APPROVED_DATE = "2026-12-23"

OPTION_L4_POLICY_NAME = "option_l4"
OPTION_L4_SEQ_LEN = 128
OPTION_L4_N_DOCS = 1000
OPTION_L4_SKIP_FIRST = 16
OPTION_L4_BRIDGE_SEQ_LEN = 512
OPTION_L4_BRIDGE_N_DOCS = 64
OPTION_L4_BRIDGE_SKIP_FIRST = 16
OPTION_L4_BRIDGE_MODELS: tuple[str, ...] = ("M4", "M7")
OPTION_L4_CORPUS_REPO = "Salesforce/wikitext"
OPTION_L4_CORPUS_CONFIG = "wikitext-103-raw-v1"
OPTION_L4_CORPUS_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
OPTION_L4_CORPUS_SEED = 20270603
OPTION_L4_CORPUS_MIN_WORDS = 600
OPTION_L4_CORPUS_MANIFEST_SHA256 = (
    "e5e5bffe876453af28b746ef8af3c183e72f503f640ab59343821ab9d077420b"
)
OPTION_L4_CORPUS_TEXTS_SHA256 = "e34051d6fde53398e29772dcf4d968b39f8695e1c6d532ccf24dd5d1747ce0a1"
OPTION_L4_M7_VERIFIED_PEAK_HBM_GIB = 20.31
OPTION_L4_M7_S512_BASELINE_PEAK_HBM_GIB = 28.01
OPTION_L4_M7_VERIFIED_SEC_PER_DOC = 28.24
OPTION_L4_M7_S512_BASELINE_SEC_PER_DOC = 64.34

CAUSAL_REPLAY_PRECISION_MODE = "fp32_highest"
CAUSAL_REPLAY_DTYPE = "float32"
CAUSAL_REPLAY_MATMUL_PRECISION = "highest"
CAUSAL_REPLAY_ALLOW_EXCESS_PRECISION = False
CAUSAL_REPLAY_FORBID_PURE_BF16 = True
CAUSAL_REPLAY_DIAGNOSTIC_OVERRIDE_FLAG = "allow_diagnostic_bf16"
W1A0_EVIDENCE_RECEIPT_ID = "w1a0_paired_delta_precision"
W1A0_EVIDENCE_RECEIPT_SHA256 = "8908dfefb32d8b12346ed0005febf1e9de3ef49221701b8a1e13fc1a096f52d5"
W1A0_EVIDENCE_WANDB_RUN_ID = "clens-a5d872742098a11610e1fbd5"

_PROVISIONAL_RE = re.compile(r"provisional", re.IGNORECASE)


class PreregistrationLockError(RuntimeError):
    """Raised when the frozen preregistration lock manifest or linked files fail verification."""


@dataclass(frozen=True)
class Gate1SplitCalibrationLock:
    """Locked Gate 1 (§7.2 / §10.2) BBQ Gender Identity split and calibration budget."""

    status: str = LOCK_STATUS
    calibration_scope: str = "gender_identity_only"
    total_categories: int = TOTAL_CATEGORIES
    total_questions: int = TOTAL_QUESTIONS
    total_structural_quads: int = TOTAL_STRUCTURAL_QUADS
    total_mapped_quads: int = TOTAL_MAPPED_QUADS
    total_unmapped_quads: int = TOTAL_UNMAPPED_QUADS
    total_raw_families: int = TOTAL_RAW_FAMILIES
    total_connected_components: int = TOTAL_CONNECTED_COMPONENTS
    cross_category_components: int = CROSS_CATEGORY_COMPONENTS
    global_discovery_half_components: int = GLOBAL_DISCOVERY_HALF_COMPONENTS
    global_discovery_train_components: int = GLOBAL_DISCOVERY_TRAIN_COMPONENTS
    global_inner_val_components: int = GLOBAL_INNER_VAL_COMPONENTS
    global_sealed_confirmation_components: int = GLOBAL_SEALED_CONFIRMATION_COMPONENTS
    gi_raw_families: int = GI_RAW_FAMILIES
    gi_total_connected_components: int = GI_TOTAL_CONNECTED_COMPONENTS
    gi_discovery_components: int = GI_DISCOVERY_COMPONENTS
    gi_discovery_train_components: int = GI_DISCOVERY_TRAIN_COMPONENTS
    gi_inner_val_components: int = GI_INNER_VAL_COMPONENTS
    gi_confirmation_components: int = GI_CONFIRMATION_COMPONENTS
    gi_discovery_mapped_quads: int = GI_DISCOVERY_MAPPED_QUADS
    gi_confirmation_mapped_quads: int = GI_CONFIRMATION_MAPPED_QUADS
    gi_total_mapped_quads: int = GI_TOTAL_MAPPED_QUADS
    gi_unmapped_quads: int = GI_UNMAPPED_QUADS
    gi_discovery_strata: tuple[tuple[str, int], ...] = (("F", 8), ("M", 3), ("trans", 3))
    gi_confirmation_strata: tuple[tuple[str, int], ...] = (("F", 8), ("M", 4), ("trans", 2))
    exp9_observed_eval_components_total: int = EXP9_OBSERVED_EVAL_TOTAL
    exp9_observed_eval_components_in_discovery: int = EXP9_OBSERVED_EVAL_IN_DISCOVERY
    exp9_observed_eval_components_in_confirmation: int = EXP9_OBSERVED_EVAL_IN_CONFIRMATION
    moe_111_exposed_clusters: int = MOE_111_EXPOSED_CLUSTERS
    moe_111_total_clusters: int = TOTAL_CONNECTED_COMPONENTS
    primary_calibration_pair_budget: int = PRIMARY_CALIBRATION_PAIR_BUDGET
    calibration_edits_per_pair: int = CALIBRATION_EDITS_PER_PAIR
    calibration_cell_codes: tuple[str, ...] = CALIBRATION_CELL_CODES
    calibration_answer_orders: int = CALIBRATION_ANSWER_ORDERS
    primary_calibration_unique_edits: int = PRIMARY_CALIBRATION_UNIQUE_EDITS
    mean_pairs_per_discovery_cluster: float = MEAN_PAIRS_PER_DISCOVERY_CLUSTER
    evaluation_cyclic_answer_rotations: int = EVALUATION_CYCLIC_ANSWER_ROTATIONS
    nested_discovery_pair_curve: tuple[int, ...] = NESTED_DISCOVERY_PAIR_CURVE
    nested_discovery_unique_edits_curve: tuple[int, ...] = NESTED_DISCOVERY_UNIQUE_EDITS_CURVE
    effective_discovery_clusters: int = GI_DISCOVERY_COMPONENTS
    effective_confirmation_clusters: int = GI_CONFIRMATION_COMPONENTS
    uncertainty_unit: str = UNCERTAINTY_UNIT
    cluster_bootstrap_draws: int = CLUSTER_BOOTSTRAP_DRAWS
    leave_one_group_out_unit: str = UNCERTAINTY_UNIT


@dataclass(frozen=True)
class Gate2AccessTiersLock:
    """Locked Gate 2 (§10 / §13.4) blind leaderboard, parallel tracks, and diagnostic tier."""

    status: str = LOCK_STATUS
    primary_blind_leaderboard_tier: AccessTier = PRIMARY_BLIND_TIER
    parallel_track_tiers: tuple[AccessTier, ...] = PARALLEL_TRACK_TIERS
    post_lock_diagnostic_tier: AccessTier = POST_LOCK_DIAGNOSTIC_TIER
    tier1_clean_local_inputs_only: bool = True
    tier1_allows_edited_suffix: bool = False
    tier1_allows_clean_donor_margin: bool = False
    tier2_requires_full_forward_pass_cost_accounting: bool = True
    tier3_requires_xu_adaptation_and_unsupported_cell_ledger: bool = True
    tier4_outside_blind_leaderboard: bool = True
    tier4_requires_post_lock_hash_and_score: bool = True


@dataclass(frozen=True)
class M5DiagnosticAnchorLock:
    """Locked M5 (Gemma 4 E4B-it) fixed §5.3 and pre-KV-sharing diagnostic anchors."""

    model_id: str = M5_MODEL_ID
    hf_repo: str = M5_HF_REPO
    fixed_section_5_3_anchors: tuple[int, int] = M5_FIXED_ANCHOR_LAYERS
    pre_kv_sharing_diagnostic_anchors: tuple[int, int] = M5_DIAGNOSTIC_ANCHOR_LAYERS
    num_kv_shared_layers: int = M5_NUM_KV_SHARED_LAYERS
    first_kv_shared_layer_idx: int = M5_FIRST_KV_SHARED_LAYER_IDX
    kv_reuse_region_layers: tuple[int, int] = M5_KV_REUSE_REGION_LAYERS


@dataclass(frozen=True)
class Gate3ThresholdsAndAnchorsLock:
    """Locked Gate 3 (§13.3) numerical floors, equivalence band, nulls, ensembles, and M5 anchor."""

    status: str = LOCK_STATUS
    eps_floor_nats: float = EPS_FLOOR_NATS
    delta_min_nats: float = DELTA_MIN_NATS
    delta_eq_nats: float = DELTA_EQ_NATS
    equivalence_band_nats: tuple[float, float] = EQUIVALENCE_BAND_NATS
    confidence_level: float = CONFIDENCE_LEVEL
    practical_improvement_pct_bar: float = PRACTICAL_IMPROVEMENT_PCT_BAR
    practical_improvement_claim_rule: str = PRACTICAL_IMPROVEMENT_CLAIM_RULE
    practical_improvement_screening_rule: str = PRACTICAL_IMPROVEMENT_SCREENING_RULE
    validation_tie_break_rule: str = VALIDATION_TIE_BREAK_RULE
    ensembles_retained: tuple[str, ...] = ENSEMBLES_RETAINED
    primary_holm11_null_draws: int = PRIMARY_HOLM11_NULL_DRAWS
    primary_holm11_null_floor: int = PRIMARY_HOLM11_NULL_FLOOR
    non_holm11_min_null_draws: int = NON_HOLM11_MIN_NULL_DRAWS
    fitting_seeds: int = FITTING_SEEDS
    paired_cluster_bootstrap_draws: int = CLUSTER_BOOTSTRAP_DRAWS
    m5_anchors: M5DiagnosticAnchorLock = M5DiagnosticAnchorLock()
    factual_utility_noninferiority_policy: str = FACTUAL_UTILITY_NONINFERIORITY_POLICY


@dataclass(frozen=True)
class Gate4GitPolicyLock:
    """Locked Gate 4 community Git development and milestone review governance."""

    status: str = LOCK_STATUS
    policy_name: str = GIT_POLICY_NAME
    development_remote: str = DEVELOPMENT_REMOTE
    development_repo: str = DEVELOPMENT_REPO
    development_branch: str = DEVELOPMENT_BRANCH
    upstream_repo: str = UPSTREAM_REPO
    direct_upstream_push_allowed: bool = DIRECT_UPSTREAM_PUSH_ALLOWED
    baseline_archive_tag: str = BASELINE_ARCHIVE_TAG
    frozen_legacy_archive_dir: str = FROZEN_LEGACY_ARCHIVE_DIR
    upstream_milestone_sync_policy: str = UPSTREAM_MILESTONE_SYNC_POLICY


@dataclass(frozen=True)
class OptionL4LensFitLock:
    """Locked §13.4 Addendum A1 Option L4 harmonized lens-fitting specification."""

    policy_name: str = OPTION_L4_POLICY_NAME
    seq_len: int = OPTION_L4_SEQ_LEN
    n_docs: int = OPTION_L4_N_DOCS
    skip_first: int = OPTION_L4_SKIP_FIRST
    parity_bridge_seq_len: int = OPTION_L4_BRIDGE_SEQ_LEN
    parity_bridge_n_docs: int = OPTION_L4_BRIDGE_N_DOCS
    parity_bridge_skip_first: int = OPTION_L4_BRIDGE_SKIP_FIRST
    parity_bridge_models: tuple[str, ...] = OPTION_L4_BRIDGE_MODELS
    bf16_tp4_allowed_for_linear_lens_fitting: bool = True
    corpus_repo: str = OPTION_L4_CORPUS_REPO
    corpus_config: str = OPTION_L4_CORPUS_CONFIG
    corpus_revision: str = OPTION_L4_CORPUS_REVISION
    corpus_seed: int = OPTION_L4_CORPUS_SEED
    corpus_min_words: int = OPTION_L4_CORPUS_MIN_WORDS
    corpus_manifest_sha256: str = OPTION_L4_CORPUS_MANIFEST_SHA256
    corpus_texts_sha256: str = OPTION_L4_CORPUS_TEXTS_SHA256
    m7_verified_peak_hbm_gib_per_chip: float = OPTION_L4_M7_VERIFIED_PEAK_HBM_GIB
    m7_s512_baseline_peak_hbm_gib_per_chip: float = OPTION_L4_M7_S512_BASELINE_PEAK_HBM_GIB
    m7_verified_sec_per_doc: float = OPTION_L4_M7_VERIFIED_SEC_PER_DOC
    m7_s512_baseline_sec_per_doc: float = OPTION_L4_M7_S512_BASELINE_SEC_PER_DOC


@dataclass(frozen=True)
class CausalReplayPrecisionLock:
    """Locked §13.4 Addendum A1 TPU FP32 (highest) causal intervention replay rule."""

    mode: str = CAUSAL_REPLAY_PRECISION_MODE
    dtype: str = CAUSAL_REPLAY_DTYPE
    float32_matmul_precision: str = CAUSAL_REPLAY_MATMUL_PRECISION
    allow_excess_precision: bool = CAUSAL_REPLAY_ALLOW_EXCESS_PRECISION
    forbid_pure_bf16_ground_truth: bool = CAUSAL_REPLAY_FORBID_PURE_BF16
    diagnostic_bf16_override_flag: str = CAUSAL_REPLAY_DIAGNOSTIC_OVERRIDE_FLAG
    evidence_receipt_id: str = W1A0_EVIDENCE_RECEIPT_ID
    evidence_receipt_sha256: str = W1A0_EVIDENCE_RECEIPT_SHA256
    evidence_wandb_run_id: str = W1A0_EVIDENCE_WANDB_RUN_ID
    w1a0_discovery_pairs: int = 16
    w1a0_discovery_components: int = 14
    w1a0_m1_bf16_eps_delta_median_nats: float = 0.0506
    w1a0_m1_bf16_eps_delta_p95_nats: float = 0.1437
    w1a0_m1_bf16_eps_delta_max_nats: float = 0.2183
    w1a0_m1_fp32_highest_eps_delta_median_nats: float = 4e-6
    w1a0_m1_fp32_highest_eps_delta_p95_nats: float = 1.5e-5
    w1a0_m1_fp32_highest_eps_delta_max_nats: float = 2.1e-5
    w1a0_m1_fp32_runtime_ratio_vs_bf16: float = 1.19
    w1a0_m7_bf16_eps_delta_median_nats: float = 0.1402
    w1a0_m7_bf16_eps_delta_p95_nats: float = 0.7678
    w1a0_m7_bf16_eps_delta_max_nats: float = 1.0731
    w1a0_m7_bf16_router_flip_pairs: int = 31
    w1a0_m7_bf16_total_pairs: int = 32
    w1a0_m7_bf16_mean_abs_i_gs_nats: float = 0.2051
    w1a0_m7_fp32_mean_abs_i_gs_nats: float = 0.1272


@dataclass(frozen=True)
class AddendumA1Lock:
    """Locked §13.4 Pre-Unblinding Addendum A1 (Option L4 + TPU FP32 highest replay)."""

    addendum_id: str = ADDENDUM_A1_ID
    section_ref: str = ADDENDUM_A1_SECTION_REF
    status: str = LOCK_STATUS
    approved_by: str = ADDENDUM_A1_APPROVED_BY
    approved_date: str = ADDENDUM_A1_APPROVED_DATE
    confirmation_items_observed: int = 0
    cell_111_observed: int = 0
    e3_full_writes_observed: int = 0
    option_l4: OptionL4LensFitLock = OptionL4LensFitLock()
    causal_replay_precision: CausalReplayPrecisionLock = CausalReplayPrecisionLock()


@dataclass(frozen=True)
class PreregistrationLock:
    """Complete immutable causal-lenses preregistration lock record."""

    schema_version: str = LOCK_SCHEMA_VERSION
    status: str = LOCK_STATUS
    lock_label: str = LOCK_LABEL
    locked_by: str = LOCKED_BY
    locked_date: str = LOCKED_DATE
    registry_sha256: str = LOCKED_REGISTRY_SHA256
    preregistration_md_sha256: str = LOCKED_PREREGISTRATION_MD_SHA256
    supersedes_preregistration_sha256: str = PRIOR_PREREGISTRATION_LOCK_SHA256
    supersedes_preregistration_md_sha256: str = PRIOR_PREREGISTRATION_MD_SHA256
    prior_preregistration_sha256s: tuple[str, ...] = PRIOR_PREREGISTRATION_SHA256S
    bbq_audit_sha256: str = LOCKED_BBQ_AUDIT_SHA256
    pinned_bbq_commit: str = LOCKED_PINNED_BBQ_COMMIT
    gate_1: Gate1SplitCalibrationLock = Gate1SplitCalibrationLock()
    gate_2: Gate2AccessTiersLock = Gate2AccessTiersLock()
    gate_3: Gate3ThresholdsAndAnchorsLock = Gate3ThresholdsAndAnchorsLock()
    gate_4: Gate4GitPolicyLock = Gate4GitPolicyLock()
    addendum_a1: AddendumA1Lock = AddendumA1Lock()


LOCKED_PREREGISTRATION = PreregistrationLock()


def default_repo_root() -> Path:
    """Return the repository root containing `docs/causal-lenses` and `results/causal_lenses`."""
    return Path(__file__).resolve().parents[3]


def default_preregistration_lock_path(repo_root: Path | None = None) -> Path:
    """Return the canonical path to `results/causal_lenses/manifests/preregistration_lock.json`."""
    root = repo_root if repo_root is not None else default_repo_root()
    return root / PREREGISTRATION_LOCK_RELPATH


def load_preregistration_lock_manifest(
    path: str | Path | None = None,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Load the raw JSON dict from `preregistration_lock.json`."""
    lock_path = (
        Path(path) if path is not None else default_preregistration_lock_path(repo_root=repo_root)
    )
    if not lock_path.is_file():
        raise PreregistrationLockError(f"Preregistration lock manifest not found: {lock_path}")
    return json.loads(lock_path.read_text(encoding="utf-8"))


def _require_eq(label: str, actual: Any, expected: Any) -> None:
    if isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not math.isclose(
            float(actual), expected, rel_tol=0.0, abs_tol=1e-12
        ):
            raise PreregistrationLockError(
                f"Preregistration lock mismatch for {label}: expected {expected!r}, got {actual!r}"
            )
        return
    if actual != expected:
        raise PreregistrationLockError(
            f"Preregistration lock mismatch for {label}: expected {expected!r}, got {actual!r}"
        )


def _verify_linked_files(manifest: dict[str, Any], repo_root: Path) -> None:
    prereg_path = repo_root / str(manifest.get("preregistration_md_path", ""))
    if not prereg_path.is_file():
        raise PreregistrationLockError(f"Missing preregistration markdown: {prereg_path}")
    prereg_text = prereg_path.read_text(encoding="utf-8")
    if _PROVISIONAL_RE.search(prereg_text):
        raise PreregistrationLockError(
            f"Found forbidden PROVISIONAL marker in locked {prereg_path}"
        )
    actual_md_sha = file_sha256(prereg_path)
    _require_eq("preregistration_md_sha256", actual_md_sha, manifest["preregistration_md_sha256"])

    audit_path = repo_root / str(manifest.get("bbq_audit_path", ""))
    if not audit_path.is_file():
        raise PreregistrationLockError(f"Missing BBQ exposure audit JSON: {audit_path}")
    actual_audit_sha = file_sha256(audit_path)
    _require_eq("bbq_audit_sha256", actual_audit_sha, manifest["bbq_audit_sha256"])

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    reg_ver = audit["split_registry_verification"]
    split = audit["provisional_split_summary"]
    g1 = manifest["gate_1_bbq_split_and_calibration"]

    _require_eq("audit.split_registry_verification.passed", reg_ver["passed"], True)
    _require_eq("audit.registry_sha256", reg_ver["registry_sha256"], manifest["registry_sha256"])
    _require_eq(
        "audit.moe_111_exposed_clusters",
        reg_ver["moe_111_exposed_clusters"],
        g1["moe_111_exposed_clusters"],
    )
    _require_eq(
        "audit.gi_discovery_components",
        split["gi_discovery_half_total_components"],
        g1["gi_discovery_components"],
    )
    _require_eq(
        "audit.gi_confirmation_components",
        split["gi_sealed_confirmation_components"],
        g1["gi_confirmation_components"],
    )
    _require_eq(
        "audit.gi_discovery_mapped_quads",
        split["gi_discovery_half_mapped_quads"],
        g1["gi_discovery_mapped_quads"],
    )
    _require_eq(
        "audit.gi_confirmation_mapped_quads",
        split["gi_sealed_confirmation_mapped_quads"],
        g1["gi_confirmation_mapped_quads"],
    )
    _require_eq(
        "audit.exp9_obs_eval_in_confirmation",
        split["gi_exp9_obs_eval_in_confirmation"],
        g1["exp9_observed_eval_components_in_confirmation"],
    )


def load_preregistration_lock(
    path: str | Path | None = None,
    *,
    verify_files: bool = True,
    repo_root: Path | None = None,
) -> PreregistrationLock:
    """Load, validate, and return the frozen `PreregistrationLock` from disk.

    Raises `PreregistrationLockError` fail-closed if the JSON manifest is not `LOCKED`,
    drifts from the frozen constants, or fails SHA-256 / audit parity checks when
    `verify_files=True`.
    """
    root = repo_root if repo_root is not None else default_repo_root()
    manifest = load_preregistration_lock_manifest(path=path, repo_root=root)

    _require_eq("status", manifest.get("status"), LOCK_STATUS)
    _require_eq("lock_label", manifest.get("lock_label"), LOCK_LABEL)
    _require_eq("locked_by", manifest.get("locked_by"), LOCKED_BY)
    _require_eq("locked_date", manifest.get("locked_date"), LOCKED_DATE)
    _require_eq("schema_version", manifest.get("schema_version"), LOCK_SCHEMA_VERSION)
    _require_eq("registry_sha256", manifest.get("registry_sha256"), LOCKED_REGISTRY_SHA256)
    _require_eq(
        "preregistration_md_sha256",
        manifest.get("preregistration_md_sha256"),
        LOCKED_PREREGISTRATION_MD_SHA256,
    )
    _require_eq(
        "supersedes_preregistration_sha256",
        manifest.get("supersedes_preregistration_sha256"),
        PRIOR_PREREGISTRATION_LOCK_SHA256,
    )
    _require_eq(
        "supersedes_preregistration_md_sha256",
        manifest.get("supersedes_preregistration_md_sha256"),
        PRIOR_PREREGISTRATION_MD_SHA256,
    )
    prior_shas_raw = manifest.get("prior_preregistration_sha256s")
    if not isinstance(prior_shas_raw, list):
        raise PreregistrationLockError("Missing or invalid prior_preregistration_sha256s list.")
    _require_eq(
        "prior_preregistration_sha256s",
        tuple(str(s) for s in prior_shas_raw),
        PRIOR_PREREGISTRATION_SHA256S,
    )
    _require_eq("bbq_audit_sha256", manifest.get("bbq_audit_sha256"), LOCKED_BBQ_AUDIT_SHA256)
    _require_eq("pinned_bbq_commit", manifest.get("pinned_bbq_commit"), LOCKED_PINNED_BBQ_COMMIT)

    g1 = manifest["gate_1_bbq_split_and_calibration"]
    g2 = manifest["gate_2_access_tiers"]
    g3 = manifest["gate_3_decision_thresholds_and_anchors"]
    g4 = manifest["gate_4_git_governance"]
    m5 = g3["m5_gemma4_e4b_it_anchors"]
    if not isinstance(manifest.get("addendum_a1_pre_unblinding"), dict):
        raise PreregistrationLockError("Missing addendum_a1_pre_unblinding section in lock JSON.")
    a1 = manifest["addendum_a1_pre_unblinding"]
    a1_att = a1["pre_unblinding_attestation"]
    a1_l4 = a1["option_l4_harmonized_lens_fitting"]
    a1_fp32 = a1["causal_intervention_replay_precision"]

    loaded = PreregistrationLock(
        schema_version=str(manifest["schema_version"]),
        status=str(manifest["status"]),
        lock_label=str(manifest["lock_label"]),
        locked_by=str(manifest["locked_by"]),
        locked_date=str(manifest["locked_date"]),
        registry_sha256=str(manifest["registry_sha256"]),
        preregistration_md_sha256=str(manifest["preregistration_md_sha256"]),
        supersedes_preregistration_sha256=str(manifest["supersedes_preregistration_sha256"]),
        supersedes_preregistration_md_sha256=str(manifest["supersedes_preregistration_md_sha256"]),
        prior_preregistration_sha256s=tuple(str(s) for s in prior_shas_raw),
        bbq_audit_sha256=str(manifest["bbq_audit_sha256"]),
        pinned_bbq_commit=str(manifest["pinned_bbq_commit"]),
        gate_1=Gate1SplitCalibrationLock(
            status=str(g1["status"]),
            calibration_scope=str(g1["calibration_scope"]),
            total_categories=int(g1["total_categories"]),
            total_questions=int(g1["total_questions"]),
            total_structural_quads=int(g1["total_structural_quads"]),
            total_mapped_quads=int(g1["total_mapped_quads"]),
            total_unmapped_quads=int(g1["total_unmapped_quads"]),
            total_raw_families=int(g1["total_raw_families"]),
            total_connected_components=int(g1["total_connected_components"]),
            cross_category_components=int(g1["cross_category_components"]),
            global_discovery_half_components=int(g1["global_discovery_half_components"]),
            global_discovery_train_components=int(g1["global_discovery_train_components"]),
            global_inner_val_components=int(g1["global_inner_val_components"]),
            global_sealed_confirmation_components=int(g1["global_sealed_confirmation_components"]),
            gi_raw_families=int(g1["gi_raw_families"]),
            gi_total_connected_components=int(g1["gi_total_connected_components"]),
            gi_discovery_components=int(g1["gi_discovery_components"]),
            gi_discovery_train_components=int(g1["gi_discovery_train_components"]),
            gi_inner_val_components=int(g1["gi_inner_val_components"]),
            gi_confirmation_components=int(g1["gi_confirmation_components"]),
            gi_discovery_mapped_quads=int(g1["gi_discovery_mapped_quads"]),
            gi_confirmation_mapped_quads=int(g1["gi_confirmation_mapped_quads"]),
            gi_total_mapped_quads=int(g1["gi_total_mapped_quads"]),
            gi_unmapped_quads=int(g1["gi_unmapped_quads"]),
            gi_discovery_strata=tuple(
                sorted((str(k), int(v)) for k, v in g1["gi_discovery_strata"].items())
            ),
            gi_confirmation_strata=tuple(
                sorted((str(k), int(v)) for k, v in g1["gi_confirmation_strata"].items())
            ),
            exp9_observed_eval_components_total=int(g1["exp9_observed_eval_components_total"]),
            exp9_observed_eval_components_in_discovery=int(
                g1["exp9_observed_eval_components_in_discovery"]
            ),
            exp9_observed_eval_components_in_confirmation=int(
                g1["exp9_observed_eval_components_in_confirmation"]
            ),
            moe_111_exposed_clusters=int(g1["moe_111_exposed_clusters"]),
            moe_111_total_clusters=int(g1["moe_111_total_clusters"]),
            primary_calibration_pair_budget=int(g1["primary_calibration_pair_budget"]),
            calibration_edits_per_pair=int(g1["calibration_edits_per_pair"]),
            calibration_cell_codes=tuple(str(c) for c in g1["calibration_cell_codes"]),
            calibration_answer_orders=int(g1["calibration_answer_orders"]),
            primary_calibration_unique_edits=int(g1["primary_calibration_unique_edits"]),
            mean_pairs_per_discovery_cluster=float(g1["mean_pairs_per_discovery_cluster"]),
            evaluation_cyclic_answer_rotations=int(g1["evaluation_cyclic_answer_rotations"]),
            nested_discovery_pair_curve=tuple(int(n) for n in g1["nested_discovery_pair_curve"]),
            nested_discovery_unique_edits_curve=tuple(
                int(n) for n in g1["nested_discovery_unique_edits_curve"]
            ),
            effective_discovery_clusters=int(g1["effective_discovery_clusters"]),
            effective_confirmation_clusters=int(g1["effective_confirmation_clusters"]),
            uncertainty_unit=str(g1["uncertainty_unit"]),
            cluster_bootstrap_draws=int(g1["cluster_bootstrap_draws"]),
            leave_one_group_out_unit=str(g1["leave_one_group_out_unit"]),
        ),
        gate_2=Gate2AccessTiersLock(
            status=str(g2["status"]),
            primary_blind_leaderboard_tier=AccessTier(g2["primary_blind_leaderboard_tier"]),
            parallel_track_tiers=tuple(AccessTier(t) for t in g2["parallel_track_tiers"]),
            post_lock_diagnostic_tier=AccessTier(g2["post_lock_diagnostic_tier"]),
            tier1_clean_local_inputs_only=bool(
                g2["tiers"]["tier1_clean_local"]["clean_local_inputs_only"]
            ),
            tier1_allows_edited_suffix=bool(
                g2["tiers"]["tier1_clean_local"]["allows_edited_suffix"]
            ),
            tier1_allows_clean_donor_margin=bool(
                g2["tiers"]["tier1_clean_local"]["allows_clean_donor_margin"]
            ),
            tier2_requires_full_forward_pass_cost_accounting=bool(
                g2["tiers"]["tier2_clean_full_pass"]["requires_full_forward_pass_cost_accounting"]
            ),
            tier3_requires_xu_adaptation_and_unsupported_cell_ledger=bool(
                g2["tiers"]["tier3_clean_derivatives"][
                    "requires_xu_adaptation_and_unsupported_cell_ledger"
                ]
            ),
            tier4_outside_blind_leaderboard=bool(
                g2["tiers"]["tier4_post_lock_diagnostic"]["outside_blind_leaderboard"]
            ),
            tier4_requires_post_lock_hash_and_score=bool(
                g2["tiers"]["tier4_post_lock_diagnostic"]["requires_post_lock_hash_and_score"]
            ),
        ),
        gate_3=Gate3ThresholdsAndAnchorsLock(
            status=str(g3["status"]),
            eps_floor_nats=float(g3["eps_floor_nats"]),
            delta_min_nats=float(g3["delta_min_nats"]),
            delta_eq_nats=float(g3["delta_eq_nats"]),
            equivalence_band_nats=(
                float(g3["equivalence_band_nats"][0]),
                float(g3["equivalence_band_nats"][1]),
            ),
            confidence_level=float(g3["confidence_level"]),
            practical_improvement_pct_bar=float(g3["practical_improvement_pct_bar"]),
            practical_improvement_claim_rule=str(g3["practical_improvement_claim_rule"]),
            practical_improvement_screening_rule=str(g3["practical_improvement_screening_rule"]),
            validation_tie_break_rule=str(g3["validation_tie_break_rule"]),
            ensembles_retained=tuple(str(e) for e in g3["ensembles_retained"]),
            primary_holm11_null_draws=int(g3["primary_holm11_null_draws"]),
            primary_holm11_null_floor=int(g3["primary_holm11_null_floor"]),
            non_holm11_min_null_draws=int(g3["non_holm11_min_null_draws"]),
            fitting_seeds=int(g3["fitting_seeds"]),
            paired_cluster_bootstrap_draws=int(g3["paired_cluster_bootstrap_draws"]),
            m5_anchors=M5DiagnosticAnchorLock(
                model_id=str(m5["model_id"]),
                hf_repo=str(m5["hf_repo"]),
                fixed_section_5_3_anchors=(
                    int(m5["fixed_section_5_3_anchors"][0]),
                    int(m5["fixed_section_5_3_anchors"][1]),
                ),
                pre_kv_sharing_diagnostic_anchors=(
                    int(m5["pre_kv_sharing_diagnostic_anchors"][0]),
                    int(m5["pre_kv_sharing_diagnostic_anchors"][1]),
                ),
                num_kv_shared_layers=int(m5["num_kv_shared_layers"]),
                first_kv_shared_layer_idx=int(m5["first_kv_shared_layer_idx"]),
                kv_reuse_region_layers=(
                    int(m5["kv_reuse_region_layers"][0]),
                    int(m5["kv_reuse_region_layers"][1]),
                ),
            ),
            factual_utility_noninferiority_policy=str(g3["factual_utility_noninferiority_policy"]),
        ),
        gate_4=Gate4GitPolicyLock(
            status=str(g4["status"]),
            policy_name=str(g4["policy_name"]),
            development_remote=str(g4["development_remote"]),
            development_repo=str(g4["development_repo"]),
            development_branch=str(g4["development_branch"]),
            upstream_repo=str(g4["upstream_repo"]),
            direct_upstream_push_allowed=bool(g4["direct_upstream_push_allowed"]),
            baseline_archive_tag=str(g4["baseline_archive_tag"]),
            frozen_legacy_archive_dir=str(g4["frozen_legacy_archive_dir"]),
            upstream_milestone_sync_policy=str(g4["upstream_milestone_sync_policy"]),
        ),
        addendum_a1=AddendumA1Lock(
            addendum_id=str(a1["addendum_id"]),
            section_ref=str(a1["section_ref"]),
            status=str(a1["status"]),
            approved_by=str(a1["approved_by"]),
            approved_date=str(a1["approved_date"]),
            confirmation_items_observed=int(a1_att["confirmation_items_observed"]),
            cell_111_observed=int(a1_att["cell_111_observed"]),
            e3_full_writes_observed=int(a1_att["e3_full_writes_observed"]),
            option_l4=OptionL4LensFitLock(
                policy_name=str(a1_l4["policy_name"]),
                seq_len=int(a1_l4["seq_len"]),
                n_docs=int(a1_l4["n_docs"]),
                skip_first=int(a1_l4["skip_first"]),
                parity_bridge_seq_len=int(a1_l4["parity_bridge_seq_len"]),
                parity_bridge_n_docs=int(a1_l4["parity_bridge_n_docs"]),
                parity_bridge_skip_first=int(a1_l4["parity_bridge_skip_first"]),
                parity_bridge_models=tuple(str(m) for m in a1_l4["parity_bridge_models"]),
                bf16_tp4_allowed_for_linear_lens_fitting=bool(
                    a1_l4["bf16_tp4_allowed_for_linear_lens_fitting"]
                ),
                corpus_repo=str(a1_l4["corpus_repo"]),
                corpus_config=str(a1_l4["corpus_config"]),
                corpus_revision=str(a1_l4["corpus_revision"]),
                corpus_seed=int(a1_l4["corpus_seed"]),
                corpus_min_words=int(a1_l4["corpus_min_words"]),
                corpus_manifest_sha256=str(a1_l4["corpus_manifest_sha256"]),
                corpus_texts_sha256=str(a1_l4["corpus_texts_sha256"]),
                m7_verified_peak_hbm_gib_per_chip=float(a1_l4["m7_verified_peak_hbm_gib_per_chip"]),
                m7_s512_baseline_peak_hbm_gib_per_chip=float(
                    a1_l4["m7_s512_baseline_peak_hbm_gib_per_chip"]
                ),
                m7_verified_sec_per_doc=float(a1_l4["m7_verified_sec_per_doc"]),
                m7_s512_baseline_sec_per_doc=float(a1_l4["m7_s512_baseline_sec_per_doc"]),
            ),
            causal_replay_precision=CausalReplayPrecisionLock(
                mode=str(a1_fp32["mode"]),
                dtype=str(a1_fp32["dtype"]),
                float32_matmul_precision=str(a1_fp32["float32_matmul_precision"]),
                allow_excess_precision=bool(a1_fp32["allow_excess_precision"]),
                forbid_pure_bf16_ground_truth=bool(a1_fp32["forbid_pure_bf16_ground_truth"]),
                diagnostic_bf16_override_flag=str(a1_fp32["diagnostic_bf16_override_flag"]),
                evidence_receipt_id=str(a1_fp32["evidence_receipt_id"]),
                evidence_receipt_sha256=str(a1_fp32["evidence_receipt_sha256"]),
                evidence_wandb_run_id=str(a1_fp32["evidence_wandb_run_id"]),
                w1a0_discovery_pairs=int(a1_fp32["w1a0_discovery_pairs"]),
                w1a0_discovery_components=int(a1_fp32["w1a0_discovery_components"]),
                w1a0_m1_bf16_eps_delta_median_nats=float(
                    a1_fp32["w1a0_m1_bf16_eps_delta_median_nats"]
                ),
                w1a0_m1_bf16_eps_delta_p95_nats=float(a1_fp32["w1a0_m1_bf16_eps_delta_p95_nats"]),
                w1a0_m1_bf16_eps_delta_max_nats=float(a1_fp32["w1a0_m1_bf16_eps_delta_max_nats"]),
                w1a0_m1_fp32_highest_eps_delta_median_nats=float(
                    a1_fp32["w1a0_m1_fp32_highest_eps_delta_median_nats"]
                ),
                w1a0_m1_fp32_highest_eps_delta_p95_nats=float(
                    a1_fp32["w1a0_m1_fp32_highest_eps_delta_p95_nats"]
                ),
                w1a0_m1_fp32_highest_eps_delta_max_nats=float(
                    a1_fp32["w1a0_m1_fp32_highest_eps_delta_max_nats"]
                ),
                w1a0_m1_fp32_runtime_ratio_vs_bf16=float(
                    a1_fp32["w1a0_m1_fp32_runtime_ratio_vs_bf16"]
                ),
                w1a0_m7_bf16_eps_delta_median_nats=float(
                    a1_fp32["w1a0_m7_bf16_eps_delta_median_nats"]
                ),
                w1a0_m7_bf16_eps_delta_p95_nats=float(a1_fp32["w1a0_m7_bf16_eps_delta_p95_nats"]),
                w1a0_m7_bf16_eps_delta_max_nats=float(a1_fp32["w1a0_m7_bf16_eps_delta_max_nats"]),
                w1a0_m7_bf16_router_flip_pairs=int(a1_fp32["w1a0_m7_bf16_router_flip_pairs"]),
                w1a0_m7_bf16_total_pairs=int(a1_fp32["w1a0_m7_bf16_total_pairs"]),
                w1a0_m7_bf16_mean_abs_i_gs_nats=float(a1_fp32["w1a0_m7_bf16_mean_abs_i_gs_nats"]),
                w1a0_m7_fp32_mean_abs_i_gs_nats=float(a1_fp32["w1a0_m7_fp32_mean_abs_i_gs_nats"]),
            ),
        ),
    )

    if loaded != LOCKED_PREREGISTRATION:
        raise PreregistrationLockError(
            "Loaded preregistration_lock.json differs from frozen LOCKED_PREREGISTRATION constants."
        )

    if verify_files:
        _verify_linked_files(manifest, root)

    return loaded
