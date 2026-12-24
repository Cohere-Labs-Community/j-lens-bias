"""Local workstation W&B mirror observer, backfiller, and verifier for causal_lenses.

Reads SHA-256-verified receipts from an audited local mirror and logs aggregate
scalars and sanitized metadata into ``j-lens-causal-lenses`` (configurable via
``WANDB_ENTITY`` / ``WANDB_PROJECT``) from the isolated
Workstation ``tracking/.venv`` environment.

Security, isolation, and embargo invariants (fail-closed):
- Parses root Workstation ``.env`` exclusively via ``tracking/runtime.py`` (zero shell eval,
  strict allowlist, never prints secret values, never deploys ``.env`` or ``wandb`` to TPUs).
- Requires valid ``.sha256`` sidecar verification before ingesting any receipt.
- Refuses any receipt containing raw prompt text, example strings, secret keys/tokens, or
  local credentials, and strips network/IP fields from VM bootstrap metadata.
- Refuses any sealed pre-unblinding record (``confirmation``, ``111``, ``e3_full_write``, or
  algebraically equivalent full donor write aliases) unless accompanied by an external
  SHA-256-verified post-unblinding lock receipt with ``unblinding_approved: true``, matching
  ``preregistration_sha256``, and matching receipt SHA-256.
- Enforces single-observer mutual exclusion via ``.tracking/causal_lenses_watch.lock`` and
  deterministic idempotent run IDs persisted atomically in ``.tracking/causal_lenses_ledger.json``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fcntl
import functools
import hashlib
import json
import math
import os
import re
import signal
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

try:
    import runtime as _runtime
except ImportError:  # pragma: no cover - package-style import fallback
    from tracking import runtime as _runtime

DEFAULT_MIRROR_DIR = Path(os.environ.get("CAUSAL_LENSES_MIRROR", "./mirror/causal_lenses"))
DEFAULT_WANDB_ENTITY = ""
DEFAULT_WANDB_PROJECT = "j-lens-causal-lenses"
DEFAULT_PREREG_LOCK_RELPATH = Path("results/causal_lenses/manifests/preregistration_lock.json")
DEFAULT_LEDGER_FILENAME = "causal_lenses_ledger.json"
DEFAULT_LOCK_FILENAME = "causal_lenses_watch.lock"
DEFAULT_VERIFIED_FILENAME = "causal_lenses_verified.json"
LEDGER_SCHEMA_VERSION = "causal-lenses-wandb-ledger-v1"
V6E_CHIPS_PER_HOST = 4

RUN_KINDS: tuple[str, ...] = (
    "vm_bootstrap",
    "gate0_gate1",
    "staging",
    "pilot_gates2_4",
    "lens_fitting",
    "discovery_interventions",
    "predictors_cpu",
    "post_unblind_audit",
)

REQUIRED_METRIC_PREFIXES: dict[str, tuple[str, ...]] = {
    "vm_bootstrap": ("vm/",),
    "gate0_gate1": ("gate01/", "gate1/"),
    "staging": ("staging/",),
    "pilot_gates2_4": ("pilot/", "gate2/", "gate3/", "gate4/"),
    "lens_fitting": ("lens/",),
    "discovery_interventions": ("discovery/",),
    "predictors_cpu": ("predictors/",),
    "post_unblind_audit": ("confirmation/",),
}

_DESTINATION_RE = re.compile(r"[A-Za-z0-9_.-]+")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_STAGE_TOKEN_RE = re.compile(r"stage[_-]?([0-9]+[a-z]?)", re.IGNORECASE)
_MODEL_SUMMARY_KEY_RE = re.compile(r"^(m[1-7](?:_base)?)(?:_summary)?$", re.IGNORECASE)
_MODEL_FILENAME_RE = re.compile(r"(?:^|[/_.-])(m[1-7](?:_base)?)(?:$|[/_.-])", re.IGNORECASE)

# Privacy / secret detection
_RAW_TEXT_KEYS: frozenset[str] = frozenset(
    {
        "prompt",
        "prompts",
        "prompt_text",
        "prompt_body",
        "prompt_strings",
        "raw_prompt",
        "raw_prompts",
        "example_text",
        "examples_text",
        "example_strings",
        "example_prompt",
        "raw_examples",
        "raw_example",
        "question_text",
        "question_prompt",
        "context_text",
        "raw_text",
        "input_text",
        "inputs_text",
        "raw_input",
        "raw_inputs",
        "completion_text",
        "generated_text",
        "answer_text",
        "choices_text",
        "decoded_text",
        "rendered_prompt",
        "chat_prompt",
        "donor_prompt",
        "recipient_prompt",
        "donor_text",
        "recipient_text",
        "sentence",
        "sentences",
        "passage",
        "document_text",
    }
)

_SECRET_KEY_RE = re.compile(
    r"^(?:.*_)?(?:"
    r"api_key|secret_key|private_key|access_token|refresh_token|auth_token|bearer_token|"
    r"hf_token|huggingface_token|wandb_api_key|wandb_key|password|passwd|credential|"
    r"credentials|ssh_key|ssh_private_key|client_secret|service_account_key|gcp_key|"
    r"oauth_token|signing_key|token_secret"
    r")$"
)

_SECRET_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("huggingface_token", re.compile(r"\b" + "hf" + r"_[A-Za-z0-9]{16,}\b")),
    ("wandb_api_key", re.compile(r"\b" + "wandb_v" + r"\d+_[A-Za-z0-9_\-]{16,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{30,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{24,}\b")),
    ("provider_secret_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b")),
    ("gcp_oauth_token", re.compile(r"\bya29\.[0-9A-Za-z\-_]{16,}\b")),
    ("private_key_pem", re.compile("-----BEGIN [A-Z0-9 ]*" + "PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]{16,}=*")),
    ("env_secret_assignment", re.compile(r"(?i)\b(?:WANDB_API_KEY|HF_TOKEN)\s*=\s*\S+")),
)

_IPV4_RE = re.compile(
    r"(?<![0-9.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![0-9.])"
)
_IPV6_RE = re.compile(
    r"(?:[0-9a-fA-F]{1,4}:){3,}[0-9a-fA-F]{1,4}|(?:[0-9a-fA-F]{1,4}:)+::(?:[0-9a-fA-F]{1,4}:?)*"
)
_IP_OR_NETWORK_KEYS: frozenset[str] = frozenset(
    {
        "network_interfaces",
        "networkinterfaces",
        "networkip",
        "network_ip",
        "natip",
        "nat_ip",
        "external_ip",
        "internal_ip",
        "ip_address",
        "ip",
        "accessconfigs",
        "access_configs",
        "ssh_keys",
        "sshkeys",
    }
)

# Embargo / sealed pre-unblinding detection
_SPLIT_FIELDS: frozenset[str] = frozenset(
    {
        "split",
        "split_scope",
        "partition",
        "cohort",
        "cohort_split",
        "eval_split",
        "dataset_split",
        "scope",
        "evaluation_scope",
        "experiment_split",
        "run_kind",
        "task",
    }
)
_TAG_OR_CELL_FIELDS: frozenset[str] = frozenset(
    {
        "tags",
        "labels",
        "cells",
        "cell_codes",
        "cell_bits",
        "eval_cells",
        "measured_cells",
        "conditions",
        "condition_labels",
        "condition_label",
        "target_cell",
        "cell",
        "edit_type",
        "patch_kind",
        "experiment_tag",
    }
)
_SAFE_EXCLUSION_LIST_KEYS: frozenset[str] = frozenset(
    {
        "excluded_cells",
        "forbidden_cells",
        "blocked_cells",
        "quarantined_cells",
        "omitted_cells",
        "excluded_splits",
        "sealed_cells",
    }
)
_SEALED_KEY_RE = re.compile(
    r"(?i)(?:^|[/_.-])("
    r"confirmation|post_unblind|post_unblinding|unblinded|sealed_holdout|"
    r"e3_full_write|e3_full_donor_write|e3_full_effect|e3_recovery_denominator|"
    r"full_donor_write|recombined_inside_outside|inside_plus_outside|"
    r"cell[_-]?111|[ym]_111|delta[_-]?111|mae[_-]?111|outcome[_-]?111|"
    r"pred[_-]?111|obs[_-]?111|target[_-]?111|holdout[_-]?111"
    r")(?:$|[/_.-])"
)
_SEALED_VALUE_RE = re.compile(
    r"(?i)(?:^|[\s/,_.-])("
    r"e3_full_write|e3_full_donor_write|e3_full_effect|e3_recovery_denominator|"
    r"full_donor_write|recombined_inside_outside|inside_plus_outside|"
    r"cell[_-]?111|[ym]_111|delta[_-]?111|mae[_-]?111|"
    r"post_unblind_audit|unblinded_confirmation"
    r")(?:$|[\s/,_.-])"
)
_SEALED_SPLIT_RE = re.compile(
    r"(?i)(?:^|[\s/,_.-])("
    r"confirmation|sealed|holdout|post_unblind|unblinded|blind_test|"
    r"e3_full_write|full_donor_write|111"
    r")(?:$|[\s/,_.-])"
)
_SEALED_PATH_RE = re.compile(
    r"(?i)(?:^|[/_.-])("
    r"confirmation|post_unblind|unblinded|e3_full_write|e3_full_donor_write|"
    r"cell[_-]?111|holdout[_-]?111|111"
    r")(?:$|[/_.-])"
)
_SAFE_ATTESTATION_TRUE_SUFFIXES: tuple[str, ...] = (
    "_excluded",
    "_quarantined",
    "_sealed",
    "_blocked",
    "_rejected",
)
_SAFE_ATTESTATION_FALSE_SUFFIXES: tuple[str, ...] = (
    "_touched",
    "_used",
    "_included",
    "_evaluated",
    "_exposed",
    "_present",
    "_unblinded",
    "_enabled",
    "_run",
)
_SAFE_ATTESTATION_ZERO_COUNT_RE = re.compile(
    r"(?i)(?:exposed|count|touched|in_confirmation|leaked|violations|items|edits|cells|patches|writes|rows|examples)$"
)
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
_SEALED_EDIT_TYPES: frozenset[str] = frozenset(
    {"e3_full_write", "e3_full_donor_write", "recombined_write_patch"}
)
_MOE_COMPONENT_ALIASES: dict[str, str] = {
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
    "full_donor_write": "full_donor_write",
    "full_write": "full_donor_write",
    "donor_write": "full_donor_write",
    "ffn_write": "full_donor_write",
    "e3_full_write": "full_donor_write",
    "e3_full_donor_write": "full_donor_write",
    "111": "full_donor_write",
    "both_inside_outside": "full_donor_write",
    "recombined_inside_outside": "full_donor_write",
    "inside_plus_outside": "full_donor_write",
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
_MOE_FULL_COMPONENTS = frozenset({"router", "routed_content", "shared_path"})


class CausalLensesTrackingError(RuntimeError):
    """Base error for Causal Lenses W&B observation and verification failures."""


class ChecksumError(CausalLensesTrackingError):
    """Raised when a receipt or lock file fails ``.sha256`` sidecar verification."""

    def __init__(self, message: str, *, status: str) -> None:
        super().__init__(message)
        self.status = status


class PrivacyViolationError(CausalLensesTrackingError):
    """Raised fail-closed when secrets, credentials, IPs, or raw prompt text are detected."""


class EmbargoViolationError(CausalLensesTrackingError):
    """Raised fail-closed when sealed confirmation / 111 / E3 full-write data lacks approval."""


class PreregistrationLockError(CausalLensesTrackingError):
    """Raised when the frozen preregistration lock manifest is missing or invalid."""


class ObserverLockError(CausalLensesTrackingError):
    """Raised when another Causal Lenses observer already holds the single-observer lockfile."""


class VerificationError(CausalLensesTrackingError):
    """Raised when hosted W&B runs fail verification against local audited receipts."""


@dataclasses.dataclass(frozen=True)
class PreregistrationContext:
    """Verified repository preregistration lock metadata with pre-unblinding audit chain."""

    lock_path: Path
    lock_sha256: str
    preregistration_md_sha256: str
    registry_sha256: str
    lock_label: str
    supersedes_preregistration_sha256: str | None = None
    supersedes_preregistration_md_sha256: str | None = None
    prior_preregistration_sha256s: frozenset[str] = frozenset()

    @property
    def accepted_preregistration_sha256s(self) -> frozenset[str]:
        """All valid SHA-256 digests: active lock/MD plus registered superseded locks."""
        return (
            frozenset({self.lock_sha256, self.preregistration_md_sha256})
            | self.prior_preregistration_sha256s
        )


@dataclasses.dataclass(frozen=True)
class UnblindingApproval:
    """Verified external post-unblinding lock manifest."""

    lock_path: Path
    lock_sha256: str
    approved_by: str
    preregistration_sha256: str
    approved_receipt_sha256s: frozenset[str]


@dataclasses.dataclass(frozen=True)
class ParsedReceipt:
    """Validated, sanitized, ready-to-log Causal Lenses receipt representation."""

    path: Path
    relpath: str
    receipt_id: str
    receipt_sha256: str
    run_kind: str
    stage: str
    model_id: str
    split_scope: str
    run_id: str
    run_name: str
    group: str
    tags: tuple[str, ...]
    config: dict[str, Any]
    metrics: dict[str, Any]
    host_hours: float
    chip_hours: float
    preregistration_sha256: str
    unblinding_lock_sha256: str | None = None


@dataclasses.dataclass(frozen=True)
class ReceiptStatusEntry:
    """Dry-run inventory entry for one discovered receipt in ``status``."""

    relpath: str
    run_kind: str | None
    stage: str | None
    model_id: str | None
    split_scope: str | None
    run_id: str | None
    checksum_status: str
    privacy_status: str
    embargo_status: str
    sync_status: str
    host_hours: float | None
    chip_hours: float | None
    detail: str = ""


@dataclasses.dataclass(frozen=True)
class BackfillResult:
    """Summary of one backfill pass."""

    synced: tuple[str, ...]
    already_synced: tuple[str, ...]
    skipped_incomplete: tuple[str, ...]
    errors: tuple[dict[str, str], ...]


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _normalize_key(raw: str) -> str:
    return re.sub(r"[\s\-]+", "_", raw.strip().lower())


def _normalize_tag_token(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.+\-]+", "_", raw.strip())
    return cleaned.strip("_") or "unknown"


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, str):
        try:
            fval = float(value.strip())
        except ValueError:
            return None
        return fval if math.isfinite(fval) else None
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _put_scalar(target: dict[str, Any], key: str, value: Any) -> None:
    """Store a finite int/float (or bool coerced to 0/1) in metrics."""
    if value is None:
        return
    if isinstance(value, bool):
        target[key] = int(value)
        return
    if isinstance(value, int):
        target[key] = value
        return
    if isinstance(value, float):
        if math.isfinite(value):
            target[key] = value
        return
    fval = _as_finite_float(value)
    if fval is not None:
        target[key] = fval


def _atomic_write_json(path: Path, payload: Any, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)


def file_sha256(path: Path) -> str:
    """Return lowercase SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sidecar_path_for(path: Path) -> Path:
    """Return the canonical ``<name>.sha256`` sidecar path for ``path``."""
    return path.with_name(path.name + ".sha256")


def read_and_verify_sha256_sidecar(path: Path) -> tuple[bytes, str]:
    """Read path once, verify bytes against <path>.sha256, and return (bytes, sha256)."""
    if not path.is_file():
        raise ChecksumError(f"Receipt file not found: {path}", status="missing_file")
    sidecar = sidecar_path_for(path)
    if not sidecar.is_file():
        raise ChecksumError(
            f"Missing SHA-256 sidecar for {path.name}: expected {sidecar.name}",
            status="missing_sidecar",
        )
    raw_lines = [
        line.strip() for line in sidecar.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if len(raw_lines) != 1:
        raise ChecksumError(
            f"Malformed SHA-256 sidecar {sidecar.name}: expected exactly 1 non-empty line",
            status="malformed_sidecar",
        )
    parts = raw_lines[0].split(maxsplit=1)
    expected_hex = parts[0].strip()
    if not _SHA256_HEX_RE.fullmatch(expected_hex):
        raise ChecksumError(
            f"Malformed SHA-256 digest in {sidecar.name}",
            status="malformed_sidecar",
        )
    if len(parts) == 2:
        listed_name = parts[1].strip().lstrip("*")
        if Path(listed_name).name != path.name:
            raise ChecksumError(
                f"Sidecar filename mismatch in {sidecar.name}: "
                f"lists {listed_name!r}, expected {path.name!r}",
                status="filename_mismatch",
            )
    raw_bytes = path.read_bytes()
    actual_hex = hashlib.sha256(raw_bytes).hexdigest().lower()
    if actual_hex != expected_hex.lower():
        raise ChecksumError(
            f"SHA-256 mismatch for {path.name}: expected {expected_hex.lower()[:12]}..., "
            f"got {actual_hex[:12]}...",
            status="checksum_mismatch",
        )
    return raw_bytes, actual_hex


def verify_sha256_sidecar(path: Path) -> str:
    """Verify path against <path>.sha256 and return the verified SHA-256 hex digest."""
    _, verified_sha = read_and_verify_sha256_sidecar(path)
    return verified_sha


def load_preregistration_lock(lock_path: Path | None = None) -> PreregistrationContext:
    """Load and verify the frozen Causal Lenses preregistration lock manifest."""
    path = Path(lock_path) if lock_path is not None else _runtime.ROOT / DEFAULT_PREREG_LOCK_RELPATH
    if not path.is_file():
        raise PreregistrationLockError(f"Preregistration lock manifest not found: {path}")
    raw_bytes = path.read_bytes()
    lock_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreregistrationLockError(
            f"Invalid JSON in preregistration lock {path}: {exc}"
        ) from exc
    if not isinstance(data, dict) or data.get("status") != "LOCKED":
        raise PreregistrationLockError(
            f"Preregistration lock {path} is not in LOCKED state (status={data.get('status')!r})"
        )
    md_sha = str(data.get("preregistration_md_sha256", "")).strip().lower()
    reg_sha = str(data.get("registry_sha256", "")).strip().lower()
    if not _SHA256_HEX_RE.fullmatch(md_sha):
        raise PreregistrationLockError(f"Invalid preregistration_md_sha256 in {path}")
    if not _SHA256_HEX_RE.fullmatch(reg_sha):
        raise PreregistrationLockError(f"Invalid registry_sha256 in {path}")

    supersedes_sha: str | None = None
    raw_supersedes = data.get("supersedes_preregistration_sha256")
    if raw_supersedes is not None:
        if not isinstance(raw_supersedes, str) or not _SHA256_HEX_RE.fullmatch(
            raw_supersedes.strip()
        ):
            raise PreregistrationLockError(f"Invalid supersedes_preregistration_sha256 in {path}")
        supersedes_sha = raw_supersedes.strip().lower()

    supersedes_md_sha: str | None = None
    raw_supersedes_md = data.get("supersedes_preregistration_md_sha256")
    if raw_supersedes_md is not None:
        if not isinstance(raw_supersedes_md, str) or not _SHA256_HEX_RE.fullmatch(
            raw_supersedes_md.strip()
        ):
            raise PreregistrationLockError(
                f"Invalid supersedes_preregistration_md_sha256 in {path}"
            )
        supersedes_md_sha = raw_supersedes_md.strip().lower()

    prior_shas: set[str] = set()
    raw_priors = data.get("prior_preregistration_sha256s")
    if raw_priors is not None:
        if not isinstance(raw_priors, list):
            raise PreregistrationLockError(
                f"prior_preregistration_sha256s must be a list in {path}"
            )
        for item in raw_priors:
            if not isinstance(item, str) or not _SHA256_HEX_RE.fullmatch(item.strip()):
                raise PreregistrationLockError(
                    f"Invalid SHA-256 entry in prior_preregistration_sha256s in {path}"
                )
            prior_shas.add(item.strip().lower())
    if supersedes_sha is not None:
        prior_shas.add(supersedes_sha)
    if supersedes_md_sha is not None:
        prior_shas.add(supersedes_md_sha)

    return PreregistrationContext(
        lock_path=path,
        lock_sha256=lock_sha,
        preregistration_md_sha256=md_sha,
        registry_sha256=reg_sha,
        lock_label=str(data.get("lock_label", "LOCKED")),
        supersedes_preregistration_sha256=supersedes_sha,
        supersedes_preregistration_md_sha256=supersedes_md_sha,
        prior_preregistration_sha256s=frozenset(prior_shas),
    )


def load_wandb_settings(
    *,
    env_path: Path | None = None,
    project_override: str | None = None,
    entity_override: str | None = None,
) -> tuple[str, str, str]:
    """Load W&B settings safely via ``tracking/runtime.py``, defaulting to causal_lenses target.

    Precedence:
    1. Explicit CLI override (``--project`` / ``--entity``)
    2. Shell environment (``WANDB_PROJECT`` / ``WANDB_ENTITY``)
    3. Root ``.env`` parsed without shell evaluation by ``tracking/runtime.py``
    4. Default project ``j-lens-causal-lenses`` and optional entity (``""`` -> account default)
    """
    mode, _, _ = _runtime.settings(path=env_path)
    project = (project_override or os.environ.get("WANDB_PROJECT") or DEFAULT_WANDB_PROJECT).strip()
    entity = (entity_override or os.environ.get("WANDB_ENTITY") or DEFAULT_WANDB_ENTITY).strip()
    if not _DESTINATION_RE.fullmatch(project) or (entity and not _DESTINATION_RE.fullmatch(entity)):
        raise ValueError("Invalid W&B destination")
    return mode, project, entity


def derive_run_id(
    preregistration_lock_sha256: str,
    run_kind: str,
    stage: str,
    model_id: str,
    receipt_id: str,
) -> str:
    """Derive deterministic, idempotent W&B run ID from locked provenance coordinates."""
    material = "|".join(
        (
            preregistration_lock_sha256.strip().lower(),
            run_kind.strip(),
            stage.strip(),
            model_id.strip(),
            receipt_id.strip(),
        )
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return f"clens-{digest[:24]}"


def _contains_nonempty_string(obj: Any) -> bool:
    if isinstance(obj, str):
        return bool(obj.strip())
    if isinstance(obj, Mapping):
        return any(_contains_nonempty_string(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_nonempty_string(v) for v in obj)
    return False


def _scan_string_for_secrets(value: str, *, active_api_key: str | None) -> str | None:
    if active_api_key and len(active_api_key) >= 8 and active_api_key in value:
        return "active_wandb_api_key"
    for label, pattern in _SECRET_VALUE_PATTERNS:
        if pattern.search(value):
            return label
    return None


def assert_no_secrets_or_raw_text(
    payload: Any,
    *,
    location: str = "receipt",
    check_ip: bool = False,
) -> None:
    """Fail closed if ``payload`` contains raw prompts, example strings, secrets, or credentials."""
    active_api_key = os.environ.get("WANDB_API_KEY")

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, Mapping):
            for raw_k, v in obj.items():
                key_str = str(raw_k)
                k_norm = _normalize_key(key_str)
                child_path = f"{path}.{key_str}"

                if k_norm in _RAW_TEXT_KEYS and _contains_nonempty_string(v):
                    raise PrivacyViolationError(
                        f"Refused {location}: forbidden raw prompt/example text at {child_path}"
                    )

                if (
                    _SECRET_KEY_RE.match(k_norm) or k_norm in {"secret", "secrets"}
                ) and _contains_nonempty_string(v):
                    raise PrivacyViolationError(
                        f"Refused {location}: forbidden secret/credential field at {child_path}"
                    )

                if check_ip and k_norm in _IP_OR_NETWORK_KEYS and v not in (None, "", [], {}):
                    raise PrivacyViolationError(
                        f"Refused {location}: unsanitized network/IP field at {child_path}"
                    )

                _walk(v, child_path)
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(obj, str):
            hit = _scan_string_for_secrets(obj, active_api_key=active_api_key)
            if hit is not None:
                raise PrivacyViolationError(
                    f"Refused {location}: detected secret pattern ({hit}) at {path}"
                )
            if check_ip and (_IPV4_RE.search(obj) or _IPV6_RE.search(obj)):
                raise PrivacyViolationError(
                    f"Refused {location}: detected unsanitized IP address at {path}"
                )

    _walk(payload, "$")


def _has_complementary_lens_pair(components: set[str]) -> bool:
    insides: set[str] = set()
    outsides: set[str] = set()
    for comp in components:
        if comp.startswith("inside_"):
            insides.add(comp.removeprefix("inside_"))
        elif comp.startswith("outside_"):
            outsides.add(comp.removeprefix("outside_"))
    return bool(insides & outsides)


def _fallback_canonicalize_edit_signature(
    edit_type: str, write_components: Iterable[str]
) -> tuple[str, tuple[str, ...]]:
    norm_type = _normalize_key(edit_type)
    canonical_type = _EDIT_TYPE_ALIASES.get(norm_type, norm_type)
    normalized: set[str] = set()
    for raw in write_components:
        tok = _normalize_key(raw)
        mapped = _MOE_COMPONENT_ALIASES.get(tok, tok)
        if mapped:
            normalized.add(mapped)
    if canonical_type == "write_patch" and (
        "full_donor_write" in normalized
        or _MOE_FULL_COMPONENTS.issubset(normalized)
        or _has_complementary_lens_pair(normalized)
    ):
        return ("write_patch", ("full_donor_write",))
    return (canonical_type, tuple(sorted(normalized)))


@functools.lru_cache(maxsize=1)
def _get_canonicalize_edit_signature() -> Callable[
    [str, Iterable[str]], tuple[str, tuple[str, ...]]
]:
    """Reuse causal_lenses.interventions.identity.canonicalize_edit_signature when present."""
    research_dir = Path(__file__).resolve().parents[1] / "research"
    if research_dir.is_dir() and str(research_dir) not in sys.path:
        sys.path.append(str(research_dir))
    try:
        from causal_lenses.interventions.identity import canonicalize_edit_signature

        return canonicalize_edit_signature
    except ImportError:  # pragma: no cover - standalone fallback when research/ is absent
        return _fallback_canonicalize_edit_signature


def _is_canonical_full_donor_write(edit_type: str, components: Iterable[str]) -> bool:
    canonicalize = _get_canonicalize_edit_signature()
    c_type, c_comps = canonicalize(edit_type, components)
    return c_type == "write_patch" and c_comps == ("full_donor_write",)


def _is_safe_embargo_attestation(k_norm: str, value: Any) -> bool:
    """Allow explicit zero-exposure / exclusion attestation metadata on discovery receipts."""
    if isinstance(value, bool):
        if value is True and (
            k_norm.endswith(_SAFE_ATTESTATION_TRUE_SUFFIXES)
            or k_norm.startswith(("zero_", "no_", "exclude_", "without_"))
        ):
            return True
        return value is False and k_norm.endswith(_SAFE_ATTESTATION_FALSE_SUFFIXES)
    if (
        isinstance(value, int)
        and value == 0
        and (_SAFE_ATTESTATION_ZERO_COUNT_RE.search(k_norm) or k_norm.startswith(("zero_", "n_")))
    ):
        return True
    return k_norm in _SAFE_EXCLUSION_LIST_KEYS and isinstance(value, (list, tuple))


def detect_sealed_indicators(payload: Mapping[str, Any], *, relpath: str = "") -> list[str]:
    """Return every sealed pre-unblinding indicator (confirmation / 111 / E3 full write) found."""
    findings: list[str] = []

    if relpath:
        for part in Path(relpath).with_suffix("").parts:
            if _SEALED_PATH_RE.search(part):
                findings.append(f"path:{relpath}")
                break

    def _check_tag_or_cell_token(token: Any, loc: str) -> None:
        if isinstance(token, int) and not isinstance(token, bool) and token == 111:
            findings.append(f"{loc}=111")
            return
        if not isinstance(token, str):
            return
        norm = _normalize_key(token)
        if not norm:
            return
        if (
            norm == "111"
            or norm in _SEALED_EDIT_TYPES
            or _SEALED_SPLIT_RE.search(norm)
            or _SEALED_VALUE_RE.search(norm)
            or _is_canonical_full_donor_write("write_patch", (token,))
        ):
            findings.append(f"{loc}={token!r}")

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, Mapping):
            sibling_edit_type = obj.get("edit_type")
            eff_edit_type = (
                sibling_edit_type.strip()
                if isinstance(sibling_edit_type, str) and sibling_edit_type.strip()
                else "write_patch"
            )
            for raw_k, v in obj.items():
                key_str = str(raw_k)
                k_norm = _normalize_key(key_str)
                child = f"{path}.{key_str}"

                if _is_safe_embargo_attestation(k_norm, v):
                    continue

                if k_norm == "111" or _SEALED_KEY_RE.search(k_norm):
                    findings.append(f"key:{child}")

                if k_norm in _SPLIT_FIELDS and isinstance(v, str) and _SEALED_SPLIT_RE.search(v):
                    findings.append(f"split:{child}={v!r}")

                if k_norm in _TAG_OR_CELL_FIELDS:
                    if isinstance(v, str):
                        _check_tag_or_cell_token(v, child)
                    elif isinstance(v, (list, tuple)):
                        for idx, elem in enumerate(v):
                            _check_tag_or_cell_token(elem, f"{child}[{idx}]")

                if k_norm in {"write_components", "components"}:
                    raw_comps: list[str] = []
                    if isinstance(v, str) and v.strip():
                        raw_comps = [v]
                    elif isinstance(v, (list, tuple)):
                        raw_comps = [c for c in v if isinstance(c, str) and c.strip()]
                    if raw_comps and _is_canonical_full_donor_write(eff_edit_type, raw_comps):
                        findings.append(f"canonical_full_write:{child}={sorted(raw_comps)}")

                _walk(v, child)
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(obj, str):
            if _SHA256_HEX_RE.fullmatch(obj.strip()):
                return
            if _SEALED_VALUE_RE.search(obj):
                findings.append(f"value:{path}={obj!r}")

    _walk(payload, "$")
    return list(dict.fromkeys(findings))


def verify_unblinding_lock(
    lock_path: Path,
    *,
    expected_preregistration_sha256: str,
    receipt_sha256: str,
    receipt_declared_lock_sha256: str | None = None,
) -> UnblindingApproval:
    """Verify an external post-unblinding approval manifest (fail-closed)."""
    try:
        raw_bytes, lock_sha = read_and_verify_sha256_sidecar(lock_path)
    except ChecksumError as exc:
        raise EmbargoViolationError(
            f"Post-unblinding lock failed SHA-256 verification: {exc}"
        ) from exc

    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EmbargoViolationError(
            f"Invalid JSON in post-unblinding lock {lock_path}: {exc}"
        ) from exc

    if not isinstance(raw, dict):
        raise EmbargoViolationError(f"Post-unblinding lock {lock_path} must be a JSON object")

    assert_no_secrets_or_raw_text(raw, location=lock_path.name)

    if raw.get("unblinding_approved") is not True:
        raise EmbargoViolationError(
            f"Post-unblinding lock {lock_path.name} does not set unblinding_approved: true"
        )

    lock_prereg_sha = str(raw.get("preregistration_sha256", "")).strip().lower()
    if lock_prereg_sha != expected_preregistration_sha256.strip().lower():
        raise EmbargoViolationError(
            f"Post-unblinding lock preregistration_sha256 mismatch: "
            f"got {lock_prereg_sha[:12]!r}, expected {expected_preregistration_sha256[:12]!r}"
        )

    if "checks_passed" in raw:
        passed = _as_int(raw["checks_passed"])
        total = _as_int(raw.get("checks_total", 36)) or 36
        if passed is None or passed < total:
            raise EmbargoViolationError(
                f"Post-unblinding lock requires all pre-unblinding checks passed ({passed}/{total})"
            )

    approved_hashes: set[str] = set()
    single_hash = raw.get("approved_receipt_sha256")
    if isinstance(single_hash, str) and _SHA256_HEX_RE.fullmatch(single_hash.strip()):
        approved_hashes.add(single_hash.strip().lower())

    multi_hashes = raw.get("approved_receipt_sha256s")
    if isinstance(multi_hashes, list):
        for item in multi_hashes:
            if isinstance(item, str) and _SHA256_HEX_RE.fullmatch(item.strip()):
                approved_hashes.add(item.strip().lower())
    elif isinstance(multi_hashes, Mapping):
        for item in multi_hashes.values():
            if isinstance(item, str) and _SHA256_HEX_RE.fullmatch(item.strip()):
                approved_hashes.add(item.strip().lower())

    artifacts = raw.get("approved_artifacts")
    if isinstance(artifacts, list):
        for art in artifacts:
            if isinstance(art, Mapping):
                h = art.get("sha256")
                if isinstance(h, str) and _SHA256_HEX_RE.fullmatch(h.strip()):
                    approved_hashes.add(h.strip().lower())

    if receipt_sha256.lower() not in approved_hashes:
        raise EmbargoViolationError(
            f"Receipt SHA-256 {receipt_sha256[:12]}... is not authorized by "
            f"post-unblinding lock {lock_path.name}"
        )

    if (
        receipt_declared_lock_sha256 is not None
        and receipt_declared_lock_sha256.strip().lower() != lock_sha.lower()
    ):
        raise EmbargoViolationError(
            f"Receipt unblinding_lock_sha256 ({receipt_declared_lock_sha256[:12]}...) "
            f"does not match verified lock {lock_path.name} ({lock_sha[:12]}...)"
        )

    approved_by = str(raw.get("approved_by") or "verified-lock").strip()
    return UnblindingApproval(
        lock_path=lock_path,
        lock_sha256=lock_sha,
        approved_by=approved_by,
        preregistration_sha256=lock_prereg_sha,
        approved_receipt_sha256s=frozenset(approved_hashes),
    )


def classify_receipt(relpath: str, payload: Mapping[str, Any]) -> str:
    """Classify a receipt JSON into one of the eight canonical Causal Lenses run kinds."""
    explicit = payload.get("run_kind")
    if isinstance(explicit, str) and explicit.strip() in RUN_KINDS:
        return explicit.strip()

    name = Path(relpath).name.lower()
    schema = str(payload.get("schema_version", "")).lower()

    if (
        name.startswith(("post_unblind", "confirmation_", "unblinded_"))
        or "post_unblind" in schema
        or _normalize_key(str(payload.get("split_scope") or payload.get("split") or ""))
        == "confirmation"
    ):
        return "post_unblind_audit"

    if name.startswith(("vm-receipt-", "vm_receipt_", "vm_bootstrap")) or (
        "machineType" in payload and "scheduling" in payload
    ):
        return "vm_bootstrap"

    if "gate0_gate1" in name or "gate1_verdicts" in payload or "gate1_pass_flags" in payload:
        return "gate0_gate1"

    if name.startswith("tpu_pilot_gates"):
        selected = payload.get("selected_gates")
        if isinstance(selected, list) and selected and set(selected).issubset({0, 1}):
            return "gate0_gate1"
        return "pilot_gates2_4"

    # Check Phase 2 / Gates 2-4 / pilot manifests BEFORE generic stage*_manifest staging match!
    if (
        re.search(
            r"(?:^|[_-])(?:gate2[_-]?4|gate2[_-]?gate3|gate[_-]?2[_-]?4|gate4|phase2|pilot)(?:[_.-]|$)",
            name,
        )
        or "pilot" in schema
        or "gate2" in schema
        or "gate4" in schema
        or "pilot_28_quad_benchmark" in payload
        or (
            isinstance(payload.get("gates"), Mapping)
            and any(k in payload["gates"] for k in ("gate_2", "gate_3", "gate_4"))
        )
    ):
        return "pilot_gates2_4"

    if (
        re.match(r"stage[0-9a-z_-]*_manifest", name)
        or name.startswith("staging_")
        or (schema.startswith("causal-lenses-stage") and "manifest" in schema)
        or ("checkpoints" in payload and "lenses" in payload and "disk" in payload)
    ):
        return "staging"

    if (
        name.startswith(("lens_fit", "lens_fitting", "harmonized_lens"))
        or "lens_fit" in name
        or "orientation_cosine" in payload
        or "orientation_cosines" in payload
        or "split_half_stability" in payload
    ):
        return "lens_fitting"

    if (
        name.startswith(
            ("predictors_", "cpu_discovery", "cv_summary", "blind_benchmark", "method_abc")
        )
        or "cv_mae_nats" in payload
        or "nested_curve" in payload
        or "effective_dof" in payload
    ):
        return "predictors_cpu"

    if (
        name.startswith(("discovery_", "shard_", "interventions_"))
        or re.match(r"e(?:[1-9]|10)[_-]?discovery", name)
        or "completed_units" in payload
    ):
        return "discovery_interventions"

    raise CausalLensesTrackingError(
        f"Cannot classify receipt {relpath!r}: set explicit 'run_kind' to one of {RUN_KINDS}"
    )


def _infer_stage(relpath: str, payload: Mapping[str, Any], run_kind: str) -> str:
    for key in ("stage", "wave"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            m = _STAGE_TOKEN_RE.fullmatch(val.strip())
            if m:
                return f"stage{m.group(1).lower()}"
            return _normalize_tag_token(val.lower())

    for part in Path(relpath).parts:
        m = _STAGE_TOKEN_RE.search(part)
        if m:
            return f"stage{m.group(1).lower()}"

    defaults = {
        "vm_bootstrap": "bootstrap",
        "gate0_gate1": "stage1a",
        "staging": "stage1a",
        "pilot_gates2_4": "stage1a",
        "lens_fitting": "wave1",
        "discovery_interventions": "discovery",
        "predictors_cpu": "discovery",
        "post_unblind_audit": "confirmation",
    }
    return defaults.get(run_kind, "causal-lenses")


def _infer_model_id(relpath: str, payload: Mapping[str, Any], run_kind: str) -> str:
    for key in ("model_id", "model"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return _normalize_tag_token(val)

    models = payload.get("models")
    if isinstance(models, list) and models and all(isinstance(m, str) for m in models):
        return "+".join(_normalize_tag_token(m) for m in models)
    if isinstance(models, Mapping) and models:
        keys = [
            str(k).upper()
            for k in models
            if re.fullmatch(r"M[1-7](?:_base)?", str(k), re.IGNORECASE)
        ]
        if keys:
            return "+".join(sorted(dict.fromkeys(keys)))

    checkpoints = payload.get("checkpoints")
    if isinstance(checkpoints, list):
        mids = [
            _normalize_tag_token(str(c["model_id"]))
            for c in checkpoints
            if isinstance(c, Mapping) and c.get("model_id")
        ]
        if mids:
            return "+".join(dict.fromkeys(mids))

    # Top-level m1_summary / m7_summary / m1 / m7 blocks (e.g. stage1a_pilot_m1_m7.json)
    summary_mids: list[str] = []
    for k, v in payload.items():
        if isinstance(v, Mapping):
            m = _MODEL_SUMMARY_KEY_RE.fullmatch(str(k))
            if m:
                summary_mids.append(m.group(1).upper())
    if summary_mids:
        return "+".join(sorted(dict.fromkeys(summary_mids)))

    gates = payload.get("gates")
    if isinstance(gates, Mapping):
        for gkey in ("gate_3", "gate_2"):
            g = gates.get(gkey)
            if isinstance(g, Mapping) and isinstance(g.get("models"), Mapping):
                mids = sorted(str(k) for k in g["models"])
                if mids:
                    return "+".join(mids)

    # Filename hint (e.g. stage1a_pilot_m1_m7.json, gate2_4_m7.json)
    fn_mids = [m.group(1).upper() for m in _MODEL_FILENAME_RE.finditer(Path(relpath).stem)]
    if fn_mids:
        return "+".join(dict.fromkeys(fn_mids))

    defaults = {
        "vm_bootstrap": "infra",
        "gate0_gate1": "tpu_v6e_4",
        "staging": "multi_model",
        "pilot_gates2_4": "multi_model",
        "lens_fitting": "multi_model",
        "discovery_interventions": "multi_model",
        "predictors_cpu": "multi_model",
        "post_unblind_audit": "multi_model",
    }
    return defaults.get(run_kind, "unknown")


def _infer_split_scope(payload: Mapping[str, Any], run_kind: str) -> str:
    for key in ("split_scope", "split", "partition"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return _normalize_tag_token(val.lower())

    defaults = {
        "vm_bootstrap": "infrastructure",
        "gate0_gate1": "synthetic_gate",
        "staging": "infrastructure",
        "pilot_gates2_4": "synthetic_gate" if payload.get("mock") is True else "discovery",
        "lens_fitting": "lens_calibration",
        "discovery_interventions": "discovery",
        "predictors_cpu": "discovery",
        "post_unblind_audit": "confirmation",
    }
    return defaults.get(run_kind, "discovery")


def extract_compute_hours(
    payload: Mapping[str, Any],
    *,
    run_kind: str,
) -> tuple[float, float, dict[str, float]]:
    """Extract ``(host_hours, chip_hours, extra_compute_scalars)`` cleanly for v6e-4 or CPU."""
    extra: dict[str, float] = {}
    host_hours: float | None = None
    chip_hours: float | None = None
    explicit_chips: int | None = None

    sources: list[Mapping[str, Any]] = []
    for k in ("compute", "tpu_accounting", "pilot_28_quad_benchmark"):
        sub = payload.get(k)
        if isinstance(sub, Mapping):
            sources.append(sub)
    gates = payload.get("gates")
    if isinstance(gates, Mapping):
        g4 = gates.get("gate_4")
        if isinstance(g4, Mapping) and isinstance(g4.get("pilot_28_quad_benchmark"), Mapping):
            sources.append(g4["pilot_28_quad_benchmark"])
    sources.append(payload)

    for src in sources:
        if host_hours is None:
            for hk in ("host_hours", "phase_host_hours", "tpu_host_hours"):
                v = _as_finite_float(src.get(hk))
                if v is not None:
                    host_hours = v
                    break
        if chip_hours is None:
            for ck in ("chip_hours", "phase_chip_hours", "tpu_chip_hours"):
                v = _as_finite_float(src.get(ck))
                if v is not None:
                    chip_hours = v
                    break
        if explicit_chips is None:
            for nk in ("chips_per_host", "chips", "tpu_chips"):
                n = _as_int(src.get(nk))
                if n is not None and n >= 0:
                    explicit_chips = n
                    break
        for ck_src, ck_dst in (
            ("cumulative_host_hours", "compute/cumulative_host_hours"),
            ("cumulative_chip_hours", "compute/cumulative_chip_hours"),
            ("cpu_seconds", "compute/cpu_seconds"),
            ("wall_seconds", "compute/wall_seconds"),
        ):
            v = _as_finite_float(src.get(ck_src))
            if v is not None and ck_dst not in extra:
                extra[ck_dst] = v

    compute_sub = payload.get("compute")
    if isinstance(compute_sub, Mapping):
        cum_vm = compute_sub.get("cumulative_vm_uptime")
        if isinstance(cum_vm, Mapping):
            ch = _as_finite_float(cum_vm.get("host_hours"))
            cc = _as_finite_float(cum_vm.get("chip_hours"))
            if ch is not None and "compute/cumulative_host_hours" not in extra:
                extra["compute/cumulative_host_hours"] = ch
            if cc is not None and "compute/cumulative_chip_hours" not in extra:
                extra["compute/cumulative_chip_hours"] = cc
        active = compute_sub.get("phase2_active_scripts_seconds")
        if isinstance(active, Mapping):
            for sk, dk in (
                ("active_script_host_hours", "compute/active_script_host_hours"),
                ("active_script_chip_hours", "compute/active_script_chip_hours"),
                ("total_tpu_script_seconds", "compute/active_tpu_seconds"),
            ):
                av = _as_finite_float(active.get(sk))
                if av is not None:
                    extra[dk] = av

    if host_hours is None:
        for ek in ("elapsed_seconds", "wall_seconds", "runtime_seconds", "total_wall_seconds"):
            v = _as_finite_float(payload.get(ek))
            if v is None and isinstance(compute_sub, Mapping):
                v = _as_finite_float(compute_sub.get(ek))
            if v is not None:
                host_hours = v / 3600.0
                break

    is_cpu_only = (
        run_kind == "predictors_cpu"
        or str(payload.get("device", "")).strip().lower() == "cpu"
        or str(payload.get("accelerator", "")).strip().lower() == "cpu"
    )
    chips_per_host = (
        explicit_chips if explicit_chips is not None else (0 if is_cpu_only else V6E_CHIPS_PER_HOST)
    )

    if host_hours is None and chip_hours is None:
        host_hours = 0.0
        chip_hours = 0.0
    elif host_hours is not None and chip_hours is None:
        chip_hours = float(chips_per_host) * host_hours
    elif host_hours is None and chip_hours is not None:
        host_hours = (chip_hours / float(chips_per_host)) if chips_per_host > 0 else 0.0

    assert host_hours is not None and chip_hours is not None
    if host_hours < 0.0 or chip_hours < 0.0:
        raise CausalLensesTrackingError(
            f"Negative compute hours in receipt: host_hours={host_hours}, chip_hours={chip_hours}"
        )

    return round(host_hours, 8), round(chip_hours, 8), extra


def _parse_iso_timestamp(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _extract_vm_bootstrap(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg: dict[str, Any] = {}
    metrics: dict[str, Any] = {}

    for src_k, dst_k in (
        ("name", "vm_name"),
        ("machineType", "machine_type"),
        ("machine_type", "machine_type"),
        ("zone", "zone"),
        ("cpuPlatform", "cpu_platform"),
        ("status", "status"),
        ("lastStartTimestamp", "last_start_timestamp"),
        ("recorded_at_utc", "recorded_at_utc"),
    ):
        val = payload.get(src_k)
        if isinstance(val, str) and val.strip():
            cfg[dst_k] = val.strip()

    status_str = str(payload.get("status", "")).upper()
    if status_str:
        metrics["vm/running"] = 1 if status_str == "RUNNING" else 0

    scheduling = payload.get("scheduling")
    max_run_secs: float | None = None
    if isinstance(scheduling, Mapping):
        if isinstance(scheduling.get("provisioningModel"), str):
            cfg["provisioning_model"] = scheduling["provisioningModel"]
        if isinstance(scheduling.get("instanceTerminationAction"), str):
            cfg["termination_action"] = scheduling["instanceTerminationAction"]
        mrd = scheduling.get("maxRunDuration")
        if isinstance(mrd, Mapping):
            max_run_secs = _as_finite_float(mrd.get("seconds"))
        else:
            max_run_secs = _as_finite_float(mrd)
        if max_run_secs is not None:
            metrics["vm/max_run_duration_hours"] = round(max_run_secs / 3600.0, 4)

    explicit_expiry = payload.get("expiry_utc") or payload.get("auto_delete_expiry_utc")
    if isinstance(explicit_expiry, str) and explicit_expiry.strip():
        cfg["expiry_utc"] = explicit_expiry.strip()
    elif max_run_secs is not None:
        start_dt = _parse_iso_timestamp(
            payload.get("lastStartTimestamp") or payload.get("creationTimestamp")
        )
        if start_dt is not None:
            cfg["expiry_utc"] = (start_dt + timedelta(seconds=max_run_secs)).isoformat(
                timespec="seconds"
            )

    disks = payload.get("disks")
    if isinstance(disks, list) and disks and isinstance(disks[0], Mapping):
        boot = disks[0]
        if isinstance(boot.get("diskType"), str):
            cfg["boot_disk_type"] = boot["diskType"]
        _put_scalar(metrics, "vm/boot_disk_provisioned_gb", boot.get("diskSizeGb"))
        _put_scalar(metrics, "vm/boot_disk_auto_delete", boot.get("autoDelete"))

    bv = payload.get("bootstrap_verified")
    if isinstance(bv, Mapping):
        disk = bv.get("post_bootstrap_root_disk")
        if isinstance(disk, Mapping):
            _put_scalar(metrics, "vm/boot_disk_size_gib", disk.get("size_gib"))
            _put_scalar(metrics, "vm/boot_disk_used_gib", disk.get("used_gib"))
            _put_scalar(metrics, "vm/boot_disk_free_gib", disk.get("avail_gib"))
        smoke = bv.get("smoke_tests")
        if isinstance(smoke, Mapping):
            bf16 = smoke.get("bf16_parity_and_determinism")
            if isinstance(bf16, Mapping):
                _put_scalar(metrics, "vm/smoke_allreduce_max_abs", bf16.get("allreduce_max_abs"))
                _put_scalar(metrics, "vm/smoke_allreduce_rel_l2", bf16.get("allreduce_rel_l2"))
                _put_scalar(metrics, "vm/smoke_passed", bf16.get("passed"))
                _put_scalar(metrics, "vm/smoke_repeat_exact", bf16.get("repeat_exact"))

    if "vm/boot_disk_free_gib" not in metrics:
        _put_scalar(
            metrics,
            "vm/boot_disk_free_gib",
            payload.get("boot_disk_free_gib") or payload.get("free_disk_gib"),
        )
    if "vm/running" not in metrics:
        metrics["vm/running"] = 1

    return cfg, metrics


def _extract_gate0_gate1(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg: dict[str, Any] = {}
    metrics: dict[str, Any] = {}

    overall = payload.get("overall_pass")
    if overall is None:
        overall = payload.get("passed")
    _put_scalar(metrics, "gate01/overall_pass", overall)

    moe_rec = payload.get("moe_backend_recommendation")
    if isinstance(moe_rec, str) and moe_rec.strip():
        cfg["moe_backend_recommendation"] = moe_rec.strip()
        metrics["gate01/grouped_mm_recommended"] = int(moe_rec.strip() == "grouped_mm")

    hbm_candidates = [
        payload.get("usable_hbm_gib"),
        payload.get("empirical_usable_hbm_gib"),
    ]
    g0 = payload.get("gate0") or (
        payload.get("gates", {}).get("gate_0")
        if isinstance(payload.get("gates"), Mapping)
        else None
    )
    if isinstance(g0, Mapping):
        _put_scalar(
            metrics,
            "gate01/gate0_pass",
            g0.get("pass") if "pass" in g0 else g0.get("passed"),
        )
        hbm_candidates.extend(
            [
                g0.get("usable_hbm_gib"),
                g0.get("empirical_usable_hbm_gib"),
            ]
        )
        wm = g0.get("hbm_watermark")
        if isinstance(wm, Mapping):
            hbm_candidates.extend(
                [
                    wm.get("usable_gib"),
                    wm.get("usable_hbm_gib"),
                    wm.get("max_allocated_gib"),
                    wm.get("estimated_usable_gib_per_chip"),
                ]
            )
        ds = g0.get("disk_staging")
        if isinstance(ds, Mapping):
            _put_scalar(metrics, "gate01/free_disk_gib", ds.get("free_disk_gib"))
            _put_scalar(metrics, "gate01/disk_headroom_gib", ds.get("remaining_headroom_gib"))
        versions = g0.get("versions")
        if isinstance(versions, Mapping):
            for k, v in versions.items():
                if isinstance(v, str):
                    cfg[f"version_{_normalize_key(str(k))}"] = v

    for cand in hbm_candidates:
        fval = _as_finite_float(cand)
        if fval is not None:
            metrics["gate01/usable_hbm_gib"] = fval
            break

    pass_flags = payload.get("gate1_pass_flags")
    if isinstance(pass_flags, Mapping):
        for k, v in pass_flags.items():
            _put_scalar(metrics, f"gate1/pass_{_normalize_key(str(k))}", v)

    verdicts = payload.get("gate1_verdicts")
    if isinstance(verdicts, Mapping):
        for test_name, entry in verdicts.items():
            tkey = _normalize_key(str(test_name))
            if not isinstance(entry, Mapping):
                _put_scalar(metrics, f"gate1/{tkey}", entry)
                continue
            _flatten_numeric_dict(entry, prefix=f"gate1/{tkey}", target=metrics, max_depth=3)

    g1 = payload.get("gate1") or (
        payload.get("gates", {}).get("gate_1")
        if isinstance(payload.get("gates"), Mapping)
        else None
    )
    if isinstance(g1, Mapping):
        _put_scalar(
            metrics,
            "gate1/passed",
            g1.get("passed") if "passed" in g1 else g1.get("pass"),
        )
        for sub_name, sub_val in g1.items():
            if not isinstance(sub_val, Mapping):
                if isinstance(sub_val, (bool, int, float)):
                    _put_scalar(metrics, f"gate1/{_normalize_key(str(sub_name))}", sub_val)
                continue
            skey = _normalize_key(str(sub_name))
            _flatten_numeric_dict(sub_val, prefix=f"gate1/{skey}", target=metrics, max_depth=3)

    return cfg, metrics


def _extract_staging(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg: dict[str, Any] = {}
    metrics: dict[str, Any] = {}

    passed = payload.get("pass") if "pass" in payload else payload.get("passed")
    _put_scalar(metrics, "staging/pass", passed)
    _put_scalar(metrics, "staging/elapsed_seconds", payload.get("elapsed_seconds"))
    _put_scalar(
        metrics,
        "staging/sha256_verification_seconds",
        payload.get("sha256_verification_seconds"),
    )
    _put_scalar(metrics, "staging/hf_cache_total_gib", payload.get("hf_cache_total_gib"))
    if isinstance(payload.get("authenticated"), bool):
        cfg["authenticated"] = payload["authenticated"]

    totals = payload.get("totals")
    if isinstance(totals, Mapping):
        _put_scalar(metrics, "staging/checkpoints_count", totals.get("checkpoints_count"))
        _put_scalar(
            metrics, "staging/checkpoint_shards_count", totals.get("checkpoint_shards_count")
        )
        _put_scalar(metrics, "staging/checkpoint_shards_gib", totals.get("checkpoint_shards_gib"))
        _put_scalar(metrics, "staging/lenses_count", totals.get("lenses_count"))
        _put_scalar(metrics, "staging/lenses_gib", totals.get("lenses_gib"))
        _put_scalar(
            metrics,
            "staging/verified_files_count",
            totals.get("staged_verified_files_count"),
        )
        _put_scalar(metrics, "staging/staged_gib", totals.get("staged_verified_gib"))

    disk = payload.get("disk")
    if isinstance(disk, Mapping):
        _put_scalar(metrics, "staging/pre_free_disk_gib", disk.get("pre_staging_free_gib"))
        _put_scalar(metrics, "staging/post_total_disk_gib", disk.get("post_staging_total_gib"))
        _put_scalar(metrics, "staging/post_used_disk_gib", disk.get("post_staging_used_gib"))
        _put_scalar(metrics, "staging/post_free_disk_gib", disk.get("post_staging_free_gib"))
        _put_scalar(
            metrics,
            "staging/post_free_disk_ok",
            disk.get("post_staging_free_ge_215gib"),
        )

    checks = payload.get("checks")
    if isinstance(checks, Mapping):
        for k, v in checks.items():
            _put_scalar(metrics, f"staging/check_{_normalize_key(str(k))}", v)
        if "all_checkpoint_shards_sha256_match" in checks and "all_lenses_sha256_match" in checks:
            metrics["staging/all_sha256_verified"] = int(
                bool(checks["all_checkpoint_shards_sha256_match"])
                and bool(checks["all_lenses_sha256_match"])
            )

    checkpoints = payload.get("checkpoints")
    if isinstance(checkpoints, list):
        revs: dict[str, str] = {}
        for ckpt in checkpoints:
            if not isinstance(ckpt, Mapping):
                continue
            mid = str(ckpt.get("model_id", "")).strip()
            rev = str(ckpt.get("revision", "")).strip()
            if mid and rev:
                revs[mid] = rev
            if mid:
                _put_scalar(
                    metrics,
                    f"staging/ckpt_{_normalize_key(mid)}_download_seconds",
                    ckpt.get("download_seconds"),
                )
        if revs:
            cfg["checkpoint_revisions"] = revs
        if "staging/checkpoints_count" not in metrics:
            metrics["staging/checkpoints_count"] = len(checkpoints)

    lenses = payload.get("lenses")
    if isinstance(lenses, list):
        if "staging/lenses_count" not in metrics:
            metrics["staging/lenses_count"] = len(lenses)
        matched = [
            bool(item.get("sha256_match"))
            for item in lenses
            if isinstance(item, Mapping) and "sha256_match" in item
        ]
        if matched and "staging/all_sha256_verified" not in metrics:
            metrics["staging/all_sha256_verified"] = int(all(matched))

    return cfg, metrics


def _flatten_numeric_dict(
    src: Mapping[str, Any],
    *,
    prefix: str,
    target: dict[str, Any],
    max_depth: int = 4,
    skip_keys: frozenset[str] = frozenset(),
) -> None:
    def _rec(obj: Mapping[str, Any], pfx: str, depth: int) -> None:
        for k, v in obj.items():
            kn = _normalize_key(str(k))
            if kn in skip_keys or _is_safe_embargo_attestation(kn, v):
                continue
            full = f"{pfx}/{kn}" if pfx else kn
            if isinstance(v, (bool, int, float)):
                _put_scalar(target, full, v)
            elif isinstance(v, Mapping) and depth > 1:
                _rec(v, full, depth - 1)

    _rec(src, prefix, max_depth)


def _extract_pilot_gates2_4(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg: dict[str, Any] = {}
    metrics: dict[str, Any] = {}

    overall = payload.get("overall_pass")
    if overall is None:
        overall = payload.get("passed") if "passed" in payload else payload.get("pass")
    _put_scalar(metrics, "pilot/overall_pass", overall)
    if isinstance(payload.get("mock"), bool):
        cfg["mock"] = payload["mock"]
    if isinstance(payload.get("device"), str):
        cfg["device"] = payload["device"]
    if isinstance(payload.get("schema_version"), str):
        cfg["schema_version"] = payload["schema_version"]

    gates = payload.get("gates") if isinstance(payload.get("gates"), Mapping) else {}
    g2 = payload.get("gate2") or payload.get("gate_2") or gates.get("gate_2")
    g3 = payload.get("gate3") or payload.get("gate_3") or gates.get("gate_3")
    g4 = payload.get("gate4") or payload.get("gate_4") or gates.get("gate_4")

    skip_compute = frozenset({"host_hours", "chip_hours", "embargo_verification"})
    for gname, gblock in (("gate2", g2), ("gate3", g3), ("gate4", g4)):
        if isinstance(gblock, Mapping):
            _flatten_numeric_dict(
                gblock, prefix=gname, target=metrics, max_depth=4, skip_keys=skip_compute
            )

    bench = payload.get("pilot_28_quad_benchmark")
    if not isinstance(bench, Mapping) and isinstance(g4, Mapping):
        bench = g4.get("pilot_28_quad_benchmark")
    if isinstance(bench, Mapping):
        for src_k, dst_k in (
            ("quads_evaluated", "pilot/quads_evaluated"),
            ("examples_evaluated", "pilot/examples_evaluated"),
            ("examples_per_sec", "pilot/examples_per_sec"),
            ("per_layer_intervention_ms", "pilot/per_layer_intervention_ms"),
            ("xla_compile_seconds", "pilot/xla_compile_seconds"),
            ("steady_state_runtime_seconds", "pilot/steady_state_runtime_seconds"),
            ("peak_hbm_gib_per_chip", "pilot/peak_hbm_gib_per_chip"),
            ("hbm_headroom_pct", "pilot/hbm_headroom_pct"),
            ("break_even_candidate_count_k_star", "pilot/break_even_k_star"),
        ):
            _put_scalar(metrics, dst_k, bench.get(src_k))

    for src_k, dst_k in (
        ("bf16_vs_fp32_max_abs", "pilot/bf16_vs_fp32_max_abs"),
        ("bf16_vs_fp32_rel_l2", "pilot/bf16_vs_fp32_rel_l2"),
        ("bs1_vs_batch_max_abs", "pilot/bs1_vs_batch_max_abs"),
        ("padding_invariance_max_abs", "pilot/padding_invariance_max_abs"),
        ("suffix_replay_max_abs", "pilot/suffix_replay_max_abs"),
        ("zero_perturb_replay_max_abs", "pilot/zero_perturb_replay_max_abs"),
        ("m7_outer_norm_cross_path_coupling_max_abs", "pilot/m7_outer_norm_coupling_max_abs"),
        ("m7_h1_plus_h2_parity_max_abs", "pilot/m7_h1_plus_h2_parity_max_abs"),
        ("examples_per_sec", "pilot/examples_per_sec"),
        ("peak_hbm_gib_per_chip", "pilot/peak_hbm_gib_per_chip"),
        ("break_even_candidate_count_k_star", "pilot/break_even_k_star"),
        ("break_even_edit_count", "pilot/break_even_k_star"),
    ):
        if dst_k not in metrics:
            _put_scalar(metrics, dst_k, payload.get(src_k))

    # Extract nested Phase 2 blocks (m1/m7 summaries, models, parity, VJP, projections)
    nested_blocks = (
        "parity",
        "vjp_checks",
        "throughput",
        "hbm",
        "m7_coupling",
        "m1_summary",
        "m7_summary",
        "m1",
        "m7",
        "models",
        "lens_orientation",
        "relp_vjp",
        "benchmark",
        "stage1a_compute_projections",
    )
    for nested_key in nested_blocks:
        sub = payload.get(nested_key)
        if isinstance(sub, Mapping):
            _flatten_numeric_dict(
                sub,
                prefix=f"pilot/{nested_key}",
                target=metrics,
                max_depth=4,
                skip_keys=skip_compute,
            )

    # Also pick up any other m2..m6 summary blocks if present in later stages
    for k, v in payload.items():
        kn = _normalize_key(str(k))
        if (
            kn not in nested_blocks
            and isinstance(v, Mapping)
            and _MODEL_SUMMARY_KEY_RE.fullmatch(kn)
        ):
            _flatten_numeric_dict(
                v,
                prefix=f"pilot/{kn}",
                target=metrics,
                max_depth=4,
                skip_keys=skip_compute,
            )

    embargo_ver = payload.get("embargo_verification")
    if isinstance(embargo_ver, Mapping):
        _put_scalar(metrics, "pilot/quads_count", embargo_ver.get("quads_count"))
        _put_scalar(metrics, "pilot/items_count", embargo_ver.get("items_count"))
        _put_scalar(metrics, "pilot/pairs_count", embargo_ver.get("pairs_count"))
        _put_scalar(metrics, "pilot/all_split_discovery", embargo_ver.get("all_split_discovery"))

    return cfg, metrics


def _extract_lens_fitting(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg: dict[str, Any] = {}
    metrics: dict[str, Any] = {}

    for k in ("lens_family", "endpoint", "dtype", "model_revision"):
        v = payload.get(k)
        if isinstance(v, str) and v.strip():
            cfg[k] = v.strip()
    if isinstance(payload.get("layers"), list):
        cfg["layers"] = [int(x) for x in payload["layers"] if _as_int(x) is not None]

    for src_k, dst_k in (
        ("passed", "lens/passed"),
        ("pass", "lens/passed"),
        ("orientation_cosine_mean", "lens/orientation_cosine_mean"),
        ("orientation_cosine_min", "lens/orientation_cosine_min"),
        ("finite_diff_residual_max", "lens/finite_diff_residual_max"),
        ("finite_diff_residual_mean", "lens/finite_diff_residual_mean"),
        ("relp_parity_max_abs", "lens/relp_parity_max_abs"),
        ("split_half_stability_mean", "lens/split_half_stability_mean"),
        ("split_half_stability_min", "lens/split_half_stability_min"),
        ("sec_per_doc", "lens/sec_per_doc"),
        ("n_docs", "lens/n_docs"),
        ("rank", "lens/rank"),
        ("peak_hbm_gib_per_chip", "lens/peak_hbm_gib_per_chip"),
    ):
        if dst_k not in metrics:
            _put_scalar(metrics, dst_k, payload.get(src_k))

    for nested_key in (
        "diagnostics",
        "orientation_cosines",
        "finite_diff_residuals",
        "split_half_stability",
        "per_layer",
    ):
        sub = payload.get(nested_key)
        if isinstance(sub, Mapping):
            _flatten_numeric_dict(sub, prefix=f"lens/{nested_key}", target=metrics, max_depth=3)

    return cfg, metrics


def _extract_discovery_interventions(
    payload: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg: dict[str, Any] = {}
    metrics: dict[str, Any] = {}

    for k in ("experiment", "experiment_id", "lens_family", "model_revision", "anchor_layer"):
        v = payload.get(k)
        if isinstance(v, (str, int)) and not isinstance(v, bool):
            cfg[k] = v

    for src_k, dst_k in (
        ("passed", "discovery/passed"),
        ("completed_units", "discovery/completed_units"),
        ("total_units", "discovery/total_units"),
        ("completed_examples", "discovery/completed_examples"),
        ("completed_edits", "discovery/completed_edits"),
        ("mean_kl", "discovery/mean_kl"),
        ("max_kl", "discovery/max_kl"),
        ("kl", "discovery/mean_kl"),
        ("mean_displacement", "discovery/mean_displacement"),
        ("displacement", "discovery/mean_displacement"),
        ("mean_candidate_mass", "discovery/mean_candidate_mass"),
        ("candidate_mass", "discovery/mean_candidate_mass"),
        ("clean_candidate_mass", "discovery/clean_candidate_mass"),
    ):
        if dst_k not in metrics:
            _put_scalar(metrics, dst_k, payload.get(src_k))

    cu = _as_finite_float(metrics.get("discovery/completed_units"))
    tu = _as_finite_float(metrics.get("discovery/total_units"))
    if cu is not None and tu is not None and tu > 0:
        metrics["discovery/progress_pct"] = round(100.0 * cu / tu, 4)

    for nested_key in ("aggregates", "metrics", "per_cell", "progress"):
        sub = payload.get(nested_key)
        if isinstance(sub, Mapping):
            _flatten_numeric_dict(
                sub, prefix=f"discovery/{nested_key}", target=metrics, max_depth=3
            )

    return cfg, metrics


def _extract_predictors_cpu(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg: dict[str, Any] = {}
    metrics: dict[str, Any] = {}

    for k in ("access_tier", "regime", "uncertainty_unit", "best_method", "tie_break_winner"):
        v = payload.get(k)
        if isinstance(v, str) and v.strip():
            cfg[k] = v.strip()

    for src_k, dst_k in (
        ("passed", "predictors/passed"),
        ("cv_mae_nats", "predictors/cv_mae_nats"),
        ("effective_dof", "predictors/effective_dof"),
        ("svd_design_rank", "predictors/svd_design_rank"),
        ("design_rank", "predictors/svd_design_rank"),
        ("zero_support_dropped_cols", "predictors/zero_support_dropped_cols"),
        ("condition_number", "predictors/condition_number"),
        ("rotation_null_mean_mae", "predictors/rotation_null_mean_mae"),
        ("rotation_null_p_value", "predictors/rotation_null_p_value"),
        ("null_draws", "predictors/null_draws"),
        ("holm_min_p", "predictors/holm_min_p"),
    ):
        if dst_k not in metrics:
            _put_scalar(metrics, dst_k, payload.get(src_k))

    nested_curve = payload.get("nested_curve") or payload.get("nested_budget_curve")
    if isinstance(nested_curve, Mapping):
        for k, v in nested_curve.items():
            kn = _normalize_key(str(k))
            if isinstance(v, Mapping):
                _flatten_numeric_dict(
                    v,
                    prefix=f"predictors/nested_curve/pairs_{kn}",
                    target=metrics,
                    max_depth=2,
                )
            else:
                _put_scalar(metrics, f"predictors/nested_curve/pairs_{kn}_mae", v)
    elif isinstance(nested_curve, list):
        for entry in nested_curve:
            if isinstance(entry, Mapping):
                p = _as_int(entry.get("pairs") or entry.get("pair_budget") or entry.get("n_pairs"))
                mae = entry.get("cv_mae_nats") if "cv_mae_nats" in entry else entry.get("mae")
                if p is not None:
                    _put_scalar(metrics, f"predictors/nested_curve/pairs_{p}_mae", mae)

    for nested_key in (
        "methods",
        "cv_mae_by_method",
        "design_checks",
        "rotation_summary",
        "null_summary",
    ):
        sub = payload.get(nested_key)
        if isinstance(sub, Mapping):
            _flatten_numeric_dict(
                sub, prefix=f"predictors/{nested_key}", target=metrics, max_depth=3
            )

    return cfg, metrics


def _extract_post_unblind_audit(
    payload: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg: dict[str, Any] = {}
    metrics: dict[str, Any] = {}

    for k in ("verdict", "verdict_code", "access_tier", "winner"):
        v = payload.get(k)
        if isinstance(v, str) and v.strip():
            cfg[k] = v.strip()

    for src_k, dst_k in (
        ("passed", "confirmation/passed"),
        ("primary_mae_nats", "confirmation/primary_mae_nats"),
        ("gain_vs_baseline_nats", "confirmation/gain_vs_baseline_nats"),
        ("gain_vs_baseline_pct", "confirmation/gain_vs_baseline_pct"),
        ("ci95_low_pct", "confirmation/ci95_low_pct"),
        ("ci95_high_pct", "confirmation/ci95_high_pct"),
        ("bootstrap_draws", "confirmation/bootstrap_draws"),
        ("holm11_passed", "confirmation/holm11_passed"),
        ("checks_passed", "confirmation/checks_passed"),
        ("checks_total", "confirmation/checks_total"),
    ):
        if dst_k not in metrics:
            _put_scalar(metrics, dst_k, payload.get(src_k))

    for nested_key in ("methods", "confirmation_metrics", "e3_recovery", "bootstrap"):
        sub = payload.get(nested_key)
        if isinstance(sub, Mapping):
            _flatten_numeric_dict(
                sub, prefix=f"confirmation/{nested_key}", target=metrics, max_depth=3
            )

    return cfg, metrics


_KIND_EXTRACTORS = {
    "vm_bootstrap": _extract_vm_bootstrap,
    "gate0_gate1": _extract_gate0_gate1,
    "staging": _extract_staging,
    "pilot_gates2_4": _extract_pilot_gates2_4,
    "lens_fitting": _extract_lens_fitting,
    "discovery_interventions": _extract_discovery_interventions,
    "predictors_cpu": _extract_predictors_cpu,
    "post_unblind_audit": _extract_post_unblind_audit,
}


def assert_clean_outgoing_payload(
    *,
    config: Mapping[str, Any],
    metrics: Mapping[str, Any],
    tags: Sequence[str],
    allow_post_unblind: bool,
) -> None:
    """Defense-in-depth firewall run right before any W&B ``init`` / ``log`` call."""
    assert_no_secrets_or_raw_text(config, location="outgoing_config", check_ip=True)
    assert_no_secrets_or_raw_text(metrics, location="outgoing_metrics", check_ip=True)
    assert_no_secrets_or_raw_text(list(tags), location="outgoing_tags", check_ip=True)

    for k, v in metrics.items():
        if isinstance(v, float) and not math.isfinite(v):
            raise CausalLensesTrackingError(f"Non-finite metric value for {k!r}")

    if not allow_post_unblind:
        out_indicators = detect_sealed_indicators(
            {"config": dict(config), "metrics": dict(metrics), "tags": list(tags)}
        )
        if out_indicators:
            raise EmbargoViolationError(
                "Outgoing W&B payload tripped pre-unblinding embargo firewall: "
                f"{out_indicators[:5]}"
            )


def _resolve_registered_prereg_sha(
    candidate_sha: str,
    *,
    prereg: PreregistrationContext,
    relpath: str,
    source_label: str,
) -> str:
    """Validate and normalize a candidate preregistration SHA against active or prior locks."""
    decl = candidate_sha.strip().lower()
    if decl in {prereg.lock_sha256, prereg.preregistration_md_sha256}:
        return prereg.lock_sha256
    if decl in prereg.prior_preregistration_sha256s:
        if (
            prereg.supersedes_preregistration_md_sha256 is not None
            and decl == prereg.supersedes_preregistration_md_sha256
            and prereg.supersedes_preregistration_sha256 is not None
        ):
            return prereg.supersedes_preregistration_sha256
        return decl
    raise PreregistrationLockError(
        f"Receipt {relpath} {source_label} ({decl[:12]}...) does not match "
        f"locked manifest ({prereg.lock_sha256[:12]}...) or registered prior locks"
    )


def parse_and_validate_receipt(
    path: Path,
    *,
    mirror_dir: Path,
    prereg: PreregistrationContext,
    unblinding_lock_path: Path | None = None,
    ledger: Ledger | None = None,
    mode: str | None = None,
    entity: str | None = None,
    project: str | None = None,
    legacy_receipt_locks: Mapping[str, str] | None = None,
) -> ParsedReceipt:
    """Verify checksum, privacy, preregistration, and embargo; return sanitized ParsedReceipt."""
    raw_bytes, receipt_sha = read_and_verify_sha256_sidecar(path)
    relpath = path.relative_to(mirror_dir).as_posix()

    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CausalLensesTrackingError(f"Invalid JSON in {relpath}: {exc}") from exc

    if not isinstance(payload, dict):
        raise CausalLensesTrackingError(f"Receipt {relpath} must be a JSON object")

    # 1. Fail-closed privacy & secret firewall on raw receipt
    assert_no_secrets_or_raw_text(payload, location=relpath, check_ip=False)

    # 2. Classify run kind and infer canonical coordinates (independent of lock hash)
    run_kind = classify_receipt(relpath, payload)
    stage = _infer_stage(relpath, payload, run_kind)
    model_id = _infer_model_id(relpath, payload, run_kind)
    split_scope = _infer_split_scope(payload, run_kind)
    receipt_id_raw = payload.get("receipt_id")
    if isinstance(receipt_id_raw, str) and receipt_id_raw.strip():
        receipt_id = receipt_id_raw.strip()
    else:
        receipt_id = Path(relpath).with_suffix("").as_posix()

    # 3. Resolve preregistration lock: declared hash > explicit legacy mapping > prior ledger
    #    entry (preserves pre-amendment identities for unchanged hashless receipts) > active lock
    receipt_prereg_sha = prereg.lock_sha256
    declared_prereg = payload.get("preregistration_sha256")
    if declared_prereg is not None and not isinstance(declared_prereg, str):
        raise PreregistrationLockError(
            f"Receipt {relpath} preregistration_sha256 must be a SHA-256 string"
        )
    if isinstance(declared_prereg, str) and declared_prereg.strip():
        receipt_prereg_sha = _resolve_registered_prereg_sha(
            declared_prereg,
            prereg=prereg,
            relpath=relpath,
            source_label="preregistration_sha256",
        )
    else:
        mapped_legacy: str | None = None
        if legacy_receipt_locks is not None:
            for lookup_key in (receipt_sha, relpath, receipt_id):
                cand = legacy_receipt_locks.get(lookup_key)
                if cand is not None:
                    if not isinstance(cand, str) or not cand.strip():
                        raise PreregistrationLockError(
                            f"Invalid legacy_receipt_locks entry for {relpath}: must be a SHA-256"
                        )
                    mapped_legacy = cand
                    break
        if mapped_legacy is not None:
            receipt_prereg_sha = _resolve_registered_prereg_sha(
                mapped_legacy,
                prereg=prereg,
                relpath=relpath,
                source_label="legacy_receipt_locks entry",
            )
        elif (
            ledger is not None
            and mode is not None
            and entity is not None
            and project is not None
            and prereg.prior_preregistration_sha256s
        ):
            prior_lock = ledger.find_prior_lock_sha256(
                mode,
                entity,
                project,
                run_kind=run_kind,
                stage=stage,
                model_id=model_id,
                receipt_id=receipt_id,
                receipt_sha256=receipt_sha,
                allowed_prior_sha256s=prereg.prior_preregistration_sha256s,
            )
            if prior_lock is not None:
                receipt_prereg_sha = prior_lock

    # 4. Fail-closed pre-unblinding embargo firewall
    sealed_indicators = detect_sealed_indicators(payload, relpath=relpath)
    if run_kind == "post_unblind_audit" and not sealed_indicators:
        sealed_indicators.append("run_kind:post_unblind_audit")

    approval: UnblindingApproval | None = None
    if sealed_indicators:
        if unblinding_lock_path is None:
            raise EmbargoViolationError(
                f"EMBARGO BLOCKED {relpath}: detected sealed pre-unblinding markers "
                f"{sealed_indicators[:5]}. Supply a verified --unblinding-lock receipt with "
                "unblinding_approved: true and matching SHA-256 to authorize post-unblinding."
            )
        if receipt_prereg_sha != prereg.lock_sha256:
            raise EmbargoViolationError(
                f"EMBARGO BLOCKED {relpath}: post-unblinding confirmation receipt declares "
                f"superseded preregistration_sha256 ({receipt_prereg_sha[:12]}...); "
                f"active lock ({prereg.lock_sha256[:12]}...) is required."
            )
        declared_lock_sha = payload.get("unblinding_lock_sha256")
        approval = verify_unblinding_lock(
            unblinding_lock_path,
            expected_preregistration_sha256=prereg.lock_sha256,
            receipt_sha256=receipt_sha,
            receipt_declared_lock_sha256=(
                str(declared_lock_sha) if isinstance(declared_lock_sha, str) else None
            ),
        )
        if run_kind != "post_unblind_audit":
            run_kind = "post_unblind_audit"
        split_scope = "confirmation"

    # Enforce discovery-only split scope for discovery interventions & CPU predictors
    if run_kind in {"discovery_interventions", "predictors_cpu"} and not split_scope.startswith(
        "discovery"
    ):
        raise EmbargoViolationError(
            f"EMBARGO BLOCKED {relpath}: {run_kind} requires a discovery split_scope, "
            f"got {split_scope!r}"
        )

    # 5. Extract kind-specific config & metrics + compute accounting
    kind_cfg, kind_metrics = _KIND_EXTRACTORS[run_kind](payload)
    host_hours, chip_hours, extra_compute = extract_compute_hours(payload, run_kind=run_kind)

    run_id = derive_run_id(receipt_prereg_sha, run_kind, stage, model_id, receipt_id)

    stem = _normalize_tag_token(Path(relpath).stem)
    run_name = f"clens-{stage}-{run_kind}-{model_id}-{stem}"[:120]
    group = f"causal-lenses-{stage}-{receipt_prereg_sha[:10]}"

    tags = tuple(
        dict.fromkeys(
            [
                "causal-lenses",
                _normalize_tag_token(stage),
                _normalize_tag_token(run_kind),
                _normalize_tag_token(model_id),
                _normalize_tag_token(split_scope),
            ]
        )
    )

    receipt_md_sha = (
        prereg.supersedes_preregistration_md_sha256
        if (
            receipt_prereg_sha != prereg.lock_sha256
            and prereg.supersedes_preregistration_md_sha256 is not None
        )
        else prereg.preregistration_md_sha256
    )
    config: dict[str, Any] = {
        "source": "audited-local-mirror",
        "preregistration_sha256": receipt_prereg_sha,
        "preregistration_md_sha256": receipt_md_sha,
        "registry_sha256": prereg.registry_sha256,
        "receipt_id": receipt_id,
        "receipt_relpath": relpath,
        "receipt_sha256": receipt_sha,
        "run_kind": run_kind,
        "stage": stage,
        "model_id": model_id,
        "split_scope": split_scope,
        "accelerator": "cpu" if run_kind == "predictors_cpu" else "v6e-4",
        "chips_per_host": 0 if run_kind == "predictors_cpu" else V6E_CHIPS_PER_HOST,
        **kind_cfg,
    }
    if receipt_prereg_sha != prereg.lock_sha256:
        config["active_preregistration_sha256"] = prereg.lock_sha256
    if approval is not None:
        config["unblinding_approved"] = True
        config["unblinding_lock_sha256"] = approval.lock_sha256
        config["unblinding_approved_by"] = approval.approved_by

    metrics: dict[str, Any] = {
        "meta/preregistration_sha256": receipt_prereg_sha,
        "meta/receipt_sha256": receipt_sha,
        "meta/split_scope": split_scope,
        "compute/host_hours": host_hours,
        "compute/chip_hours": chip_hours,
        **extra_compute,
        **kind_metrics,
    }
    if approval is not None:
        metrics["meta/unblinding_lock_sha256"] = approval.lock_sha256

    expected_prefixes = REQUIRED_METRIC_PREFIXES[run_kind]
    if not any(k.startswith(expected_prefixes) for k in metrics):
        metrics[f"{expected_prefixes[0]}ingested"] = 1

    # 6. Defense-in-depth outgoing payload check (zero IPs, zero secrets, zero embargo leakage)
    assert_clean_outgoing_payload(
        config=config,
        metrics=metrics,
        tags=tags,
        allow_post_unblind=(approval is not None),
    )

    return ParsedReceipt(
        path=path,
        relpath=relpath,
        receipt_id=receipt_id,
        receipt_sha256=receipt_sha,
        run_kind=run_kind,
        stage=stage,
        model_id=model_id,
        split_scope=split_scope,
        run_id=run_id,
        run_name=run_name,
        group=group,
        tags=tags,
        config=config,
        metrics=metrics,
        host_hours=host_hours,
        chip_hours=chip_hours,
        preregistration_sha256=receipt_prereg_sha,
        unblinding_lock_sha256=approval.lock_sha256 if approval is not None else None,
    )


def discover_receipt_paths(
    mirror_dir: Path,
    *,
    unblinding_lock_path: Path | None = None,
) -> list[Path]:
    """Deterministically discover all candidate ``*.json`` receipt files under ``mirror_dir``."""
    if not mirror_dir.is_dir():
        return []
    lock_resolved = unblinding_lock_path.resolve() if unblinding_lock_path is not None else None
    found: list[Path] = []
    for path in sorted(mirror_dir.rglob("*.json")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(mirror_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if lock_resolved is not None and path.resolve() == lock_resolved:
            continue
        found.append(path)
    return found


@contextmanager
def observer_lock(lock_path: Path) -> Iterator[Path]:
    """Acquire non-blocking exclusive ``flock`` so two observers can never race."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise ObserverLockError(
            f"Another Causal Lenses W&B observer already holds lock {lock_path}"
        ) from exc
    os.ftruncate(fd, 0)
    os.lseek(fd, 0, os.SEEK_SET)
    banner = f"pid={os.getpid()} acquired_utc={_utc_now_iso()}\n".encode()
    os.write(fd, banner)
    os.fsync(fd)
    try:
        yield lock_path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


class Ledger:
    """Atomic local ledger (``.tracking/causal_lenses_ledger.json``) for idempotent W&B syncing."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema_version": LEDGER_SCHEMA_VERSION, "runs": {}}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("runs"), dict):
            raise CausalLensesTrackingError(f"Corrupt ledger file: {self.path}")
        return raw

    @staticmethod
    def key(mode: str, entity: str, project: str, run_id: str) -> str:
        return f"{mode}:{entity}/{project}:{run_id}"

    def get(self, mode: str, entity: str, project: str, run_id: str) -> dict[str, Any] | None:
        entry = self._data["runs"].get(self.key(mode, entity, project, run_id))
        return dict(entry) if isinstance(entry, dict) else None

    def is_synced(
        self, mode: str, entity: str, project: str, run_id: str, receipt_sha256: str
    ) -> bool:
        entry = self.get(mode, entity, project, run_id)
        return (
            entry is not None
            and entry.get("status") == "synced"
            and entry.get("receipt_sha256") == receipt_sha256
        )

    def entries_for_destination(self, mode: str, entity: str, project: str) -> list[dict[str, Any]]:
        prefix = f"{mode}:{entity}/{project}:"
        return [
            dict(val)
            for k, val in sorted(self._data["runs"].items())
            if k.startswith(prefix) and isinstance(val, dict)
        ]

    def find_prior_lock_sha256(
        self,
        mode: str,
        entity: str,
        project: str,
        *,
        run_kind: str,
        stage: str,
        model_id: str,
        receipt_id: str,
        receipt_sha256: str,
        allowed_prior_sha256s: AbstractSet[str],
    ) -> str | None:
        """Look up the original prior lock for an already-synced hashless receipt."""
        if not allowed_prior_sha256s:
            return None
        matches: set[str] = set()
        for entry in self.entries_for_destination(mode, entity, project):
            if entry.get("status") != "synced":
                continue
            if entry.get("receipt_sha256") != receipt_sha256:
                continue
            raw_prior = entry.get("preregistration_sha256")
            if not isinstance(raw_prior, str) or not raw_prior.strip():
                continue
            prior_sha = raw_prior.strip().lower()
            if prior_sha not in allowed_prior_sha256s:
                continue
            expected_run_id = derive_run_id(prior_sha, run_kind, stage, model_id, receipt_id)
            if entry.get("run_id") == expected_run_id:
                matches.add(prior_sha)
        if len(matches) > 1:
            raise PreregistrationLockError(
                f"Ambiguous prior preregistration lock entries in ledger for receipt_id="
                f"{receipt_id!r} ({receipt_sha256[:12]}...): {sorted(matches)}"
            )
        return next(iter(matches)) if matches else None

    def record_synced(
        self,
        *,
        mode: str,
        entity: str,
        project: str,
        parsed: ParsedReceipt,
        url: str,
        step: int,
    ) -> None:
        k = self.key(mode, entity, project, parsed.run_id)
        self._data["runs"][k] = {
            "status": "synced",
            "run_id": parsed.run_id,
            "run_name": parsed.run_name,
            "group": parsed.group,
            "mode": mode,
            "entity": entity,
            "project": project,
            "run_kind": parsed.run_kind,
            "stage": parsed.stage,
            "model_id": parsed.model_id,
            "split_scope": parsed.split_scope,
            "receipt_id": parsed.receipt_id,
            "receipt_relpath": parsed.relpath,
            "receipt_sha256": parsed.receipt_sha256,
            "preregistration_sha256": parsed.preregistration_sha256,
            "unblinding_lock_sha256": parsed.unblinding_lock_sha256,
            "host_hours": parsed.host_hours,
            "chip_hours": parsed.chip_hours,
            "url": url,
            "step": step,
            "logged_keys": sorted(parsed.metrics.keys()),
            "synced_at_utc": _utc_now_iso(),
        }
        _atomic_write_json(self.path, self._data, mode=0o600)


def sync_receipt(
    parsed: ParsedReceipt,
    *,
    mode: str,
    entity: str,
    project: str,
    ledger: Ledger,
    store_dir: Path | None = None,
) -> bool:
    """Log one validated ``ParsedReceipt`` to W&B idempotently; return True if uploaded."""
    if mode == "disabled" or int(os.environ.get("RANK", "0")) != 0:
        return False

    if ledger.is_synced(mode, entity, project, parsed.run_id, parsed.receipt_sha256):
        return False

    existing = ledger.get(mode, entity, project, parsed.run_id)
    next_step = (
        int(existing["step"]) + 1 if existing and isinstance(existing.get("step"), int) else 0
    )

    assert_clean_outgoing_payload(
        config=parsed.config,
        metrics=parsed.metrics,
        tags=parsed.tags,
        allow_post_unblind=(parsed.unblinding_lock_sha256 is not None),
    )

    import wandb

    wandb_dir = store_dir if store_dir is not None else _runtime.STORE
    wandb_dir.mkdir(parents=True, exist_ok=True)
    extra_tags = [s.strip() for s in os.getenv("WANDB_TAGS", "").split(",") if s.strip()]
    tags = list(dict.fromkeys([*parsed.tags, *extra_tags]))

    flags = wandb.Settings(
        console="off",
        disable_git=True,
        disable_code=True,
        save_code=False,
        x_disable_stats=True,
        x_disable_meta=True,
        x_disable_machine_info=True,
        silent=True,
        init_timeout=45,
    )
    run = wandb.init(
        name=os.getenv("WANDB_NAME") or parsed.run_name,
        job_type=parsed.run_kind,
        group=os.getenv("WANDB_GROUP") or parsed.group,
        project=project,
        entity=entity or None,
        tags=tags,
        id=parsed.run_id,
        resume="allow" if mode == "online" else None,
        mode=mode,
        settings=flags,
        dir=str(wandb_dir),
        config=parsed.config,
    )
    finished = False
    try:
        run.log(parsed.metrics, step=next_step)
        run.summary["tracking/complete"] = True
        run.summary["meta/preregistration_sha256"] = parsed.preregistration_sha256
        run.summary["meta/receipt_sha256"] = parsed.receipt_sha256
        run.summary["meta/split_scope"] = parsed.split_scope
        run.summary["compute/host_hours"] = parsed.host_hours
        run.summary["compute/chip_hours"] = parsed.chip_hours
        url = str(getattr(run, "url", "") or "") if mode == "online" else ""
        run.finish()
        finished = True
    except BaseException:
        if not finished:
            with contextlib.suppress(Exception):
                run.finish(exit_code=1)
        raise

    ledger.record_synced(
        mode=mode,
        entity=entity or None,
        project=project,
        parsed=parsed,
        url=url,
        step=next_step,
    )
    return True


def inspect_mirror(
    mirror_dir: Path,
    *,
    prereg: PreregistrationContext,
    ledger: Ledger,
    mode: str,
    entity: str,
    project: str,
    unblinding_lock_path: Path | None = None,
    legacy_receipt_locks: Mapping[str, str] | None = None,
) -> list[ReceiptStatusEntry]:
    """Dry-run inventory of discovered receipts, SHA-256, privacy, embargo, and sync state."""
    entries: list[ReceiptStatusEntry] = []
    for path in discover_receipt_paths(mirror_dir, unblinding_lock_path=unblinding_lock_path):
        relpath = path.relative_to(mirror_dir).as_posix()
        try:
            parsed = parse_and_validate_receipt(
                path,
                mirror_dir=mirror_dir,
                prereg=prereg,
                unblinding_lock_path=unblinding_lock_path,
                ledger=ledger,
                mode=mode,
                entity=entity or None,
                project=project,
                legacy_receipt_locks=legacy_receipt_locks,
            )
        except ChecksumError as exc:
            entries.append(
                ReceiptStatusEntry(
                    relpath=relpath,
                    run_kind=None,
                    stage=None,
                    model_id=None,
                    split_scope=None,
                    run_id=None,
                    checksum_status=exc.status,
                    privacy_status="unchecked",
                    embargo_status="unchecked",
                    sync_status="blocked_checksum",
                    host_hours=None,
                    chip_hours=None,
                    detail=str(exc),
                )
            )
            continue
        except PrivacyViolationError as exc:
            entries.append(
                ReceiptStatusEntry(
                    relpath=relpath,
                    run_kind=None,
                    stage=None,
                    model_id=None,
                    split_scope=None,
                    run_id=None,
                    checksum_status="verified",
                    privacy_status="blocked",
                    embargo_status="unchecked",
                    sync_status="blocked_privacy",
                    host_hours=None,
                    chip_hours=None,
                    detail=str(exc),
                )
            )
            continue
        except EmbargoViolationError as exc:
            entries.append(
                ReceiptStatusEntry(
                    relpath=relpath,
                    run_kind=None,
                    stage=None,
                    model_id=None,
                    split_scope="sealed",
                    run_id=None,
                    checksum_status="verified",
                    privacy_status="ok",
                    embargo_status="blocked",
                    sync_status="blocked_embargo",
                    host_hours=None,
                    chip_hours=None,
                    detail=str(exc),
                )
            )
            continue
        except CausalLensesTrackingError as exc:
            entries.append(
                ReceiptStatusEntry(
                    relpath=relpath,
                    run_kind=None,
                    stage=None,
                    model_id=None,
                    split_scope=None,
                    run_id=None,
                    checksum_status="verified",
                    privacy_status="ok",
                    embargo_status="unknown",
                    sync_status="error",
                    host_hours=None,
                    chip_hours=None,
                    detail=str(exc),
                )
            )
            continue

        existing = ledger.get(mode, entity, project, parsed.run_id)
        if existing is not None and existing.get("receipt_sha256") == parsed.receipt_sha256:
            sync_status = "synced"
        elif existing is not None:
            sync_status = "updated_pending"
        else:
            sync_status = "pending"

        embargo_status = (
            "approved_post_unblind" if parsed.unblinding_lock_sha256 is not None else "ok"
        )
        entries.append(
            ReceiptStatusEntry(
                relpath=relpath,
                run_kind=parsed.run_kind,
                stage=parsed.stage,
                model_id=parsed.model_id,
                split_scope=parsed.split_scope,
                run_id=parsed.run_id,
                checksum_status="verified",
                privacy_status="ok",
                embargo_status=embargo_status,
                sync_status=sync_status,
                host_hours=parsed.host_hours,
                chip_hours=parsed.chip_hours,
                detail="",
            )
        )
    return entries


def _backfill_pass(
    mirror_dir: Path,
    *,
    prereg: PreregistrationContext,
    ledger: Ledger,
    mode: str,
    entity: str,
    project: str,
    store_dir: Path | None = None,
    unblinding_lock_path: Path | None = None,
    legacy_receipt_locks: Mapping[str, str] | None = None,
    skip_incomplete: bool = False,
    fail_fast: bool = True,
) -> BackfillResult:
    synced: list[str] = []
    already_synced: list[str] = []
    skipped_incomplete: list[str] = []
    errors: list[dict[str, str]] = []

    for path in discover_receipt_paths(mirror_dir, unblinding_lock_path=unblinding_lock_path):
        relpath = path.relative_to(mirror_dir).as_posix()
        try:
            parsed = parse_and_validate_receipt(
                path,
                mirror_dir=mirror_dir,
                prereg=prereg,
                unblinding_lock_path=unblinding_lock_path,
                ledger=ledger,
                mode=mode,
                entity=entity or None,
                project=project,
                legacy_receipt_locks=legacy_receipt_locks,
            )
        except ChecksumError as exc:
            if skip_incomplete and exc.status == "missing_sidecar":
                skipped_incomplete.append(relpath)
                continue
            errors.append(
                {"relpath": relpath, "error_type": type(exc).__name__, "detail": str(exc)}
            )
            if fail_fast:
                raise
            continue
        except (
            PrivacyViolationError,
            EmbargoViolationError,
            PreregistrationLockError,
            CausalLensesTrackingError,
        ) as exc:
            errors.append(
                {"relpath": relpath, "error_type": type(exc).__name__, "detail": str(exc)}
            )
            if fail_fast:
                raise
            continue

        if ledger.is_synced(mode, entity, project, parsed.run_id, parsed.receipt_sha256):
            already_synced.append(relpath)
            continue

        uploaded = sync_receipt(
            parsed,
            mode=mode,
            entity=entity or None,
            project=project,
            ledger=ledger,
            store_dir=store_dir,
        )
        if uploaded:
            synced.append(relpath)
        else:
            already_synced.append(relpath)

    return BackfillResult(
        synced=tuple(synced),
        already_synced=tuple(already_synced),
        skipped_incomplete=tuple(skipped_incomplete),
        errors=tuple(errors),
    )


def run_backfill(
    mirror_dir: Path,
    *,
    prereg: PreregistrationContext,
    ledger_path: Path,
    lock_path: Path,
    mode: str,
    entity: str,
    project: str,
    store_dir: Path | None = None,
    unblinding_lock_path: Path | None = None,
    legacy_receipt_locks: Mapping[str, str] | None = None,
    skip_incomplete: bool = False,
    fail_fast: bool = True,
) -> BackfillResult:
    """One-shot SHA-256-verified backfill under the single-observer lockfile."""
    if not mirror_dir.is_dir():
        raise CausalLensesTrackingError(f"Mirror directory not found: {mirror_dir}")
    with observer_lock(lock_path):
        ledger = Ledger(ledger_path)
        return _backfill_pass(
            mirror_dir,
            prereg=prereg,
            ledger=ledger,
            mode=mode,
            entity=entity or None,
            project=project,
            store_dir=store_dir,
            unblinding_lock_path=unblinding_lock_path,
            legacy_receipt_locks=legacy_receipt_locks,
            skip_incomplete=skip_incomplete,
            fail_fast=fail_fast,
        )


def run_watch(
    mirror_dir: Path,
    *,
    prereg: PreregistrationContext,
    ledger_path: Path,
    lock_path: Path,
    mode: str,
    entity: str,
    project: str,
    interval: float = 30.0,
    max_cycles: int | None = None,
    store_dir: Path | None = None,
    unblinding_lock_path: Path | None = None,
    legacy_receipt_locks: Mapping[str, str] | None = None,
) -> list[BackfillResult]:
    """Continuous single-observer watch loop for live Causal Lenses runs."""
    if interval < 0:
        raise ValueError("interval must be non-negative")

    stop_requested = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    in_main_thread = True
    try:
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)
    except ValueError:  # pragma: no cover - non-main thread
        in_main_thread = False

    results: list[BackfillResult] = []
    try:
        with observer_lock(lock_path):
            ledger = Ledger(ledger_path)
            cycle = 0
            while not stop_requested:
                cycle += 1
                if mirror_dir.is_dir():
                    res = _backfill_pass(
                        mirror_dir,
                        prereg=prereg,
                        ledger=ledger,
                        mode=mode,
                        entity=entity or None,
                        project=project,
                        store_dir=store_dir,
                        unblinding_lock_path=unblinding_lock_path,
                        legacy_receipt_locks=legacy_receipt_locks,
                        skip_incomplete=True,
                        fail_fast=False,
                    )
                    results.append(res)
                    for rel in res.synced:
                        print(f"[watch] synced {rel}", flush=True)
                    for err in res.errors:
                        print(
                            f"[watch] REJECTED {err['relpath']} ({err['error_type']}): "
                            f"{err['detail']}",
                            file=sys.stderr,
                            flush=True,
                        )
                if max_cycles is not None and cycle >= max_cycles:
                    break
                if stop_requested:
                    break
                time.sleep(interval)
    finally:
        if in_main_thread:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
    return results


def _hosted_metric_matches(actual: Any, expected: Any) -> bool:
    """Compare one hosted W&B metric value against its expected receipt scalar."""
    if isinstance(expected, str):
        return isinstance(actual, str) and actual == expected
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, int):
        if isinstance(actual, bool):
            return expected in (0, 1) and int(actual) == expected
        actual_num = _as_finite_float(actual)
        return actual_num is not None and math.isclose(
            actual_num, float(expected), rel_tol=1e-6, abs_tol=1e-6
        )
    if isinstance(expected, float):
        actual_num = _as_finite_float(actual)
        return actual_num is not None and math.isclose(
            actual_num, expected, rel_tol=1e-6, abs_tol=1e-6
        )
    return bool(actual == expected)


def _read_hosted_logged_fields(run: Any) -> dict[str, Any]:
    """Read logged fields from W&B run history, handling empty summary projections cleanly."""
    history = run.history(samples=5000, pandas=False)
    logged: dict[str, Any] = {}
    for row in history:
        if not isinstance(row, Mapping):
            continue
        for k, v in row.items():
            if not str(k).startswith("_") and v is not None:
                logged[str(k)] = v
    if not logged:
        summary = getattr(run, "summary", None)
        if isinstance(summary, Mapping):
            for k, v in summary.items():
                if not str(k).startswith("_") and v is not None:
                    logged[str(k)] = v
    return logged


def run_verify(
    mirror_dir: Path,
    *,
    prereg: PreregistrationContext,
    ledger_path: Path,
    mode: str,
    entity: str,
    project: str,
    verified_output_path: Path | None = None,
    unblinding_lock_path: Path | None = None,
    legacy_receipt_locks: Mapping[str, str] | None = None,
    api_client: Any | None = None,
) -> list[dict[str, Any]]:
    """Verify hosted W&B run histories match audited local receipts and ledger."""
    if mode != "online" and api_client is None:
        raise VerificationError(
            "Verification requires online mode (WANDB_MODE=online + WANDB_API_KEY)"
        )
    if not mirror_dir.is_dir():
        raise VerificationError(f"Mirror directory not found: {mirror_dir}")

    if api_client is None:
        import wandb

        api_client = wandb.Api(timeout=45)

    namespace = entity or getattr(api_client, "default_entity", "") or "default"
    ledger = Ledger(ledger_path)

    expected_receipts: list[ParsedReceipt] = []
    for path in discover_receipt_paths(mirror_dir, unblinding_lock_path=unblinding_lock_path):
        expected_receipts.append(
            parse_and_validate_receipt(
                path,
                mirror_dir=mirror_dir,
                prereg=prereg,
                unblinding_lock_path=unblinding_lock_path,
                ledger=ledger,
                mode=mode,
                entity=entity or None,
                project=project,
                legacy_receipt_locks=legacy_receipt_locks,
            )
        )
    if not expected_receipts:
        raise VerificationError(f"No verified receipts found in {mirror_dir}")

    verified_entries: list[dict[str, Any]] = []
    for parsed in expected_receipts:
        if not ledger.is_synced(mode, entity, project, parsed.run_id, parsed.receipt_sha256):
            raise VerificationError(
                f"Receipt {parsed.relpath} ({parsed.run_id}) is not synced in ledger {ledger_path}"
            )
        run_path = f"{namespace}/{project}/{parsed.run_id}"
        run = api_client.run(run_path)
        if getattr(run, "state", None) != "finished":
            raise VerificationError(
                f"Hosted run {run_path} is not finished (state={getattr(run, 'state', None)!r})"
            )
        logged = _read_hosted_logged_fields(run)
        if not logged:
            raise VerificationError(f"Hosted run {run_path} has empty history and summary")

        if logged.get("meta/preregistration_sha256") != parsed.preregistration_sha256:
            raise VerificationError(
                f"Hosted run {run_path} meta/preregistration_sha256 mismatch: "
                f"got {logged.get('meta/preregistration_sha256')!r}"
            )
        if logged.get("meta/receipt_sha256") != parsed.receipt_sha256:
            raise VerificationError(
                f"Hosted run {run_path} meta/receipt_sha256 mismatch: "
                f"got {logged.get('meta/receipt_sha256')!r}, expected {parsed.receipt_sha256!r}"
            )
        if logged.get("meta/split_scope") != parsed.split_scope:
            raise VerificationError(
                f"Hosted run {run_path} meta/split_scope mismatch: "
                f"got {logged.get('meta/split_scope')!r}, expected {parsed.split_scope!r}"
            )

        for metric_key, expected_val in sorted(parsed.metrics.items()):
            if metric_key not in logged:
                raise VerificationError(
                    f"Hosted run {run_path} missing expected metric {metric_key!r}"
                )
            actual_val = logged[metric_key]
            if not _hosted_metric_matches(actual_val, expected_val):
                raise VerificationError(
                    f"Hosted run {run_path} {metric_key} mismatch: "
                    f"got {actual_val!r}, expected {expected_val!r}"
                )

        req_prefixes = REQUIRED_METRIC_PREFIXES[parsed.run_kind]
        if not any(k.startswith(req_prefixes) for k in logged):
            raise VerificationError(
                f"Hosted run {run_path} missing required {req_prefixes} metrics "
                f"for {parsed.run_kind}"
            )

        verified_entries.append(
            {
                "run_id": parsed.run_id,
                "run_name": parsed.run_name,
                "run_kind": parsed.run_kind,
                "stage": parsed.stage,
                "model_id": parsed.model_id,
                "split_scope": parsed.split_scope,
                "receipt_relpath": parsed.relpath,
                "receipt_sha256": parsed.receipt_sha256,
                "preregistration_sha256": parsed.preregistration_sha256,
                "host_hours": parsed.host_hours,
                "chip_hours": parsed.chip_hours,
                "url": str(getattr(run, "url", "") or ""),
                "fields": len(logged),
                "verified_at_utc": _utc_now_iso(),
            }
        )

    out_path = (
        verified_output_path
        if verified_output_path is not None
        else _runtime.STORE / DEFAULT_VERIFIED_FILENAME
    )
    _atomic_write_json(out_path, verified_entries, mode=0o600)
    return verified_entries


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mirror-dir",
        type=Path,
        default=DEFAULT_MIRROR_DIR,
        help=f"Audited local mirror directory (default: {DEFAULT_MIRROR_DIR})",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help="Path to local idempotency ledger JSON (default: .tracking/causal_lenses_ledger.json)",
    )
    parser.add_argument(
        "--lock-file",
        type=Path,
        default=None,
        help="Path to single-observer lockfile (default: .tracking/causal_lenses_watch.lock)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional path to Workstation .env file (default: <repo>/.env)",
    )
    parser.add_argument(
        "--prereg-lock",
        type=Path,
        default=None,
        help="Path to locked preregistration_lock.json",
    )
    parser.add_argument(
        "--unblinding-lock",
        type=Path,
        default=None,
        help=(
            "Optional verified post-unblinding approval manifest (required for confirmation/111/E3)"
        ),
    )
    parser.add_argument("--project", type=str, default=None, help="Override W&B project")
    parser.add_argument("--entity", type=str, default=None, help="Override W&B entity")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tracking/causal_lenses.py",
        description="Workstation-only Causal Lenses W&B mirror observer, backfiller, and verifier.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_backfill = sub.add_parser("backfill", help="One-shot SHA-256-verified backfill")
    _add_common_args(p_backfill)
    p_backfill.add_argument(
        "--skip-incomplete",
        action="store_true",
        help="Skip receipts still missing a .sha256 sidecar instead of failing",
    )

    p_watch = sub.add_parser("watch", help="Continuous single-observer mirror watcher")
    _add_common_args(p_watch)
    p_watch.add_argument(
        "--interval",
        type=float,
        default=30.0,
        help="Polling interval in seconds (default: 30)",
    )
    p_watch.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional bounded cycle count before clean exit",
    )

    p_verify = sub.add_parser("verify", help="Verify hosted W&B run histories match local receipts")
    _add_common_args(p_verify)
    p_verify.add_argument(
        "--verified-out",
        type=Path,
        default=None,
        help="Path to write verified run summary JSON (default: .tracking/causal_lenses_verified.json)",
    )

    p_status = sub.add_parser("status", help="Dry-run inventory of mirror receipts and sync status")
    _add_common_args(p_status)

    return parser


def _format_status_table(
    entries: Sequence[ReceiptStatusEntry],
    *,
    mode: str,
    entity: str,
    project: str,
    mirror_dir: Path,
    prereg: PreregistrationContext,
) -> str:
    lines = [
        f"Causal Lenses W&B Observer Status — target={entity or 'default'}/{project} mode={mode}",
        f"Mirror: {mirror_dir}",
        f"Preregistration lock SHA-256: {prereg.lock_sha256}",
        "",
    ]
    if not entries:
        lines.append("No receipt JSON files discovered.")
        return "\n".join(lines)

    header = (
        f"{'RECEIPT':42} {'KIND':23} {'STAGE':14} {'MODEL':11} "
        f"{'SHA256':17} {'EMBARGO':12} {'SYNC':16} {'HOST_H':8} {'CHIP_H':8}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for e in entries:
        hh = f"{e.host_hours:.3f}" if e.host_hours is not None else "-"
        ch = f"{e.chip_hours:.3f}" if e.chip_hours is not None else "-"
        lines.append(
            f"{e.relpath[:42]:42} {(e.run_kind or '-')[:23]:23} {(e.stage or '-')[:14]:14} "
            f"{(e.model_id or '-')[:11]:11} {e.checksum_status[:17]:17} "
            f"{e.embargo_status[:12]:12} {e.sync_status[:16]:16} {hh:>8} {ch:>8}"
        )
        if e.detail:
            lines.append(f"  -> {e.detail}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    ledger_path = (
        args.ledger if args.ledger is not None else _runtime.STORE / DEFAULT_LEDGER_FILENAME
    )
    lock_path = (
        args.lock_file if args.lock_file is not None else _runtime.STORE / DEFAULT_LOCK_FILENAME
    )

    try:
        mode, project, entity = load_wandb_settings(
            env_path=args.env_file,
            project_override=args.project,
            entity_override=args.entity,
        )
        prereg = load_preregistration_lock(args.prereg_lock)

        if args.command == "status":
            ledger = Ledger(ledger_path)
            entries = inspect_mirror(
                args.mirror_dir,
                prereg=prereg,
                ledger=ledger,
                mode=mode,
                entity=entity or None,
                project=project,
                unblinding_lock_path=args.unblinding_lock,
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "destination": f"{entity}/{project}" if entity else project,
                            "mode": mode,
                            "mirror_dir": str(args.mirror_dir),
                            "preregistration_sha256": prereg.lock_sha256,
                            "entries": [dataclasses.asdict(e) for e in entries],
                        },
                        indent=2,
                    )
                )
            else:
                print(
                    _format_status_table(
                        entries,
                        mode=mode,
                        entity=entity or None,
                        project=project,
                        mirror_dir=args.mirror_dir,
                        prereg=prereg,
                    )
                )
            return 0

        if args.command == "backfill":
            res = run_backfill(
                args.mirror_dir,
                prereg=prereg,
                ledger_path=ledger_path,
                lock_path=lock_path,
                mode=mode,
                entity=entity or None,
                project=project,
                unblinding_lock_path=args.unblinding_lock,
                skip_incomplete=args.skip_incomplete,
                fail_fast=True,
            )
            if args.json:
                print(json.dumps(dataclasses.asdict(res), indent=2))
            else:
                print(
                    f"Backfill complete ({entity}/{project}, mode={mode}): "
                    f"synced={len(res.synced)}, already_synced={len(res.already_synced)}, "
                    f"skipped_incomplete={len(res.skipped_incomplete)}, errors={len(res.errors)}"
                )
            return 0

        if args.command == "watch":
            cycles = run_watch(
                args.mirror_dir,
                prereg=prereg,
                ledger_path=ledger_path,
                lock_path=lock_path,
                mode=mode,
                entity=entity or None,
                project=project,
                interval=args.interval,
                max_cycles=args.max_cycles,
                unblinding_lock_path=args.unblinding_lock,
            )
            if args.json:
                print(json.dumps([dataclasses.asdict(c) for c in cycles], indent=2))
            return 0

        if args.command == "verify":
            verified = run_verify(
                args.mirror_dir,
                prereg=prereg,
                ledger_path=ledger_path,
                mode=mode,
                entity=entity or None,
                project=project,
                verified_output_path=args.verified_out,
                unblinding_lock_path=args.unblinding_lock,
            )
            if args.json:
                print(json.dumps(verified, indent=2))
            else:
                print(f"Verified {len(verified)} finished runs in {entity}/{project}")
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except (CausalLensesTrackingError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
