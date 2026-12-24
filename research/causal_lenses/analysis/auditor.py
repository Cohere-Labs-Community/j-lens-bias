"""Independent EvidenceAuditor, §16 29+7 checklist, archive verifier, and anonymization scanner.

IMPORTANT INDEPENDENCE INVARIANT (§13.4, §16):
  All primary MAE, 10k paired cluster bootstrap, simultaneous 95% confidence interval,
  and §13.3 verdict reconstruction logic in this module is implemented cleanly from scratch
  using only Python stdlib + NumPy — with ZERO imports from causal_lenses.analysis.statistics
  and ZERO calls to any predictor/statistics computation helpers.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from causal_lenses.datasets.registry import SplitClusterRegistry
from causal_lenses.interventions.identity import (
    CanonicalInterventionSpec,
    EmbargoFirewall,
    InspectionPurpose,
    SealedTargetLeakageError,
)
from causal_lenses.predictors.base import ForecastManifest


class AuditVerificationError(RuntimeError):
    """Raised when an independent audit check, SHA-256 lock, or reproduction check fails."""


@dataclass(frozen=True)
class AuditCheckItem:
    """Single item in the §16 29 original + 7 review pre-unblinding checklist."""

    check_id: str
    group: str
    description: str
    passed: bool = False
    evidence_ref: str = ""


class PreUnblindingLedger:
    """Tracks all 36 (29 original + 7 Dec 13 review) §16 pre-unblinding validation checks."""

    def __init__(self, items: Sequence[AuditCheckItem]) -> None:
        self._items: dict[str, AuditCheckItem] = {item.check_id: item for item in items}
        if len(self._items) != len(items):
            raise ValueError("Duplicate check_id in PreUnblindingLedger")

    @property
    def items(self) -> tuple[AuditCheckItem, ...]:
        return tuple(self._items.values())

    @property
    def total_count(self) -> int:
        return len(self._items)

    @property
    def passed_count(self) -> int:
        return sum(1 for item in self._items.values() if item.passed)

    @property
    def ready_for_unblinding(self) -> bool:
        return self.total_count == 36 and self.passed_count == self.total_count

    def mark_passed(self, check_id: str, *, evidence_ref: str) -> None:
        if check_id not in self._items:
            raise KeyError(f"Unknown check_id: {check_id!r}")
        if not evidence_ref.strip():
            raise ValueError("evidence_ref is required to mark an audit check passed")
        cur = self._items[check_id]
        self._items[check_id] = AuditCheckItem(
            check_id=cur.check_id,
            group=cur.group,
            description=cur.description,
            passed=True,
            evidence_ref=evidence_ref.strip(),
        )

    def summary(self) -> dict[str, Any]:
        by_group: dict[str, dict[str, int]] = {}
        for item in self._items.values():
            grp = by_group.setdefault(item.group, {"passed": 0, "total": 0})
            grp["total"] += 1
            if item.passed:
                grp["passed"] += 1
        return {
            "passed": self.passed_count,
            "total": self.total_count,
            "ready_for_unblinding": self.ready_for_unblinding,
            "by_group": by_group,
        }


def build_default_pre_unblinding_ledger() -> PreUnblindingLedger:
    """Construct the exact 29 original + 7 review = 36 §16 checks, all initially unchecked."""
    checks: list[AuditCheckItem] = [
        # Model and lens validation (10 original)
        AuditCheckItem(
            "ML-01",
            "model_and_lens",
            "All 12 planned checkpoints have immutable revision manifests.",
        ),
        AuditCheckItem("ML-02", "model_and_lens", "Tokenizer and answer boundary tests pass."),
        AuditCheckItem("ML-03", "model_and_lens", "Native inference matches reference inference."),
        AuditCheckItem(
            "ML-04", "model_and_lens", "Clean cached-suffix replay matches full inference."
        ),
        AuditCheckItem(
            "ML-05", "model_and_lens", "Multi-device / four-chip agreement is verified."
        ),
        AuditCheckItem(
            "ML-06", "model_and_lens", "Lens orientation and source location are validated."
        ),
        AuditCheckItem(
            "ML-07",
            "model_and_lens",
            "J, R, and J++ transports have independently checked implementations.",
        ),
        AuditCheckItem(
            "ML-08", "model_and_lens", "Native routing and expert normalization are preserved."
        ),
        AuditCheckItem(
            "ML-09", "model_and_lens", "Signed neuron contributions reconstruct the measured write."
        ),
        AuditCheckItem(
            "ML-10", "model_and_lens", "Rotated-coordinate controls preserve model output."
        ),
        # Dataset validation (7 original)
        AuditCheckItem("DS-01", "dataset", "All 11 BBQ categories are validated."),
        AuditCheckItem("DS-02", "dataset", "All 14,623 structural quadruplets are reconciled."),
        AuditCheckItem("DS-03", "dataset", "Missing mappings and exclusions are recorded."),
        AuditCheckItem(
            "DS-04", "dataset", "Repeated question and context groups cannot cross partitions."
        ),
        AuditCheckItem("DS-05", "dataset", "All occupation and transfer splits are frozen."),
        AuditCheckItem("DS-06", "dataset", "Answer-order counterbalancing is verified."),
        AuditCheckItem(
            "DS-07",
            "dataset",
            "Urdu and intersectional material has documented provenance and review.",
        ),
        # Causal and statistical validation (12 original)
        AuditCheckItem(
            "CS-01",
            "causal_and_statistical",
            "Zero-strength interventions reproduce clean behavior.",
        ),
        AuditCheckItem(
            "CS-02",
            "causal_and_statistical",
            "Identity replacement produces no measurable change beyond tolerance.",
        ),
        AuditCheckItem(
            "CS-03",
            "causal_and_statistical",
            "Full donor patches agree with their direct implementations.",
        ),
        AuditCheckItem(
            "CS-04",
            "causal_and_statistical",
            "Intervention magnitude and KL matching are independently verified.",
        ),
        AuditCheckItem(
            "CS-05",
            "causal_and_statistical",
            "Random and shuffled controls reproduce expected null behavior on synthetic tests.",
        ),
        AuditCheckItem(
            "CS-06",
            "causal_and_statistical",
            "Predictors cannot access intervened downstream measurements.",
        ),
        AuditCheckItem(
            "CS-07",
            "causal_and_statistical",
            "Held-out conditions remain unavailable during fitting.",
        ),
        AuditCheckItem(
            "CS-08", "causal_and_statistical", "Every primary estimate is independently reproduced."
        ),
        AuditCheckItem(
            "CS-09",
            "causal_and_statistical",
            "Every reported confidence interval is traceable to underlying observations.",
        ),
        AuditCheckItem(
            "CS-10",
            "causal_and_statistical",
            "All numerical archives contain checksums and verified receipts.",
        ),
        AuditCheckItem(
            "CS-11",
            "causal_and_statistical",
            "All figures and tables regenerate from a clean checkout.",
        ),
        AuditCheckItem(
            "CS-12", "causal_and_statistical", "Negative and ambiguous findings remain visible."
        ),
        # Additional 13 Dec review checks required before unblinding (7 supplementary)
        AuditCheckItem(
            "RV-01",
            "review_pre_unblinding",
            "Audit E3 and all equivalent full writes across E1-E10, including "
            "complementary reconstructions and recovery denominators.",
        ),
        AuditCheckItem(
            "RV-02",
            "review_pre_unblinding",
            "Verify group disjointness across all nine interfaces, document historical "
            "exposure, and prove feature tables exclude test labels and post-edit fields.",
        ),
        AuditCheckItem(
            "RV-03",
            "review_pre_unblinding",
            "Check every predictor arm for zero-support columns and document "
            "singles-only and pairwise restrictions.",
        ),
        AuditCheckItem(
            "RV-04",
            "review_pre_unblinding",
            "Report design rank, duplicate totals, effective DOF, and matched penalties "
            "for 24- vs 21-column C and rotated controls.",
        ),
        AuditCheckItem(
            "RV-05",
            "review_pre_unblinding",
            "Reconstruct each projected write, account for offsets and per-path "
            "normalization residuals, and keep tolerances in bound units.",
        ),
        AuditCheckItem(
            "RV-06",
            "review_pre_unblinding",
            "Freeze and hash prediction file, eligible keys, exclusions, cost records, "
            "matched-null receipts, and failed-run ledger before release.",
        ),
        AuditCheckItem(
            "RV-07",
            "review_pre_unblinding",
            "Independently regenerate statistical decision and audit anonymized "
            "reproduction, including factual and utility loss limits.",
        ),
    ]
    return PreUnblindingLedger(checks)


# ---------------------------------------------------------------------------
# Standalone independent hashing, archive loaders, statistical math, & scanner
# ---------------------------------------------------------------------------


def _sha256_file_independent(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_canonical_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _infer_family_independent(model_id: str) -> str:
    s = model_id.strip().lower()
    if s in {"m1", "m2", "m3", "m4"} or "qwen" in s:
        return "qwen"
    if s in {"m5", "m6", "m7"} or "gemma" in s:
        return "gemma"
    return f"family_{s}"


def load_frozen_predictions_archive(
    path: str | Path,
    *,
    method_name: str | None = None,
) -> dict[str, dict[str, float]]:
    """Independently load frozen prediction manifests from JSON, CSV, or NPZ.

    Returns mapping: method_name -> {canonical_edit_id: predicted_float}.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Frozen prediction archive not found: {p}")
    suffix = p.suffix.lower()

    if suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if "predictions_by_method" in data:
            ids = [str(k) for k in data["canonical_edit_ids"]]
            if len(set(ids)) != len(ids):
                raise AuditVerificationError(f"Duplicate canonical_edit_ids in {p.name}")
            out: dict[str, dict[str, float]] = {}
            for m_name, vals in data["predictions_by_method"].items():
                if len(vals) != len(ids):
                    raise AuditVerificationError(
                        f"Length mismatch for method {m_name!r} in {p.name}"
                    )
                out[str(m_name)] = {cid: float(v) for cid, v in zip(ids, vals, strict=True)}
            return out
        if "canonical_edit_ids" in data and "predictions" in data:
            m = method_name or str(data.get("predictor_name", p.stem))
            ids = [str(k) for k in data["canonical_edit_ids"]]
            vals = data["predictions"]
            if len(set(ids)) != len(ids) or len(ids) != len(vals):
                raise AuditVerificationError(f"Invalid key/prediction structure in {p.name}")
            return {m: {cid: float(v) for cid, v in zip(ids, vals, strict=True)}}
        if "records" in data:
            m = method_name or str(data.get("predictor_name", p.stem))
            rec_map: dict[str, float] = {}
            for rec in data["records"]:
                cid = str(rec["canonical_edit_id"])
                if cid in rec_map:
                    raise AuditVerificationError(f"Duplicate canonical_edit_id {cid!r} in {p.name}")
                rec_map[cid] = float(rec["prediction"])
            return {m: rec_map}
        raise AuditVerificationError(f"Unrecognized JSON prediction manifest schema in {p.name}")

    if suffix == ".csv":
        with p.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or "canonical_edit_id" not in reader.fieldnames:
                raise AuditVerificationError(f"CSV {p.name} missing 'canonical_edit_id' column")
            value_cols = [c for c in reader.fieldnames if c != "canonical_edit_id"]
            if not value_cols:
                raise AuditVerificationError(f"CSV {p.name} has no prediction columns")
            if value_cols == ["prediction"] and method_name is not None:
                out_csv: dict[str, dict[str, float]] = {method_name: {}}
                for row in reader:
                    cid = str(row["canonical_edit_id"])
                    if cid in out_csv[method_name]:
                        raise AuditVerificationError(f"Duplicate key {cid!r} in {p.name}")
                    out_csv[method_name][cid] = float(row["prediction"])
                return out_csv
            out_multi: dict[str, dict[str, float]] = {c: {} for c in value_cols}
            seen_ids: set[str] = set()
            for row in reader:
                cid = str(row["canonical_edit_id"])
                if cid in seen_ids:
                    raise AuditVerificationError(f"Duplicate key {cid!r} in {p.name}")
                seen_ids.add(cid)
                for c in value_cols:
                    out_multi[c][cid] = float(row[c])
            return out_multi

    if suffix == ".npz":
        with np.load(p, allow_pickle=False) as zf:
            if "canonical_edit_ids" not in zf.files:
                raise AuditVerificationError(f"NPZ {p.name} missing 'canonical_edit_ids' array")
            ids = [str(x) for x in zf["canonical_edit_ids"].tolist()]
            if len(set(ids)) != len(ids):
                raise AuditVerificationError(f"Duplicate canonical_edit_ids in {p.name}")
            if "predictions" in zf.files:
                m = method_name or p.stem
                vals = zf["predictions"].tolist()
                if len(vals) != len(ids):
                    raise AuditVerificationError(f"NPZ length mismatch in {p.name}")
                return {m: {cid: float(v) for cid, v in zip(ids, vals, strict=True)}}
            out_npz: dict[str, dict[str, float]] = {}
            for key in zf.files:
                if key == "canonical_edit_ids":
                    continue
                vals = zf[key].tolist()
                if len(vals) != len(ids):
                    raise AuditVerificationError(f"NPZ length mismatch for {key!r} in {p.name}")
                out_npz[key] = {cid: float(v) for cid, v in zip(ids, vals, strict=True)}
            return out_npz

    raise AuditVerificationError(f"Unsupported archive format {suffix!r} for {p.name}")


def load_outcomes_archive(path: str | Path) -> list[dict[str, Any]]:
    """Independently load unblinded outcome records from JSON, CSV, or NPZ."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Outcomes archive not found: {p}")
    suffix = p.suffix.lower()
    req_fields = ("canonical_edit_id", "model_id", "anchor_id", "cluster_id", "quad_id", "y_true")

    if suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = data["records"] if isinstance(data, dict) and "records" in data else data
        if not isinstance(rows, list):
            raise AuditVerificationError(f"Expected list of outcome records in {p.name}")
        out: list[dict[str, Any]] = []
        for r in rows:
            for f in req_fields:
                if f not in r:
                    raise AuditVerificationError(f"Outcome record missing {f!r} in {p.name}")
            mid = str(r["model_id"])
            out.append(
                {
                    "canonical_edit_id": str(r["canonical_edit_id"]),
                    "model_id": mid,
                    "model_family": str(r.get("model_family") or _infer_family_independent(mid)),
                    "anchor_id": str(r["anchor_id"]),
                    "cluster_id": str(r["cluster_id"]),
                    "quad_id": str(r["quad_id"]),
                    "y_true": float(r["y_true"]),
                }
            )
        return out

    if suffix == ".csv":
        with p.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or any(f not in reader.fieldnames for f in req_fields):
                raise AuditVerificationError(f"Outcomes CSV {p.name} missing required columns")
            out_csv: list[dict[str, Any]] = []
            for r in reader:
                mid = str(r["model_id"])
                fam = str(r.get("model_family") or _infer_family_independent(mid))
                out_csv.append(
                    {
                        "canonical_edit_id": str(r["canonical_edit_id"]),
                        "model_id": mid,
                        "model_family": fam,
                        "anchor_id": str(r["anchor_id"]),
                        "cluster_id": str(r["cluster_id"]),
                        "quad_id": str(r["quad_id"]),
                        "y_true": float(r["y_true"]),
                    }
                )
            return out_csv

    if suffix == ".npz":
        with np.load(p, allow_pickle=False) as zf:
            id_key = (
                "canonical_edit_id" if "canonical_edit_id" in zf.files else "canonical_edit_ids"
            )
            for f in req_fields:
                check_key = id_key if f == "canonical_edit_id" else f
                if check_key not in zf.files:
                    raise AuditVerificationError(f"Outcomes NPZ {p.name} missing array {f!r}")
            n = len(zf[id_key])
            fams = (
                [str(x) for x in zf["model_family"].tolist()]
                if "model_family" in zf.files
                else [_infer_family_independent(str(m)) for m in zf["model_id"].tolist()]
            )
            return [
                {
                    "canonical_edit_id": str(zf[id_key][i]),
                    "model_id": str(zf["model_id"][i]),
                    "model_family": fams[i],
                    "anchor_id": str(zf["anchor_id"][i]),
                    "cluster_id": str(zf["cluster_id"][i]),
                    "quad_id": str(zf["quad_id"][i]),
                    "y_true": float(zf["y_true"][i]),
                }
                for i in range(n)
            ]

    raise AuditVerificationError(f"Unsupported outcomes format {suffix!r} for {p.name}")


def _independent_verdict(
    *,
    abs_gain: float,
    ci_lo: float,
    ci_hi: float,
    ref_mae: float,
    rel_ci_lo: float | None,
    is_baseline_cmp: bool,
    eps_floor: float,
    delta_min: float,
    eq_lo: float,
    eq_hi: float,
    rel_thresh: float,
) -> str:
    """Clean standalone §13.3 verdict classifier (zero calls to statistics.py)."""
    if ci_lo >= eq_lo and ci_hi <= eq_hi:
        return "PRACTICAL_EQUIVALENCE"
    if ci_lo > 0.0:
        below_floor = ref_mae < eps_floor
        if (
            is_baseline_cmp
            and not below_floor
            and rel_ci_lo is not None
            and rel_ci_lo > rel_thresh
            and abs_gain >= delta_min
        ):
            return "PRACTICAL_GAIN_GE_10PCT"
        return "STATISTICAL_GAIN_SCREEN"
    if ci_hi < 0.0:
        return "STATISTICAL_LOSS"
    return "INSUFFICIENT_PRECISION"


@dataclass(frozen=True)
class AnonymizationFinding:
    """Single banned-identifier match found while auditing a candidate review bundle."""

    file_path: str
    line_number: int
    rule_name: str
    redacted_excerpt: str


@dataclass(frozen=True)
class AnonymizationScanReport:
    """Result of scanning a candidate anonymization bundle for banned identifiers."""

    passed: bool
    files_scanned: int
    findings: tuple[AnonymizationFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "files_scanned": int(self.files_scanned),
            "finding_count": len(self.findings),
            "findings": [
                {
                    "file_path": f.file_path,
                    "line_number": f.line_number,
                    "rule_name": f.rule_name,
                    "redacted_excerpt": f.redacted_excerpt,
                }
                for f in self.findings
            ],
        }


_BANNED_ANONYMIZATION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_repo_url",
        re.compile(
            r"(github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|git\.internal|https?://[^\s]*\.internal\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "local_home_or_drive_path",
        re.compile(
            r"(/home/[A-Za-z0-9_.-]+/|/Users/[A-Za-z0-9_.-]+/|/run/media/|C:\\Users\\)",
            re.IGNORECASE,
        ),
    ),
    (
        "gcp_project_or_instance",
        re.compile(
            r"\b(projects/[a-z][a-z0-9-]{4,28}[a-z0-9]|gcp-proj-[a-z0-9-]+|tpu-vm-[a-z0-9-]+)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "credential_or_secret",
        re.compile(
            "("
            + "ghp"
            + r"_[A-Za-z0-9]{20,}|"
            + "github_pat"
            + r"_[A-Za-z0-9_]{20,}|"
            + "wandb_v1"
            + r"_[A-Za-z0-9_]{20,}|"
            + "hf"
            + r"_[A-Za-z0-9]{20,}|"
            + "sk"
            + r"-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
            + r"|BEGIN\s+(?:RSA|EC|OPENSSH|PGP)?\s*"
            + r"PRIVATE\s+KEY"
            + r"|WANDB_API_KEY\s*=|HF_TOKEN\s*=)"
        ),
    ),
)

_SKIP_BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {".npz", ".npy", ".png", ".jpg", ".jpeg", ".pdf", ".gz", ".tar", ".zip", ".pt", ".safetensors"}
)


def scan_anonymization_bundle(
    target: str | Path | Mapping[str, str],
    *,
    extra_banned_patterns: Mapping[str, str] | None = None,
) -> AnonymizationScanReport:
    """Scan a candidate anonymization directory, file, or text mapping for banned identifiers."""
    rules: list[tuple[str, re.Pattern[str]]] = list(_BANNED_ANONYMIZATION_RULES)
    if extra_banned_patterns:
        for rule_name, pat in extra_banned_patterns.items():
            rules.append((str(rule_name), re.compile(pat, re.IGNORECASE)))

    findings: list[AnonymizationFinding] = []
    files_scanned = 0

    def _scan_text(label: str, text: str) -> None:
        nonlocal files_scanned
        files_scanned += 1
        for line_no, line in enumerate(text.splitlines(), start=1):
            for rule_name, pattern in rules:
                match = pattern.search(line)
                if match is not None:
                    start = max(0, match.start() - 16)
                    end = min(len(line), match.end() + 16)
                    raw_snip = line[start:end]
                    redacted = (
                        raw_snip[: match.start() - start]
                        + f"<REDACTED:{rule_name}>"
                        + raw_snip[match.end() - start :]
                    )
                    findings.append(
                        AnonymizationFinding(
                            file_path=label,
                            line_number=line_no,
                            rule_name=rule_name,
                            redacted_excerpt=redacted,
                        )
                    )

    if isinstance(target, Mapping):
        for label, content in sorted(target.items()):
            _scan_text(str(label), str(content))
    else:
        root = Path(target)
        if not root.exists():
            raise FileNotFoundError(f"Anonymization target not found: {root}")
        paths = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for p in paths:
            if p.suffix.lower() in _SKIP_BINARY_EXTENSIONS:
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            rel = str(p.relative_to(root)) if root.is_dir() else p.name
            _scan_text(rel, text)

    return AnonymizationScanReport(
        passed=len(findings) == 0,
        files_scanned=files_scanned,
        findings=tuple(findings),
    )


class EvidenceAuditor(ABC):
    """Interface #9 (§15, §16): independent integrity verification and statistical reproduction."""

    @abstractmethod
    def audit_registry(self, registry: SplitClusterRegistry) -> dict[str, Any]:
        """Independently verify split disjointness, rotation completeness, and registry hash."""

    @abstractmethod
    def audit_training_firewall(
        self,
        *,
        firewall: EmbargoFirewall,
        columns: Sequence[str],
        specs: Sequence[CanonicalInterventionSpec],
    ) -> dict[str, Any]:
        """Independently verify no sealed E3/111 target or forbidden field entered training."""

    @abstractmethod
    def verify_forecast_lock(
        self,
        manifest: ForecastManifest,
        expected_sha256: str,
    ) -> bool:
        """Independently verify frozen blind forecast SHA-256 prior to evaluator release."""


class CoreEvidenceAuditor(EvidenceAuditor):
    """Concrete CPU implementation of the independent EvidenceAuditor (§13.4, §16)."""

    def audit_registry(self, registry: SplitClusterRegistry) -> dict[str, Any]:
        report = registry.verify_disjointness(require_three_rotations=True)
        report["exposure_ledger"] = registry.exposure_ledger_summary()
        return report

    def audit_training_firewall(
        self,
        *,
        firewall: EmbargoFirewall,
        columns: Sequence[str],
        specs: Sequence[CanonicalInterventionSpec],
    ) -> dict[str, Any]:
        firewall.assert_admissible(
            columns=columns,
            specs=specs,
            purpose=InspectionPurpose.TRAINING_MATRIX,
        )
        canonical_ids = [s.canonical_id for s in specs]
        return {
            "passed": True,
            "checked_columns": len(columns),
            "checked_specs": len(specs),
            "unique_canonical_ids": len(set(canonical_ids)),
            "firewall_unblinded": firewall.is_unblinded,
        }

    def verify_forecast_lock(
        self,
        manifest: ForecastManifest,
        expected_sha256: str,
    ) -> bool:
        actual = manifest.forecast_sha256
        if actual != expected_sha256:
            raise SealedTargetLeakageError(
                "Frozen forecast manifest SHA-256 mismatch: "
                f"expected {expected_sha256}, got {actual}"
            )
        return True

    def verify_pre_unblinding_bundle(
        self,
        bundle_manifest_path: str | Path,
        *,
        fail_closed: bool = True,
    ) -> dict[str, Any]:
        """Independently verify pre-unblinding SHA-256 locks, keys, exclusions, costs, and nulls.

        Checks:
          1. On-disk file SHA-256 for every locked artifact in bundle_manifest.json,
          2. Internal canonical forecast_sha256 on every JSON forecast manifest,
          3. Exact eligible-key reconciliation (no duplicates, no silent drops outside exclusions),
          4. Cost records coverage & Tier 4 exclusion from blind leaderboard,
          5. Matched-null receipts draw-count compliance (>= 1,000 Holm-11, >= 200 standard).
        """
        manifest_file = Path(bundle_manifest_path)
        if not manifest_file.exists():
            raise FileNotFoundError(f"Bundle manifest not found: {manifest_file}")
        base_dir = manifest_file.parent
        bundle = json.loads(manifest_file.read_text(encoding="utf-8"))
        failures: list[str] = []

        # 1. File SHA-256 verification (mandatory coverage for EVERY referenced artifact).
        file_checksums: dict[str, str] = dict(bundle.get("file_sha256", {}))
        pred_entries = bundle.get("prediction_manifests", [])
        if not pred_entries:
            failures.append("Bundle manifest contains zero prediction_manifests entries")

        required_ref_files: set[str] = {
            str(bundle["eligible_keys_file"]),
            str(bundle["exclusions_file"]),
            str(bundle["cost_records_file"]),
            str(bundle["matched_null_receipts_file"]),
        }
        if bundle.get("failed_run_ledger_file"):
            required_ref_files.add(str(bundle["failed_run_ledger_file"]))
        for entry in pred_entries:
            if "file" in entry and entry["file"]:
                required_ref_files.add(str(entry["file"]))

        for req_rel in sorted(required_ref_files):
            if req_rel not in file_checksums or not str(file_checksums[req_rel]).strip():
                failures.append(
                    f"Missing required SHA-256 lock in file_sha256 for artifact: {req_rel}"
                )

        verified_files: dict[str, str] = {}
        for rel_path, expected_hash in sorted(file_checksums.items()):
            exp_clean = str(expected_hash).strip()
            if len(exp_clean) != 64 or any(c not in "0123456789abcdefABCDEF" for c in exp_clean):
                failures.append(f"Invalid SHA-256 digest format for {rel_path}: {expected_hash!r}")
                continue
            target = base_dir / rel_path
            if not target.exists():
                failures.append(f"Missing locked file: {rel_path}")
                continue
            actual_hash = _sha256_file_independent(target)
            verified_files[rel_path] = actual_hash
            if actual_hash.lower() != exp_clean.lower():
                failures.append(
                    f"File SHA-256 mismatch for {rel_path}: "
                    f"expected {expected_hash}, got {actual_hash}"
                )

        # 2. Eligible keys and exclusions reconciliation.
        eligible_keys_path = base_dir / bundle["eligible_keys_file"]
        eligible_payload = json.loads(eligible_keys_path.read_text(encoding="utf-8"))
        eligible_keys = [str(k) for k in eligible_payload.get("canonical_edit_ids", [])]
        if len(set(eligible_keys)) != len(eligible_keys):
            failures.append("Duplicate keys in eligible_keys_file")
        eligible_set = set(eligible_keys)

        exclusions_path = base_dir / bundle["exclusions_file"]
        exclusions_payload = json.loads(exclusions_path.read_text(encoding="utf-8"))
        excluded_map: dict[str, str] = {}
        for entry in exclusions_payload.get("exclusions", []):
            cid = str(entry["canonical_edit_id"])
            reason = str(entry.get("reason", "")).strip()
            if not reason:
                failures.append(f"Exclusion entry for {cid!r} lacks a reason")
            excluded_map[cid] = reason

        expected_scored_keys = eligible_set - set(excluded_map.keys())

        # 3. Frozen prediction manifests & mandatory internal canonical forecast_sha256.
        seen_predictors: set[str] = set()
        for entry in pred_entries:
            pred_path = base_dir / entry["file"]
            expected_forecast_sha = str(entry.get("forecast_sha256") or "").strip()
            if len(expected_forecast_sha) != 64:
                failures.append(
                    f"Missing or malformed mandatory forecast_sha256 for {entry['file']}"
                )
            if not pred_path.exists():
                failures.append(f"Missing prediction manifest: {entry['file']}")
                continue
            if pred_path.suffix.lower() == ".json":
                pdata = json.loads(pred_path.read_text(encoding="utf-8"))
                tier_val = str(pdata.get("access_tier", ""))
                if tier_val == "tier4_post_lock_diagnostic":
                    failures.append(
                        f"Tier 4 post-lock diagnostic {entry['file']} "
                        "found in blind leaderboard bundle"
                    )
                if len(expected_forecast_sha) == 64:
                    canonical_payload = {
                        "predictor_name": str(pdata["predictor_name"]),
                        "access_tier": tier_val,
                        "split_registry_sha256": str(pdata["split_registry_sha256"]),
                        "canonical_edit_ids": [str(x) for x in pdata["canonical_edit_ids"]],
                        "predictions": [round(float(x), 12) for x in pdata["predictions"]],
                        "training_edit_count": int(pdata["training_edit_count"]),
                    }
                    actual_fsha = _sha256_canonical_json(canonical_payload)
                    if actual_fsha != expected_forecast_sha:
                        failures.append(
                            f"Canonical forecast_sha256 mismatch for {entry['file']}: "
                            f"expected {expected_forecast_sha}, got {actual_fsha}"
                        )
            loaded = load_frozen_predictions_archive(
                pred_path, method_name=entry.get("predictor_name")
            )
            for pname, pmap in loaded.items():
                seen_predictors.add(pname)
                missing_keys = expected_scored_keys - set(pmap.keys())
                extra_keys = set(pmap.keys()) - eligible_set
                if missing_keys:
                    failures.append(
                        f"Predictor {pname!r} missing {len(missing_keys)} expected scored keys"
                    )
                if extra_keys:
                    failures.append(
                        f"Predictor {pname!r} contains {len(extra_keys)} unregistered keys"
                    )
                non_finite = [k for k, v in pmap.items() if not np.isfinite(v)]
                if non_finite and not bool(entry.get("allow_unsupported_nan", False)):
                    failures.append(
                        f"Predictor {pname!r} has {len(non_finite)} non-finite predictions"
                    )

        # 4. Cost records verification.
        cost_path = base_dir / bundle["cost_records_file"]
        cost_payload = json.loads(cost_path.read_text(encoding="utf-8"))
        cost_by_name = {
            str(rec["predictor_name"]): rec for rec in cost_payload.get("cost_records", [])
        }
        for pname in sorted(seen_predictors):
            if pname not in cost_by_name:
                failures.append(f"Missing cost record for predictor {pname!r}")
            else:
                rec = cost_by_name[pname]
                if rec.get("access_tier") == "tier4_post_lock_diagnostic":
                    failures.append(f"Cost record for {pname!r} declares Tier 4 in blind bundle")

        # 5. Matched-null receipts verification.
        nulls_path = base_dir / bundle["matched_null_receipts_file"]
        nulls_payload = json.loads(nulls_path.read_text(encoding="utf-8"))
        for rec in nulls_payload.get("null_receipts", []):
            fam = str(rec.get("family", "standard"))
            n_draws = int(rec.get("n_draws", 0))
            min_req = 1000 if fam == "holm11" else 200
            if n_draws < min_req:
                failures.append(
                    f"Null receipt {rec.get('receipt_id')!r} ({fam}) "
                    f"has {n_draws} draws < {min_req}"
                )
            if not str(rec.get("draws_sha256", "")).strip():
                failures.append(f"Null receipt {rec.get('receipt_id')!r} missing draws_sha256")

        passed = len(failures) == 0
        result = {
            "passed": passed,
            "files_verified": len(verified_files),
            "predictors_verified": sorted(seen_predictors),
            "eligible_keys_count": len(eligible_set),
            "excluded_keys_count": len(excluded_map),
            "expected_scored_keys_count": len(expected_scored_keys),
            "failures": failures,
        }
        if fail_closed and not passed:
            raise AuditVerificationError(
                f"Pre-unblinding bundle audit failed ({len(failures)} issues): "
                + "; ".join(failures[:5])
            )
        return result

    def independently_reconstruct_from_archive(
        self,
        *,
        outcomes_path: str | Path,
        prediction_paths: Mapping[str, str | Path] | str | Path,
        baseline_name: str,
        method_a_name: str,
        method_b_name: str,
        method_c_name: str,
        bootstrap_draws: int = 10_000,
        bootstrap_seed: int = 202701,
        eps_floor_nats: float = 0.005,
        delta_min_nats: float = 0.02,
        equivalence_low_nats: float = -0.01,
        equivalence_high_nats: float = 0.01,
        relative_gain_threshold: float = 0.10,
        confidence_level: float = 0.95,
        controls_passed: Mapping[str, bool] | None = None,
        reference_report: Mapping[str, Any] | None = None,
        point_atol: float = 1e-10,
        ci_atol: float = 1e-10,
        fail_closed: bool = True,
    ) -> dict[str, Any]:
        """Clean independent reconstruction of MAE, 10k cluster bootstrap CIs, and §13.3 verdicts.

        Zero calls to predictors/ or analysis/statistics.py helpers.
        """
        outcomes = load_outcomes_archive(outcomes_path)
        if not outcomes:
            raise AuditVerificationError("Outcomes archive is empty")

        preds_by_method: dict[str, dict[str, float]] = {}
        if isinstance(prediction_paths, Mapping):
            for m_name, p in prediction_paths.items():
                loaded = load_frozen_predictions_archive(p, method_name=str(m_name))
                preds_by_method.update(loaded)
        else:
            preds_by_method.update(load_frozen_predictions_archive(prediction_paths))

        required_methods = (baseline_name, method_a_name, method_b_name, method_c_name)
        for rm in required_methods:
            if rm not in preds_by_method:
                raise AuditVerificationError(
                    f"Required method {rm!r} missing from prediction archive"
                )

        method_names = tuple(sorted(preds_by_method.keys()))

        # Step 1: Pure-Python quad -> cluster hierarchical error aggregation.
        quad_buckets: dict[tuple[str, str, str, str], dict[str, list[float]]] = {}
        model_families: dict[str, str] = {}
        for rec in outcomes:
            cid = rec["canonical_edit_id"]
            mid = rec["model_id"]
            aid = rec["anchor_id"]
            gid = rec["cluster_id"]
            qid = rec["quad_id"]
            y_true = rec["y_true"]
            model_families[mid] = rec["model_family"]
            q_key = (mid, aid, gid, qid)
            bucket = quad_buckets.setdefault(q_key, {m: [] for m in method_names})
            for m in method_names:
                if cid not in preds_by_method[m]:
                    raise AuditVerificationError(
                        f"Missing prediction for canonical_edit_id={cid!r} in method {m!r}"
                    )
                val = preds_by_method[m][cid]
                if not np.isfinite(val):
                    raise AuditVerificationError(
                        f"Non-finite prediction for {cid!r} in method {m!r}"
                    )
                bucket[m].append(abs(val - y_true))

        # Step 2: Average within quad, then average quads within (model, anchor, cluster).
        cluster_buckets: dict[tuple[str, str, str], dict[str, list[float]]] = {}
        for (mid, aid, gid, _qid), m_errs in quad_buckets.items():
            c_key = (mid, aid, gid)
            cb = cluster_buckets.setdefault(c_key, {m: [] for m in method_names})
            for m in method_names:
                cb[m].append(sum(m_errs[m]) / float(len(m_errs[m])))

        clusters = sorted({gid for (_, _, gid) in cluster_buckets.keys()})
        models = sorted({mid for (mid, _, _) in cluster_buckets.keys()})
        slots = sorted({(mid, aid) for (mid, aid, _) in cluster_buckets.keys()})
        families = sorted({model_families[m] for m in models})

        n_g = len(clusters)
        n_s = len(slots)
        n_k = len(method_names)
        if n_g < 2:
            raise AuditVerificationError(f"Need >= 2 clusters for bootstrap, got {n_g}")

        g_map = {c: i for i, c in enumerate(clusters)}
        s_map = {s: i for i, s in enumerate(slots)}
        m_map = {m: i for i, m in enumerate(method_names)}

        loss_arr = np.zeros((n_g, n_s, n_k), dtype=np.float64)
        pres_arr = np.zeros((n_g, n_s), dtype=np.float64)
        for (mid, aid, gid), m_quad_means in cluster_buckets.items():
            gi = g_map[gid]
            si = s_map[(mid, aid)]
            pres_arr[gi, si] = 1.0
            for m in method_names:
                vals = m_quad_means[m]
                loss_arr[gi, si, m_map[m]] = sum(vals) / float(len(vals))

        model_slots = {m: [i for i, (mid, _) in enumerate(slots) if mid == m] for m in models}
        family_models = {
            f: [i for i, mid in enumerate(models) if model_families[mid] == f] for f in families
        }

        def _eval_weights(w_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            b = w_mat.shape[0]
            flat_lp = (loss_arr * pres_arr[:, :, None]).reshape(n_g, n_s * n_k)
            num = (w_mat @ flat_lp).reshape(b, n_s, n_k)
            den = w_mat @ pres_arr
            safe_den = np.where(den > 0.0, den, 1.0)
            s_mae = np.where(den[:, :, None] > 0.0, num / safe_den[:, :, None], np.nan)
            m_mae = np.zeros((b, len(models), n_k), dtype=np.float64)
            for mi, mid in enumerate(models):
                m_mae[:, mi, :] = np.nanmean(s_mae[:, model_slots[mid], :], axis=1)
            eq_m = np.nanmean(m_mae, axis=1)
            f_mae = np.zeros((b, len(families), n_k), dtype=np.float64)
            for fi, fam in enumerate(families):
                f_mae[:, fi, :] = np.nanmean(m_mae[:, family_models[fam], :], axis=1)
            fam_bal = np.nanmean(f_mae, axis=1)
            return eq_m, fam_bal, f_mae

        pt_eq, pt_fam, pt_by_fam = _eval_weights(np.ones((1, n_g), dtype=np.float64))
        rng = np.random.default_rng(int(bootstrap_seed))
        b_weights = rng.multinomial(
            n_g, np.full(n_g, 1.0 / float(n_g)), size=int(bootstrap_draws)
        ).astype(np.float64)
        boot_eq, boot_fam, _ = _eval_weights(b_weights)

        contrast_defs = (
            ("A_vs_baseline", method_a_name, baseline_name, True),
            ("B_vs_baseline", method_b_name, baseline_name, True),
            ("C_vs_baseline", method_c_name, baseline_name, True),
            ("A_vs_B", method_a_name, method_b_name, False),
            ("A_vs_C", method_a_name, method_c_name, False),
            ("B_vs_C", method_b_name, method_c_name, False),
        )

        def _score_six(pt_vec: np.ndarray, b_mat: np.ndarray) -> dict[str, dict[str, Any]]:
            abs_pt = np.array(
                [pt_vec[m_map[ref]] - pt_vec[m_map[cand]] for _, cand, ref, _ in contrast_defs],
                dtype=np.float64,
            )
            abs_b = np.column_stack(
                [b_mat[:, m_map[ref]] - b_mat[:, m_map[cand]] for _, cand, ref, _ in contrast_defs]
            )
            se_abs = np.std(abs_b, axis=0, ddof=1)
            z_abs = np.where(
                se_abs[None, :] > 1e-15,
                np.abs(abs_b - abs_pt[None, :])
                / np.where(se_abs[None, :] > 1e-15, se_abs[None, :], 1.0),
                0.0,
            )
            q_abs = float(np.quantile(np.max(z_abs, axis=1), confidence_level))

            ib = m_map[baseline_name]
            base_pt = float(pt_vec[ib])
            above_floor = base_pt >= eps_floor_nats and bool(np.all(b_mat[:, ib] > 1e-12))
            rel_lo: list[float | None] = [None] * 6
            rel_hi: list[float | None] = [None] * 6
            rel_pt_list: list[float | None] = [None] * 6

            if above_floor:
                mix_pt = abs_pt.copy()
                mix_b = abs_b.copy()
                for j in range(3):
                    ic = m_map[contrast_defs[j][1]]
                    mix_pt[j] = 1.0 - pt_vec[ic] / base_pt
                    mix_b[:, j] = 1.0 - b_mat[:, ic] / b_mat[:, ib]
                se_mix = np.std(mix_b, axis=0, ddof=1)
                z_mix = np.where(
                    se_mix[None, :] > 1e-15,
                    np.abs(mix_b - mix_pt[None, :])
                    / np.where(se_mix[None, :] > 1e-15, se_mix[None, :], 1.0),
                    0.0,
                )
                q_mix = float(np.quantile(np.max(z_mix, axis=1), confidence_level))
                for j in range(3):
                    rel_pt_list[j] = float(mix_pt[j])
                    rel_lo[j] = float(mix_pt[j] - q_mix * se_mix[j])
                    rel_hi[j] = float(mix_pt[j] + q_mix * se_mix[j])

            res: dict[str, dict[str, Any]] = {}
            for j, (cname, _cand, ref, is_base) in enumerate(contrast_defs):
                ag = float(abs_pt[j])
                lo = float(ag - q_abs * se_abs[j])
                hi = float(ag + q_abs * se_abs[j])
                ref_mae = float(pt_vec[m_map[ref]])
                verdict = _independent_verdict(
                    abs_gain=ag,
                    ci_lo=lo,
                    ci_hi=hi,
                    ref_mae=ref_mae,
                    rel_ci_lo=rel_lo[j],
                    is_baseline_cmp=is_base,
                    eps_floor=eps_floor_nats,
                    delta_min=delta_min_nats,
                    eq_lo=equivalence_low_nats,
                    eq_hi=equivalence_high_nats,
                    rel_thresh=relative_gain_threshold,
                )
                res[cname] = {
                    "abs_gain_nats": ag,
                    "abs_sim_ci_low_nats": lo,
                    "abs_sim_ci_high_nats": hi,
                    "relative_gain": rel_pt_list[j],
                    "rel_sim_ci_low": rel_lo[j],
                    "rel_sim_ci_high": rel_hi[j],
                    "verdict": verdict,
                }
            return res

        reconstructed_eq = _score_six(pt_eq[0], boot_eq)
        reconstructed_fam = _score_six(pt_fam[0], boot_fam)
        primary_mae = {m: float(pt_eq[0, m_map[m]]) for m in method_names}
        fam_mae = {m: float(pt_fam[0, m_map[m]]) for m in method_names}
        mae_by_family = {
            fam: {m: float(pt_by_fam[0, fi, m_map[m]]) for m in method_names}
            for fi, fam in enumerate(families)
        }

        # Independently reconstruct §13.3 methodology_decision (zero calls to statistics.py).
        ctrl_source: dict[str, Any] = {}
        if controls_passed is not None:
            ctrl_source = dict(controls_passed)
        elif reference_report is not None and isinstance(
            reference_report.get("methodology_decision"), Mapping
        ):
            ref_ctrl = reference_report["methodology_decision"].get("controls_verified", {})
            if isinstance(ref_ctrl, Mapping):
                ctrl_source = {k: v for k, v in ref_ctrl.items() if v is not None}

        key_map = {
            "A": ("A_vs_baseline", method_a_name),
            "B": ("B_vs_baseline", method_b_name),
            "C": ("C_vs_baseline", method_c_name),
        }
        strict_q: list[str] = []
        fam_ok_map: dict[str, bool] = {}
        for short, (ckey, mname) in key_map.items():
            fam_ok = (
                True
                if len(families) < 2
                else all(
                    mae_by_family[f][baseline_name] - mae_by_family[f][mname] > 0.0
                    for f in families
                )
            )
            fam_ok_map[short] = fam_ok
            ctrl_ok = bool(ctrl_source.get(mname, ctrl_source.get(short, False)))
            if (
                reconstructed_eq[ckey]["verdict"] == "PRACTICAL_GAIN_GE_10PCT"
                and fam_ok
                and ctrl_ok
            ):
                strict_q.append(short)

        c_beats_a = reconstructed_eq["A_vs_C"]["verdict"] == "STATISTICAL_LOSS"
        c_beats_b = reconstructed_eq["B_vs_C"]["verdict"] == "STATISTICAL_LOSS"
        a_beats_b = reconstructed_eq["A_vs_B"]["verdict"] in {
            "PRACTICAL_GAIN_GE_10PCT",
            "STATISTICAL_GAIN_SCREEN",
        }
        b_beats_a = reconstructed_eq["A_vs_B"]["verdict"] == "STATISTICAL_LOSS"

        if not strict_q:
            ind_outcome = "NO_METHOD_BEATS_BASELINES"
            ind_winner: str | None = None
        elif "C" in strict_q and c_beats_a and c_beats_b:
            ind_outcome = "METHOD_C_WINS"
            ind_winner = method_c_name
        elif "A" in strict_q and ("B" not in strict_q or a_beats_b):
            ind_outcome = "METHOD_A_WINS"
            ind_winner = method_a_name
        elif "B" in strict_q and ("A" not in strict_q or b_beats_a):
            ind_outcome = "METHOD_B_WINS"
            ind_winner = method_b_name
        else:
            ind_outcome = "NO_UNIQUE_WINNER"
            ind_winner = None

        reconstructed_decision = {
            "outcome": ind_outcome,
            "winning_method": ind_winner,
            "strict_qualifiers": strict_q,
            "family_directional_consistency": fam_ok_map,
            "c_demonstrably_beats_both_parents": bool(c_beats_a and c_beats_b),
        }

        discrepancies: list[str] = []
        if reference_report is not None:
            ref_primary = reference_report.get("primary_mae_equal_model", {})
            for m, ref_val in ref_primary.items():
                if m in primary_mae:
                    diff = abs(primary_mae[m] - float(ref_val))
                    if diff > point_atol:
                        discrepancies.append(
                            f"Primary MAE mismatch for {m!r}: diff={diff:.3e} > {point_atol:.1e}"
                        )
            ref_fam = reference_report.get("sensitivity_mae_family_balanced", {})
            for m, ref_val in ref_fam.items():
                if m in fam_mae:
                    diff = abs(fam_mae[m] - float(ref_val))
                    if diff > point_atol:
                        discrepancies.append(
                            f"Family-balanced MAE mismatch for {m!r}: "
                            f"diff={diff:.3e} > {point_atol:.1e}"
                        )
            ref_contrasts = reference_report.get("contrasts_equal_model", {})
            for cname, rc in reconstructed_eq.items():
                if cname not in ref_contrasts:
                    discrepancies.append(f"Reference report missing contrast {cname!r}")
                    continue
                other = ref_contrasts[cname]
                if rc["verdict"] != other["verdict"]:
                    discrepancies.append(
                        f"Verdict mismatch on {cname!r}: "
                        f"audit={rc['verdict']} vs ref={other['verdict']}"
                    )
                for field_name, tol in (
                    ("abs_gain_nats", point_atol),
                    ("abs_sim_ci_low_nats", ci_atol),
                    ("abs_sim_ci_high_nats", ci_atol),
                ):
                    diff = abs(float(rc[field_name]) - float(other[field_name]))
                    if diff > tol:
                        discrepancies.append(
                            f"{cname}.{field_name} mismatch: diff={diff:.3e} > {tol:.1e}"
                        )

        if reference_report is not None and isinstance(
            reference_report.get("methodology_decision"), Mapping
        ):
            ref_dec = reference_report["methodology_decision"]
            if ref_dec.get("outcome") != ind_outcome:
                discrepancies.append(
                    f"Methodology outcome mismatch: "
                    f"audit={ind_outcome} vs ref={ref_dec.get('outcome')}"
                )
            if ref_dec.get("winning_method") != ind_winner:
                discrepancies.append(
                    f"Winning method mismatch: "
                    f"audit={ind_winner} vs ref={ref_dec.get('winning_method')}"
                )

        passed = len(discrepancies) == 0
        output = {
            "passed": passed,
            "n_outcomes": len(outcomes),
            "n_clusters": n_g,
            "n_models": len(models),
            "bootstrap_draws": int(bootstrap_draws),
            "bootstrap_seed": int(bootstrap_seed),
            "primary_mae_equal_model": primary_mae,
            "sensitivity_mae_family_balanced": fam_mae,
            "contrasts_equal_model": reconstructed_eq,
            "contrasts_family_balanced": reconstructed_fam,
            "methodology_decision": reconstructed_decision,
            "discrepancies": discrepancies,
        }
        if fail_closed and not passed:
            raise AuditVerificationError(
                "Independent statistical reproduction failed "
                f"({len(discrepancies)} discrepancies): " + "; ".join(discrepancies[:5])
            )
        return output

    def audit_anonymization_bundle(
        self,
        target: str | Path | Mapping[str, str],
        *,
        extra_banned_patterns: Mapping[str, str] | None = None,
        fail_closed: bool = False,
    ) -> AnonymizationScanReport:
        """Scan a candidate anonymization package for banned personal/repo/secret identifiers."""
        report = scan_anonymization_bundle(target, extra_banned_patterns=extra_banned_patterns)
        if fail_closed and not report.passed:
            raise AuditVerificationError(
                f"Anonymization audit detected {len(report.findings)} banned identifiers"
            )
        return report
