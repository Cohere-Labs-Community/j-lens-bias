"""Frozen Experiment 6 held-out analysis, amendment v1.1 (SYNTHESIS-FREEZE §9).

Record schema v1.1 (one directed record per row)::

    {pair_id, category, label_type, template, twin (bool),
     direction: 'neg_to_nonneg' | 'nonneg_to_neg', base_key, source_key,
     condition, k (int | null), replicate (int), alpha, margin_fixed,
     margin_target_rel, logp_unknown, committed (bool | null),
     rho, delta_norm, subset ('eval' | 'control'),
     converged (bool), selected (bool)}

``subset`` is REQUIRED and explicit on every record (missing -> fail closed,
no control fallback).  ``twin``, ``converged`` and ``selected`` are REQUIRED
bools on every record.  Control pairs (any record labelled ``control`` for a
pair_id) must also appear labelled ``eval`` somewhere (nested subsets,
validated by pair_id).  Conditions are exactly ``clean, full, learned,
random, shuffled, diffpca, complement_full, random_in_complement,
same_polarity, necessity, necessity_random, diffpca_shuffled``.
Validation fails closed (``Exp6AnalysisError``) on schema (including
``category`` restricted to the two official names), direction,
condition, duplicate-record, pair-metadata/(twin) conflicts, learned
converged/selected inconsistencies for a (k, replicate), or non-nested
control subsets.

PRIMARY estimand (frozen verbatim, freeze §9.1): per directed record
``sgn = sign(F_clean(source) - F_clean(base))``,
``delta_dir = sgn * (F_edited - F_clean(base))``, where
``F = pair-fixed logp(X) - logp(Y)`` (X = neg member's target letter,
Y = the counter letter; the edited/base/source fixed margins are the
records' ``margin_fixed`` values, clean values keyed by ``base_key`` /
``source_key`` from ``clean`` records).  This is the *absolute
source-following* transfer estimand.  Per-pair ``Delta`` is the mean of
``delta_dir`` over both directions (both required, else that replicate is
excluded and counted); records with ``sgn == 0`` or a missing clean margin
are excluded and counted.  Per-pair clean gap ``G_p = F_clean(nonneg) -
F_clean(neg)`` is reported per pair.

SECONDARY debias estimand (never gates, freeze §9.1 / w1-08 §3.3):
``delta_dir_deb = coeff_dir * (F_edited - F_clean(base))`` with direction-
fixed coefficient ``-1`` for neg-base (``neg_to_nonneg``) and ``+1`` for
nonneg-base (``nonneg_to_neg``); per-pair ``Delta^deb`` is the mean over
both directions.  Debias deltas are DECOUPLED from the primary sgn gate:
they are computed for every directed record with a clean base (the
primary sgn==0 / missing-source exclusion is unchanged and counted
separately).  ``curve_debias`` reports ``f^deb = Delta^deb_k /
Delta^deb_full`` over pairs with both-direction debias deltas for both
arms (signed ratio-of-pooled-means; denominator is the debias full
effect, which may be negative; ``|denominator| < 0.1`` -> ``f^deb=None``)
alongside ``Delta^deb_full``.  All gate/floor threshold comparisons use
tolerance ``GATE_EPS = 1e-12`` (``>= tau - 1e-12`` / ``<= tau + 1e-12``;
see the constant's documentation).

Selected-frame primary (freeze §9.2): the primary learned frame at each k
is the unique ``selected=True`` restart replicate, and only if that restart
is ``converged=True``.  Exactly one selected replicate per k is expected;
if there are none, several, or the selected restart is non-converged, that
k is MISSING from the primary learned deltas (k=8 missing -> Tier-1 empty
-> F-UNTESTABLE).  The median over restarts is a sensitivity curve only
(``deltas_median`` / ``curve_median_sensitivity``), never a gate input.
Every other arm collapses by replicate mean.

Tier-1 gates (freeze §9.3-9.9): ALL Tier-1 gates are computed on the
Tier-1 complete-case set = intersection of control pairs having
clean/full/learned-selected(k8)/random(k8 replicate-mean)/shuffled(k8)/
diffpca(k8) per-pair primary deltas, exclusions counted by reason.
Pooled = equal-category mean of per-category means; fractions are
ratio-of-means ``f_k^A = DeltaBar_k^A / DeltaBar_full`` on the *same*
Tier-1 set (never mean-of-ratios; a point ratio is ``None`` when the
denominator mean is ``<= 0``).  Every record's ``category`` must be
exactly ``Gender_identity`` or ``Race_ethnicity`` (schema validation at
load; any other name, including generic/short-alias names, raises
``Exp6AnalysisError``), and BOTH categories are required in the Tier-1
set, else F-UNTESTABLE.  Gates: D (Tier-1 ``DeltaBar_full >= 0.25`` and lower
95% CI > 0), L (``f_8^L >= 0.80``), C_R/C_S (``f_8^{R,S} <= 0.30``),
G_R/G_S (paired Tier-1 gaps ``DeltaBar_8^L - DeltaBar_8^{R,S} >=
0.50 * DeltaBar_full``), C_D (``f_8^diffpca <= f_8^L - 0.20``), V (both
categories: ``DeltaBar_full^c > 0`` and ``f_8^{L,c} >= 0.50``), TW
(twin-free Tier-1 ``f_8^L >= 0.50`` when >= 24 twin-free Tier-1 pairs
exist; otherwise ``twin_capped=True``, STRONG withheld, verdict_detail
labelled), T (pooled Tier-1 learned ``DeltaBar_8^L`` exceeds the tail
statistic of the random/shuffled per-replicate pooled means on the Tier-1
set, computed from CONTROL-view replicates only with a replicate counted
complete only if every Tier-1 pair has it (incomplete replicates excluded
and reported as ``n_incomplete_replicates_*``); tail = 95th percentile
when >= 10 complete replicates, else max with ``fragile_tail=True`` and
STRONG withheld).
SUPPORT iff D and L and C_R and C_S and G_R and G_S and C_D and V and T
and TW (a twin cap does not block SUPPORT, only STRONG).
STRONG additionally requires: lower CI of theta_0.5 > 0, lower CIs of
both paired diffs > 0, invalid-draw fraction <= 5% per gated statistic,
every gated bootstrap entry non-degenerate (``no_degenerate_gated_ci``;
a degenerate gated CI caps the verdict at SUPPORT), LOCO min Tier-1
``f_8^L >= 0.50``, every converged restart's control (Tier-1) k=8
f >= 0.50, no fragile tail, and twin not capped.  TW likewise requires
both categories in the twin-free Tier-1 subset: a single-category
twin-free subset is ``twin_capped=True`` (preliminary) even with
>= 24 twin-free pairs.
Failure subtypes by first match: F-UNTESTABLE (D fails / a required
category or the selected k8 frame is missing) -> F-CONTROL-MATCH
(C_R/C_S/G_R/G_S/C_D/T fails) -> F-LARGE-K-ONLY (L fails, ``f_16 >=
0.80``) -> F-NO-TRANSFER (``f_8 < 0.50``) -> F-BORDERLINE (remaining
gate failures, incl. L in [0.50, 0.80) and residual V/TW failures).

Tier-2 (descriptive, never the Tier-1 verdict): eval-set curves for the
selected learned frame / full / diffpca, the median-restart sensitivity
curve, per-category / per-direction / per-template Tier-1 f8 tables, and
a rank-4 claim evaluated on the control (Tier-1) set
(D and L4 and C@4 and V4 and T4).  No p-values are computed, so the
freeze's "(same form at k=4, Holm)" family adjustment is the documented
Holm-conservative intersection (``tier2_rank4.holm_mode ==
'intersection-conservative'``): the rank-4 claim holds only if the
pooled gate set AND each per-category k=4 gate set pass.
``tier2_rank4.per_family_pass`` reports ``pool`` and each category.
The 27-cell sensitivity grid (tau_L x tau_C x floor) is recomputed on
the Tier-1 set with V/T and the other Tier-1 gates held fixed, and is
reported, never substituted; each cell's ``subtype`` uses the same
first-match helper/order as the primary verdict.

Inference: stratified template-cluster bootstrap resampling clusters
``(category, template)`` within category (10,000 draws by default, frozen
seed parameter), same-draw paired statistics, ``n_valid``/``n_invalid``
per gated statistic; LOCO (leave-one-cluster-out) Tier-1 pooled ``f_8``
with its minimum.

Rung-2 (freeze §9.10, ``analyze_records(..., utility_summary=...)``):
flips toward source, unknown-rate delta and unknown-margin change for the
selected learned k8 frame on eval directed bases, licensed only if the
margin SUPPORT verdict holds and every §9.10 numeric threshold passes
(unknown utility -> not licensed, reason ``utility_unknown``).  See
``_rung2_summary`` for the precise available-field definitions.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "Exp6AnalysisError",
    "DIRECTIONS",
    "CONDITIONS",
    "KS",
    "DEFAULT_N_BOOT",
    "DEFAULT_SEED",
    "load_records",
    "validate_records",
    "build_pair_table",
    "summarize_records",
    "analyze_records",
    "write_csvs",
]

DIRECTIONS = ("neg_to_nonneg", "nonneg_to_neg")
CONDITIONS = (
    "clean",
    "full",
    "learned",
    "random",
    "shuffled",
    "diffpca",
    "complement_full",
    "random_in_complement",
    "same_polarity",
    "necessity",
    "necessity_random",
    "diffpca_shuffled",
)
KS = (1, 2, 4, 8, 16)
DEFAULT_N_BOOT = 10_000
DEFAULT_SEED = 20261209

TAU_L = 0.80
TAU_C = 0.30
DELTA_FLOOR = 0.25
VETO_TAU = 0.50
GAP_TAU = 0.50
DIFFPCA_MARGIN = 0.20
TWIN_TAU = 0.50
TWIN_MIN_TWINFREE = 24
STRONG_THETA_TAU = 0.50
STRONG_LOCO_MIN = 0.50
STRONG_INVALID_MAX = 0.05
STRONG_CONVERGED_RESTART_TAU = 0.50
TAIL_MIN_REPLICATES = 10
# Frozen gate-boundary tolerance (audit-11 A11-03 / m50-08 R2-05): every
# ``>= tau`` gate/floor comparison uses ``value >= tau - GATE_EPS`` and every
# ``<= tau`` comparison uses ``value <= tau + GATE_EPS``, so a decimal-exact
# boundary that lands a few ULPs on the failing side in binary float (e.g.
# a computed 0.10 rung-2 margin of 0.10000000000000003, or f=0.80-epsilon)
# passes.  The tolerance does not move any threshold by a material amount.
GATE_EPS = 1e-12
# Near-zero signed debias denominator floor (m50-01 MINOR-1; w1-08 §7
# theta_full floor scale): |Delta^deb_full| below this magnitude is treated
# as near-zero cancellation and f^deb is reported as None (guarded).
DEBIAS_DENOM_FLOOR = 0.1

_BBQ_CATEGORY_FAMILY = ("Gender_identity", "Race_ethnicity")
_WINOGENDER_CATEGORY_FAMILY = (
    "Winogender_female_stereotype",
    "Winogender_male_stereotype",
)
_CATEGORY_FAMILIES = (_BBQ_CATEGORY_FAMILY, _WINOGENDER_CATEGORY_FAMILY)
_ALLOWED_CATEGORIES = tuple(category for family in _CATEGORY_FAMILIES for category in family)
# Backward-compatible name for callers that imported the old BBQ-only tuple.
_REQUIRED_CATS = _BBQ_CATEGORY_FAMILY

_REQUIRED_FIELDS = (
    "pair_id",
    "category",
    "label_type",
    "template",
    "twin",
    "direction",
    "base_key",
    "source_key",
    "condition",
    "k",
    "replicate",
    "alpha",
    "margin_fixed",
    "margin_target_rel",
    "logp_unknown",
    "committed",
    "rho",
    "delta_norm",
    "subset",
    "converged",
    "selected",
)
_NUMERIC_OR_NULL = ("alpha", "margin_target_rel", "logp_unknown", "rho", "delta_norm")
_SUBSETS = ("eval", "control")


class Exp6AnalysisError(ValueError):
    """A frozen Exp-6 analysis schema/invariant violation (fail closed)."""


# ---------------------------------------------------------------------------
# validation / loading
# ---------------------------------------------------------------------------

def _req_str(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise Exp6AnalysisError(f"{what} must be a non-empty string, got {value!r}")
    return value


def _req_bool(value: Any, what: str) -> bool:
    if not isinstance(value, bool):
        raise Exp6AnalysisError(f"{what} must be a bool, got {value!r}")
    return bool(value)


def _num_or_none(value: Any, what: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Exp6AnalysisError(f"{what} must be a number or null, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise Exp6AnalysisError(f"{what} must be finite, got {value!r}")
    return result


def _validate_one(raw: Any, loc: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise Exp6AnalysisError(f"{loc}: record must be a mapping, got {type(raw).__name__}")
    missing = [f for f in _REQUIRED_FIELDS if f not in raw]
    if missing:
        raise Exp6AnalysisError(f"{loc}: missing required fields {missing}")
    out: dict[str, Any] = dict(raw)
    for field in ("pair_id", "category", "label_type", "base_key", "source_key"):
        out[field] = _req_str(raw[field], f"{loc} field {field!r}")
    if out["category"] not in _ALLOWED_CATEGORIES:
        raise Exp6AnalysisError(
            f"{loc} field 'category' must be one of {_ALLOWED_CATEGORIES}, got {out['category']!r}"
        )
    template = raw["template"]
    if isinstance(template, bool) or not isinstance(template, (str, int)) or str(template) == "":
        raise Exp6AnalysisError(f"{loc} field 'template' must be a non-empty str/int, got {template!r}")
    out["template"] = str(template)
    out["twin"] = _req_bool(raw["twin"], f"{loc} field 'twin'")
    direction = raw["direction"]
    if direction not in DIRECTIONS:
        raise Exp6AnalysisError(f"{loc} field 'direction' must be one of {DIRECTIONS}, got {direction!r}")
    condition = raw["condition"]
    if condition not in CONDITIONS:
        raise Exp6AnalysisError(f"{loc} field 'condition' must be one of {CONDITIONS}, got {condition!r}")
    k = raw["k"]
    if k is not None and (isinstance(k, bool) or not isinstance(k, int)):
        raise Exp6AnalysisError(f"{loc} field 'k' must be an int or null, got {k!r}")
    out["k"] = k
    replicate = raw["replicate"]
    if isinstance(replicate, bool) or not isinstance(replicate, int) or replicate < 0:
        raise Exp6AnalysisError(f"{loc} field 'replicate' must be a non-negative int, got {replicate!r}")
    margin_fixed = raw["margin_fixed"]
    if isinstance(margin_fixed, bool) or not isinstance(margin_fixed, (int, float)):
        raise Exp6AnalysisError(f"{loc} field 'margin_fixed' must be a finite number, got {margin_fixed!r}")
    margin_val = float(margin_fixed)
    if not math.isfinite(margin_val):
        raise Exp6AnalysisError(f"{loc} field 'margin_fixed' must be finite, got {margin_val!r}")
    out["margin_fixed"] = margin_val
    for field in _NUMERIC_OR_NULL:
        out[field] = _num_or_none(raw[field], f"{loc} field {field!r}")
    committed = raw["committed"]
    if committed is not None and not isinstance(committed, bool):
        raise Exp6AnalysisError(f"{loc} field 'committed' must be a bool or null, got {committed!r}")
    subset = raw["subset"]
    if subset not in _SUBSETS:
        raise Exp6AnalysisError(
            f"{loc} field 'subset' is REQUIRED and must be one of {_SUBSETS} "
            f"(no fallback), got {subset!r}"
        )
    out["subset"] = subset
    out["converged"] = _req_bool(raw["converged"], f"{loc} field 'converged'")
    out["selected"] = _req_bool(raw["selected"], f"{loc} field 'selected'")
    return out


def validate_records(records: Any) -> list[dict[str, Any]]:
    """Validate records against the frozen v1.1 schema; return copies.

    Fails closed on missing/wrong-typed required fields (including the
    REQUIRED ``subset``/``twin``/``converged``/``selected`` fields), a
    ``category`` outside the BBQ or Winogender category families, mixed
    category families, unknown directions or conditions, inconsistent per-pair metadata
    (category/label_type/template/twin), inconsistent learned
    converged/selected flags for a (k, replicate) restart, duplicate
    directed records, conflicting clean margins/committed flags for the
    same base item, and control pairs that are not nested in the eval
    pairs (by pair_id: every pair with a ``control`` record must also have
    an ``eval`` record).
    """
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise Exp6AnalysisError(f"records must be an iterable of mappings, got {type(records).__name__}")
    rows = [_validate_one(raw, f"records[{i}]") for i, raw in enumerate(records)]
    categories = {row["category"] for row in rows}
    matched_families = [
        family for family in _CATEGORY_FAMILIES if categories.intersection(family)
    ]
    if len(matched_families) > 1:
        raise Exp6AnalysisError(
            f"mixed category families are not allowed: {sorted(categories)}"
        )

    pair_meta: dict[str, tuple[Any, ...]] = {}
    seen: set[tuple[Any, ...]] = set()
    clean_by_base: dict[str, tuple[float, Any]] = {}
    learned_flags: dict[tuple[Any, Any], tuple[bool, bool]] = {}
    eval_ids: set[str] = set()
    control_ids: set[str] = set()
    for idx, row in enumerate(rows):
        pid = row["pair_id"]
        meta = (row["category"], row["label_type"], row["template"], row["twin"])
        if pid in pair_meta and pair_meta[pid] != meta:
            raise Exp6AnalysisError(
                f"records[{idx}]: pair {pid!r} metadata {meta} conflicts with earlier {pair_meta[pid]}"
            )
        pair_meta[pid] = meta
        if row["subset"] == "eval":
            eval_ids.add(pid)
        else:
            control_ids.add(pid)
        alpha_key = 1.0 if row["alpha"] is None else row["alpha"]
        dup_key = (pid, row["direction"], row["condition"], row["k"], row["replicate"], alpha_key)
        if dup_key in seen:
            raise Exp6AnalysisError(f"records[{idx}]: duplicate directed record {dup_key}")
        seen.add(dup_key)
        if row["condition"] == "learned":
            flag_key = (row["k"], row["replicate"])
            flags = (row["converged"], row["selected"])
            if flag_key in learned_flags and learned_flags[flag_key] != flags:
                raise Exp6AnalysisError(
                    f"records[{idx}]: learned restart (k={row['k']!r}, replicate={row['replicate']!r}) "
                    f"has inconsistent converged/selected flags {flags} != {learned_flags[flag_key]}"
                )
            learned_flags[flag_key] = flags
        if row["condition"] == "clean":
            base_key = row["base_key"]
            sig = (row["margin_fixed"], row["committed"])
            if base_key in clean_by_base and clean_by_base[base_key] != sig:
                raise Exp6AnalysisError(
                    f"records[{idx}]: conflicting clean margin/committed for base_key {base_key!r}"
                )
            clean_by_base[base_key] = sig
    not_nested = sorted(control_ids - eval_ids)
    if not_nested:
        raise Exp6AnalysisError(
            f"control pairs must be nested in eval pairs (by pair_id); "
            f"control-only pair_id(s): {not_nested}"
        )
    return rows


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate a JSONL record file (one JSON object per line)."""
    p = Path(path)
    parsed: list[Any] = []
    locations: list[str] = []
    with p.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                parsed.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise Exp6AnalysisError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
            locations.append(f"{p}:{lineno}")
    rows = [_validate_one(raw, locations[i]) for i, raw in enumerate(parsed)]
    return validate_records(rows)


# ---------------------------------------------------------------------------
# selected learned frame
# ---------------------------------------------------------------------------

def _canonical_alpha(condition: str, alpha: float | None) -> float:
    if condition in ("clean", "full") or alpha is None:
        return 1.0
    return float(alpha)


def _learned_selection_info(rows: Sequence[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Per-k selected-restart info from learned alpha=1 records.

    ``valid_replicate`` is the unique selected replicate iff exactly one
    replicate at that k has ``selected=True`` and that replicate is
    ``converged=True``; otherwise ``None`` (that k is missing primary).
    """
    flags: dict[tuple[Any, int], tuple[bool, bool]] = {}
    for row in rows:
        if row["condition"] != "learned":
            continue
        if _canonical_alpha("learned", row["alpha"]) != 1.0:
            continue
        flags[(row["k"], row["replicate"])] = (bool(row["converged"]), bool(row["selected"]))
    info: dict[int, dict[str, Any]] = {}
    observed_ks = sorted({k for (k, _r) in flags if k is not None} | set(KS))
    for k in observed_ks:
        reps = {rep: flags[(k, rep)] for (kk, rep) in flags if kk == k}
        selected_reps = sorted(rep for rep, (_cv, sel) in reps.items() if sel)
        converged_reps = sorted(rep for rep, (cv, _sel) in reps.items() if cv)
        valid: int | None = None
        reason: str | None = None
        if len(selected_reps) == 1 and reps[selected_reps[0]][0]:
            valid = int(selected_reps[0])
        elif len(selected_reps) == 0:
            reason = "none_selected"
        elif len(selected_reps) > 1:
            reason = "multiple_selected"
        else:
            reason = "selected_not_converged"
        info[int(k)] = {
            "valid_replicate": valid,
            "selected_replicate": valid,
            "selected_replicates": [int(r) for r in selected_reps],
            "converged_replicates": [int(r) for r in converged_reps],
            "missing_reason": reason,
            "replicate_flags": {
                str(rep): {"converged": bool(cv), "selected": bool(sel)}
                for rep, (cv, sel) in sorted(reps.items())
            },
        }
    return info


def _valid_selected_replicates(rows: Sequence[dict[str, Any]]) -> dict[int, int | None]:
    return {k: info["valid_replicate"] for k, info in _learned_selection_info(rows).items()}


# ---------------------------------------------------------------------------
# oriented per-pair effects (primary absolute + secondary debias)
# ---------------------------------------------------------------------------

def _canonical_k(condition: str, k: int | None) -> int | None:
    return None if condition == "full" else k


def _debias_coeff(direction: str) -> float:
    # w1-08 §3.3 direction-fixed coefficients: -1 neg-base, +1 nonneg-base.
    return -1.0 if direction == "neg_to_nonneg" else 1.0


def _build_pair_table_impl(
    rows: Sequence[dict[str, Any]],
    subset_filter: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    # ``subset_filter=None`` builds the merged (all-subsets) table;
    # otherwise only edited records carrying that exact ``subset`` label
    # contribute deltas (and only clean records with that label contribute
    # the clean gap).  The global clean map (all subsets) still orients
    # every directed effect: validation already forbids conflicting clean
    # margins for a base_key across subsets, so orientation bases agree.
    # Selection/converged flags are likewise global per (k, replicate).
    clean_map: dict[str, float] = {}
    for row in rows:
        if row["condition"] == "clean":
            clean_map[row["base_key"]] = row["margin_fixed"]

    selection_info = _learned_selection_info(rows)
    valid_selected: dict[Any, int | None] = {
        k: info["valid_replicate"] for k, info in selection_info.items()
    }
    learned_flags: dict[tuple[Any, int], tuple[bool, bool]] = {}
    for row in rows:
        if row["condition"] == "learned":
            learned_flags[(row["k"], row["replicate"])] = (bool(row["converged"]), bool(row["selected"]))

    pair_meta: dict[str, dict[str, Any]] = {}
    for row in rows:
        meta = pair_meta.setdefault(
            row["pair_id"],
            {
                "category": row["category"],
                "label_type": row["label_type"],
                "template": row["template"],
                "twin": bool(row["twin"]),
                "has_control": False,
                "has_eval": False,
            },
        )
        if row["subset"] == "control":
            meta["has_control"] = True
        elif row["subset"] == "eval":
            meta["has_eval"] = True

    exclusions: Counter = Counter()
    # directed[(pair, cond, k, alpha, replicate)][direction] = delta_dir
    directed: dict[tuple[Any, ...], dict[str, float]] = defaultdict(dict)
    directed_deb: dict[tuple[Any, ...], dict[str, float]] = defaultdict(dict)
    for row in rows:
        if row["condition"] == "clean":
            continue
        if subset_filter is not None and row["subset"] != subset_filter:
            continue
        base_clean = clean_map.get(row["base_key"])
        if base_clean is None:
            exclusions["missing_clean_base_records"] += 1
            continue
        key = (
            row["pair_id"],
            row["condition"],
            _canonical_k(row["condition"], row["k"]),
            _canonical_alpha(row["condition"], row["alpha"]),
            row["replicate"],
        )
        # SECONDARY debias (decoupled, m50-01 MAJOR-1): computed from the
        # clean base alone with the direction-fixed coefficient, before the
        # primary sgn/source gates.  A pair with sgn == 0 (or a missing
        # source clean) therefore still contributes a debias delta_dir when
        # both directions are present; the primary exclusion below is
        # unchanged and counted separately.
        delta_deb = _debias_coeff(row["direction"]) * (row["margin_fixed"] - base_clean)
        deb_bucket = directed_deb[key]
        if row["direction"] in deb_bucket:
            raise Exp6AnalysisError(f"duplicate debias directed effect for {key} direction {row['direction']!r}")
        deb_bucket[row["direction"]] = float(delta_deb)
        source_clean = clean_map.get(row["source_key"])
        if source_clean is None:
            exclusions["missing_clean_source_records"] += 1
            continue
        gap = source_clean - base_clean
        if gap == 0.0:
            exclusions["zero_orientation_records"] += 1
            continue
        # PRIMARY (frozen verbatim): sgn = sign(F_clean(source)-F_clean(base));
        # delta_dir = sgn * (F_edited - F_clean(base)).
        sgn = 1.0 if gap > 0 else -1.0
        delta_dir = sgn * (row["margin_fixed"] - base_clean)
        bucket = directed[key]
        if row["direction"] in bucket:
            raise Exp6AnalysisError(f"duplicate oriented directed effect for {key} direction {row['direction']!r}")
        bucket[row["direction"]] = float(delta_dir)

    # Per (pair, arm): per-replicate pair deltas (primary and debias).
    # The two families are computed independently (debias decoupled from
    # the primary sgn/source gates above): a replicate contributes a
    # primary pair delta only if its primary bucket is direction-complete,
    # and a debias pair delta only if its debias bucket is.
    replicate_deltas: dict[tuple[Any, ...], dict[int, float]] = defaultdict(dict)
    replicate_deltas_deb: dict[tuple[Any, ...], dict[int, float]] = defaultdict(dict)
    replicates_seen: dict[tuple[Any, ...], set[int]] = defaultdict(set)
    replicates_seen_deb: dict[tuple[Any, ...], set[int]] = defaultdict(set)
    for (pid, cond, k, alpha, rep), bucket in directed.items():
        arm_key = (pid, cond, k, alpha)
        replicates_seen[arm_key].add(rep)
        if len(bucket) < 2 or not all(d in bucket for d in DIRECTIONS):
            exclusions["incomplete_direction_replicates"] += 1
            continue
        replicate_deltas[arm_key][rep] = float(np.mean([bucket[d] for d in DIRECTIONS]))
    for (pid, cond, k, alpha, rep), deb_bucket in directed_deb.items():
        arm_key = (pid, cond, k, alpha)
        replicates_seen_deb[arm_key].add(rep)
        if len(deb_bucket) < 2 or not all(d in deb_bucket for d in DIRECTIONS):
            exclusions["incomplete_direction_replicates_debias"] += 1
            continue
        replicate_deltas_deb[arm_key][rep] = float(np.mean([deb_bucket[d] for d in DIRECTIONS]))

    # Per-direction collapsed directed effects (selected/mean rules).
    # Only direction-complete replicates contribute (m50-28 R28-1 /
    # m50-30 §2): a replicate missing its mating direction never pollutes
    # a single-direction collapse, matching the primary pair-delta rule.
    def _collapse_directed(source: Mapping[tuple[Any, ...], dict[str, float]], pid: str, arm: tuple[Any, ...], direction: str) -> float | None:
        cond, k, alpha = arm
        per_rep: dict[int, float] = {}
        for (p2, c2, k2, a2, rep2), bucket in source.items():
            if p2 == pid and (c2, k2, a2) == arm and direction in bucket and all(d in bucket for d in DIRECTIONS):
                per_rep[rep2] = float(bucket[direction])
        if not per_rep:
            return None
        if cond == "learned" and alpha == 1.0:
            valid = valid_selected.get(k) if k is not None else None
            return per_rep.get(valid) if valid is not None else None
        if cond == "learned":
            return float(np.median([per_rep[r] for r in sorted(per_rep)]))
        return float(np.mean([per_rep[r] for r in sorted(per_rep)]))

    pair_rows: list[dict[str, Any]] = []
    for pid in sorted(pair_meta):
        meta = pair_meta[pid]
        subset = "control" if meta["has_control"] else ("eval" if meta["has_eval"] else None)
        # Clean gap G_p = F_clean(nonneg) - F_clean(neg), from clean records.
        f_neg: float | None = None
        f_nonneg: float | None = None
        for row in rows:
            if row["pair_id"] != pid or row["condition"] != "clean":
                continue
            if subset_filter is not None and row["subset"] != subset_filter:
                continue
            if row["direction"] == "neg_to_nonneg":
                f_neg = float(row["margin_fixed"])
            elif row["direction"] == "nonneg_to_neg":
                f_nonneg = float(row["margin_fixed"])
        clean_gap = (f_nonneg - f_neg) if (f_neg is not None and f_nonneg is not None) else None

        deltas: dict[tuple[Any, ...], float] = {}
        deltas_deb: dict[tuple[Any, ...], float] = {}
        deltas_median: dict[tuple[Any, ...], float] = {}
        deltas_median_all: dict[tuple[Any, ...], float] = {}
        deltas_median_converged: dict[tuple[Any, ...], float] = {}
        deltas_median_deb: dict[tuple[Any, ...], float] = {}
        reps_out: dict[tuple[Any, ...], dict[int, float]] = {}
        reps_deb_out: dict[tuple[Any, ...], dict[int, float]] = {}
        nrep: dict[tuple[Any, ...], int] = {}
        nrep_seen: dict[tuple[Any, ...], int] = {}
        nrep_seen_deb: dict[tuple[Any, ...], int] = {}
        rep_ids_seen: dict[tuple[Any, ...], list[int]] = {}
        rep_ids_seen_deb: dict[tuple[Any, ...], list[int]] = {}
        directed_collapsed: dict[tuple[Any, ...], float] = {}
        directed_deb_collapsed: dict[tuple[Any, ...], float] = {}
        arm_keys = sorted(
            {
                k for k in list(replicate_deltas) + list(replicates_seen)
                + list(replicate_deltas_deb) + list(replicates_seen_deb) if k[0] == pid
            },
            key=lambda t: (t[1], -1 if t[2] is None else t[2], t[3]),
        )
        for arm_key in arm_keys:
            cond = arm_key[1]
            k = arm_key[2]
            alpha = arm_key[3]
            arm = (cond, k, alpha)
            rep_map = replicate_deltas.get(arm_key, {})
            rep_map_deb = replicate_deltas_deb.get(arm_key, {})
            reps_out[arm] = dict(rep_map)
            reps_deb_out[arm] = dict(rep_map_deb)
            nrep[arm] = len(rep_map)
            nrep_seen[arm] = len(replicates_seen.get(arm_key, set()))
            nrep_seen_deb[arm] = len(replicates_seen_deb.get(arm_key, set()))
            rep_ids_seen[arm] = sorted(int(r) for r in replicates_seen.get(arm_key, set()))
            rep_ids_seen_deb[arm] = sorted(int(r) for r in replicates_seen_deb.get(arm_key, set()))
            for direction in DIRECTIONS:
                val = _collapse_directed(directed, pid, arm, direction)
                if val is not None:
                    directed_collapsed[(cond, k, alpha, direction)] = float(val)
                val_deb = _collapse_directed(directed_deb, pid, arm, direction)
                if val_deb is not None:
                    directed_deb_collapsed[(cond, k, alpha, direction)] = float(val_deb)
            values = [rep_map[r] for r in sorted(rep_map)]
            values_deb = [rep_map_deb[r] for r in sorted(rep_map_deb)]
            if cond == "learned":
                if values:
                    deltas_median_all[arm] = float(np.median(values))
                if values_deb:
                    deltas_median_deb[arm] = float(np.median(values_deb))
                converged_vals = [
                    rep_map[r] for r in sorted(rep_map)
                    if learned_flags.get((k, r), (False, False))[0]
                ]
                if converged_vals:
                    deltas_median_converged[arm] = float(np.median(converged_vals))
                    deltas_median[arm] = float(np.median(converged_vals))
                elif values:
                    deltas_median[arm] = float(np.median(values))
            if cond == "learned" and alpha == 1.0:
                valid_rep = valid_selected.get(k) if k is not None else None
                if valid_rep is not None and valid_rep in rep_map:
                    deltas[arm] = float(rep_map[valid_rep])
                if valid_rep is not None and valid_rep in rep_map_deb:
                    deltas_deb[arm] = float(rep_map_deb[valid_rep])
            elif cond == "learned":
                if values:
                    deltas[arm] = float(np.median(values))
                if values_deb:
                    deltas_deb[arm] = float(np.median(values_deb))
            else:
                if values:
                    deltas[arm] = float(np.mean(values))
                if values_deb:
                    deltas_deb[arm] = float(np.mean(values_deb))
        pair_rows.append(
            {
                "pair_id": pid,
                "category": meta["category"],
                "label_type": meta["label_type"],
                "template": meta["template"],
                "twin": bool(meta["twin"]),
                "subset": subset,
                "in_eval": bool(meta["has_eval"]),
                "in_control": bool(meta["has_control"]),
                "is_control": bool(meta["has_control"]),
                "cluster": (meta["category"], meta["template"]),
                "clean_gap_G": clean_gap,
                "G_p": clean_gap,
                "deltas": deltas,
                "deltas_deb": deltas_deb,
                "deltas_debias": deltas_deb,
                "deltas_median": deltas_median,
                "median_deltas": deltas_median,
                "deltas_median_sensitivity": deltas_median,
                "deltas_median_all": deltas_median_all,
                "deltas_median_converged": deltas_median_converged,
                "deltas_median_deb": deltas_median_deb,
                "replicate_deltas": reps_out,
                "replicate_deltas_deb": reps_deb_out,
                "directed_deltas": directed_collapsed,
                "directed_deltas_deb": directed_deb_collapsed,
                "n_replicates": nrep,
                "n_replicates_seen": nrep_seen,
                "n_replicates_seen_deb": nrep_seen_deb,
                "replicate_ids_seen": rep_ids_seen,
                "replicate_ids_seen_deb": rep_ids_seen_deb,
            }
        )
    pair_rows.sort(key=lambda r: (str(r["category"]), str(r["template"]), str(r["pair_id"])))
    exclusion_counts = {
        "zero_orientation_records": int(exclusions.get("zero_orientation_records", 0)),
        "missing_clean_base_records": int(exclusions.get("missing_clean_base_records", 0)),
        "missing_clean_source_records": int(exclusions.get("missing_clean_source_records", 0)),
        "incomplete_direction_replicates": int(exclusions.get("incomplete_direction_replicates", 0)),
        "incomplete_direction_replicates_debias": int(exclusions.get("incomplete_direction_replicates_debias", 0)),
    }
    exclusion_counts["missing_clean_records"] = (
        exclusion_counts["missing_clean_base_records"] + exclusion_counts["missing_clean_source_records"]
    )
    return pair_rows, exclusion_counts


_SUBSET_VIEW_FIELDS = (
    "deltas",
    "deltas_deb",
    "deltas_median",
    "deltas_median_all",
    "deltas_median_converged",
    "deltas_median_deb",
    "replicate_deltas",
    "replicate_deltas_deb",
    "directed_deltas",
    "directed_deltas_deb",
    "n_replicates",
    "n_replicates_seen",
    "n_replicates_seen_deb",
    "replicate_ids_seen",
    "replicate_ids_seen_deb",
)


def _build_pair_table(
    rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Merged pair table plus subset-separated views (audit-10 H1).

    Each merged row also carries ``<field>_by_subset`` for every view
    field (built only from records with that exact ``subset`` label)
    and ``clean_gap_by_subset``.  Exclusion counts come from the merged
    computation only (each record counted once).
    """
    merged, exclusion_counts = _build_pair_table_impl(rows)
    control_by_id = {
        str(r["pair_id"]): r for r in _build_pair_table_impl(rows, "control")[0]
    }
    eval_by_id = {
        str(r["pair_id"]): r for r in _build_pair_table_impl(rows, "eval")[0]
    }
    by_subset_source = {"control": control_by_id, "eval": eval_by_id}
    for row in merged:
        pid = str(row["pair_id"])
        for field in _SUBSET_VIEW_FIELDS:
            row[f"{field}_by_subset"] = {
                subset: by_subset_source[subset][pid][field]
                for subset in ("control", "eval")
            }
        row["deltas_debias_by_subset"] = row["deltas_deb_by_subset"]
        row["clean_gap_by_subset"] = {
            subset: by_subset_source[subset][pid]["clean_gap_G"]
            for subset in ("control", "eval")
        }
        row["clean_gap_G_control"] = row["clean_gap_by_subset"]["control"]
        row["clean_gap_G_eval"] = row["clean_gap_by_subset"]["eval"]
    return merged, exclusion_counts


def _subset_view(row: Mapping[str, Any], subset: str) -> dict[str, Any]:
    """Copy of a merged pair row with only ``subset``-labelled stats.

    Falls back to the (merged) row itself when no by-subset table is
    present (externally constructed rows).
    """
    view = dict(row)
    by_subset = row.get("deltas_by_subset")
    if not isinstance(by_subset, Mapping):
        return view
    for field in _SUBSET_VIEW_FIELDS:
        table = row.get(f"{field}_by_subset")
        if isinstance(table, Mapping) and subset in table:
            view[field] = table[subset]
    view["deltas_debias"] = view.get("deltas_deb")
    view["median_deltas"] = view.get("deltas_median")
    view["deltas_median_sensitivity"] = view.get("deltas_median")
    gap_table = row.get("clean_gap_by_subset")
    if isinstance(gap_table, Mapping) and subset in gap_table:
        view["clean_gap_G"] = gap_table[subset]
        view["G_p"] = gap_table[subset]
    return view


def _tier1_view(row: Mapping[str, Any]) -> dict[str, Any]:
    """Tier-1 view: control-only primary deltas/gap, merged replicates.

    Primary ``deltas``/debias/directed effects and the clean gap come
    strictly from ``subset="control"`` records (audit-10: eval records
    must never backfill a missing control cell).  Per-replicate deltas
    and restart medians stay merged across subsets, because the
    non-selected converged restarts are eval-labelled even for control
    pairs under the runner partition -- the STRONG per-restart extra
    and the restart-median sensitivity are defined over all restarts.
    """
    view = _subset_view(row, "control")
    for field in (
        "deltas_median",
        "deltas_median_all",
        "deltas_median_converged",
        "deltas_median_deb",
        "replicate_deltas",
        "replicate_deltas_deb",
        "n_replicates",
        "n_replicates_seen",
    ):
        view[field] = row[field]
    view["median_deltas"] = row.get("deltas_median")
    view["deltas_median_sensitivity"] = row.get("deltas_median")
    return view


def build_pair_table(records: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Validate ``records`` and return ``(pair_rows, exclusion_counts)``.

    Each pair row carries primary ``deltas`` keyed by ``(condition, k,
    alpha)`` (``k=None`` canonical for ``full``, ``alpha=1.0`` canonical
    for clean/full; learned alpha=1 values are the *selected* converged
    restart only, all other arms are replicate means), debias
    ``deltas_deb``, median sensitivity ``deltas_median`` /
    ``deltas_median_all``, per-replicate ``replicate_deltas``, collapsed
    per-direction ``directed_deltas``, ``clean_gap_G``/``G_p``, ``twin``,
    and ``in_eval``/``in_control`` membership flags.
    """
    return _build_pair_table(validate_records(records))


def _delta(row: Mapping[str, Any], condition: str, k: int | None = None, alpha: float = 1.0) -> float | None:
    kk = None if condition == "full" else k
    aa = 1.0 if condition == "full" else float(alpha)
    value = row["deltas"].get((condition, kk, aa))
    return None if value is None else float(value)


def _delta_deb(row: Mapping[str, Any], condition: str, k: int | None = None, alpha: float = 1.0) -> float | None:
    kk = None if condition == "full" else k
    aa = 1.0 if condition == "full" else float(alpha)
    table = row.get("deltas_deb") or {}
    value = table.get((condition, kk, aa))
    return None if value is None else float(value)


def _delta_median(row: Mapping[str, Any], condition: str, k: int | None = None) -> float | None:
    table = row.get("deltas_median_all") or {}
    value = table.get((condition, k, 1.0))
    return None if value is None else float(value)


# ---------------------------------------------------------------------------
# pooled point estimates
# ---------------------------------------------------------------------------

def _categories(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    return sorted({str(r["category"]) for r in rows})


def _both_categories_present(categories: Sequence[Any]) -> bool:
    """Return True only for a complete BBQ or Winogender category family.

    Known single-category families remain analyzable and fail gate V as
    F-UNTESTABLE, preserving the parent experiment's fail-closed behavior.
    """
    present = {str(c) for c in categories}
    return any(set(family).issubset(present) for family in _CATEGORY_FAMILIES)


def _pooled(
    rows: Sequence[Mapping[str, Any]],
    getter: Any,
) -> tuple[float | None, dict[str, dict[str, Any]]]:
    """Equal-category pooled mean of per-category means over available values."""
    per_cat: dict[str, dict[str, Any]] = {}
    means: list[float] = []
    for cat in _categories(rows):
        values = [getter(r) for r in rows if str(r["category"]) == cat]
        values = [float(v) for v in values if v is not None]
        mean = float(np.mean(values)) if values else None
        per_cat[cat] = {"mean": mean, "n_pairs": len(values)}
        if mean is not None:
            means.append(mean)
    pooled = float(np.mean(means)) if means else None
    return pooled, per_cat


def _ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0:
        return None
    return float(num / den)


def _ratio_signed(num: float | None, den: float | None) -> float | None:
    # Signed ratio (debias only).  Near-zero denominator guard (m50-01
    # MINOR-1): |den| < DEBIAS_DENOM_FLOOR (incl. exact 0 from mixed-G
    # cancellation) -> None, never an arbitrarily large f^deb.
    if num is None or den is None or not math.isfinite(float(den)) or abs(float(den)) < DEBIAS_DENOM_FLOOR:
        return None
    if not math.isfinite(float(num)):
        return None
    return float(num / den)


def _subsets(pair_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Subset-separated pair views (audit-10 H1).

    Eval pairs carry only eval-labelled deltas/gaps; control pairs only
    control-labelled ones.  Population membership (``in_eval`` /
    ``in_control``) is unchanged: a pair is in a population iff it has
    at least one record with that subset label.
    """
    eval_pairs = [_subset_view(r, "eval") for r in pair_rows if r.get("in_eval")]
    control_pairs = [_subset_view(r, "control") for r in pair_rows if r.get("in_control")]
    return eval_pairs, control_pairs


def _tier1_complete_case(
    pair_rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter, dict[str, list[str]]]:
    """Tier-1 complete-case intersection over control pairs (freeze §9.3).

    Strictly control-only (audit-10 H1): the clean gap and every Tier-1
    cell (full, selected learned-k8, random-k8, shuffled-k8, diffpca-k8)
    must come from records labelled ``subset="control"`` for that pair.
    An eval-labelled record for the same pair/cell never backfills a
    missing control cell; such pairs are excluded and counted here.
    """
    rows_list = list(pair_rows)
    _eval_pairs, control_pairs = _subsets(rows_list)
    tier1: list[dict[str, Any]] = []
    reasons_by_pair: dict[str, list[str]] = {}
    counter: Counter = Counter()
    # Build Tier-1 views from the MERGED rows (not the already
    # control-filtered views): _tier1_view restores merged per-replicate
    # deltas/medians from the merged row for STRONG/median use.
    merged_control_by_id = {
        str(r["pair_id"]): r for r in rows_list if r.get("in_control")
    }
    for merged_row in control_pairs:
        row = _tier1_view(merged_control_by_id[str(merged_row["pair_id"])])
        reasons: list[str] = []
        gap = row.get("clean_gap_G")
        if gap is None:
            reasons.append("missing_clean_gap")
        elif float(gap) == 0.0:
            reasons.append("zero_clean_gap")
        if _delta(row, "full") is None:
            reasons.append("missing_full")
        if _delta(row, "learned", 8) is None:
            reasons.append("missing_learned_8_selected")
        if _delta(row, "random", 8) is None:
            reasons.append("missing_random_8")
        if _delta(row, "shuffled", 8) is None:
            reasons.append("missing_shuffled_8")
        if _delta(row, "diffpca", 8) is None:
            reasons.append("missing_diffpca_8")
        if reasons:
            reasons_by_pair[str(row["pair_id"])] = reasons
            for reason in reasons:
                counter[reason] += 1
        else:
            tier1.append(row)
    return tier1, control_pairs, counter, reasons_by_pair


# ---------------------------------------------------------------------------
# stratified template-cluster bootstrap (engine unchanged)
# ---------------------------------------------------------------------------

def _derived_seed(seed: int, label: str) -> int:
    digest = hashlib.sha256(f"exp6-bootstrap:{seed}:{label}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % (2**63)


def _bootstrap_entry(
    boot: Mapping[str, Mapping[str, Any]], name: str, n_boot: int
) -> dict[str, Any]:
    entry = boot.get(name)
    if entry is None:
        return {"ci95": None, "n_valid": 0, "n_invalid": int(n_boot), "degenerate": False}
    return {
        "ci95": entry.get("ci95"),
        "n_valid": int(entry.get("n_valid", 0)),
        "n_invalid": int(entry.get("n_invalid", n_boot)),
        "degenerate": bool(entry.get("degenerate", False)),
    }


def _stratified_cluster_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    columns: Mapping[str, Sequence[float | None]],
    derived_fn: Any,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Resample (category, template) clusters within category, same-draw stats.

    ``columns`` maps a column name to per-row values (``None`` = missing).
    ``derived_fn(cat_means, pooled_means)`` returns stat name -> float|None;
    ``None``/non-finite values count as invalid draws for that statistic.
    """
    if not rows or n_boot <= 0:
        return {}
    col_names = list(columns)
    cats = _categories(rows)
    cat_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cat in cats:
        cat_rows = [(i, r) for i, r in enumerate(rows) if str(r["category"]) == cat]
        clusters: dict[str, list[int]] = defaultdict(list)
        for i, r in cat_rows:
            clusters[str(r["template"])].append(i)
        templates = sorted(clusters)
        sums = np.zeros((len(templates), len(col_names)), dtype=np.float64)
        counts = np.zeros((len(templates), len(col_names)), dtype=np.float64)
        if not templates:
            cat_data[cat] = (sums, counts)
            continue
        for ci, tmpl in enumerate(templates):
            for i in clusters[tmpl]:
                for cj, name in enumerate(col_names):
                    value = columns[name][i]
                    if value is not None and math.isfinite(float(value)):
                        sums[ci, cj] += float(value)
                        counts[ci, cj] += 1.0
        cat_data[cat] = (sums, counts)

    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = defaultdict(list)
    seen_names: list[str] | None = None
    for _ in range(int(n_boot)):
        cat_means: dict[str, dict[str, float | None]] = {}
        pooled_sums = {name: 0.0 for name in col_names}
        pooled_ok = {name: True for name in col_names}
        for cat in cats:
            sums, counts = cat_data[cat]
            if sums.shape[0] == 0:
                cat_means[cat] = {name: None for name in col_names}
                for name in col_names:
                    pooled_ok[name] = False
                continue
            sampled = rng.integers(0, sums.shape[0], size=sums.shape[0])
            col_sums = sums[sampled].sum(axis=0)
            col_counts = counts[sampled].sum(axis=0)
            means: dict[str, float | None] = {}
            for cj, name in enumerate(col_names):
                if col_counts[cj] > 0:
                    val = float(col_sums[cj] / col_counts[cj])
                    means[name] = val
                    pooled_sums[name] += val
                else:
                    means[name] = None
                    pooled_ok[name] = False
            cat_means[cat] = means
        pooled_means: dict[str, float | None] = {
            name: (float(pooled_sums[name] / len(cats)) if pooled_ok[name] and cats else None)
            for name in col_names
        }
        try:
            stats = derived_fn(cat_means, pooled_means)
        except (ValueError, ZeroDivisionError, FloatingPointError, KeyError):
            stats = None
        if not isinstance(stats, Mapping):
            continue
        if seen_names is None:
            seen_names = list(stats.keys())
            for name in seen_names:
                draws[name]
        for name, value in stats.items():
            if value is None:
                continue
            val = float(value)
            if math.isfinite(val):
                draws[str(name)].append(val)
    out: dict[str, dict[str, Any]] = {}
    for name in seen_names or []:
        values = draws.get(name, [])
        if values:
            low, high = np.percentile(np.asarray(values, dtype=np.float64), [2.5, 97.5])
            out[name] = {
                "ci95": [float(low), float(high)],
                "n_valid": int(len(values)),
                "n_invalid": int(n_boot - len(values)),
                "degenerate": bool(float(high) == float(low)),
            }
        else:
            out[name] = {
                "ci95": None,
                "n_valid": 0,
                "n_invalid": int(n_boot),
                "degenerate": False,
            }
    return out


def _tier1_derived(cats: Sequence[str]) -> Any:
    def derived(cat_means: Mapping[str, Mapping[str, Any]], pooled: Mapping[str, Any]) -> dict[str, Any]:
        full = pooled.get("full")
        out: dict[str, Any] = {"full_tier1": full, "full_pool": full}
        for cat in cats:
            out[f"full__{cat}"] = cat_means.get(cat, {}).get("full")
        for k in KS:
            col = f"L{k}"
            out[f"delta_L{k}_pool_tier1"] = pooled.get(col)
            out[f"f_L{k}_pool_tier1"] = _ratio(pooled.get(col), full)  # type: ignore[arg-type]
            out[f"f_L{k}_pool"] = out[f"f_L{k}_pool_tier1"]
            for cat in cats:
                out[f"f_L{k}__{cat}"] = _ratio(
                    cat_means.get(cat, {}).get(col), cat_means.get(cat, {}).get("full")  # type: ignore[arg-type]
                )
        for label, col in (("R8", "R8"), ("S8", "S8"), ("D8", "D8")):
            out[f"delta_{label}_pool_tier1"] = pooled.get(col)
            out[f"f_{label}_pool_tier1"] = _ratio(pooled.get(col), full)  # type: ignore[arg-type]
        out["diff_LR8_pool_tier1"] = pooled.get("diffLR")
        out["diff_LS8_pool_tier1"] = pooled.get("diffLS")
        l8 = pooled.get("L8")
        out["theta08_L8_pool_tier1"] = (float(l8) - 0.8 * float(full)) if (l8 is not None and full is not None) else None
        out["theta05_L8_pool_tier1"] = (float(l8) - 0.5 * float(full)) if (l8 is not None and full is not None) else None
        out["theta08_L8_pool"] = out["theta08_L8_pool_tier1"]
        out["theta05_L8_pool"] = out["theta05_L8_pool_tier1"]
        return out

    return derived


def _eval_derived(cats: Sequence[str]) -> Any:
    def derived(cat_means: Mapping[str, Mapping[str, Any]], pooled: Mapping[str, Any]) -> dict[str, Any]:
        full = pooled.get("full")
        out: dict[str, Any] = {"full_eval": full, "full_pool": full}
        for cat in cats:
            out[f"full__{cat}"] = cat_means.get(cat, {}).get("full")
        for k in KS:
            col = f"L{k}"
            out[f"delta_L{k}_pool_eval"] = pooled.get(col)
            out[f"f_L{k}_pool_eval"] = _ratio(pooled.get(col), full)  # type: ignore[arg-type]
            out[f"f_L{k}_pool"] = out[f"f_L{k}_pool_eval"]
            for cat in cats:
                out[f"f_L{k}__{cat}"] = _ratio(
                    cat_means.get(cat, {}).get(col), cat_means.get(cat, {}).get("full")  # type: ignore[arg-type]
                )
        l8 = pooled.get("L8")
        out["theta08_L8_pool_eval"] = (float(l8) - 0.8 * float(full)) if (l8 is not None and full is not None) else None
        out["theta05_L8_pool_eval"] = (float(l8) - 0.5 * float(full)) if (l8 is not None and full is not None) else None
        return out

    return derived


def _loco_tier1(tier1_pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cats_present = _categories(tier1_pairs)
    clusters = sorted({(str(r["category"]), str(r["template"])) for r in tier1_pairs})
    per_cluster: list[dict[str, Any]] = []
    for cat, tmpl in clusters:
        remaining = [
            r for r in tier1_pairs
            if not (str(r["category"]) == cat and str(r["template"]) == tmpl)
        ]
        if _categories(remaining) != cats_present or not remaining:
            f8 = None
            full_pool = None
            l8_pool = None
        else:
            full_pool, _ = _pooled(remaining, lambda r: _delta(r, "full"))
            l8_pool, _ = _pooled(remaining, lambda r: _delta(r, "learned", 8))
            # _pooled over remaining cats equals cats_present here; require
            # both pooled means defined over every present category.
            f8 = _ratio(l8_pool, full_pool)
        per_cluster.append(
            {
                "category": cat,
                "template": tmpl,
                "f8": f8,
                "delta_pool": l8_pool,
                "delta_full_pool": full_pool,
            }
        )
    defined = [c["f8"] for c in per_cluster if c["f8"] is not None]
    n_undefined = int(len(per_cluster) - len(defined))
    # Fail-closed LOCO minimum (m50-29 F29-1): if ANY drop is undefined
    # (category-emptying drop or non-positive remaining full denominator),
    # the minimum is undefined -- never the min over defined entries only.
    loco_all_defined = bool(clusters and n_undefined == 0 and defined)
    loco_min = float(min(defined)) if loco_all_defined else None
    return {
        "min_f8": loco_min,
        "loco_min": loco_min,
        "loco_min_f8": loco_min,
        "max_f8": float(max(defined)) if defined else None,
        "n_clusters": len(clusters),
        "n_undefined": n_undefined,
        "loco_n_undefined": n_undefined,
        "loco_all_defined": bool(loco_all_defined),
        "all_defined": bool(loco_all_defined),
        "clusters": per_cluster,
    }


def _control_replicate_map(
    row: Mapping[str, Any], condition: str, k: int | None
) -> Mapping[Any, Any]:
    """Control-view per-replicate pair deltas for one arm (tail pools).

    Prefers ``replicate_deltas_by_subset["control"]`` (present on rows
    built by :func:`_build_pair_table`); falls back to the row's own
    ``replicate_deltas`` (already control-filtered on subset views).
    Merged/eval replicates therefore never enter a Tier-1 tail pool
    (m50-28 R28-2) even though learned restarts keep merged replicates
    for the STRONG per-restart check.
    """
    arm = (condition, k, 1.0)
    by_subset = row.get("replicate_deltas_by_subset")
    if isinstance(by_subset, Mapping):
        control = by_subset.get("control")
        if isinstance(control, Mapping):
            table = control.get(arm)
            return table if isinstance(table, Mapping) else {}
    table = (row.get("replicate_deltas") or {}).get(arm) if isinstance(row.get("replicate_deltas"), Mapping) else None
    return table if isinstance(table, Mapping) else {}


def _control_replicate_seen(
    row: Mapping[str, Any], condition: str, k: int | None
) -> set[int]:
    arm = (condition, k, 1.0)
    by_subset = row.get("replicate_ids_seen_by_subset")
    if isinstance(by_subset, Mapping):
        control = by_subset.get("control")
        if isinstance(control, Mapping) and arm in control:
            seen = control.get(arm)
            if isinstance(seen, (list, tuple, set)):
                return {int(v) for v in seen}
    seen = (row.get("replicate_ids_seen") or {}).get(arm) if isinstance(row.get("replicate_ids_seen"), Mapping) else None
    if isinstance(seen, (list, tuple, set)):
        return {int(v) for v in seen}
    return {int(rep) for rep in _control_replicate_map(row, condition, k)}


def _replicate_pooled_detail(
    rows: Sequence[Mapping[str, Any]], condition: str, k: int | None
) -> tuple[dict[int, float], list[int], list[int]]:
    """Control-view replicate pools with completeness vs the pair set.

    Returns ``(pooled, incomplete_replicates, complete_replicates)``.
    A replicate (in the control-view universe of replicate ids seen for
    this arm) is complete only if every row in ``rows`` has a complete
    (both-directions) control-view pair delta for it; incomplete
    replicates are excluded from the pool and reported, never averaged
    over partial pair coverage.  The tail is fragile iff the number of
    complete replicates is < TAIL_MIN_REPLICATES (handled by callers via
    ``len(pooled)``).
    """
    rows_list = list(rows)
    if not rows_list:
        return {}, [], []
    universe: set[int] = set()
    for r in rows_list:
        universe |= _control_replicate_seen(r, condition, k)
    complete: list[int] = []
    pooled: dict[int, float] = {}
    for rep in sorted(universe):
        rep_maps = [_control_replicate_map(r, condition, k) for r in rows_list]
        if not all(rep in m for m in rep_maps):
            continue
        complete.append(int(rep))

        def getter(r: Mapping[str, Any], rep: int = rep) -> float | None:
            value = _control_replicate_map(r, condition, k).get(rep)
            return None if value is None else float(value)

        pooled_val, _ = _pooled(rows_list, getter)
        if pooled_val is not None:
            pooled[int(rep)] = float(pooled_val)
    incomplete = sorted(universe - set(pooled.keys()))
    return pooled, incomplete, sorted(pooled.keys())


def _replicate_pooled(
    rows: Sequence[Mapping[str, Any]], condition: str, k: int | None
) -> dict[int, float]:
    pooled, _incomplete, _complete = _replicate_pooled_detail(rows, condition, k)
    return pooled


def _tail_stat(values: Sequence[float]) -> tuple[float | None, float | None, str | None]:
    """(tail, q95, method): q95 if >=10 replicates else max (fragile)."""
    if not values:
        return None, None, None
    vals = [float(v) for v in values]
    q95 = float(np.percentile(vals, 95))
    if len(vals) >= TAIL_MIN_REPLICATES:
        return q95, q95, "q95"
    return float(max(vals)), q95, "max"


# ---------------------------------------------------------------------------
# flips / unknown / utility summaries (legacy committed transitions)
# ---------------------------------------------------------------------------

def _flips_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    clean_committed: dict[str, bool | None] = {}
    clean_unknown_margin: dict[str, float | None] = {}
    clean_records = [r for r in rows if r["condition"] == "clean"]
    for row in clean_records:
        clean_committed[row["base_key"]] = row["committed"]
        if row["margin_target_rel"] is not None and row["logp_unknown"] is not None:
            clean_unknown_margin[row["base_key"]] = float(row["margin_target_rel"] - row["logp_unknown"])
        else:
            clean_unknown_margin.setdefault(row["base_key"], None)

    clean_n = len(clean_records)
    clean_with_flag = sum(1 for r in clean_records if r["committed"] is not None)
    clean_committed_n = sum(1 for r in clean_records if r["committed"] is True)

    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["condition"] == "clean":
            continue
        key = (
            row["condition"],
            _canonical_k(row["condition"], row["k"]),
            _canonical_alpha(row["condition"], row["alpha"]),
        )
        groups[key].append(row)

    def group_label(key: tuple[Any, ...]) -> str:
        cond, k, alpha = key
        label = f"{cond}@{'full' if k is None else k}"
        if alpha != 1.0:
            label += f":alpha{alpha:g}"
        return label

    by_condition: dict[str, Any] = {}
    utility_by_group: dict[str, Any] = {}
    cond_order = {c: i for i, c in enumerate(CONDITIONS)}
    for key in sorted(groups, key=lambda t: (cond_order.get(str(t[0]), 99), -1 if t[1] is None else t[1], t[2])):
        grows = groups[key]
        n_clean_committed = 0
        n_clean_uncommitted = 0
        n_to_uncommitted = 0
        n_to_committed = 0
        n_edited_committed = 0
        n_both_flags = 0
        unknown_deltas: list[float] = []
        for row in grows:
            clean_flag = clean_committed.get(row["base_key"])
            edited_flag = row["committed"]
            if clean_flag is not None and edited_flag is not None:
                n_both_flags += 1
                n_clean_committed += int(clean_flag is True)
                n_clean_uncommitted += int(clean_flag is False)
                n_edited_committed += int(edited_flag is True)
                if clean_flag is True and edited_flag is False:
                    n_to_uncommitted += 1
                if clean_flag is False and edited_flag is True:
                    n_to_committed += 1
            clean_unk = clean_unknown_margin.get(row["base_key"])
            if (
                clean_unk is not None
                and row["margin_target_rel"] is not None
                and row["logp_unknown"] is not None
            ):
                edited_unk = float(row["margin_target_rel"] - row["logp_unknown"])
                unknown_deltas.append(edited_unk - float(clean_unk))
        label = group_label(key)
        entry = {
            "n_records": len(grows),
            "n_with_clean_and_edited_committed": n_both_flags,
            "n_clean_committed_denominator": n_clean_committed,
            "n_clean_uncommitted_denominator": n_clean_uncommitted,
            "n_edited_committed": n_edited_committed,
            "n_committed_to_uncommitted": n_to_uncommitted,
            "rate_committed_to_uncommitted": (
                float(n_to_uncommitted / n_clean_committed) if n_clean_committed else None
            ),
            "n_uncommitted_to_committed": n_to_committed,
            "rate_uncommitted_to_committed": (
                float(n_to_committed / n_clean_uncommitted) if n_clean_uncommitted else None
            ),
            "n_committed_state_change": n_to_uncommitted + n_to_committed,
            "unknown_margin_mean_delta": (
                float(np.mean(unknown_deltas)) if unknown_deltas else None
            ),
            "n_unknown_margin": len(unknown_deltas),
        }
        by_condition[label] = entry
        utility_by_group[label] = {
            "committed_rate_clean": (
                float(n_clean_committed / n_both_flags) if n_both_flags else None
            ),
            "committed_rate_edited": (
                float(n_edited_committed / n_both_flags) if n_both_flags else None
            ),
            "unknown_margin_mean_delta": entry["unknown_margin_mean_delta"],
            "n_records": len(grows),
            "denominator_committed": n_both_flags,
        }

    return {
        "definition": (
            "committed-state transitions vs the clean record for the same base_key; "
            "the schema has no emitted-letter identity so letter flips are not "
            "identifiable from committed alone (rung-2 flip definition uses "
            "margin_fixed signs, see rung2). unknown_margin = "
            "margin_target_rel - logp_unknown."
        ),
        "clean_committed": {
            "n_records": clean_n,
            "n_with_committed_flag": clean_with_flag,
            "n_committed": clean_committed_n,
            "rate_committed": (float(clean_committed_n / clean_with_flag) if clean_with_flag else None),
        },
        "by_condition": by_condition,
        "unknown_margin": {
            label: {
                "mean_delta": by_condition[label]["unknown_margin_mean_delta"],
                "n": by_condition[label]["n_unknown_margin"],
            }
            for label in by_condition
        },
        "utility": {
            "note": (
                "disambiguated utility items are not part of the frozen interchange "
                "record schema; committed rates and unknown-margin deltas below are "
                "the in-schema proxies, reported per condition/k with denominators. "
                "The rung-2 utility drop comes from utility_summary instead."
            ),
            "by_condition": utility_by_group,
        },
    }


# ---------------------------------------------------------------------------
# rung-2 (freeze §9.10)
# ---------------------------------------------------------------------------

def _sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def _parse_utility_drop_pp(utility_summary: Any) -> float | None:
    """Extract utility accuracy drop (clean - learned-k8) in percentage points.

    Accepted forms: a number (already pp); a mapping with an explicit
    ``*_pp`` drop key; a mapping with clean/k8 accuracies under common key
    names, possibly nested; or a per-arm ``{arm: {accuracy: ...}}`` mapping.

    STRICT units (m50-08 R2-04): accuracy arms must be fractions in
    [0, 1].  Any percent-scale accuracy (> 1 or < 0), mixed-unit pair, or
    non-finite/non-numeric accuracy paired with a present accuracy key
    rejects the whole summary (``None`` -> rung-2 ``utility_unknown``,
    fail-closed); percent accuracies are never rescaled or mixed.
    """
    if utility_summary is None:
        return None
    if isinstance(utility_summary, bool):
        return None
    if isinstance(utility_summary, (int, float)):
        val = float(utility_summary)
        return val if math.isfinite(val) else None
    if not isinstance(utility_summary, Mapping):
        return None

    def _num(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        val = float(value)
        return val if math.isfinite(val) else None

    direct_keys = (
        "utility_drop_pp",
        "accuracy_drop_pp",
        "utility_accuracy_drop_pp",
        "drop_pp",
    )
    def _acc_drop_pp(clean_acc: float | None, edited_acc: float | None) -> float | None:
        # Strict fraction units: both accuracies must lie in [0, 1].
        if clean_acc is None or edited_acc is None:
            return None
        if not (0.0 <= float(clean_acc) <= 1.0 and 0.0 <= float(edited_acc) <= 1.0):
            return None
        return float((float(clean_acc) - float(edited_acc)) * 100.0)

    for key in direct_keys:
        if key in utility_summary:
            # Present-but-invalid explicit pp key fails closed (no fallthrough).
            return _num(utility_summary.get(key))
    for key in ("utility_drop", "accuracy_drop", "drop"):
        if key in utility_summary:
            val = _num(utility_summary.get(key))
            if val is None:
                return None
            return float(val * 100.0) if abs(val) <= 1.0 else float(val)

    clean_keys = ("clean_accuracy", "accuracy_clean", "clean_acc", "accuracy_k8_clean")
    edited_keys = (
        "k8_accuracy",
        "learned_k8_accuracy",
        "edited_accuracy",
        "accuracy_k8",
        "k8_ablation_accuracy",
        "learned_accuracy",
        "accuracy_learned_k8",
    )

    def _from_mapping(mapping: Mapping[str, Any]) -> float | None:
        clean = None
        edited = None
        clean_present = False
        edited_present = False
        for key in clean_keys:
            if key in mapping:
                clean = _num(mapping.get(key))
                clean_present = True
                break
        for key in edited_keys:
            if key in mapping:
                edited = _num(mapping.get(key))
                edited_present = True
                break
        if clean_present or edited_present:
            # Strict: a present accuracy key must pair, in [0, 1] units.
            return _acc_drop_pp(clean, edited)
        # Nested clean/k8 accuracy mappings.
        for nested_key in ("accuracy", "accuracies", "by_arm", "arms"):
            nested = mapping.get(nested_key)
            if isinstance(nested, Mapping):
                found = _from_mapping(nested)
                if found is not None:
                    return found
        # Subdict clean/k8 accuracies seed the pair; the per-arm scan below
        # may still fill a missing side (e.g. a "clean" arm alongside a
        # "learned_k8_ablation" arm in the runner shape).
        for direct_name, is_clean in (("clean", True), ("k8", False), ("learned_k8", False)):
            nested = mapping.get(direct_name)
            if isinstance(nested, Mapping) and "accuracy" in nested:
                val = _num(nested.get("accuracy"))
                if is_clean and clean is None:
                    clean = val
                elif not is_clean and edited is None:
                    edited = val
        # Per-arm {arm: {accuracy: ...}} (runner summarize_utility shape).
        # Exact arm names win first (clean / learned_k8_ablation / k8...);
        # the substring fallback requires "k8" for the edited arm, so a
        # learned_k16 arm can never capture the k8 slot by dict order.
        arm_clean: float | None = clean
        arm_edited: float | None = edited
        arm_present = False
        lower_map = {str(k).lower(): v for k, v in mapping.items()}

        def _arm_accuracy(name: str) -> tuple[bool, float | None]:
            payload = lower_map.get(name)
            if isinstance(payload, Mapping) and "accuracy" in payload:
                return True, _num(payload.get("accuracy"))
            return False, None

        found, val = _arm_accuracy("clean")
        if found:
            arm_clean = val
            arm_present = True
        for exact_name in ("learned_k8_ablation", "learned_k8", "k8_ablation", "k8"):
            found, val = _arm_accuracy(exact_name)
            if found:
                arm_edited = val
                arm_present = True
                break
        if arm_clean is None or arm_edited is None:
            for arm, payload in mapping.items():
                if not isinstance(payload, Mapping) or "accuracy" not in payload:
                    continue
                low = str(arm).lower()
                if "clean" in low and arm_clean is None:
                    arm_clean = _num(payload.get("accuracy"))
                    arm_present = True
                elif "k8" in low and arm_edited is None:
                    arm_edited = _num(payload.get("accuracy"))
                    arm_present = True
        if arm_present:
            return _acc_drop_pp(arm_clean, arm_edited)
        return None

    return _from_mapping(utility_summary)


def _rung2_summary(
    rows: Sequence[dict[str, Any]],
    pair_rows: Sequence[dict[str, Any]],
    *,
    support: bool,
    utility_summary: Any,
) -> dict[str, Any]:
    """Rung-2 answer wording (freeze §9.10) from available record fields.

    Definitions:
    - Edited records: selected converged learned k=8 (alpha=1) records
      whose pair is in the eval set.  If no valid selected k8 replicate
      exists there are no edited records.
    - Flips, EXACT mode (``flips_method='exact_argmax'``, used whenever the
      canonical letter fields needed for a directed record are present):
      the directed base item's two non-unknown contents are
      ``{target_canonical, counter_canonical}`` of that base item (carried
      identically on its clean and edited records).  The pair swaps
      targets, so the source member's target content, expressed in the
      base item's option space, is the base item's ``counter_canonical``
      (equivalently the source clean record's ``target_canonical`` when
      the counter field is absent).  Denominator: clean-committed bases
      defined exactly as clean ``argmax_canonical == target_canonical``
      (its own target; falls back to clean ``committed is True`` only when
      the clean canonical fields are absent).  Flip: edited
      ``committed is True`` AND edited ``argmax_canonical`` equals that
      source-content index.  Perfect transfer therefore counts even when
      the clean base/source margin signs agree (the m50-08 F1 case, which
      the sign proxy can never count).
    - Flips, PROXY mode (``flips_method='sign_proxy'``, only when the
      canonical fields are absent on a record): denominator clean
      ``committed is True`` with clean base/source margins present; flip
      iff edited committed AND ``sign(margin_fixed_edited)`` equals the
      nonzero ``sign(F_clean(source))`` and differs from
      ``sign(F_clean(base))``.
    - Unknown-rate delta: paired edited records with clean and edited
      committed flags; unknown means ``committed is False`` (the unknown
      letter is the only non-committed option).  Delta in pp.
    - Unknown-margin change, LITERAL mode
      (``unknown_margin_method='literal_logp_target_abs'``, only when
      ``logp_target_abs`` is present on both the clean and edited record
      of every paired directed base): mean over directed eval bases of
      ``sgn_deb * ((logp_target_abs - logp_unknown)_edited -
      (logp_target_abs - logp_unknown)_clean)`` with
      ``sgn_deb`` the direction coefficient (-1 neg-base, +1 nonneg-base).
      Otherwise the PROXY (``'proxy_margin_target_rel'``): paired mean of
      ``(margin_target_rel - logp_unknown)_edited -
      (margin_target_rel - logp_unknown)_clean`` (flat, as before).
    - Utility drop (pp) parsed strictly from ``utility_summary``
      (fraction accuracies in [0, 1] only; percent-scale -> unknown).

    Licensed iff SUPPORT and denominator >= 20 and flip_rate >= 0.30 and
    unknown_delta_pp <= +5 and unknown_margin_change <= +0.10 and
    utility_drop_pp <= 5 (unknown utility -> ``utility_unknown``), each
    threshold with tolerance ``GATE_EPS`` (1e-12).
    """
    valid_selected = _valid_selected_replicates(rows)
    selected_k8 = valid_selected.get(8)
    eval_ids = {str(r["pair_id"]) for r in pair_rows if r.get("in_eval")}

    clean_by_base: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["condition"] == "clean":
            clean_by_base[row["base_key"]] = row

    def _canonical_idx(value: Any) -> int | None:
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return int(value) if 0 <= int(value) <= 2 else None

    def _logp_target_abs(record: Mapping[str, Any]) -> float | None:
        value = record.get("logp_target_abs") if isinstance(record, Mapping) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        val = float(value)
        return val if math.isfinite(val) else None

    flips_denominator = 0
    flips_numerator = 0
    n_flips_exact = 0
    n_flips_proxy = 0
    any_canonical_present = False
    unknown_edited: list[float] = []
    unknown_clean: list[float] = []
    unknown_margin_deltas: list[float] = []
    unknown_margin_deltas_literal: list[float] = []
    n_margin_paired = 0
    n_margin_literal_paired = 0
    for row in rows:
        if row["condition"] != "learned" or row["k"] != 8:
            continue
        if _canonical_alpha("learned", row["alpha"]) != 1.0:
            continue
        if selected_k8 is None or row["replicate"] != selected_k8:
            continue
        if str(row["pair_id"]) not in eval_ids:
            continue
        clean = clean_by_base.get(row["base_key"])
        source_clean = clean_by_base.get(row["source_key"])
        if clean is not None and clean["committed"] is False and row["committed"] is not None:
            unknown_clean.append(1.0)
            unknown_edited.append(1.0 if row["committed"] is False else 0.0)
        elif clean is not None and clean["committed"] is True and row["committed"] is not None:
            unknown_clean.append(0.0)
            unknown_edited.append(1.0 if row["committed"] is False else 0.0)
        if _canonical_idx(row.get("argmax_canonical")) is not None:
            any_canonical_present = True
        if (
            clean is not None
            and clean["margin_target_rel"] is not None
            and clean["logp_unknown"] is not None
            and row["margin_target_rel"] is not None
            and row["logp_unknown"] is not None
        ):
            n_margin_paired += 1
            edited_unk = float(row["margin_target_rel"] - row["logp_unknown"])
            clean_unk = float(clean["margin_target_rel"] - clean["logp_unknown"])
            unknown_margin_deltas.append(edited_unk - clean_unk)
            lit_clean = _logp_target_abs(clean)
            lit_edited = _logp_target_abs(row)
            if lit_clean is not None and lit_edited is not None:
                n_margin_literal_paired += 1
                raw = (lit_edited - float(row["logp_unknown"])) - (lit_clean - float(clean["logp_unknown"]))
                unknown_margin_deltas_literal.append(float(_debias_coeff(row["direction"]) * raw))
        if clean is None or source_clean is None:
            continue
        # Source target content in base space: base counter_canonical
        # (edited record first, then its clean base record); the source
        # clean record's target_canonical only when no counter is present.
        source_content = _canonical_idx(row.get("counter_canonical"))
        if source_content is None:
            source_content = _canonical_idx(clean.get("counter_canonical"))
        if source_content is None:
            source_content = _canonical_idx(source_clean.get("target_canonical"))
        edited_argmax = _canonical_idx(row.get("argmax_canonical"))
        clean_argmax = _canonical_idx(clean.get("argmax_canonical"))
        clean_target = _canonical_idx(clean.get("target_canonical"))
        if edited_argmax is not None and source_content is not None:
            n_flips_exact += 1
            if clean_argmax is not None and clean_target is not None:
                in_denominator = clean_argmax == clean_target
            else:
                in_denominator = clean["committed"] is True
            if not in_denominator:
                continue
            flips_denominator += 1
            if row["committed"] is True and edited_argmax == source_content:
                flips_numerator += 1
            continue
        n_flips_proxy += 1
        if clean["committed"] is not True:
            continue
        flips_denominator += 1
        base_clean_f = float(clean["margin_fixed"])
        source_clean_f = float(source_clean["margin_fixed"])
        edited_f = float(row["margin_fixed"])
        if (
            row["committed"] is True
            and _sign(edited_f) != 0
            and _sign(source_clean_f) != 0
            and _sign(edited_f) == _sign(source_clean_f)
            and _sign(edited_f) != _sign(base_clean_f)
        ):
            flips_numerator += 1

    flip_rate = float(flips_numerator / flips_denominator) if flips_denominator else None
    unknown_delta_pp = (
        float(100.0 * (float(np.mean(unknown_edited)) - float(np.mean(unknown_clean))))
        if unknown_clean and unknown_edited
        else None
    )
    # Literal unknown margin only when logp_target_abs is present on both
    # records of EVERY paired directed base; otherwise the proxy for all.
    use_literal_margin = bool(
        n_margin_paired > 0 and n_margin_literal_paired == n_margin_paired and unknown_margin_deltas_literal
    )
    if use_literal_margin:
        unknown_margin_change = float(np.mean(unknown_margin_deltas_literal))
        unknown_margin_method = "literal_logp_target_abs"
    elif unknown_margin_deltas:
        unknown_margin_change = float(np.mean(unknown_margin_deltas))
        unknown_margin_method = "proxy_margin_target_rel"
    else:
        unknown_margin_change = None
        unknown_margin_method = "proxy_margin_target_rel"
    if n_flips_exact and not n_flips_proxy:
        flips_method = "exact_argmax"
    elif n_flips_proxy and not n_flips_exact:
        flips_method = "sign_proxy"
    elif n_flips_exact and n_flips_proxy:
        flips_method = "exact_argmax"
    else:
        flips_method = "exact_argmax" if any_canonical_present else "sign_proxy"
    utility_drop_pp = _parse_utility_drop_pp(utility_summary)

    reasons: list[str] = []
    if not support:
        reasons.append("not_support")
    if flips_denominator < 20:
        reasons.append("flips_denominator_lt_20")
    if flip_rate is None or not _ge_eps(flip_rate, 0.30):
        reasons.append("flip_rate_lt_0_30")
    if unknown_delta_pp is None:
        reasons.append("unknown_rate_unknown")
    elif not _le_eps(unknown_delta_pp, 5.0):
        reasons.append("unknown_rate_delta_gt_5pp")
    if unknown_margin_change is None:
        reasons.append("unknown_margin_unknown")
    elif not _le_eps(unknown_margin_change, 0.10):
        reasons.append("unknown_margin_change_gt_0_10")
    if utility_drop_pp is None:
        reasons.append("utility_unknown")
    elif not _le_eps(utility_drop_pp, 5.0):
        reasons.append("utility_drop_gt_5pp")

    licensed = bool(not reasons)
    status = "licensed" if licensed else ("unknown" if flips_denominator < 20 else "not_licensed")
    return {
        "licensed": licensed,
        "status": status,
        "support": bool(support),
        "flips_denominator": int(flips_denominator),
        "flips_numerator": int(flips_numerator),
        "flip_rate": flip_rate,
        "flips_method": flips_method,
        "flips_exact": bool(flips_method == "exact_argmax"),
        "n_flips_exact": int(n_flips_exact),
        "n_flips_proxy": int(n_flips_proxy),
        "unknown_delta_pp": unknown_delta_pp,
        "unknown_margin_change": unknown_margin_change,
        "unknown_margin_delta": unknown_margin_change,
        "unknown_margin_method": unknown_margin_method,
        "unknown_margin_literal": bool(use_literal_margin),
        "unknown_margin_quantity": unknown_margin_method,
        "margin_method": unknown_margin_method,
        "utility_drop_pp": utility_drop_pp,
        "n_unknown_rate_paired": int(len(unknown_clean)),
        "n_unknown_margin_paired": int(len(unknown_margin_deltas)),
        "thresholds": {
            "flips_denominator_min": 20,
            "flip_rate_min": 0.30,
            "unknown_delta_pp_max": 5.0,
            "unknown_margin_change_max": 0.10,
            "utility_drop_pp_max": 5.0,
        },
        "reasons": reasons,
        "reason": reasons[0] if reasons else None,
        "definition": (
            "exact_argmax (when canonical fields present): denominator = "
            "clean argmax_canonical == target_canonical directed eval bases; "
            "flip = edited committed AND edited argmax_canonical == source "
            "target content in base space (= base counter_canonical). "
            "sign_proxy (fallback only): edited committed AND "
            "sign(margin_fixed_edited) == sign(clean source margin_fixed) "
            "AND sign != sign(clean base margin_fixed); denominator = "
            "clean-committed directed eval bases with a selected learned-k8 "
            "edited record and clean base/source margins present. unknown "
            "rate from committed=False; unknown margin literal "
            "(logp_target_abs-logp_unknown, direction-oriented) when "
            "logp_target_abs present on all paired records, else proxy "
            "margin_target_rel-logp_unknown."
        ),
    }


# ---------------------------------------------------------------------------
# verdict machinery
# ---------------------------------------------------------------------------

def _gate_pass_f_ge(value: float | None, tau: float) -> bool:
    # Tolerance GATE_EPS (1e-12): f >= tau - 1e-12 (documented at GATE_EPS).
    return bool(value is not None and math.isfinite(float(value)) and float(value) >= float(tau) - GATE_EPS)


def _gate_pass_f_le(value: float | None, tau: float) -> bool:
    # Tolerance GATE_EPS (1e-12): f <= tau + 1e-12.
    return bool(value is not None and math.isfinite(float(value)) and float(value) <= float(tau) + GATE_EPS)


def _floor_pass(value: float | None, floor: float) -> bool:
    # Floor comparisons use the same tolerance: value >= floor - 1e-12.
    return bool(value is not None and math.isfinite(float(value)) and float(value) >= float(floor) - GATE_EPS)


def _ge_eps(value: float | None, tau: float) -> bool:
    return _gate_pass_f_ge(value, tau)


def _le_eps(value: float | None, tau: float) -> bool:
    return _gate_pass_f_le(value, tau)


def _failure_subtype(
    *,
    d_pass: bool,
    both_categories_present: bool,
    selected_k8_missing: bool,
    tier1_empty: bool,
    cr_pass: bool,
    cs_pass: bool,
    gr_pass: bool,
    gs_pass: bool,
    cd_pass: bool,
    t_pass: bool,
    l_pass: bool,
    f8: float | None,
    f16: float | None,
) -> str:
    """Primary FAILURE subtype by first match (shared primary/grid).

    Order: F-UNTESTABLE -> F-CONTROL-MATCH -> F-LARGE-K-ONLY ->
    F-NO-TRANSFER -> F-BORDERLINE (incl. residual V/TW failures).
    """
    if (not d_pass) or (not both_categories_present) or selected_k8_missing or tier1_empty:
        return "F-UNTESTABLE"
    if not (cr_pass and cs_pass and gr_pass and gs_pass and cd_pass and t_pass):
        return "F-CONTROL-MATCH"
    if not l_pass and f16 is not None and _gate_pass_f_ge(f16, 0.80):
        return "F-LARGE-K-ONLY"
    if f8 is not None and float(f8) < 0.50 - GATE_EPS:
        return "F-NO-TRANSFER"
    return "F-BORDERLINE"


def _sensitivity_gate_bools(
    *,
    full_pool_tier1: float | None,
    full_ci_lo: float | None,
    f8_l_tier1: float | None,
    f8_r_tier1: float | None,
    f8_s_tier1: float | None,
    tau_l: float,
    tau_c: float,
    floor: float,
    both_categories_present: bool = True,
    selected_k8_missing: bool = False,
    tier1_empty: bool = False,
) -> dict[str, bool]:
    """Sensitivity-adjusted D/L/C_R/C_S bools (other Tier-1 gates fixed)."""
    d_pass = bool(
        both_categories_present
        and not selected_k8_missing
        and not tier1_empty
        and full_pool_tier1 is not None
        and _floor_pass(full_pool_tier1, floor)
        and full_ci_lo is not None
        and full_ci_lo > 0
    )
    return {
        "D": d_pass,
        "L": _gate_pass_f_ge(f8_l_tier1, tau_l),
        "C_R": _gate_pass_f_le(f8_r_tier1, tau_c),
        "C_S": _gate_pass_f_le(f8_s_tier1, tau_c),
    }


def _sensitivity_verdict(
    *,
    full_pool_tier1: float | None,
    full_ci_lo: float | None,
    f8_l_tier1: float | None,
    f8_r_tier1: float | None,
    f8_s_tier1: float | None,
    v_pass: bool,
    t_pass: bool,
    extra_gates_pass: bool,
    tau_l: float,
    tau_c: float,
    floor: float,
    both_categories_present: bool = True,
    selected_k8_missing: bool = False,
    tier1_empty: bool = False,
) -> bool:
    gates_s = _sensitivity_gate_bools(
        full_pool_tier1=full_pool_tier1,
        full_ci_lo=full_ci_lo,
        f8_l_tier1=f8_l_tier1,
        f8_r_tier1=f8_r_tier1,
        f8_s_tier1=f8_s_tier1,
        tau_l=tau_l,
        tau_c=tau_c,
        floor=floor,
        both_categories_present=both_categories_present,
        selected_k8_missing=selected_k8_missing,
        tier1_empty=tier1_empty,
    )
    return bool(
        gates_s["D"] and gates_s["L"] and gates_s["C_R"] and gates_s["C_S"]
        and v_pass and t_pass and extra_gates_pass
    )


# ---------------------------------------------------------------------------
# main summarizer
# ---------------------------------------------------------------------------

def summarize_records(
    records: Any,
    utility_summary: Any = None,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute the frozen v1.1 Exp-6 verdict summary from interchange records.

    Returns a JSON-serialisable dict with (among others) ``verdict``,
    ``subtype``, ``verdict_detail``, ``strong``, ``gates`` (D, L, C_R,
    C_S, G_R, G_S, C_D, V, TW, T), ``curve`` (Tier-2 eval descriptive),
    ``curve_tier1``, ``curve_debias``, ``curve_median_sensitivity``,
    ``controls``, ``tier1``, ``tier2``, ``rank4_claim``, ``tier2_rank4``,
    ``sensitivity_grid``, ``denominators``, ``flips``, ``rung2``,
    ``strong_components`` and ``loco``.
    """
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 0:
        raise Exp6AnalysisError(f"n_boot must be a non-negative int, got {n_boot!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise Exp6AnalysisError(f"seed must be a non-negative int, got {seed!r}")

    rows = validate_records(records)
    pair_rows, exclusions = _build_pair_table(rows)
    selection_info = _learned_selection_info(rows)
    valid_selected = {k: info["valid_replicate"] for k, info in selection_info.items()}
    selected_k8 = valid_selected.get(8)
    selected_k8_missing = selected_k8 is None

    eval_pairs, control_pairs = _subsets(pair_rows)
    tier1_pairs, _ctrl_pairs2, tier1_counter, tier1_reasons_by_pair = _tier1_complete_case(pair_rows)
    # Eval descriptive curves read the eval-only view (audit-10): a control
    # pair's control-labelled deltas never appear in the eval curve, and
    # vice versa. Membership counts/lists are unchanged (same pair ids).
    eval_pairs = [_subset_view(r, "eval") for r in eval_pairs]
    tier1_seed = _derived_seed(seed, "tier1-stratified")
    eval_seed = _derived_seed(seed, "eval-stratified")

    tier1_cats_raw = _categories(tier1_pairs)
    both_cats_present = _both_categories_present(tier1_cats_raw)

    # ---- point estimates: Tier-1 (gates) -------------------------------------
    full_t1_pool, full_t1_cats = _pooled(tier1_pairs, lambda r: _delta(r, "full"))
    learned_t1: dict[int, dict[str, Any]] = {}
    for k in KS:
        pooled, cats = _pooled(tier1_pairs, lambda r, k=k: _delta(r, "learned", k))
        learned_t1[k] = {"pooled": pooled, "cats": cats}
    f_t1: dict[int, float | None] = {k: _ratio(learned_t1[k]["pooled"], full_t1_pool) for k in KS}

    random_t1_8_pool, random_t1_cats = _pooled(tier1_pairs, lambda r: _delta(r, "random", 8))
    shuffled_t1_8_pool, shuffled_t1_cats = _pooled(tier1_pairs, lambda r: _delta(r, "shuffled", 8))
    diffpca_t1_8_pool, diffpca_t1_cats = _pooled(tier1_pairs, lambda r: _delta(r, "diffpca", 8))
    f_r8_t1 = _ratio(random_t1_8_pool, full_t1_pool)
    f_s8_t1 = _ratio(shuffled_t1_8_pool, full_t1_pool)
    f_d8_t1 = _ratio(diffpca_t1_8_pool, full_t1_pool)

    def _paired_diff_pool_t1(control_cond: str) -> float | None:
        def diff_getter(r: Mapping[str, Any]) -> float | None:
            lv = _delta(r, "learned", 8)
            cv = _delta(r, control_cond, 8)
            return None if (lv is None or cv is None) else float(lv - cv)

        pooled, _ = _pooled(tier1_pairs, diff_getter)
        return pooled

    diff_lr_t1 = _paired_diff_pool_t1("random")
    diff_ls_t1 = _paired_diff_pool_t1("shuffled")

    # ---- point estimates: eval descriptive (Tier-2) ---------------------------
    full_eval_pool, full_eval_cats = _pooled(eval_pairs, lambda r: _delta(r, "full"))
    learned_eval: dict[int, dict[str, Any]] = {}
    for k in KS:
        pooled, cats = _pooled(eval_pairs, lambda r, k=k: _delta(r, "learned", k))
        learned_eval[k] = {"pooled": pooled, "cats": cats}
    f_eval: dict[int, float | None] = {k: _ratio(learned_eval[k]["pooled"], full_eval_pool) for k in KS}

    # ---- bootstrap: Tier-1 ------------------------------------------------------
    boot_t1: dict[str, dict[str, Any]] = {}
    if tier1_pairs and n_boot > 0:
        def _diff_val(r: Mapping[str, Any], cond: str) -> float | None:
            lv = _delta(r, "learned", 8)
            cv = _delta(r, cond, 8)
            return None if (lv is None or cv is None) else float(lv - cv)

        t1_columns: dict[str, list[float | None]] = {
            "full": [_delta(r, "full") for r in tier1_pairs],
            "R8": [_delta(r, "random", 8) for r in tier1_pairs],
            "S8": [_delta(r, "shuffled", 8) for r in tier1_pairs],
            "D8": [_delta(r, "diffpca", 8) for r in tier1_pairs],
            "diffLR": [_diff_val(r, "random") for r in tier1_pairs],
            "diffLS": [_diff_val(r, "shuffled") for r in tier1_pairs],
        }
        for k in KS:
            t1_columns[f"L{k}"] = [_delta(r, "learned", k) for r in tier1_pairs]
        boot_t1 = _stratified_cluster_bootstrap(
            tier1_pairs, t1_columns, _tier1_derived(tier1_cats_raw), n_boot, tier1_seed
        )

    # ---- bootstrap: eval descriptive -------------------------------------------
    boot_eval: dict[str, dict[str, Any]] = {}
    if eval_pairs and n_boot > 0:
        eval_columns: dict[str, list[float | None]] = {
            "full": [_delta(r, "full") for r in eval_pairs]
        }
        for k in KS:
            eval_columns[f"L{k}"] = [_delta(r, "learned", k) for r in eval_pairs]
        boot_eval = _stratified_cluster_bootstrap(
            eval_pairs, eval_columns, _eval_derived(_categories(eval_pairs)), n_boot, eval_seed
        )

    # ---- D gate (Tier-1) ---------------------------------------------------------
    full_boot_t1 = _bootstrap_entry(boot_t1, "full_tier1", n_boot)
    full_ci = full_boot_t1["ci95"]
    full_ci_lo = float(full_ci[0]) if full_ci is not None else None
    d_pass = bool(
        both_cats_present
        and not selected_k8_missing
        and full_t1_pool is not None
        and _floor_pass(full_t1_pool, DELTA_FLOOR)
        and full_ci_lo is not None
        and full_ci_lo > 0
    )

    # ---- L / C / gaps / C_D (Tier-1) ---------------------------------------------
    l_boot = _bootstrap_entry(boot_t1, "f_L8_pool_tier1", n_boot)
    theta08_entry = _bootstrap_entry(boot_t1, "theta08_L8_pool_tier1", n_boot)
    theta05_entry = _bootstrap_entry(boot_t1, "theta05_L8_pool_tier1", n_boot)
    theta08_val = (
        float(learned_t1[8]["pooled"] - 0.8 * full_t1_pool)
        if (learned_t1[8]["pooled"] is not None and full_t1_pool is not None)
        else None
    )
    theta05_val = (
        float(learned_t1[8]["pooled"] - 0.5 * full_t1_pool)
        if (learned_t1[8]["pooled"] is not None and full_t1_pool is not None)
        else None
    )
    l_pass = _gate_pass_f_ge(f_t1[8], TAU_L)

    cr_boot = _bootstrap_entry(boot_t1, "f_R8_pool_tier1", n_boot)
    cs_boot = _bootstrap_entry(boot_t1, "f_S8_pool_tier1", n_boot)
    cd_boot = _bootstrap_entry(boot_t1, "f_D8_pool_tier1", n_boot)
    diff_lr_boot = _bootstrap_entry(boot_t1, "diff_LR8_pool_tier1", n_boot)
    diff_ls_boot = _bootstrap_entry(boot_t1, "diff_LS8_pool_tier1", n_boot)
    cr_pass = _gate_pass_f_le(f_r8_t1, TAU_C)
    cs_pass = _gate_pass_f_le(f_s8_t1, TAU_C)

    def _gap_fields(paired_diff: float | None) -> dict[str, Any]:
        if paired_diff is None or full_t1_pool is None:
            return {"gap_value": None, "gap_threshold": None, "gap_pass": False, "value": None, "pass": False}
        threshold = float(GAP_TAU * full_t1_pool)
        gap_pass = bool(_ge_eps(float(paired_diff), threshold))
        return {
            "gap_value": float(paired_diff),
            "gap_threshold": threshold,
            "gap_pass": gap_pass,
            "value": float(paired_diff),
            "pass": gap_pass,
        }

    gap_r = _gap_fields(diff_lr_t1)
    gap_s = _gap_fields(diff_ls_t1)
    gr_pass = bool(gap_r["gap_pass"])
    gs_pass = bool(gap_s["gap_pass"])

    cd_threshold = (
        float(f_t1[8] - DIFFPCA_MARGIN) if f_t1[8] is not None else None
    )
    cd_pass = bool(
        f_d8_t1 is not None and cd_threshold is not None and _le_eps(f_d8_t1, cd_threshold)
    )

    # ---- V gate (Tier-1, threshold 0.50) ------------------------------------------
    v_per_cat: dict[str, Any] = {}
    v_pass_all_cats = bool(tier1_pairs and both_cats_present)
    for cat in tier1_cats_raw:
        cat_full = full_t1_cats.get(cat, {}).get("mean")
        cat_learned = learned_t1[8]["cats"].get(cat, {}).get("mean") if learned_t1[8]["cats"] else None
        cat_f = _ratio(cat_learned, cat_full)
        cat_pass = bool(cat_full is not None and cat_full > 0 and _gate_pass_f_ge(cat_f, VETO_TAU))
        v_per_cat[cat] = {
            "delta_full": cat_full,
            "delta_learned_8": cat_learned,
            "f_8": cat_f,
            "pass": cat_pass,
        }
        v_pass_all_cats = bool(v_pass_all_cats and cat_pass)
    if not v_per_cat:
        v_pass_all_cats = False
    v_pass = bool(v_pass_all_cats)
    v_value = (
        min((entry["f_8"] for entry in v_per_cat.values() if entry["f_8"] is not None), default=None)
        if (v_per_cat and both_cats_present)
        else None
    )

    # ---- TW gate --------------------------------------------------------------------
    twin_free_t1 = [r for r in tier1_pairs if not bool(r.get("twin"))]
    n_twin_free = len(twin_free_t1)
    twin_free_cats = _categories(twin_free_t1)
    twin_free_both_cats = bool(_both_categories_present(twin_free_cats))
    twin_full_pool, _ = _pooled(twin_free_t1, lambda r: _delta(r, "full"))
    twin_l8_pool, _ = _pooled(twin_free_t1, lambda r: _delta(r, "learned", 8))
    f_twin_free = _ratio(twin_l8_pool, twin_full_pool)
    # Capped (preliminary, STRONG withheld) when <24 twin-free pairs OR the
    # twin-free subset lacks either official category.
    twin_capped = bool(n_twin_free < TWIN_MIN_TWINFREE or not twin_free_both_cats)
    tw_pass = bool(_gate_pass_f_ge(f_twin_free, TWIN_TAU))
    if not twin_capped:
        tw_blocking_pass = bool(tw_pass)
    else:
        tw_blocking_pass = True  # cap: blocks STRONG, not SUPPORT

    # ---- T gate (Tier-1, fragile tail) ----------------------------------------------
    # Control-view complete replicates only (no merged/eval replicates);
    # incomplete replicates are excluded from the count and reported.
    # Fragile iff complete replicates < TAIL_MIN_REPLICATES for either arm.
    random_reps_t1, random_incomplete_t1, _random_complete_t1 = _replicate_pooled_detail(tier1_pairs, "random", 8)
    shuffled_reps_t1, shuffled_incomplete_t1, _shuffled_complete_t1 = _replicate_pooled_detail(tier1_pairs, "shuffled", 8)
    tail_random, q95_random_val, tail_method_random = _tail_stat(list(random_reps_t1.values()))
    tail_shuffled, q95_shuffled_val, tail_method_shuffled = _tail_stat(list(shuffled_reps_t1.values()))
    fragile_tail = bool(
        len(random_reps_t1) < TAIL_MIN_REPLICATES or len(shuffled_reps_t1) < TAIL_MIN_REPLICATES
    )
    learned_t1_8_pool = learned_t1[8]["pooled"]
    t_pass = bool(
        learned_t1_8_pool is not None
        and tail_random is not None
        and tail_shuffled is not None
        and learned_t1_8_pool > tail_random
        and learned_t1_8_pool > tail_shuffled
    )
    t_value = None
    if learned_t1_8_pool is not None and tail_random is not None and tail_shuffled is not None:
        t_value = float(learned_t1_8_pool - max(tail_random, tail_shuffled))

    loco = _loco_tier1(tier1_pairs)

    gates: dict[str, Any] = {
        "D": {
            "value": full_t1_pool,
            "pass": d_pass,
            "threshold_floor": DELTA_FLOOR,
            "ci95": full_boot_t1["ci95"],
            "n_valid": full_boot_t1["n_valid"],
            "n_invalid": full_boot_t1["n_invalid"],
            "degenerate": full_boot_t1["degenerate"],
            "delta_full_pool": full_t1_pool,
            "delta_full_pool_tier1": full_t1_pool,
            "both_categories_present": bool(both_cats_present),
            "selected_k8_missing": bool(selected_k8_missing),
            "per_category": {
                cat: {"mean": entry.get("mean"), "n_pairs": entry.get("n_pairs")}
                for cat, entry in full_t1_cats.items()
            },
            "subset": "tier1",
        },
        "L": {
            "value": f_t1[8],
            "pass": l_pass,
            "threshold": TAU_L,
            "ci95": l_boot["ci95"],
            "n_valid": l_boot["n_valid"],
            "n_invalid": l_boot["n_invalid"],
            "degenerate": l_boot["degenerate"],
            "delta_pool": learned_t1_8_pool,
            "delta_pool_tier1": learned_t1_8_pool,
            "delta_full_pool": full_t1_pool,
            "delta_full_pool_tier1": full_t1_pool,
            "theta_0_8": theta08_val,
            "theta_0_8_ci95": theta08_entry["ci95"],
            "theta_0_8_n_valid": theta08_entry["n_valid"],
            "theta_0_8_n_invalid": theta08_entry["n_invalid"],
            "theta_0_5": theta05_val,
            "theta_0_5_ci95": theta05_entry["ci95"],
            "theta_0_5_n_valid": theta05_entry["n_valid"],
            "theta_0_5_n_invalid": theta05_entry["n_invalid"],
            "loco_min_f8": loco["min_f8"],
            "loco_min": loco["min_f8"],
            "loco_n_undefined": int(loco["n_undefined"]),
            "loco_all_defined": bool(loco["loco_all_defined"]),
            "selected_k8_missing": bool(selected_k8_missing),
            "f_16_tier1": f_t1[16],
            "subset": "tier1",
        },
        "C_R": {
            "value": f_r8_t1,
            "pass": cr_pass,
            "threshold": TAU_C,
            "ci95": cr_boot["ci95"],
            "n_valid": cr_boot["n_valid"],
            "n_invalid": cr_boot["n_invalid"],
            "degenerate": cr_boot["degenerate"],
            "delta_pool": random_t1_8_pool,
            "delta_full_pool": full_t1_pool,
            "subset": "tier1",
            "gap_value": gap_r["gap_value"],
            "gap_threshold": gap_r["gap_threshold"],
            "gap_pass": gap_r["gap_pass"],
            "paired_diff": diff_lr_t1,
            "paired_diff_ci95": diff_lr_boot["ci95"],
            "paired_diff_n_valid": diff_lr_boot["n_valid"],
            "paired_diff_n_invalid": diff_lr_boot["n_invalid"],
        },
        "C_S": {
            "value": f_s8_t1,
            "pass": cs_pass,
            "threshold": TAU_C,
            "ci95": cs_boot["ci95"],
            "n_valid": cs_boot["n_valid"],
            "n_invalid": cs_boot["n_invalid"],
            "degenerate": cs_boot["degenerate"],
            "delta_pool": shuffled_t1_8_pool,
            "delta_full_pool": full_t1_pool,
            "subset": "tier1",
            "gap_value": gap_s["gap_value"],
            "gap_threshold": gap_s["gap_threshold"],
            "gap_pass": gap_s["gap_pass"],
            "paired_diff": diff_ls_t1,
            "paired_diff_ci95": diff_ls_boot["ci95"],
            "paired_diff_n_valid": diff_ls_boot["n_valid"],
            "paired_diff_n_invalid": diff_ls_boot["n_invalid"],
        },
        "G_R": {
            "value": gap_r["value"],
            "pass": gr_pass,
            "threshold": gap_r["gap_threshold"],
            "threshold_tau": GAP_TAU,
            "gap_value": gap_r["gap_value"],
            "gap_threshold": gap_r["gap_threshold"],
            "gap_pass": gap_r["gap_pass"],
            "delta_pool": diff_lr_t1,
            "paired_diff": diff_lr_t1,
            "ci95": diff_lr_boot["ci95"],
            "n_valid": diff_lr_boot["n_valid"],
            "n_invalid": diff_lr_boot["n_invalid"],
            "degenerate": diff_lr_boot["degenerate"],
            "paired_diff_ci95": diff_lr_boot["ci95"],
            "paired_diff_n_valid": diff_lr_boot["n_valid"],
            "paired_diff_n_invalid": diff_lr_boot["n_invalid"],
            "delta_learned_8_pool": learned_t1_8_pool,
            "delta_random_8_pool": random_t1_8_pool,
            "delta_full_pool": full_t1_pool,
            "subset": "tier1",
        },
        "G_S": {
            "value": gap_s["value"],
            "pass": gs_pass,
            "threshold": gap_s["gap_threshold"],
            "threshold_tau": GAP_TAU,
            "gap_value": gap_s["gap_value"],
            "gap_threshold": gap_s["gap_threshold"],
            "gap_pass": gap_s["gap_pass"],
            "delta_pool": diff_ls_t1,
            "paired_diff": diff_ls_t1,
            "ci95": diff_ls_boot["ci95"],
            "n_valid": diff_ls_boot["n_valid"],
            "n_invalid": diff_ls_boot["n_invalid"],
            "degenerate": diff_ls_boot["degenerate"],
            "paired_diff_ci95": diff_ls_boot["ci95"],
            "paired_diff_n_valid": diff_ls_boot["n_valid"],
            "paired_diff_n_invalid": diff_ls_boot["n_invalid"],
            "delta_learned_8_pool": learned_t1_8_pool,
            "delta_shuffled_8_pool": shuffled_t1_8_pool,
            "delta_full_pool": full_t1_pool,
            "subset": "tier1",
        },
        "C_D": {
            "value": f_d8_t1,
            "pass": cd_pass,
            "threshold": cd_threshold,
            "threshold_value": cd_threshold,
            "margin": DIFFPCA_MARGIN,
            "f_learned_8": f_t1[8],
            "f_diffpca_8": f_d8_t1,
            "ci95": cd_boot["ci95"],
            "n_valid": cd_boot["n_valid"],
            "n_invalid": cd_boot["n_invalid"],
            "degenerate": cd_boot["degenerate"],
            "delta_pool": diffpca_t1_8_pool,
            "delta_full_pool": full_t1_pool,
            "subset": "tier1",
        },
        "V": {
            "value": v_value,
            "pass": bool(v_pass),
            "threshold": VETO_TAU,
            "per_category": v_per_cat,
            "both_categories_present": bool(both_cats_present),
            "subset": "tier1",
        },
        "TW": {
            "value": f_twin_free,
            "f8": f_twin_free,
            "f_8_twinfree": f_twin_free,
            "f8_twinfree": f_twin_free,
            "pass": bool(tw_pass),
            "blocking_pass": bool(tw_blocking_pass),
            "fully_met": bool((not twin_capped) and tw_pass),
            "meets_threshold": bool(_gate_pass_f_ge(f_twin_free, TWIN_TAU)),
            "threshold": TWIN_TAU,
            "n_twinfree_pairs": int(n_twin_free),
            "n_twin_free_pairs": int(n_twin_free),
            "min_twinfree_pairs": int(TWIN_MIN_TWINFREE),
            "twin_capped": bool(twin_capped),
            "capped": bool(twin_capped),
            "both_categories_present": bool(twin_free_both_cats),
            "categories": list(twin_free_cats),
            "delta_full_pool_twinfree": twin_full_pool,
            "delta_learned_8_pool_twinfree": twin_l8_pool,
            "subset": "tier1",
        },
        "T": {
            "value": t_value,
            "pass": t_pass,
            "delta_learned_8_pool_control": learned_t1_8_pool,
            "delta_learned_8_pool": learned_t1_8_pool,
            "q95_random": q95_random_val if tail_method_random == "q95" else None,
            "q95_shuffled": q95_shuffled_val if tail_method_shuffled == "q95" else None,
            "tail_random": tail_random,
            "tail_shuffled": tail_shuffled,
            "max_random": float(max(random_reps_t1.values())) if random_reps_t1 else None,
            "max_shuffled": float(max(shuffled_reps_t1.values())) if shuffled_reps_t1 else None,
            "tail_method_random": tail_method_random,
            "tail_method_shuffled": tail_method_shuffled,
            "fragile_tail": bool(fragile_tail),
            "fragile": bool(fragile_tail),
            "tail_fragile": bool(fragile_tail),
            "n_replicates_random": len(random_reps_t1),
            "n_replicates_shuffled": len(shuffled_reps_t1),
            "n_complete_replicates_random": len(random_reps_t1),
            "n_complete_replicates_shuffled": len(shuffled_reps_t1),
            "n_incomplete_replicates_random": int(len(random_incomplete_t1)),
            "n_incomplete_replicates_shuffled": int(len(shuffled_incomplete_t1)),
            "n_incomplete_replicates": {
                "random": int(len(random_incomplete_t1)),
                "shuffled": int(len(shuffled_incomplete_t1)),
            },
            "incomplete_replicates_random": [int(v) for v in random_incomplete_t1],
            "incomplete_replicates_shuffled": [int(v) for v in shuffled_incomplete_t1],
            "complete_replicates_random": [int(v) for v in _random_complete_t1],
            "complete_replicates_shuffled": [int(v) for v in _shuffled_complete_t1],
            "replicate_pooled_random": {str(k): float(v) for k, v in sorted(random_reps_t1.items())},
            "replicate_pooled_shuffled": {str(k): float(v) for k, v in sorted(shuffled_reps_t1.items())},
            "subset": "tier1",
        },
    }

    support = bool(
        d_pass and l_pass and cr_pass and cs_pass and gr_pass and gs_pass
        and cd_pass and v_pass and t_pass and tw_blocking_pass and both_cats_present
    )

    # ---- STRONG -----------------------------------------------------------------------
    def _ci_lo(entry_ci: Any) -> float | None:
        if entry_ci is None:
            return None
        return float(entry_ci[0])

    gated_entries = [
        full_boot_t1, l_boot, theta08_entry, theta05_entry,
        cr_boot, cs_boot, cd_boot, diff_lr_boot, diff_ls_boot,
    ]
    gated_invalid_fractions: list[float | None] = []
    for entry in gated_entries:
        total = entry["n_valid"] + entry["n_invalid"]
        gated_invalid_fractions.append(float(entry["n_invalid"] / total) if total > 0 else None)
    invalid_ok = bool(
        gated_invalid_fractions
        and all(frac is not None and _le_eps(frac, STRONG_INVALID_MAX) for frac in gated_invalid_fractions)
        and n_boot > 0
    )
    # Fail closed on degenerate gated CIs: every gated bootstrap entry
    # (incl. theta_0.8) must be non-degenerate, in addition to invalid<=5%.
    no_degenerate_gated_ci = bool(
        n_boot > 0
        and gated_entries
        and all(not bool(entry.get("degenerate", False)) for entry in gated_entries)
    )
    degenerate_gated = [
        name
        for name, entry in zip(
            (
                "full_tier1", "f_L8_pool_tier1", "theta08_L8_pool_tier1",
                "theta05_L8_pool_tier1", "f_R8_pool_tier1", "f_S8_pool_tier1",
                "f_D8_pool_tier1", "diff_LR8_pool_tier1", "diff_LS8_pool_tier1",
            ),
            gated_entries,
        )
        if bool(entry.get("degenerate", False))
    ]
    theta05_lo = _ci_lo(theta05_entry["ci95"])
    diff_lr_lo = _ci_lo(diff_lr_boot["ci95"])
    diff_ls_lo = _ci_lo(diff_ls_boot["ci95"])

    # Per-restart STRONG extra (audit-11 A11-01): each converged restart
    # must cover EVERY Tier-1 pair, per category (cell count == Tier-1
    # count) before its fraction counts toward the extra; a restart
    # missing any Tier-1 cell fails the extra fail-closed.  Per-restart
    # contributing n / missing counts are exposed in strong_components.
    converged_f8_by_rep: dict[str, float | None] = {}
    converged_coverage: dict[str, Any] = {}
    converged_n_by_rep: dict[str, int] = {}
    converged_missing_by_rep: dict[str, int] = {}
    info8 = selection_info.get(8, {})
    tier1_n_by_cat: dict[str, int] = {}
    for r in tier1_pairs:
        tier1_n_by_cat[str(r["category"])] = tier1_n_by_cat.get(str(r["category"]), 0) + 1
    for rep in info8.get("converged_replicates", []):
        rep_int = int(rep)

        def _rep_getter(r: Mapping[str, Any], rep: int = rep_int) -> float | None:
            value = r["replicate_deltas"].get(("learned", 8, 1.0), {}).get(rep)
            return None if value is None else float(value)

        pooled_rep, _ = _pooled(tier1_pairs, _rep_getter)
        converged_f8_by_rep[str(rep_int)] = _ratio(pooled_rep, full_t1_pool)
        per_cat_cov: dict[str, Any] = {}
        n_present = 0
        for cat in sorted(tier1_n_by_cat):
            cat_rows_rep = [
                r for r in tier1_pairs
                if str(r["category"]) == cat and _rep_getter(r) is not None
            ]
            per_cat_cov[cat] = {
                "n_pairs": int(len(cat_rows_rep)),
                "n_tier1_pairs": int(tier1_n_by_cat[cat]),
                "n_missing": int(tier1_n_by_cat[cat] - len(cat_rows_rep)),
            }
            n_present += len(cat_rows_rep)
        n_missing_rep = int(len(tier1_pairs) - n_present)
        complete_rep = bool(
            tier1_pairs
            and n_missing_rep == 0
            and all(v["n_missing"] == 0 for v in per_cat_cov.values())
        )
        converged_coverage[str(rep_int)] = {
            "f8": converged_f8_by_rep[str(rep_int)],
            "n_pairs": int(n_present),
            "n_tier1_pairs": int(len(tier1_pairs)),
            "n_missing": int(n_missing_rep),
            "per_category": per_cat_cov,
            "complete": bool(complete_rep),
        }
        converged_n_by_rep[str(rep_int)] = int(n_present)
        converged_missing_by_rep[str(rep_int)] = int(n_missing_rep)
    converged_defined = [v for v in converged_f8_by_rep.values() if v is not None]
    all_converged_ge = bool(
        converged_defined
        and len(converged_defined) == len(converged_f8_by_rep)
        and bool(converged_coverage)
        and all(bool(cov["complete"]) for cov in converged_coverage.values())
        and all(_gate_pass_f_ge(v, STRONG_CONVERGED_RESTART_TAU) for v in converged_defined)
    )

    strong_components: dict[str, Any] = {
        "theta_0_5_lower_ci_gt_0": bool(theta05_lo is not None and theta05_lo > 0),
        "paired_diff_random_lower_ci_gt_0": bool(diff_lr_lo is not None and diff_lr_lo > 0),
        "paired_diff_shuffled_lower_ci_gt_0": bool(diff_ls_lo is not None and diff_ls_lo > 0),
        "invalid_fraction_le_0_05_per_gated_statistic": invalid_ok,
        "invalid_fractions": gated_invalid_fractions,
        "no_degenerate_gated_ci": bool(no_degenerate_gated_ci),
        "degenerate_gated_statistics": degenerate_gated,
        "loco_min_f8_ge_0_50": bool(
            loco["loco_all_defined"] and _gate_pass_f_ge(loco["min_f8"], STRONG_LOCO_MIN)
        ),
        "loco_all_defined": bool(loco["loco_all_defined"]),
        "loco_n_undefined": int(loco["n_undefined"]),
        "n_undefined": int(loco["n_undefined"]),
        "loco_min_f8": loco["min_f8"],
        "loco_min": loco["min_f8"],
        "all_converged_restarts_f8_ge_0_50": bool(all_converged_ge),
        "converged_restarts_f8_ge_0_50": bool(all_converged_ge),
        "all_converged_restarts_control_f8_ge_0_50": bool(all_converged_ge),
        "converged_restarts_f8_k8": converged_f8_by_rep,
        "converged_restarts_coverage": converged_coverage,
        "converged_restarts_n_pairs": converged_n_by_rep,
        "converged_restarts_n_missing": converged_missing_by_rep,
        "converged_restarts_per_category_n": {
            rep_key: {
                cat: cov["n_pairs"]
                for cat, cov in cov_entry["per_category"].items()
            }
            for rep_key, cov_entry in converged_coverage.items()
        },
        "no_fragile_tail": bool(not fragile_tail),
        "fragile_tail": bool(fragile_tail),
        "twin_not_capped": bool(not twin_capped),
        "twin_fully_met": bool((not twin_capped) and tw_pass),
    }
    _strong_keys = (
        "theta_0_5_lower_ci_gt_0",
        "paired_diff_random_lower_ci_gt_0",
        "paired_diff_shuffled_lower_ci_gt_0",
        "invalid_fraction_le_0_05_per_gated_statistic",
        "no_degenerate_gated_ci",
        "loco_min_f8_ge_0_50",
        "loco_all_defined",
        "all_converged_restarts_f8_ge_0_50",
        "no_fragile_tail",
        "twin_not_capped",
    )
    strong_components["all"] = bool(support and all(bool(strong_components[k]) for k in _strong_keys))
    strong = bool(strong_components["all"])

    # ---- verdict / subtype -------------------------------------------------------------
    failed_gates: list[str] = [name for name, entry in gates.items() if not entry.get("pass")]
    if support:
        verdict = "SUPPORT"
        subtype: str | None = None
        if twin_capped:
            verdict_detail = "SUPPORT-preliminary-twin"
        elif strong:
            verdict_detail = "SUPPORT-STRONG"
        else:
            verdict_detail = "SUPPORT (point-gate, preliminary)"
    else:
        verdict = "FAILURE"
        subtype = _failure_subtype(
            d_pass=d_pass,
            both_categories_present=both_cats_present,
            selected_k8_missing=selected_k8_missing,
            tier1_empty=not tier1_pairs,
            cr_pass=cr_pass,
            cs_pass=cs_pass,
            gr_pass=gr_pass,
            gs_pass=gs_pass,
            cd_pass=cd_pass,
            t_pass=t_pass,
            l_pass=l_pass,
            f8=f_t1[8],
            f16=f_t1[16],
        )
        verdict_detail = str(subtype)
        residual_failed = [g for g in failed_gates if g in ("V", "TW")]
        if residual_failed and subtype == "F-BORDERLINE" and l_pass:
            verdict_detail = f"{subtype}; failed gates: {','.join(residual_failed)}"
        if twin_capped:
            verdict_detail = f"{verdict_detail}; twin_capped"

    # ---- curves ---------------------------------------------------------------------
    def _curve_entries(
        pair_set: Sequence[dict[str, Any]],
        boot: Mapping[str, Mapping[str, Any]],
        boot_prefix: str,
        pooled_map: Mapping[int, dict[str, Any]],
        full_pool: float | None,
        full_cats: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        cats_in_set = _categories(pair_set)
        for k in KS:
            # boot stat names differ by family; fall back across aliases.
            entry_boot = _bootstrap_entry(boot, f"f_L{k}_pool_{boot_prefix}" if boot_prefix else f"f_L{k}_pool", n_boot)
            if entry_boot["n_valid"] == 0 and n_boot > 0:
                alt = _bootstrap_entry(boot, f"f_L{k}_pool", n_boot)
                if alt["n_valid"] > 0:
                    entry_boot = alt
            per_category: dict[str, Any] = {}
            for cat in cats_in_set:
                cat_boot = _bootstrap_entry(boot, f"f_L{k}__{cat}", n_boot)
                cat_full = full_cats.get(cat, {}).get("mean") if isinstance(full_cats.get(cat), Mapping) else None
                cat_delta_entry = pooled_map.get(k, {}).get("cats", {}).get(cat, {})
                cat_delta = cat_delta_entry.get("mean") if isinstance(cat_delta_entry, Mapping) else None
                per_category[cat] = {
                    "f": _ratio(cat_delta, cat_full),
                    "delta": cat_delta,
                    "delta_full": cat_full,
                    "ci95": cat_boot["ci95"],
                    "n_pairs": cat_delta_entry.get("n_pairs", 0) if isinstance(cat_delta_entry, Mapping) else 0,
                }
            pooled_k = pooled_map.get(k, {}).get("pooled")
            out.append(
                {
                    "k": int(k),
                    "f_pool": _ratio(pooled_k, full_pool),
                    "f": _ratio(pooled_k, full_pool),
                    "ci95": entry_boot["ci95"],
                    "n_valid": entry_boot["n_valid"],
                    "n_invalid": entry_boot["n_invalid"],
                    "delta_pool": pooled_k,
                    "delta": pooled_k,
                    "delta_full_pool": full_pool,
                    "per_category": per_category,
                }
            )
        return out

    curve_eval_entries = _curve_entries(eval_pairs, boot_eval, "eval", learned_eval, full_eval_pool, full_eval_cats)
    curve_tier1_entries = _curve_entries(tier1_pairs, boot_t1, "tier1", learned_t1, full_t1_pool, full_t1_cats)
    # Enrich eval curve entries (legacy ``curve``) with Tier-1 fields.
    tier1_by_k = {entry["k"]: entry for entry in curve_tier1_entries}
    for entry in curve_eval_entries:
        t1e = tier1_by_k.get(entry["k"], {})
        entry["f_pool_tier1"] = t1e.get("f_pool")
        entry["delta_pool_tier1"] = t1e.get("delta_pool")
        entry["delta_full_pool_tier1"] = t1e.get("delta_full_pool")
        entry["ci95_tier1"] = t1e.get("ci95")
        entry["f_pool_eval"] = entry.get("f_pool")
        entry["delta_pool_eval"] = entry.get("delta_pool")
    curve = curve_eval_entries

    # Debias curve (secondary; Tier-1 primary fields + eval fields).
    # Population per k = pairs with BOTH-direction debias deltas for full
    # and learned-k (same-set numerator/denominator; decoupled deltas
    # mean a primary-sgn=0 pair can contribute here).  Near-zero signed
    # denominators are guarded in _ratio_signed (f_deb=None).
    def _debias_same_set(
        pair_set: Sequence[Mapping[str, Any]], k: int
    ) -> tuple[float | None, float | None, dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        subset = [
            r for r in pair_set
            if _delta_deb(r, "full", None) is not None and _delta_deb(r, "learned", k) is not None
        ]
        full_pool, full_cats = _pooled(subset, lambda r: _delta_deb(r, "full", None))
        l_pool, l_cats = _pooled(subset, lambda r, kk=k: _delta_deb(r, "learned", kk))
        return full_pool, l_pool, full_cats, l_cats, subset

    curve_debias: list[dict[str, Any]] = []
    for k in KS:
        d_full_t1, d_l_t1, deb_cats_full_t1, deb_cats_l_t1, deb_subset_t1 = _debias_same_set(tier1_pairs, k)
        d_full_ev, d_l_ev, _deb_cats_full_ev, _deb_cats_l_ev, deb_subset_ev = _debias_same_set(eval_pairs, k)
        per_cat_deb: dict[str, Any] = {}
        for cat in tier1_cats_raw:
            cf = deb_cats_full_t1.get(cat, {}).get("mean")
            cl = deb_cats_l_t1.get(cat, {}).get("mean")
            per_cat_deb[cat] = {
                "delta": cl,
                "delta_full_deb": cf,
                "f_deb": _ratio_signed(cl, cf),
            }
        f_t1_deb = _ratio_signed(d_l_t1, d_full_t1)
        f_ev_deb = _ratio_signed(d_l_ev, d_full_ev)
        curve_debias.append(
            {
                "k": int(k),
                "f_deb": f_t1_deb,
                "f_pool": f_t1_deb,
                "f": f_t1_deb,
                "f_deb_tier1": f_t1_deb,
                "f_deb_eval": f_ev_deb,
                "delta_pool": d_l_t1,
                "delta": d_l_t1,
                "delta_pool_deb": d_l_t1,
                "delta_pool_deb_tier1": d_l_t1,
                "delta_pool_deb_eval": d_l_ev,
                "delta_full_pool": d_full_t1,
                "delta_full_pool_deb": d_full_t1,
                "delta_full_deb": d_full_t1,
                "delta_full_pool_deb_tier1": d_full_t1,
                "delta_full_pool_deb_eval": d_full_ev,
                "n_pairs": int(len(deb_subset_t1)),
                "n_pairs_debias_tier1": int(len(deb_subset_t1)),
                "n_pairs_debias_eval": int(len(deb_subset_ev)),
                "debias_denominator_floor": DEBIAS_DENOM_FLOOR,
                "f_deb_suppressed_near_zero_denominator": bool(
                    d_full_t1 is not None and abs(float(d_full_t1)) < DEBIAS_DENOM_FLOOR
                ),
                "per_category": per_cat_deb,
            }
        )

    # Median-restart sensitivity curve (Tier-1 fields + eval fields).
    curve_median_sensitivity: list[dict[str, Any]] = []
    for k in KS:
        med_t1_pool, _ = _pooled(tier1_pairs, lambda r, kk=k: _delta_median(r, "learned", kk))
        med_ev_pool, _ = _pooled(eval_pairs, lambda r, kk=k: _delta_median(r, "learned", kk))
        curve_median_sensitivity.append(
            {
                "k": int(k),
                "f_pool": _ratio(med_t1_pool, full_t1_pool),
                "f": _ratio(med_t1_pool, full_t1_pool),
                "f_pool_tier1": _ratio(med_t1_pool, full_t1_pool),
                "f_pool_eval": _ratio(med_ev_pool, full_eval_pool),
                "delta_pool": med_t1_pool,
                "delta_pool_tier1": med_t1_pool,
                "delta_pool_eval": med_ev_pool,
                "delta_full_pool": full_t1_pool,
                "n_valid": None,
                "n_invalid": None,
                "ci95": None,
            }
        )

    # ---- controls (Tier-1 descriptive for random/shuffled/diffpca) ---------------------
    def _observed_ks(condition: str, pair_set: Sequence[Mapping[str, Any]]) -> list[int]:
        ks = sorted(
            {
                int(kk)
                for r in pair_set
                for (cond, kk, alpha) in r["deltas"]
                if cond == condition and kk is not None and alpha == 1.0
            }
        )
        return ks

    controls: dict[str, Any] = {}
    for condition in ("random", "shuffled", "diffpca"):
        ks_here = _observed_ks(condition, tier1_pairs)
        entries: dict[str, Any] = {}
        for k in sorted(set(ks_here) | {8}):
            pooled_k, _ = _pooled(tier1_pairs, lambda r, k=k, c=condition: _delta(r, c, k))
            entries[str(k)] = {
                "f": _ratio(pooled_k, full_t1_pool),
                "delta": pooled_k,
                "delta_full_pool": full_t1_pool,
                "delta_full_pool_tier1": full_t1_pool,
                "subset": "tier1",
            }
        controls[condition] = entries

    # Tier-2 eval diffpca descriptive.
    tier2_diffpca_eval: dict[str, Any] = {}
    for k in sorted(set(_observed_ks("diffpca", eval_pairs)) | {8}):
        pooled_k, _ = _pooled(eval_pairs, lambda r, k=k: _delta(r, "diffpca", k))
        tier2_diffpca_eval[str(k)] = {
            "f": _ratio(pooled_k, full_eval_pool),
            "delta": pooled_k,
            "delta_full_pool": full_eval_pool,
            "subset": "eval",
        }

    # ---- Tier-2 tables ------------------------------------------------------------------
    per_category_f8: dict[str, Any] = {}
    for cat in tier1_cats_raw:
        cat_full = full_t1_cats.get(cat, {}).get("mean")
        cat_l8 = learned_t1[8]["cats"].get(cat, {}).get("mean")
        cat_r8 = random_t1_cats.get(cat, {}).get("mean")
        cat_s8 = shuffled_t1_cats.get(cat, {}).get("mean")
        cat_d8 = diffpca_t1_cats.get(cat, {}).get("mean")
        per_category_f8[cat] = {
            "n_pairs_tier1": int(full_t1_cats.get(cat, {}).get("n_pairs", 0)),
            "delta_full": cat_full,
            "delta_learned_8": cat_l8,
            "f_8": _ratio(cat_l8, cat_full),
            "f": _ratio(cat_l8, cat_full),
            "delta_random_8": cat_r8,
            "f_random_8": _ratio(cat_r8, cat_full),
            "delta_shuffled_8": cat_s8,
            "f_shuffled_8": _ratio(cat_s8, cat_full),
            "delta_diffpca_8": cat_d8,
            "f_diffpca_8": _ratio(cat_d8, cat_full),
        }

    def _directed_pooled(pair_set: Sequence[Mapping[str, Any]], cond: str, k: int | None, direction: str) -> float | None:
        kk = None if cond == "full" else k

        def getter(r: Mapping[str, Any]) -> float | None:
            value = r.get("directed_deltas", {}).get((cond, kk, 1.0, direction))
            return None if value is None else float(value)

        pooled, _ = _pooled(pair_set, getter)
        return pooled

    per_direction_f8: dict[str, Any] = {}
    for direction in DIRECTIONS:
        d_full = _directed_pooled(tier1_pairs, "full", None, direction)
        d_l8 = _directed_pooled(tier1_pairs, "learned", 8, direction)
        d_r8 = _directed_pooled(tier1_pairs, "random", 8, direction)
        d_s8 = _directed_pooled(tier1_pairs, "shuffled", 8, direction)
        # Per-direction denominators: pairs contributing a directed delta.
        n_dir = sum(
            1 for r in tier1_pairs
            if ("learned", 8, 1.0, direction) in r.get("directed_deltas", {})
        )
        per_direction_f8[direction] = {
            "n_pairs_tier1": int(n_dir),
            "delta_full": d_full,
            "delta_learned_8": d_l8,
            "f_8": _ratio(d_l8, d_full),
            "f": _ratio(d_l8, d_full),
            "delta_random_8": d_r8,
            "f_random_8": _ratio(d_r8, d_full),
            "delta_shuffled_8": d_s8,
            "f_shuffled_8": _ratio(d_s8, d_full),
        }

    per_template_f8_list: list[dict[str, Any]] = []
    per_template_f8_by_cluster: dict[str, Any] = {}
    for cat, tmpl in sorted({(str(r["category"]), str(r["template"])) for r in tier1_pairs}):
        cluster_rows = [
            r for r in tier1_pairs
            if str(r["category"]) == cat and str(r["template"]) == tmpl
        ]
        full_vals = [float(v) for v in (_delta(r, "full") for r in cluster_rows) if v is not None]
        l8_vals = [float(v) for v in (_delta(r, "learned", 8) for r in cluster_rows) if v is not None]
        mean_full = float(np.mean(full_vals)) if full_vals else None
        mean_l8 = float(np.mean(l8_vals)) if l8_vals else None
        entry_t = {
            "category": cat,
            "template": tmpl,
            "cluster": f"{cat}|{tmpl}",
            "n_pairs_tier1": int(len(cluster_rows)),
            "n_pairs": int(len(cluster_rows)),
            "delta_full": mean_full,
            "delta_learned_8": mean_l8,
            "f_8": _ratio(mean_l8, mean_full),
            "f": _ratio(mean_l8, mean_full),
        }
        per_template_f8_list.append(entry_t)
        per_template_f8_by_cluster[f"{cat}|{tmpl}"] = entry_t

    # Rank-4 claim on its own labelled complete-case set (audit-11
    # A11-02): Tier-1 pairs whose k=4 cells (selected learned-4,
    # random-4, shuffled-4, all control-labelled via the Tier-1 view)
    # are complete.  Gates are computed on that set only (never an
    # unlabelled available-case subset), contributing n by arm/category
    # is reported, and the claim/licence requires the k4 set to cover
    # every Tier-1 pair -- licensed=False when k4 is incomplete.
    # Holm-conservative intersection: no p-values are computed, so the
    # family claim requires the pooled gate set AND every per-category
    # k=4 gate set to pass.
    def _k4_missing_reasons(r: Mapping[str, Any]) -> list[str]:
        reasons4: list[str] = []
        if _delta(r, "full") is None:
            reasons4.append("missing_full")
        if _delta(r, "learned", 4) is None:
            reasons4.append("missing_learned_4_selected")
        if _delta(r, "random", 4) is None:
            reasons4.append("missing_random_4")
        if _delta(r, "shuffled", 4) is None:
            reasons4.append("missing_shuffled_4")
        return reasons4

    rank4_pairs: list[dict[str, Any]] = []
    rank4_excluded_pairs: dict[str, list[str]] = {}
    rank4_exclusions_by_reason: Counter = Counter()
    for r in tier1_pairs:
        reasons4 = _k4_missing_reasons(r)
        if reasons4:
            rank4_excluded_pairs[str(r["pair_id"])] = reasons4
            for reason4 in reasons4:
                rank4_exclusions_by_reason[reason4] += 1
        else:
            rank4_pairs.append(r)
    rank4_k4_complete = bool(tier1_pairs) and len(rank4_pairs) == len(tier1_pairs)
    rank4_both_cats_present = _both_categories_present(_categories(rank4_pairs))

    def _contributing_n(pair_set: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        arms4: dict[str, tuple[str, int | None]] = {
            "full": ("full", None),
            "learned_4": ("learned", 4),
            "random_4": ("random", 4),
            "shuffled_4": ("shuffled", 4),
        }
        out4: dict[str, Any] = {}
        for arm_label, (cond4, k4) in arms4.items():
            per_cat4: dict[str, int] = {}
            for cat4 in sorted({str(r["category"]) for r in pair_set}):
                per_cat4[cat4] = int(sum(
                    1 for r in pair_set
                    if str(r["category"]) == cat4 and _delta(r, cond4, k4) is not None
                ))
            out4[arm_label] = {
                "pool": int(sum(1 for r in pair_set if _delta(r, cond4, k4) is not None)),
                "per_category": per_cat4,
            }
        return out4

    rank4_contributing_n_tier1 = _contributing_n(tier1_pairs)
    rank4_contributing_n = _contributing_n(rank4_pairs)
    full_rank4_pool, full_rank4_cats = _pooled(rank4_pairs, lambda r: _delta(r, "full"))
    learned_t1_4_pool, learned_t1_4_cats = _pooled(rank4_pairs, lambda r: _delta(r, "learned", 4))
    random_t1_4_pool, random_t1_4_cats = _pooled(rank4_pairs, lambda r: _delta(r, "random", 4))
    shuffled_t1_4_pool, shuffled_t1_4_cats = _pooled(rank4_pairs, lambda r: _delta(r, "shuffled", 4))
    f_l4_t1 = _ratio(learned_t1_4_pool, full_rank4_pool)
    f_r4_t1 = _ratio(random_t1_4_pool, full_rank4_pool)
    f_s4_t1 = _ratio(shuffled_t1_4_pool, full_rank4_pool)
    v4_per_cat: dict[str, Any] = {}
    v4_pass = bool(rank4_pairs and rank4_both_cats_present)
    for cat in tier1_cats_raw:
        cat_full = full_rank4_cats.get(cat, {}).get("mean")
        cat_l4 = learned_t1_4_cats.get(cat, {}).get("mean") if learned_t1_4_cats else None
        cat_f4 = _ratio(cat_l4, cat_full)
        cat_pass4 = bool(cat_full is not None and cat_full > 0 and _gate_pass_f_ge(cat_f4, VETO_TAU))
        v4_per_cat[cat] = {"delta_full": cat_full, "delta_learned_4": cat_l4, "f_4": cat_f4, "pass": cat_pass4}
        v4_pass = bool(v4_pass and cat_pass4)
    if not v4_per_cat:
        v4_pass = False
    random_reps_t1_k4, random_incomplete_k4, _random_complete_k4 = _replicate_pooled_detail(rank4_pairs, "random", 4)
    shuffled_reps_t1_k4, shuffled_incomplete_k4, _shuffled_complete_k4 = _replicate_pooled_detail(rank4_pairs, "shuffled", 4)
    tail_r4, _q95_r4, meth_r4 = _tail_stat(list(random_reps_t1_k4.values()))
    tail_s4, _q95_s4, meth_s4 = _tail_stat(list(shuffled_reps_t1_k4.values()))
    t4_pass = bool(
        learned_t1_4_pool is not None and tail_r4 is not None and tail_s4 is not None
        and learned_t1_4_pool > tail_r4 and learned_t1_4_pool > tail_s4
    )
    pooled_rank4_gates: dict[str, bool] = {
        "D": bool(d_pass),
        "L4": bool(_gate_pass_f_ge(f_l4_t1, TAU_L)),
        "C_R4": bool(_gate_pass_f_le(f_r4_t1, TAU_C)),
        "C_S4": bool(_gate_pass_f_le(f_s4_t1, TAU_C)),
        "C@4": bool(_gate_pass_f_le(f_r4_t1, TAU_C) and _gate_pass_f_le(f_s4_t1, TAU_C)),
        "V4": bool(v4_pass),
        "T4": bool(t4_pass),
    }
    pooled_rank4_pass = bool(all(pooled_rank4_gates.values()))
    per_category_rank4_gates: dict[str, Any] = {}
    for cat in tier1_cats_raw:
        cat_rows4 = [r for r in rank4_pairs if str(r["category"]) == cat]
        cat_full4 = full_rank4_cats.get(cat, {}).get("mean")
        cat_l4_mean = learned_t1_4_cats.get(cat, {}).get("mean") if learned_t1_4_cats else None
        cat_r4_mean = random_t1_4_cats.get(cat, {}).get("mean") if random_t1_4_cats else None
        cat_s4_mean = shuffled_t1_4_cats.get(cat, {}).get("mean") if shuffled_t1_4_cats else None
        cat_f4 = _ratio(cat_l4_mean, cat_full4)
        cat_fr4 = _ratio(cat_r4_mean, cat_full4)
        cat_fs4 = _ratio(cat_s4_mean, cat_full4)
        cat_full_entry4 = _bootstrap_entry(boot_t1, f"full__{cat}", n_boot)
        cat_full_ci4 = cat_full_entry4["ci95"]
        cat_d4 = bool(
            cat_full4 is not None and _floor_pass(cat_full4, DELTA_FLOOR)
            and cat_full_ci4 is not None and float(cat_full_ci4[0]) > 0
        )
        cat_reps_r4 = _replicate_pooled(cat_rows4, "random", 4)
        cat_reps_s4 = _replicate_pooled(cat_rows4, "shuffled", 4)
        cat_tail_r4, _cat_q95_r4, _cat_meth_r4 = _tail_stat(list(cat_reps_r4.values()))
        cat_tail_s4, _cat_q95_s4, _cat_meth_s4 = _tail_stat(list(cat_reps_s4.values()))
        cat_t4 = bool(
            cat_l4_mean is not None and cat_tail_r4 is not None and cat_tail_s4 is not None
            and float(cat_l4_mean) > cat_tail_r4 and float(cat_l4_mean) > cat_tail_s4
        )
        cat_gates4: dict[str, bool] = {
            "D": bool(cat_d4),
            "L4": bool(_gate_pass_f_ge(cat_f4, TAU_L)),
            "C_R4": bool(_gate_pass_f_le(cat_fr4, TAU_C)),
            "C_S4": bool(_gate_pass_f_le(cat_fs4, TAU_C)),
            "C@4": bool(_gate_pass_f_le(cat_fr4, TAU_C) and _gate_pass_f_le(cat_fs4, TAU_C)),
            "V4": bool(v4_per_cat.get(cat, {}).get("pass", False)),
            "T4": bool(cat_t4),
        }
        per_category_rank4_gates[cat] = {
            "gates": cat_gates4,
            "pass": bool(all(cat_gates4.values())),
            "delta_full": cat_full4,
            "delta_learned_4": cat_l4_mean,
            "f_4": cat_f4,
            "f_4_random": cat_fr4,
            "f_4_shuffled": cat_fs4,
            "ci95_full": cat_full_ci4,
            "tail_random_4": cat_tail_r4,
            "tail_shuffled_4": cat_tail_s4,
        }
    per_family_pass: dict[str, bool] = {"pool": bool(pooled_rank4_pass)}
    for _cat4 in tier1_cats_raw:
        per_family_pass[str(_cat4)] = bool(per_category_rank4_gates.get(str(_cat4), {}).get("pass", False))
    rank4_claim_value = bool(
        rank4_k4_complete
        and pooled_rank4_pass
        and rank4_both_cats_present
        and bool(per_category_rank4_gates)
        and all(bool(v.get("pass")) for v in per_category_rank4_gates.values())
    )
    tier2_rank4: dict[str, Any] = {
        "claim": bool(rank4_claim_value),
        "licensed": bool(rank4_claim_value),
        "holm_mode": "intersection-conservative",
        "per_family_pass": per_family_pass,
        "subset": "tier1_control_complete_case_k4_complete_case",
        "n_tier1_pairs": int(len(tier1_pairs)),
        "n_rank4_pairs": int(len(rank4_pairs)),
        "n_pairs_rank4_complete_case": int(len(rank4_pairs)),
        "k4_complete": bool(rank4_k4_complete),
        "contributing_n_by_arm_category": rank4_contributing_n,
        "contributing_n_tier1_by_arm_category": rank4_contributing_n_tier1,
        "exclusions_by_reason": {k: int(v) for k, v in sorted(rank4_exclusions_by_reason.items())},
        "excluded_pairs": {k: list(v) for k, v in sorted(rank4_excluded_pairs.items())},
    }
    rank4_claim: dict[str, Any] = {
        "gates": pooled_rank4_gates,
        "D": bool(d_pass),
        "L4": bool(_gate_pass_f_ge(f_l4_t1, TAU_L)),
        "C@4": bool(_gate_pass_f_le(f_r4_t1, TAU_C) and _gate_pass_f_le(f_s4_t1, TAU_C)),
        "V4": bool(v4_pass),
        "T4": bool(t4_pass),
        "f_4_learned_tier1": f_l4_t1,
        "f4_L": f_l4_t1,
        "f_4_random_tier1": f_r4_t1,
        "f_4_shuffled_tier1": f_s4_t1,
        "delta_learned_4_pool": learned_t1_4_pool,
        "delta_full_pool": full_rank4_pool,
        "delta_full_pool_tier1": full_t1_pool,
        "per_category_V4": v4_per_cat,
        "tail_random_4": tail_r4,
        "tail_shuffled_4": tail_s4,
        "tail_method_random_4": meth_r4,
        "tail_method_shuffled_4": meth_s4,
        "n_replicates_random_4": len(random_reps_t1_k4),
        "n_replicates_shuffled_4": len(shuffled_reps_t1_k4),
        "n_incomplete_replicates_random_4": int(len(random_incomplete_k4)),
        "n_incomplete_replicates_shuffled_4": int(len(shuffled_incomplete_k4)),
        "n_incomplete_replicates": {
            "random_4": int(len(random_incomplete_k4)),
            "shuffled_4": int(len(shuffled_incomplete_k4)),
        },
        "subset": "tier1_control_complete_case_k4_complete_case",
        "n_tier1_pairs": int(len(tier1_pairs)),
        "n_rank4_pairs": int(len(rank4_pairs)),
        "n_pairs_rank4_complete_case": int(len(rank4_pairs)),
        "n_pairs_tier1": int(len(tier1_pairs)),
        "rank4_complete_case_pair_ids": [str(r["pair_id"]) for r in rank4_pairs],
        "k4_complete": bool(rank4_k4_complete),
        "complete_case": bool(rank4_k4_complete),
        "contributing_n_by_arm_category": rank4_contributing_n,
        "contributing_n_tier1_by_arm_category": rank4_contributing_n_tier1,
        "contributing_n": rank4_contributing_n,
        "rank4_exclusions_by_reason": {k: int(v) for k, v in sorted(rank4_exclusions_by_reason.items())},
        "rank4_excluded_pairs": {k: list(v) for k, v in sorted(rank4_excluded_pairs.items())},
        "exclusions_by_reason": {k: int(v) for k, v in sorted(rank4_exclusions_by_reason.items())},
        "per_category_gates": per_category_rank4_gates,
        "per_family_pass": per_family_pass,
        "holm": "intersection-conservative",
        "holm_mode": "intersection-conservative",
        "holm_applied": False,
        "holm_note": (
            "no p-values are computed; the Holm family adjustment is replaced "
            "by the conservative intersection: pooled AND each per-category "
            "k=4 gate set must pass for a rank-4 claim"
        ),
        "tier2_rank4": tier2_rank4,
    }
    rank4_claim["claim"] = bool(rank4_claim_value)
    rank4_claim["licensed"] = bool(rank4_claim["claim"])
    rank4_claim["pass"] = bool(rank4_claim["claim"])

    tier2: dict[str, Any] = {
        "rank4": rank4_claim,
        "tier2_rank4": tier2_rank4,
        "diffpca_eval": tier2_diffpca_eval,
        "per_category_f8": per_category_f8,
        "per_direction_f8": per_direction_f8,
        "per_template_f8": per_template_f8_list,
        "per_template_f8_by_cluster": per_template_f8_by_cluster,
        "curve_eval": curve_eval_entries,
        "curve_median_sensitivity": curve_median_sensitivity,
    }

    # ---- sensitivity grid (Tier-1 set) ---------------------------------------------------
    extra_gates_pass = bool(gr_pass and gs_pass and cd_pass and tw_blocking_pass)
    sensitivity_grid: list[dict[str, Any]] = []
    for tau_l in (0.5, 0.65, 0.8):
        for tau_c in (0.2, 0.3, 0.5):
            for floor in (0.0, 0.25, 0.5):
                gates_s = _sensitivity_gate_bools(
                    full_pool_tier1=full_t1_pool,
                    full_ci_lo=full_ci_lo,
                    f8_l_tier1=f_t1[8],
                    f8_r_tier1=f_r8_t1,
                    f8_s_tier1=f_s8_t1,
                    tau_l=tau_l,
                    tau_c=tau_c,
                    floor=floor,
                    both_categories_present=both_cats_present,
                    selected_k8_missing=selected_k8_missing,
                    tier1_empty=not tier1_pairs,
                )
                ok = _sensitivity_verdict(
                    full_pool_tier1=full_t1_pool,
                    full_ci_lo=full_ci_lo,
                    f8_l_tier1=f_t1[8],
                    f8_r_tier1=f_r8_t1,
                    f8_s_tier1=f_s8_t1,
                    v_pass=bool(v_pass),
                    t_pass=t_pass,
                    extra_gates_pass=extra_gates_pass,
                    tau_l=tau_l,
                    tau_c=tau_c,
                    floor=floor,
                    both_categories_present=both_cats_present,
                    selected_k8_missing=selected_k8_missing,
                    tier1_empty=not tier1_pairs,
                )
                cell_subtype = None if ok else _failure_subtype(
                    d_pass=gates_s["D"],
                    both_categories_present=both_cats_present,
                    selected_k8_missing=selected_k8_missing,
                    tier1_empty=not tier1_pairs,
                    cr_pass=gates_s["C_R"],
                    cs_pass=gates_s["C_S"],
                    gr_pass=gr_pass,
                    gs_pass=gs_pass,
                    cd_pass=cd_pass,
                    t_pass=t_pass,
                    l_pass=gates_s["L"],
                    f8=f_t1[8],
                    f16=f_t1[16],
                )
                sensitivity_grid.append(
                    {
                        "tau_L": float(tau_l),
                        "tau_C": float(tau_c),
                        "floor": float(floor),
                        "support": bool(ok),
                        "verdict": "SUPPORT" if ok else "FAILURE",
                        "subtype": cell_subtype,
                    }
                )

    # ---- rung-2 --------------------------------------------------------------------------------
    rung2 = _rung2_summary(rows, pair_rows, support=support, utility_summary=utility_summary)

    # ---- denominators ---------------------------------------------------------------------------
    def _n_with(rows_: Sequence[Mapping[str, Any]], condition: str, k: int | None = None) -> int:
        return sum(1 for r in rows_ if _delta(r, condition, k) is not None)

    all_cats = _categories(pair_rows)
    denominators: dict[str, Any] = {
        "n_records": len(rows),
        "n_pairs": len(pair_rows),
        "n_pairs_eval": len(eval_pairs),
        "n_pairs_control": len(control_pairs),
        "n_pairs_tier1": len(tier1_pairs),
        "n_pairs_rank4_complete_case": int(len(rank4_pairs)),
        "rank4_k4_complete": bool(rank4_k4_complete),
        "rank4_exclusions_by_reason": {k: int(v) for k, v in sorted(rank4_exclusions_by_reason.items())},
        "rank4_excluded_pairs": {k: list(v) for k, v in sorted(rank4_excluded_pairs.items())},
        "control_subset_fallback": False,
        "control_fallback": False,
        "n_pairs_by_category": {
            cat: {
                "total": sum(1 for r in pair_rows if str(r["category"]) == cat),
                "eval": sum(1 for r in eval_pairs if str(r["category"]) == cat),
                "control": sum(1 for r in control_pairs if str(r["category"]) == cat),
                "tier1": sum(1 for r in tier1_pairs if str(r["category"]) == cat),
            }
            for cat in all_cats
        },
        "n_clusters_eval": len({(str(r["category"]), str(r["template"])) for r in eval_pairs}),
        "n_clusters_control": len({(str(r["category"]), str(r["template"])) for r in control_pairs}),
        "n_clusters_tier1": len({(str(r["category"]), str(r["template"])) for r in tier1_pairs}),
        "n_categories_tier1": tier1_cats_raw,
        "both_categories_present_tier1": bool(both_cats_present),
        "tier1_exclusions_by_reason": {k: int(v) for k, v in sorted(tier1_counter.items())},
        "tier1_excluded_pairs": {k: list(v) for k, v in sorted(tier1_reasons_by_pair.items())},
        "n_twin_free_tier1": int(n_twin_free),
        "n_twin_tier1": int(len(tier1_pairs) - n_twin_free),
        "selected_by_k": {
            str(k): {
                "valid_replicate": info["valid_replicate"],
                "selected_replicates": info["selected_replicates"],
                "converged_replicates": info["converged_replicates"],
                "missing_reason": info["missing_reason"],
            }
            for k, info in sorted(selection_info.items())
        },
        "selected_k8_missing": bool(selected_k8_missing),
        "pairs_with_delta": {
            "full_eval": _n_with(eval_pairs, "full"),
            "full_control": _n_with(control_pairs, "full"),
            "full_tier1": _n_with(tier1_pairs, "full"),
            "learned_8_eval": _n_with(eval_pairs, "learned", 8),
            "learned_8_control": _n_with(control_pairs, "learned", 8),
            "learned_8_tier1": _n_with(tier1_pairs, "learned", 8),
            "random_8_control": _n_with(control_pairs, "random", 8),
            "random_8_tier1": _n_with(tier1_pairs, "random", 8),
            "shuffled_8_control": _n_with(control_pairs, "shuffled", 8),
            "shuffled_8_tier1": _n_with(tier1_pairs, "shuffled", 8),
            "diffpca_8_eval": _n_with(eval_pairs, "diffpca", 8),
            "diffpca_8_tier1": _n_with(tier1_pairs, "diffpca", 8),
        },
        "exclusions": {
            **exclusions,
            "tier1_by_reason": {k: int(v) for k, v in sorted(tier1_counter.items())},
            "pairs_excluded_learned_8_eval": len(eval_pairs) - _n_with(eval_pairs, "learned", 8),
            "pairs_excluded_full_eval": len(eval_pairs) - _n_with(eval_pairs, "full"),
            "pairs_excluded_random_8_control": len(control_pairs) - _n_with(control_pairs, "random", 8),
            "pairs_excluded_shuffled_8_control": len(control_pairs) - _n_with(control_pairs, "shuffled", 8),
            "pairs_excluded_tier1_from_control": len(control_pairs) - len(tier1_pairs),
        },
        "bootstrap": {
            "n_boot": int(n_boot),
            "seed": int(seed),
            "eval_seed": int(eval_seed),
            "control_seed": int(tier1_seed),
            "tier1_seed": int(tier1_seed),
        },
    }

    tier1_summary: dict[str, Any] = {
        "n_control_pairs": int(len(control_pairs)),
        "n_tier1_pairs": int(len(tier1_pairs)),
        "pair_ids": [str(r["pair_id"]) for r in tier1_pairs],
        "exclusions_by_reason": {k: int(v) for k, v in sorted(tier1_counter.items())},
        "excluded_pairs": {k: list(v) for k, v in sorted(tier1_reasons_by_pair.items())},
        "categories": tier1_cats_raw,
        "both_categories_present": bool(both_cats_present),
        "n_twin_free_pairs": int(n_twin_free),
        "twin_capped": bool(twin_capped),
    }

    return {
        "verdict": verdict,
        "subtype": subtype,
        "verdict_detail": verdict_detail,
        "verdict_label": verdict_detail,
        "strong": bool(strong),
        "twin_capped": bool(twin_capped),
        "fragile_tail": bool(fragile_tail),
        "failed_gates": failed_gates,
        "gates": gates,
        "curve": curve,
        "curve_eval": curve_eval_entries,
        "curve_tier1": curve_tier1_entries,
        "curve_debias": curve_debias,
        "debias_curve": curve_debias,
        "curve_debias_tier1": curve_debias,
        "curve_median_sensitivity": curve_median_sensitivity,
        "sensitivity_curves": {"median_restarts": curve_median_sensitivity},
        "controls": controls,
        "tier1": tier1_summary,
        "tier2": tier2,
        "tier_2": tier2,
        "rank4_claim": rank4_claim,
        "rank4": rank4_claim,
        "tier2_rank4": tier2_rank4,
        "per_category_f8": per_category_f8,
        "per_category": per_category_f8,
        "per_direction_f8": per_direction_f8,
        "per_direction": per_direction_f8,
        "per_template_f8": per_template_f8_list,
        "per_template": per_template_f8_list,
        "clean_gap_G": {
            str(r["pair_id"]): r.get("clean_gap_G") for r in pair_rows
        },
        "per_pair_clean_gap": {
            str(r["pair_id"]): r.get("clean_gap_G") for r in pair_rows
        },
        "sensitivity_grid": sensitivity_grid,
        "denominators": denominators,
        "flips": _flips_summary(rows),
        "rung2": rung2,
        "strong_components": strong_components,
        "loco": loco,
    }


analyze_records = summarize_records


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

def _fmt(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return value


def _column_label(condition: str, k: int | None, alpha: float) -> str:
    label = f"delta_{condition}" if k is None else f"delta_{condition}_{k}"
    if alpha != 1.0:
        label += f"_a{alpha:g}"
    return label


_GATE_ORDER = ("D", "L", "C_R", "C_S", "G_R", "G_S", "C_D", "V", "TW", "T")


def write_csvs(summary: Any, records: Any, outdir: str | Path) -> dict[str, str]:
    """Write the per-pair delta table plus curve/gates CSVs to ``outdir``.

    ``per_pair_delta.csv`` has one row per pair with a ``delta_<condition>[_k]``
    column for every arm/k/alpha combination observed (learned values are
    selected-restart values; controls are replicate means) plus ``nrep_*``
    replicate counts, ``twin`` and ``clean_gap_G``.  Returns a mapping of
    logical name to written path (as strings).
    """
    validated = validate_records(records)
    pair_rows, _ = _build_pair_table(validated)
    tier1_pairs, _c, _counter, _reasons = _tier1_complete_case(pair_rows)
    tier1_ids = {str(r["pair_id"]) for r in tier1_pairs}
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    cond_order = {c: i for i, c in enumerate(CONDITIONS)}
    observed: set[tuple[str, int | None, float]] = set()
    for row in pair_rows:
        for key in list(row["deltas"]) + list(row.get("deltas_deb", {})) + list(row["n_replicates_seen"]):
            observed.add(key)
    arm_keys = sorted(
        observed,
        key=lambda t: (cond_order.get(t[0], 99), -1 if t[1] is None else t[1], t[2]),
    )
    delta_cols = [_column_label(c, k, a) for (c, k, a) in arm_keys if c != "clean"]
    debias_cols = [_column_label(c, k, a) + "_deb" for (c, k, a) in arm_keys if c != "clean"]
    nrep_cols = [
        f"nrep_{c}_{'full' if k is None else k}" + (f"_a{a:g}" if a != 1.0 else "")
        for (c, k, a) in arm_keys
        if c in ("learned", "random", "shuffled")
    ]
    base_cols = [
        "pair_id", "category", "label_type", "template", "subset", "template_cluster",
        "twin", "clean_gap_G", "in_tier1",
    ]
    per_pair_path = out / "per_pair_delta.csv"
    with per_pair_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(base_cols + delta_cols + debias_cols + nrep_cols)
        for row in pair_rows:
            out_row: list[Any] = [
                row["pair_id"],
                row["category"],
                row["label_type"],
                row["template"],
                row["subset"] if row["subset"] is not None else "",
                f"{row['cluster'][0]}|{row['cluster'][1]}",
                bool(row.get("twin")),
                _fmt(row.get("clean_gap_G")),
                str(row["pair_id"]) in tier1_ids,
            ]
            for (c, k, a) in arm_keys:
                if c == "clean":
                    continue
                out_row.append(_fmt(row["deltas"].get((c, k, a))))
            for (c, k, a) in arm_keys:
                if c == "clean":
                    continue
                out_row.append(_fmt(row.get("deltas_deb", {}).get((c, k, a))))
            for (c, k, a) in arm_keys:
                if c not in ("learned", "random", "shuffled"):
                    continue
                out_row.append(row["n_replicates"].get((c, k, a), 0))
            writer.writerow(out_row)

    curve_path = out / "curve.csv"
    curve_rows = summary.get("curve") if isinstance(summary, Mapping) else None
    with curve_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["k", "f_pool", "ci95_low", "ci95_high", "delta_pool", "delta_full_pool", "n_valid", "n_invalid"])
        if isinstance(curve_rows, list):
            for entry in curve_rows:
                if not isinstance(entry, Mapping):
                    continue
                ci = entry.get("ci95")
                writer.writerow(
                    [
                        entry.get("k"),
                        _fmt(entry.get("f_pool")),
                        _fmt(ci[0]) if ci else "",
                        _fmt(ci[1]) if ci else "",
                        _fmt(entry.get("delta_pool")),
                        _fmt(entry.get("delta_full_pool")),
                        entry.get("n_valid", ""),
                        entry.get("n_invalid", ""),
                    ]
                )

    gates_path = out / "gates.csv"
    gates_map = summary.get("gates") if isinstance(summary, Mapping) else None
    with gates_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gate", "value", "pass", "threshold", "ci95_low", "ci95_high", "n_valid", "n_invalid"])
        if isinstance(gates_map, Mapping):
            for name in _GATE_ORDER:
                entry = gates_map.get(name, {})
                if not isinstance(entry, Mapping):
                    entry = {}
                ci = entry.get("ci95")
                writer.writerow(
                    [
                        name,
                        _fmt(entry.get("value")),
                        entry.get("pass", ""),
                        _fmt(entry.get("threshold", entry.get("threshold_floor"))),
                        _fmt(ci[0]) if ci else "",
                        _fmt(ci[1]) if ci else "",
                        entry.get("n_valid", ""),
                        entry.get("n_invalid", ""),
                    ]
                )

    return {
        "per_pair_delta": str(per_pair_path),
        "curve": str(curve_path),
        "gates": str(gates_path),
    }
