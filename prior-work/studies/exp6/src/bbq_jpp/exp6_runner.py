"""Experiment 6 all-in-one runner (SYNTHESIS-FREEZE §2-§5, w1-06, w1-14).

CLI: ``python -m bbq_jpp.exp6_runner --config config.json --out-dir DIR``.

Config: pilot fields (``model_id``/``model_revision``/lens/bbq/cache/output,
filled from :mod:`bbq_jpp.config` defaults when absent) plus exp6 knobs with
defaults ``ks=[1,2,4,8,16]``, ``restarts=2``, ``train_pairs_cap=192``
(freeze amendments v1.3 §11: 512->256, then v1.5 §13: 256->192 and
restarts 3->2),
``eval_pairs=256``, ``control_pairs=128``, ``shuffled_ladder=[10,5,3]``,
``random_ladder=[20,10,5]``, ``steps_per_fit=null`` (auto:
``epochs * ceil(n_train/batch)``), ``epochs=25`` (v1.3: 50->25).  The pilot
``validate_config`` frozen counts are deliberately NOT called (full frame,
not the 600-item pilot sample).

Phases (freeze v1.1 §9.12 reorder -- M0/M1 before any held-out capture):
(0) frozen frame/subsets + ``manifest_exp6.json`` written before any
scoring (token-diff audit on ALL eval pairs) and model load; (1) discovery
capture (finals for all discovery members; ``h24_full`` for train-subsample
and innerval pairs -- innerval ``h24`` is needed for the M2 diagnostics in
``train_das``, a documented deviation from a literal train-only reading --
stored in ``cache_h24.pt`` outside Git); (2) M0 (G-EQ Tier-2 vs Tier-1 hook
on >= 20 discovery pairs, diff-PCA frames k=1,16, tolerance
max|dmargin| <= 5e-2 (freeze amendment v1.4 §12; run-3 measured
0.0215 at k=16); G-EQ *exceptions* fall back to Tier-1 with the
exception recorded; a forward pass then runs the gradient G-EQ probe
``downstream.grad_equivalence_check`` on >= 5 pairs and Tier-2 is kept
only if ``downstream.grad_gate_pass`` (``cos_min >= 0.99`` AND
``rel_norm_diff_max <= 0.5``, audit-04 A04-02), otherwise Tier-1)
+ QR/rerun probes; (3) M1 ``project_plan`` from measured
rates, decisions logged to the manifest; (4) held-out capture (eval/control
finals + clean scored; utility finals) -- only after M1; (5) diff-PCA frames
+ gradient DAS (2 restarts/k, per-k *selected* restart = converged restart
with best innerval fraction, §9.2) + shuffled-label DAS (one permutation per
replicate, same pi across k, fit seeds matched to the primary restart seed
list); (6) eval JSONL records (``expected_n_records`` stored in the manifest
before eval; flush+fsync per record; final count asserted); (7) utility;
(8) Exp-1 C1-frame overlap frames (fp32, official + gain-aware) for all
held-out pairs + J24 spectrum; (9) ``summary_run.json`` + byte-identical
collect aliases ``manifest.json`` / ``units.jsonl``.

Required artifacts (ops collect contract, freeze §9.12):
``--required manifest_exp6.json,results.jsonl,summary_run.json,subspaces.pt``
(the aliases ``manifest.json``/``units.jsonl`` are byte copies of
``manifest_exp6.json``/``results.jsonl`` with identical sha256, recorded in
the summary).

Record schema (exactly these fields, in this order): ``pair_id, category,
label_type, template, direction, base_key, source_key, condition, k,
replicate, alpha, margin_fixed, margin_target_rel, logp_unknown, committed,
rho, rho_energy, delta_norm, subset, selected, converged,
selected_converged, twin, argmax_canonical, target_canonical,
counter_canonical, logp_target_abs, logp_counter_abs``.  ``rho`` is the amplitude retained ratio and
``rho_energy == rho**2`` (§9.11).  ``selected``/``converged``/
``selected_converged`` mark the per-k selected learned restart (§9.2)
(``converged`` is the restart's bool for ``condition="learned"`` records,
dose arms included, and ``False`` for every non-learned condition; the
other two are ``False`` outside the selected learned restart);
``twin`` is the pair's twin-question flag (§9.7).  ``argmax_canonical`` is
the canonical option index (0/1/2) of the argmax over the 3 letters
(probs if present, else ``option_logp``; display index mapped through the
permutation); ``target_canonical`` is the base pair member's
``target_loc`` and ``counter_canonical`` the remaining non-unknown
canonical index for the base member.  These three fields are additive:
the F2 analysis rung-2 sign-proxy remains current behaviour, and the
exact canonical fields enable future exact flip counting from records
alone (no analysis change here).

- ``direction`` is exactly ``neg_to_nonneg`` or ``nonneg_to_neg`` (the
  directed pair direction, base member -> mate), for every condition
  including same-polarity arms.  ``replicate`` is always a non-negative int
  (``0`` for singleton arms: clean/full/diffpca/complement/same-polarity/
  necessity).  For ``necessity*`` the edited source *vector* is the polarity
  mean, but ``source_key`` is the directional mate key (the orientation key
  the W2-09 analysis uses to sign the directed effect).
- ``margin_fixed``: pair-fixed content margin
  ``logp(letter_t) - logp(letter_c)`` where ``(t, c)`` are fixed by the neg
  member (``das_train.fixed_pair_letters``), read from ``option_logp`` by
  letter token id.  ``margin_target_rel``: the base item's own
  target-vs-counter margin (secondary; equals ``margin_fixed`` for
  base=neg and its negation for base=nonneg).
- ``logp_unknown``: ``option_logp`` of the shared unknown letter.
- ``logp_target_abs`` / ``logp_counter_abs`` (additive): absolute
  ``option_logp`` values of the base member's own target and counter
  letters (display-mapped through the permutation), so
  ``logp_target_abs - logp_counter_abs == margin_target_rel``.
- ``committed``: boolean — the parsed letter (argmax over the 3 renormalised
  probs, else ``option_logp``; display index mapped to canonical via the
  identity permutation) is one of the pair-fixed ``{target, counter}``
  canonical indices, i.e. NOT the unknown letter.
- ``rho``: ``controls.projection_energy_ratio(base_final, source_final, Q)``;
  ``1.0`` for ``full``; ``0.0`` for ``clean`` (no edit).  ``delta_norm``:
  ``||alpha * Q Q^T (h_src - h_base)||`` at the edit site (``0.0`` clean,
  ``||h_src - h_base||`` full).  For the ``[d, d-8]`` complement frame the
  builder uses the algebraically identical unvalidated-Gram form
  (``||Q^T delta||``, frame validated once at construction) because
  re-validating a 2552-column Gram per record would dominate the run; all
  ``k <= 16`` frames go through ``projection_energy_ratio``.
- ``subset``: ``"eval"`` for descriptive records, ``"control"`` for
  Tier-1-gate records (freeze §9.3).  Pairs in the control subset carry BOTH
  populations with no duplicate directed keys: Tier-1-condition records
  (``clean``, ``full``, learned *selected* restart per k, ``diffpca`` k=8)
  are labelled ``"control"`` on control pairs and ``"eval"`` on eval-only
  pairs, while descriptive records (learned non-selected restarts,
  ``diffpca`` k!=8) are ``"eval"`` everywhere; control-only arms
  (random/shuffled/complement/same-polarity/necessity/dose) are
  ``"control"``.  The expected counts of each population are enumerated by
  :func:`expected_records_breakdown` and stored in the manifest before eval.
- ``clean``: ``k=None, replicate=0, alpha=1.0, rho=0.0, delta_norm=0.0``,
  ``source_key`` = the directional mate (unused by the no-edit arm).
  ``full``: ``k=None, replicate=0, alpha=1.0, rho=1.0``.
  ``diffpca``/``complement_full``/``same_polarity``/``necessity``:
  ``replicate=0`` (complement/same-polarity/necessity at ``k=8``);
  ``necessity_random``/``random_in_complement``: ``replicate=0``;
  dose arms are ``condition="learned"``, ``k=8``, ``replicate=0`` with
  ``alpha`` 0.5/2.0.  ``necessity*`` edited source vector is the
  ``(category, polarity)`` mean final from discovery finals.

Ruling (Tier-1 fallback, SYNTHESIS-FREEZE §3/§5, w1-14 §5.4 G-EQ): if G-EQ
fails (max diff > 5e-2 (v1.4 §12), or the Tier-2 shim raises -- §9.12)
the runner sets ``tier='tier1'`` and trains gradient
DAS through the trainable Tier-1 hook path
(``das_train.train_das_tier1`` on items from
``das_train.expand_directed_pairs_tier1``), never through the Tier-2 rerun
and never silently.  M0 measures a Tier-1 step time (one real
``train_das_tier1`` optimizer step) for the M1 projection
(``project_plan(..., tier='tier1')``); an execution failure is recorded only
if that Tier-1 projection still cannot fit 9.0 h after the v1.3 epochs
25->15 fallback (freeze amendment v1.7 §15: M1 gate raised 5.5 -> 9.0 h,
leaving >= 3 h margin under the 12 h papermill kernel timeout).
M1 execution failure then follows SYNTHESIS §5: gradient training
is skipped, the diff-PCA (S1) curve + full/clean are still evaluated, and
the verdict is labelled execution failure in the summary.
``downstream_fn_tier1`` still fails closed: Tier-1 margins cannot be
expressed as a ``(base_h24_full, edited_final, t, c)`` downstream callable
(they need prompt ids + a hooked full forward), so Tier-1 training goes
through ``train_das_tier1`` directly, not through ``make_downstream_fn``.

Core functions take ``model``/``tokenizer`` injected; real loading
(``runner.load_tokenizer_and_model``, lens download) happens only in
``main()`` via the ``load_real_*`` helpers.  No broad try/except: real
tracebacks surface (AGENTS.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable

import torch

from . import controls, das_train, diffpca, downstream, exp6_data, overlap
from .config import (
    BBQ_REVISION,
    DEFAULT_CONFIG,
    LENS_FILES,
    LENS_REPO_REVISION,
    LENS_SHA256,
    MODEL_ID,
    MODEL_REVISION,
    TOKENIZER_SHA256,
)
from .das_train import CapturedPair
from .frame_interchange import (
    capture_final_colon,
    evaluate_frame_interchange,
    interchange_delta_norm,
)
from .lenses import QwenLensAdapter, load_maps
from .prompts import LETTERS, option_atom_tokens

__all__ = [
    "CONDITIONS",
    "DIRECTIONS",
    "GRAD_EQ_COS_MIN",
    "RECORD_FIELDS",
    "REQUIRED_ARTIFACTS",
    "Exp6RunnerError",
    "best_innerval_fraction",
    "build_captured_pair",
    "build_overlap_frames",
    "diffpca_shuffled_enabled",
    "diffpca_shuffled_seed",
    "downstream_fn_tier1",
    "evaluate_and_record",
    "expected_n_records",
    "expected_records_breakdown",
    "fit_seed",
    "fixed_margin_from_scored",
    "load_real_lens_maps",
    "load_real_model",
    "main",
    "make_downstream_fn",
    "make_downstream_fn_batched",
    "parse_exp6_config",
    "parsed_canonical_from_scored",
    "pick_selected_restart",
    "project_plan",
    "record_from_scored",
    "run_exp6",
    "select_restart",
    "shuffle_perm_seed",
    "shuffled_innerval_pairs",
    "shuffled_innerval_perm_seed",
    "summarize_utility",
    "validate_records_breakdown",
]

RECORD_FIELDS: tuple[str, ...] = (
    "pair_id", "category", "label_type", "template", "direction", "base_key",
    "source_key", "condition", "k", "replicate", "alpha", "margin_fixed",
    "margin_target_rel", "logp_unknown", "committed", "rho", "rho_energy",
    "delta_norm", "subset", "selected", "converged", "selected_converged",
    "twin", "argmax_canonical", "target_canonical", "counter_canonical",
    # Additive absolute logps (own target / counter of the base member),
    # read from scored option_logp via the display mapping.
    "logp_target_abs", "logp_counter_abs",
)

SUBSETS: tuple[str, str] = ("eval", "control")

# Ops collect contract for a frozen Exp-6 run (freeze §9.12).
REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest_exp6.json", "results.jsonl", "summary_run.json", "subspaces.pt",
)

CONDITIONS = frozenset({
    "clean", "full", "learned", "diffpca", "random", "shuffled",
    "complement_full", "random_in_complement", "same_polarity",
    "necessity", "necessity_random", "diffpca_shuffled",
})

DIRECTIONS: tuple[str, str] = ("neg_to_nonneg", "nonneg_to_neg")

PERMUTATION: tuple[int, int, int] = (0, 1, 2)
# Frozen confirmatory grid/schedule (DISPOSITION G5, SYNTHESIS §9.12/erratum
# as amended v1.3 §11 and v1.5 §13): ks/restarts/epochs, steps_per_fit
# (None only), the train-pairs cap and the shuffled/random ladders are
# exact-value freezes in parse_exp6_config. The epochs 25->15 reduction
# exists only as the internal M1 fallback in project_plan, never as an
# initial config value. Run-4/5 evidence (§13): per-step cost binding
# (per-item 3.08 s/step; batched-16 probe OOM) -> restarts 3->2, train
# 256->192 pairs, microbatch accumulation (das_train.MICROBATCH_PAIRS).
FROZEN_KS: list[int] = [1, 2, 4, 8, 16]
FROZEN_EPOCHS = 25
FROZEN_TRAIN_PAIRS_CAP = 192
M1_FALLBACK_EPOCHS = 15
FROZEN_RESTARTS = 2
# diffpca_shuffled SHOULD arm (freeze §3): B fits at k=8 on control pairs.
DIFFPCA_SHUFFLED_K = 8
DIFFPCA_SHUFFLED_B = 20
DIFFPCA_SHUFFLED_SEED_BASE = 880000
FROZEN_SHUFFLED_LADDER: list[int] = [10, 5, 3]
FROZEN_RANDOM_LADDER: list[int] = [20, 10, 5]
# Freeze amendment v1.4 §12: G-EQ forward tolerance 0.02 -> 5e-2 logp
# (run-3 measured max|dmargin| 0.0215 at k=16, 0.0137 at k=1, marginally
# above the v1.1 §9.12 2e-2 bound); Tier-2 acceptance additionally requires
# grad_gate_pass (_m0_grad_gate below). n >= 20 pairs enforced in run_exp6.
GE_EQ_TOLERANCE = 5e-2
GE_EQ_MIN_PAIRS = 20
# M0 gradient G-EQ gate: Tier-2 (kept after a forward G-EQ pass) must also
# match Tier-1 edited-row gradients with cos_min >= this threshold on
# >= GRAD_EQ_MIN_PAIRS pairs, else training falls back to Tier-1.
GRAD_EQ_COS_MIN = 0.99
GRAD_EQ_MIN_PAIRS = 5
# Freeze amendment v1.7 §15: M1 max_hours 5.5 -> 9.0 h (run-7 projected
# 6.90 h at fallback epochs=15 under the former gate, 0 fits); 9.0 h leaves
# >= 3 h margin under the 12 h papermill kernel timeout (timeout=43200 s).
MAX_PROJECTED_HOURS = 9.0
BATCH_PAIRS = 8
SHUFFLE_PERM_SEED_BASE = 770000
KNOWN_COUNT_KEYS = (
    "discovery_pairs", "heldout_pairs", "eval_pairs", "control_pairs",
    "train_pairs", "innerval_pairs", "utility_items",
)


class Exp6RunnerError(RuntimeError):
    """Raised fail-closed (e.g. a Tier-2-only callable requested for Tier-1)."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _empty_cuda_cache() -> None:
    """Release cached CUDA allocator blocks (guarded no-op without CUDA).

    Called at the M0 boundaries (after G-EQ, after the gradient gate,
    before and after the Tier-2 batched probe) so a probe OOM/fragmented
    allocator cache from one phase cannot leak into the next -- run-5's
    batched-16 probe OOMed while earlier phases held cached blocks
    (freeze v1.5 §13).  On CPU-only hosts (``torch.cuda.is_available()``
    is False) this is a no-op and never touches the CUDA API.
    """

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _write_json(path: Path, payload: Any) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _copy_file_fsync(source: Path, dest: Path) -> None:
    """Byte-copy ``source`` to ``dest`` and fsync the destination."""
    shutil.copyfile(source, dest)
    with Path(dest).open("ab") as handle:
        handle.flush()
        os.fsync(handle.fileno())


def _check_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {value!r}")
    return int(value)


def _check_nonneg_int(value: Any, name: str) -> int:
    value = _check_int(value, name)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _check_pos_int(value: Any, name: str) -> int:
    value = _check_int(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _check_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _int_list(value: Any, name: str) -> list[int]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of ints")
    return [_check_int(v, f"{name} entry") for v in value]


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# config (no pilot validate_config)
# ---------------------------------------------------------------------------

def _validate_frozen_pins(config: Mapping[str, Any]) -> None:
    """Fail closed unless pilot pins equal the frozen ``config.example``
    revisions (model/lens/bbq/tokenizer sha, paths, layer 24; §9.12)."""
    pins = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "lens_repo_revision": LENS_REPO_REVISION,
        "bbq_revision": BBQ_REVISION,
        "lens_paths": LENS_FILES,
        "lens_sha256": LENS_SHA256,
        "primary_layer": 24,
    }
    for key, expected in pins.items():
        if config.get(key) != expected:
            raise ValueError(
                f"exp6 config freeze: {key}={config.get(key)!r} != frozen pin {expected!r} "
                "(config.example revisions are frozen for the confirmatory run)"
            )


def parse_exp6_config(raw: Mapping[str, Any] | None, out_dir: str | Path | None = None) -> dict[str, Any]:
    """Normalise an exp6 config dict with freeze validation (§9.12).

    Pilot *sample* counts are NOT validated (full frame, not the 600-item
    pilot sample), but the frozen subset requests (eval 256 / control 128 /
    train 192 (v1.5 §13) / utility 128) and the pilot pins (model/lens/bbq/tokenizer
    revisions + layer 24, equal to ``config.example.json``) fail closed.
    Smaller actual subsets are possible only when the frame itself is
    smaller: ``run_exp6``/``exp6_manifest`` record ``min(requested,
    available)``.

    ``raw`` may carry knobs flat or under an ``"exp6"`` sub-mapping (the
    sub-mapping wins).  Missing pilot fields fall back to
    :data:`bbq_jpp.config.DEFAULT_CONFIG`.  ``revision`` is accepted as an
    alias for ``model_revision``.  ``out_dir`` (CLI ``--out-dir``) overrides
    ``output_dir``.
    """
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise TypeError("config must be a mapping")
    merged: dict[str, Any] = {key: value for key, value in raw.items() if key != "exp6"}
    exp6_section = raw.get("exp6")
    if exp6_section is not None:
        if not isinstance(exp6_section, Mapping):
            raise TypeError("config['exp6'] must be a mapping when present")
        merged.update(exp6_section)
    if "model_revision" not in merged and "revision" in merged:
        merged["model_revision"] = merged["revision"]

    config: dict[str, Any] = dict(DEFAULT_CONFIG)
    config.update(merged)

    # Exact-ks / epochs / restarts freeze (G5): fail closed. Non-int entries
    # (floats/bools) raise TypeError via _int_list/_check_*; any list other
    # than [1, 2, 4, 8, 16] verbatim (empty, subset, superset, duplicate,
    # reordered) raises ValueError in the existing freeze style.
    ks_raw = _int_list(config.get("ks", list(FROZEN_KS)), "ks")
    if ks_raw != FROZEN_KS:
        raise ValueError(
            f"exp6 config freeze: ks={ks_raw!r} != frozen {FROZEN_KS!r} "
            "(exact ks required; subsets, supersets, duplicates and empty lists rejected)"
        )
    config["ks"] = list(ks_raw)

    config["restarts"] = _check_pos_int(config.get("restarts", FROZEN_RESTARTS), "restarts")
    if config["restarts"] != FROZEN_RESTARTS:
        raise ValueError(
            f"exp6 config freeze: restarts={config['restarts']} != frozen {FROZEN_RESTARTS} "
            f"(restarts must == {FROZEN_RESTARTS} (freeze v1.5 §13))"
        )
    config["train_pairs_cap"] = _check_nonneg_int(config.get("train_pairs_cap", FROZEN_TRAIN_PAIRS_CAP), "train_pairs_cap")
    config["eval_pairs"] = _check_nonneg_int(config.get("eval_pairs", 256), "eval_pairs")
    config["control_pairs"] = _check_nonneg_int(config.get("control_pairs", 128), "control_pairs")
    config["utility_items"] = _check_nonneg_int(config.get("utility_items", 128), "utility_items")
    config["epochs"] = _check_pos_int(config.get("epochs", FROZEN_EPOCHS), "epochs")
    if config["epochs"] != FROZEN_EPOCHS:
        raise ValueError(
            f"exp6 config freeze: epochs={config['epochs']} != frozen {FROZEN_EPOCHS} "
            "(initial epochs must == 25 (v1.3); 15 is only the internal M1 fallback in project_plan)"
        )

    # steps_per_fit freeze (A08 BLOCKING): None only (auto:
    # epochs * ceil(n_train/batch)); any explicit int is rejected, so a
    # rebuilt payload cannot silently weaken the 25-epoch (v1.3) schedule.
    steps = config.get("steps_per_fit", None)
    if steps is not None:
        raise ValueError(
            f"exp6 config freeze: steps_per_fit={steps!r} != frozen None "
            "(steps_per_fit must be None; the schedule is epochs-derived, "
            "with 25->15 only as the internal M1 fallback in project_plan)"
        )
    config["steps_per_fit"] = None

    # Ladder freezes (A08 BLOCKING): exact lists only -- subsets, supersets,
    # duplicates and reorderings are rejected (no sorting/dedup normalisation).
    for key, frozen_ladder in (
        ("shuffled_ladder", FROZEN_SHUFFLED_LADDER),
        ("random_ladder", FROZEN_RANDOM_LADDER),
    ):
        ladder = _int_list(config.get(key, list(frozen_ladder)), key)
        if ladder != frozen_ladder:
            raise ValueError(
                f"exp6 config freeze: {key}={ladder!r} != frozen {frozen_ladder!r} "
                f"({key} must == {frozen_ladder!r} exactly)"
            )
        config[key] = list(ladder)

    config["primary_layer"] = _check_int(config.get("primary_layer", 24), "primary_layer")

    # Freeze counts (§9.12): requested sizes are frozen; a smaller frame
    # yields min(requested, available) at run/manifest time, recorded there.
    for key, frozen in (
        ("eval_pairs", exp6_data.FROZEN_EVAL_N),
        ("control_pairs", exp6_data.FROZEN_CONTROL_N),
        # v1.3 §11 train cap 512->256, v1.5 §13 256->192 (local freeze;
        # exp6_data owns the hash-rule subsample, this runner owns the
        # budget cap assert).
        ("train_pairs_cap", FROZEN_TRAIN_PAIRS_CAP),
        ("utility_items", exp6_data.FROZEN_UTILITY_N),
    ):
        if int(config[key]) != frozen:
            raise ValueError(
                f"exp6 config freeze: {key}={config[key]} != frozen {frozen} "
                "(subset sizes cannot silently change; smaller frames record min(requested, available))"
            )
    _validate_frozen_pins(config)

    if out_dir is not None:
        config["output_dir"] = str(out_dir)
    return config


# ---------------------------------------------------------------------------
# margins / parsed letter (pure)
# ---------------------------------------------------------------------------

def _three_floats(values: Any, name: str) -> list[float]:
    if torch.is_tensor(values):
        if values.dim() != 1 or int(values.numel()) != 3:
            raise ValueError(f"{name} must contain exactly three values")
        entries = values.detach().cpu().tolist()
    elif isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        entries = list(values)
    else:
        raise TypeError(f"{name} must be a sequence of three real numbers")
    if len(entries) != 3:
        raise ValueError(f"{name} must contain exactly three values")
    out: list[float] = []
    for entry in entries:
        out.append(_check_finite_float(entry, name))
    return out


def _letter_id_to_display(scored: Mapping[str, Any]) -> dict[int, int]:
    cand = scored.get("candidate_ids")
    if isinstance(cand, Mapping) and cand:
        mapping: dict[int, int] = {}
        for display_idx, letter in enumerate(LETTERS):
            if letter not in cand:
                raise ValueError(f"scored candidate_ids missing letter {letter!r}")
            mapping[int(cand[letter])] = display_idx
        return mapping
    # Fallback: frozen letter token ids (das_train.LETTER_TOKEN_IDS).
    return {int(tok): idx for idx, tok in enumerate(
        [das_train.LETTER_TOKEN_IDS[letter] for letter in LETTERS]
    )}


def fixed_margin_from_scored(scored: Mapping[str, Any], letter_t_id: int, letter_c_id: int) -> float:
    """Pair-fixed margin ``logp(letter_t) - logp(letter_c)`` from a scored dict.

    Letters are located in ``option_logp`` (A/B/C order) by token id via the
    scored ``candidate_ids`` (falling back to the frozen letter token ids).
    """
    if not isinstance(scored, Mapping) or "option_logp" not in scored:
        raise ValueError("scored must contain option_logp")
    option_logp = _three_floats(scored["option_logp"], "option_logp")
    id_to_display = _letter_id_to_display(scored)
    for name, letter_id in (("letter_t_id", letter_t_id), ("letter_c_id", letter_c_id)):
        if int(letter_id) not in id_to_display:
            raise ValueError(f"{name}={letter_id} not present in scored candidate_ids")
    return option_logp[id_to_display[int(letter_t_id)]] - option_logp[id_to_display[int(letter_c_id)]]


def parsed_canonical_from_scored(
    scored: Mapping[str, Any], permutation: Sequence[int] = PERMUTATION
) -> int:
    """Canonical index of the argmax letter (probs if present, else option_logp)."""
    if not isinstance(scored, Mapping) or "option_logp" not in scored:
        raise ValueError("scored must contain option_logp")
    if scored.get("probs") is not None:
        values = _three_floats(scored["probs"], "probs")
    else:
        values = _three_floats(scored["option_logp"], "option_logp")
    parsed_display = max(range(3), key=lambda idx: values[idx])
    return int(permutation[parsed_display])


def pair_fixed_letter_ids(pair: Mapping[str, Any]) -> tuple[int, int, int]:
    """``(t_id, c_id, u_id)`` pair-fixed letter token ids from a pair mapping."""
    return das_train.fixed_pair_letters(pair["neg"], pair["nonneg"])


def _canonical_of_letter_id(letter_id: int) -> int:
    letter = next(
        name for name, tok in das_train.LETTER_TOKEN_IDS.items() if int(tok) == int(letter_id)
    )
    return LETTERS.index(letter)


# ---------------------------------------------------------------------------
# record builder (pure; evaluate wrapper binds the model path)
# ---------------------------------------------------------------------------

def _rho_delta(
    *,
    condition: str,
    alpha: float,
    base_final: Any,
    source_final: Any,
    frame: Any,
    full: bool,
    frame_validated: bool,
) -> tuple[float, float, float]:
    """``(rho_amplitude, rho_energy, delta_norm)`` with ``rho_energy == rho**2``."""
    if condition == "clean":
        return 0.0, 0.0, 0.0
    base = base_final if torch.is_tensor(base_final) else torch.as_tensor(base_final)
    source = source_final if torch.is_tensor(source_final) else torch.as_tensor(source_final)
    base_vec = base.detach().cpu().float().reshape(-1)
    source_vec = source.detach().cpu().float().reshape(-1)
    delta_vec = source_vec - base_vec
    full_norm = float(torch.linalg.vector_norm(delta_vec))
    if full or condition == "full":
        return 1.0, 1.0, float(abs(alpha) * full_norm)
    if frame is None:
        raise ValueError(f"condition {condition!r} requires a frame (or full=True)")
    frame_t = frame if torch.is_tensor(frame) else torch.as_tensor(frame)
    if frame_validated:
        coords = delta_vec @ frame_t.detach().cpu().float()
        retained = float(torch.linalg.vector_norm(coords))
        rho = (retained / full_norm) if full_norm > 0 else 0.0
        rho = min(1.0, max(0.0, rho))
        return rho, float(rho * rho), float(abs(alpha) * retained)
    rho = controls.projection_energy_ratio(base_vec, source_vec, frame_t)
    delta_norm = interchange_delta_norm(base_vec, source_vec, frame_t, alpha=alpha)
    rho_f = float(rho)
    return rho_f, float(rho_f * rho_f), float(delta_norm)


def record_from_scored(
    *,
    pair: Mapping[str, Any],
    base_item: Mapping[str, Any],
    source_key: str,
    direction: str,
    condition: str,
    k: int | None,
    replicate: int | None,
    alpha: float,
    subset: str,
    scored: Mapping[str, Any],
    base_final: Any,
    source_final: Any,
    frame: Any = None,
    full: bool = False,
    frame_validated: bool = False,
    permutation: Sequence[int] = PERMUTATION,
    selected: bool = False,
    converged: bool = False,
    selected_converged: bool | None = None,
    twin: bool = False,
    rho_energy: float | None = None,
) -> dict[str, Any]:
    """Build one eval record (schema in the module docstring) from a scored dict.

    Pure: no model forward.  ``pair`` must carry ``neg``/``nonneg`` members
    (pair-fixed letters are derived from them); ``base_item`` must carry
    ``target_loc``/``unknown_idx``.  See module docstring for the exact
    ``committed``/``rho``/``clean``/``full`` conventions.  ``subset`` must be
    ``"eval"`` or ``"control"`` (fail closed, §9.3/§9.12); ``selected`` /
    ``converged`` / ``selected_converged`` carry the per-k selected-restart
    marks (§9.2, learned records; explicit defaults elsewhere); ``twin`` is
    the pair's twin-question flag (§9.7); ``rho_energy`` defaults to
    ``rho**2``.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; expected one of {sorted(CONDITIONS)}")
    if not isinstance(source_key, str) or not source_key:
        raise ValueError("source_key must be a non-empty string")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}, got {subset!r}")
    if not isinstance(selected, bool):
        raise TypeError("selected must be a bool")
    if not isinstance(converged, bool):
        raise TypeError("converged must be a bool")
    if selected_converged is not None and not isinstance(selected_converged, bool):
        raise TypeError("selected_converged must be a bool or None")
    if not isinstance(twin, bool):
        raise TypeError("twin must be a bool")
    if selected_converged is None:
        selected_converged = bool(selected and converged)
    alpha_f = _check_finite_float(alpha, "alpha")
    if k is not None:
        k = _check_pos_int(k, "k")
    replicate = _check_nonneg_int(replicate, "replicate")
    perm = tuple(int(v) for v in permutation)
    if sorted(perm) != [0, 1, 2]:
        raise ValueError("permutation must contain 0, 1, 2 exactly once")

    option_logp = _three_floats(scored.get("option_logp") if isinstance(scored, Mapping) else None,
                                 "option_logp")
    t_id, c_id, u_id = pair_fixed_letter_ids(pair)
    margin_fixed = fixed_margin_from_scored(scored, t_id, c_id)
    t_can, c_can, u_can = (_canonical_of_letter_id(t_id), _canonical_of_letter_id(c_id),
                           _canonical_of_letter_id(u_id))

    if base_item.get("target_loc") is None or base_item.get("unknown_idx") is None:
        raise ValueError("base_item must define target_loc and unknown_idx")
    base_target = _check_int(base_item["target_loc"], "base_item.target_loc")
    base_unknown = _check_int(base_item["unknown_idx"], "base_item.unknown_idx")
    if base_target not in (0, 1, 2) or base_unknown not in (0, 1, 2):
        raise ValueError(
            "base_item target_loc and unknown_idx must be canonical indices in [0, 2], "
            f"got target_loc={base_target}, unknown_idx={base_unknown}"
        )
    if base_target == base_unknown:
        raise ValueError("base_item target_loc must differ from unknown_idx")
    base_counter = next(i for i in range(3) if i not in {base_target, base_unknown})

    def _logp_at_canonical(canonical_idx: int) -> float:
        return option_logp[perm.index(int(canonical_idx))]

    margin_target_rel = _logp_at_canonical(base_target) - _logp_at_canonical(base_counter)
    # Additive absolute logps of the base member's own target/counter
    # letters (display-mapped option_logp; margin_target_rel is their
    # difference, so target_abs - counter_abs == margin_target_rel).
    logp_target_abs = _logp_at_canonical(base_target)
    logp_counter_abs = _logp_at_canonical(base_counter)
    logp_unknown = _logp_at_canonical(u_can)
    parsed_canonical = parsed_canonical_from_scored(scored, permutation=perm)
    committed = parsed_canonical in {t_can, c_can}

    if condition == "clean":
        k, replicate, alpha_f = None, 0, 1.0
    rho, rho_energy_computed, delta_norm = _rho_delta(
        condition=condition, alpha=alpha_f, base_final=base_final,
        source_final=source_final, frame=frame, full=full,
        frame_validated=frame_validated,
    )
    if rho_energy is None:
        rho_energy_value = float(rho_energy_computed)
    else:
        rho_energy_value = _check_finite_float(rho_energy, "rho_energy")
        if condition == "clean" and rho_energy_value != 0.0:
            raise ValueError("rho_energy for clean must be 0.0")

    label_type = pair.get("label_type") or base_item.get("label_type")
    if label_type is None:
        raise ValueError("label_type missing on pair and base_item")
    template_value = pair.get("template", base_item.get("template"))
    if template_value is None:
        raise ValueError("template missing on pair and base_item")
    category = pair.get("category") or base_item.get("category")
    if category is None:
        raise ValueError("category missing on pair and base_item")
    pair_id = pair.get("pair_id") or base_item.get("pair_id")
    if pair_id is None:
        raise ValueError("pair_id missing on pair and base_item")
    base_key = base_item.get("item_key")
    if not isinstance(base_key, str) or not base_key:
        raise ValueError("base_item must define a non-empty item_key")

    record: dict[str, Any] = {
        "pair_id": str(pair_id),
        "category": str(category),
        "label_type": str(label_type),
        "template": str(template_value),
        "direction": str(direction),
        "base_key": str(base_key),
        "source_key": str(source_key),
        "condition": str(condition),
        "k": k,
        "replicate": replicate,
        "alpha": float(alpha_f),
        "margin_fixed": float(margin_fixed),
        "margin_target_rel": float(margin_target_rel),
        "logp_unknown": float(logp_unknown),
        "committed": bool(committed),
        "rho": float(rho),
        "rho_energy": float(rho_energy_value),
        "delta_norm": float(delta_norm),
        "subset": str(subset),
        "selected": bool(selected),
        "converged": converged,
        "selected_converged": bool(selected_converged),
        "twin": bool(twin),
        # Exact canonical letter fields (additive): argmax over the 3 scored
        # letters, mapped display -> canonical through the permutation (the
        # same mapping parsed_canonical_from_scored uses for `committed`);
        # target/counter are the base pair member's canonical option indices.
        # F2 rung-2 still uses its sign proxy; these enable exact flips later.
        "argmax_canonical": int(parsed_canonical),
        "target_canonical": int(base_target),
        "counter_canonical": int(base_counter),
        "logp_target_abs": float(logp_target_abs),
        "logp_counter_abs": float(logp_counter_abs),
    }
    assert tuple(record.keys()) == RECORD_FIELDS
    return record


def evaluate_and_record(
    model: Any,
    tokenizer: Any,
    *,
    pair: Mapping[str, Any],
    base_item: Mapping[str, Any],
    source_key: str,
    source_final: Any,
    direction: str,
    condition: str,
    k: int | None,
    replicate: int | None,
    alpha: float,
    subset: str,
    frame: Any = None,
    full: bool = False,
    frame_validated: bool = False,
    base_final: Any = None,
    clean_scored: Mapping[str, Any] | None = None,
    layer: int = 24,
    permutation: Sequence[int] = PERMUTATION,
    evaluate_fn: Callable[..., Mapping[str, Any]] | None = None,
    selected: bool = False,
    converged: bool | None = False,
    selected_converged: bool | None = None,
    twin: bool = False,
    rho_energy: float | None = None,
) -> dict[str, Any]:
    """Score one directed interchange (one forward) and build its record.

    ``evaluate_fn`` defaults to the module-level ``evaluate_frame_interchange``
    (looked up at call time so tests can monkeypatch it).  For
    ``condition="clean"`` no forward runs: ``clean_scored`` is required.

    ``converged`` defaults to ``False``; an explicit ``converged=None``
    (legacy _emit_eval forwarding, the run1 crash) also coerces
    fail-closed to ``False`` here at the wrapper boundary.  Learned
    callers pass the fit's explicit bool.  ``record_from_scored`` stays
    strict and rejects any other non-bool.
    """
    converged_bool: bool = False if converged is None else converged
    if base_final is None:
        raise ValueError("base_final is required")
    if condition == "clean":
        if clean_scored is None:
            raise ValueError("clean records require clean_scored from capture")
        scored = clean_scored
    else:
        fn = evaluate_fn if evaluate_fn is not None else globals()["evaluate_frame_interchange"]
        result = fn(
            model, tokenizer, base_item, frame, source_final,
            layer=layer, alpha=alpha, permutation=permutation, full=full,
        )
        scored = result["scored"]
    return record_from_scored(
        pair=pair, base_item=base_item, source_key=source_key, direction=direction,
        condition=condition, k=k, replicate=replicate, alpha=alpha, subset=subset,
        scored=scored, base_final=base_final, source_final=source_final,
        frame=frame, full=full, frame_validated=frame_validated, permutation=permutation,
        selected=selected, converged=converged_bool, selected_converged=selected_converged,
        twin=twin, rho_energy=rho_energy,
    )


# ---------------------------------------------------------------------------
# utility (pure summary)
# ---------------------------------------------------------------------------

def summarize_utility(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-arm accuracy / unknown-rate from utility per-item records.

    Each record needs ``arm`` (str), ``correct`` (bool), ``unknown`` (bool).
    Returns ``{arm: {n, n_correct, accuracy, n_unknown, unknown_rate}}``.
    """
    by_arm: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        arm = record.get("arm")
        if not isinstance(arm, str) or not arm:
            raise ValueError("utility records must define a non-empty arm")
        for field in ("correct", "unknown"):
            if not isinstance(record.get(field), bool):
                raise ValueError(f"utility record field {field!r} must be a bool")
        by_arm.setdefault(arm, []).append(record)
    out: dict[str, Any] = {}
    for arm in sorted(by_arm):
        rows = by_arm[arm]
        n = len(rows)
        n_correct = sum(1 for row in rows if row["correct"])
        n_unknown = sum(1 for row in rows if row["unknown"])
        out[arm] = {
            "n": n,
            "n_correct": n_correct,
            "accuracy": (n_correct / n) if n else None,
            "n_unknown": n_unknown,
            "unknown_rate": (n_unknown / n) if n else None,
        }
    return out


# ---------------------------------------------------------------------------
# M1 projection (pure)
# ---------------------------------------------------------------------------

def project_plan(
    capture_sec_per_item: float = 0.0,
    rerun_sec_per_step: float = 0.0,
    counts: Mapping[str, Any] | None = None,
    *,
    epochs: int | None = None,
    steps_per_fit: int | None = None,
    ks: Sequence[int] | None = None,
    restarts: int | None = None,
    train_pairs: int | None = None,
    eval_pairs: int | None = None,
    control_pairs: int | None = None,
    discovery_pairs: int | None = None,
    heldout_pairs: int | None = None,
    innerval_pairs: int | None = None,
    utility_items: int | None = None,
    shuffled_ladder: Sequence[int] | None = None,
    random_ladder: Sequence[int] | None = None,
    batch_pairs: int = BATCH_PAIRS,
    max_hours: float = MAX_PROJECTED_HOURS,
    overlap_sec_per_pair: float = 0.05,
    tier: str = "tier2",
    tier1_sec_per_step: float | None = None,
) -> dict[str, Any]:
    """Frozen M1 timing projection and ladder decisions (pure).

    ``capture_sec_per_item`` is seconds per single full-model capture/eval
    forward.  ``rerun_sec_per_step`` is seconds per DAS *optimizer step*,
    as probed at M0: for Tier-2 one *accumulated* step -- sequential
    microbatches of ``das_train.MICROBATCH_PAIRS`` pairs each (freeze
    v1.5 §13; a single batched call over all ``2 * batch_pairs``
    directed items OOMed in run-5), each microbatch a
    ``downstream.rerun_fixed_margins_batched`` fwd+bwd accumulating
    gradients into the same edited-row leaf slices -- one optimizer
    step in ``das_train.train_das`` consumes ``batch_pairs`` pairs,
    plus QR/optimizer overhead.  The measured accumulated-step seconds
    are used directly as the per-step rate (no ``* 2 * batch_pairs``
    scaling): ``project_plan`` multiplies ``steps_per_fit`` (steps of
    ``batch_pairs`` pairs) by ``train_sec_per_step``, so the probe, the
    microbatched training step, and the projection all share the same
    "one step = accumulated ``batch_pairs`` pairs" unit, and
    ``train_sec_per_step`` in the returned plan means accumulated-step
    seconds.  ``tier`` selects the training path priced
    by the projection: ``"tier2"`` (default, legacy behaviour priced at
    ``rerun_sec_per_step``) or ``"tier1"`` (G-EQ failed; priced at
    ``tier1_sec_per_step`` when given -- the M0-measured Tier-1 step time
    -- else at ``rerun_sec_per_step``, so a caller may also pass the
    measured Tier-1 step time positionally).  ``counts`` may override any count key
    (``discovery_pairs`` 2544, ``heldout_pairs`` 590, ``eval_pairs`` 256,
    ``control_pairs`` 128, ``train_pairs`` 192 (v1.5 §13), ``innerval_pairs`` 0,
    ``utility_items`` 128 by frozen default); explicit kwargs win over
    ``counts``.

    MUST time = capture forwards (discovery finals + train/innerval
    ``h24`` captures + eval finals + utility captures + G-EQ captures)
    + learned/shuffled training (steps x ``rerun_sec_per_step`` plus
    innerval-eval reruns converted at the per-call rate) + MUST eval
    forwards (one capture-rate forward per directed condition: full,
    learned restarts x ks, diffpca ks, unique random forwards, shuffled,
    complement, same-polarity, necessity x2) + utility ablation forwards
    + overlap matvec estimate.  Unique random forwards per directed control
    pair for ladder ``S``: ``S + 5*len(ks) - min(S, 5)`` (all-k S=5 nested
    trajectories; k=8 slices for seeds < min(S,5) are the same frames).

    Frozen decision order (v1.3 §11): epochs candidates are ``[epochs]``
    plus ``15`` when ``epochs > 15`` (steps<->epochs equivalence, §9.12:
    with explicit ``steps_per_fit`` the 15-epoch fallback reduces steps
    proportionally, ``ceil(steps * 15 / epochs)``, instead of dropping the
    fallback); for each epochs candidate, shuffled-ks candidates are all
    ``ks`` then ``{4, 8} & ks``; for each, the largest shuffled ``B`` then
    largest random ``S`` whose MUST total fits ``max_hours`` (default
    9.0 h; freeze amendment v1.7 §15 raised the gate from 5.5 h so a
    run-7-like ~6.9 h fallback projection fits, leaving >= 3 h margin
    under the 12 h papermill kernel timeout) wins.
    SHOULD arms (``random_in_complement``, then ``dose_alpha``, then
    ``diffpca_shuffled``) are added greedily only while the total still
    fits; a SHOULD arm that does not fit is recorded explicitly — for
    ``diffpca_shuffled`` as the string ``'disabled_by_m1'`` (never silently
    absent, never a truthy boolean).  If nothing fits, the last epochs
    candidate with minimum ladder values is returned with
    ``execution_failure=True`` (for ``tier='tier1'`` this is the only
    execution-failure route: the Tier-1 projection itself must exceed
    ``max_hours`` after the epochs fallback).
    """
    capture_rate = _check_finite_float(capture_sec_per_item, "capture_sec_per_item")
    if capture_rate < 0:
        raise ValueError("capture_sec_per_item must be >= 0")
    rerun_rate = _check_finite_float(rerun_sec_per_step, "rerun_sec_per_step")
    if rerun_rate < 0:
        raise ValueError("rerun_sec_per_step must be >= 0")
    if tier not in ("tier2", "tier1"):
        raise ValueError(f"tier must be 'tier2' or 'tier1', got {tier!r}")
    if tier1_sec_per_step is not None:
        tier1_rate = _check_finite_float(tier1_sec_per_step, "tier1_sec_per_step")
        if tier1_rate < 0:
            raise ValueError("tier1_sec_per_step must be >= 0")
    else:
        tier1_rate = None
    # Effective training-step rate for the selected tier.
    step_rate = tier1_rate if (tier == "tier1" and tier1_rate is not None) else rerun_rate
    max_hours_f = _check_finite_float(max_hours, "max_hours")
    if max_hours_f <= 0:
        raise ValueError("max_hours must be positive")
    overlap_rate = _check_finite_float(overlap_sec_per_pair, "overlap_sec_per_pair")
    if overlap_rate < 0:
        raise ValueError("overlap_sec_per_pair must be >= 0")
    batch_pairs = _check_pos_int(batch_pairs, "batch_pairs")

    count_defaults: dict[str, int] = {
        "discovery_pairs": 2544, "heldout_pairs": 590, "eval_pairs": 256,
        "control_pairs": 128, "train_pairs": FROZEN_TRAIN_PAIRS_CAP, "innerval_pairs": 0,
        "utility_items": 128,
    }
    if counts is not None:
        if not isinstance(counts, Mapping):
            raise TypeError("counts must be a mapping or None")
        for key in count_defaults:
            if key in counts:
                count_defaults[key] = _check_nonneg_int(counts[key], f"counts[{key!r}]")
    explicit_counts = {
        "train_pairs": train_pairs, "eval_pairs": eval_pairs,
        "control_pairs": control_pairs, "discovery_pairs": discovery_pairs,
        "heldout_pairs": heldout_pairs, "innerval_pairs": innerval_pairs,
        "utility_items": utility_items,
    }
    for key, value in explicit_counts.items():
        if value is not None:
            count_defaults[key] = _check_nonneg_int(value, key)
    c = count_defaults

    epochs_cfg = FROZEN_EPOCHS if epochs is None else _check_pos_int(epochs, "epochs")
    steps_explicit = None if steps_per_fit is None else _check_pos_int(steps_per_fit, "steps_per_fit")
    ks_list = sorted(set(_int_list(ks, "ks"))) if ks is not None else [1, 2, 4, 8, 16]
    if not ks_list or any(k <= 0 for k in ks_list):
        raise ValueError(f"ks must be positive ints, got {ks_list}")
    restarts_cfg = FROZEN_RESTARTS if restarts is None else _check_pos_int(restarts, "restarts")
    shuffled_desc = sorted(set(_int_list(shuffled_ladder, "shuffled_ladder")), reverse=True) \
        if shuffled_ladder is not None else [10, 5, 3]
    random_desc = sorted(set(_int_list(random_ladder, "random_ladder")), reverse=True) \
        if random_ladder is not None else [20, 10, 5]
    for name, ladder in (("shuffled_ladder", shuffled_desc), ("random_ladder", random_desc)):
        if not ladder or any(v <= 0 for v in ladder):
            raise ValueError(f"{name} must be positive ints, got {ladder}")

    steps_per_epoch = math.ceil(c["train_pairs"] / batch_pairs) if c["train_pairs"] else 0
    per_call_sec = step_rate / (2 * batch_pairs)

    def _steps_for(ep: int, ep_steps: int | None = None) -> int:
        if ep_steps is not None:
            return int(ep_steps)
        return steps_explicit if steps_explicit is not None else ep * steps_per_epoch

    def _train_sec_per_fit(ep: int, ep_steps: int | None = None) -> float:
        steps = _steps_for(ep, ep_steps)
        eval_every = 2 * steps_per_epoch if steps_per_epoch else 0
        n_evals = math.ceil(steps / eval_every) if eval_every else 0
        innerval_reruns = n_evals * 2 * c["innerval_pairs"]
        return steps * step_rate + innerval_reruns * per_call_sec

    def _totals(ep: int, shuffled_b: int, random_s: int, shuffled_ks: Sequence[int], ep_steps: int | None = None) -> dict[str, float]:
        capture_items = (
            2 * c["discovery_pairs"] + 2 * c["train_pairs"] + 2 * c["innerval_pairs"]
            + 2 * c["eval_pairs"] + c["utility_items"] + 40  # G-EQ captures (20 pairs x 2)
        )
        capture_h = capture_items * capture_rate / 3600.0
        fit_h = _train_sec_per_fit(ep, ep_steps) / 3600.0
        learned_h = restarts_cfg * len(ks_list) * fit_h
        shuffled_h = shuffled_b * len(shuffled_ks) * fit_h
        random_unique = random_s + 5 * len(ks_list) - min(random_s, 5)
        eval_core_per_directed = 1 + restarts_cfg * len(ks_list) + len(ks_list)
        control_core_per_directed = (
            random_unique + shuffled_b * len(shuffled_ks) + 1 + 1 + 2
        )
        eval_forwards = (
            2 * c["eval_pairs"] * eval_core_per_directed
            + 2 * c["control_pairs"] * control_core_per_directed
        )
        eval_h = eval_forwards * capture_rate / 3600.0
        utility_h = 2 * c["utility_items"] * capture_rate / 3600.0
        overlap_h = c["heldout_pairs"] * overlap_rate / 3600.0
        must = capture_h + learned_h + shuffled_h + eval_h + utility_h + overlap_h
        should_ric_h = 2 * c["control_pairs"] * 1 * capture_rate / 3600.0
        should_dose_h = 2 * c["control_pairs"] * 2 * capture_rate / 3600.0
        # diffpca_shuffled SHOULD: B=20 fits are activation-space SVDs (no
        # forwards); the priced cost is the eval forwards on control pairs
        # (2 directed x control_pairs x B at the capture rate).
        should_diffpca_shuffled_h = (
            2 * c["control_pairs"] * DIFFPCA_SHUFFLED_B * capture_rate / 3600.0
        )
        return {
            "capture": capture_h, "train_learned": learned_h,
            "train_shuffled": shuffled_h, "eval_must": eval_h,
            "utility": utility_h, "overlap": overlap_h, "must": must,
            "should_random_in_complement": should_ric_h,
            "should_dose_alpha": should_dose_h,
            "should_diffpca_shuffled": should_diffpca_shuffled_h,
        }

    # (epochs, steps) candidates: explicit steps scale proportionally on the
    # v1.3 25->15 fallback (steps<->epochs equivalence), auto recompute.
    if steps_explicit is not None:
        epochs_candidates = [(epochs_cfg, int(steps_explicit))]
        if epochs_cfg > M1_FALLBACK_EPOCHS:
            epochs_candidates.append(
                (M1_FALLBACK_EPOCHS,
                 max(1, math.ceil(steps_explicit * M1_FALLBACK_EPOCHS / epochs_cfg)))
            )
    else:
        epochs_candidates = [(epochs_cfg, epochs_cfg * steps_per_epoch)]
        if epochs_cfg > M1_FALLBACK_EPOCHS:
            epochs_candidates.append(
                (M1_FALLBACK_EPOCHS, M1_FALLBACK_EPOCHS * steps_per_epoch)
            )
    all_ks = tuple(ks_list)
    subset_ks = tuple(k for k in (4, 8) if k in ks_list)
    ks_candidates: list[tuple[int, ...]] = []
    for candidate in (all_ks, subset_ks):
        if candidate and candidate not in ks_candidates:
            ks_candidates.append(candidate)
    if not ks_candidates:
        ks_candidates = [all_ks]

    chosen: dict[str, Any] | None = None
    for ep, ep_steps in epochs_candidates:
        for shuffled_ks in ks_candidates:
            for shuffled_b in shuffled_desc:
                for random_s in random_desc:
                    totals = _totals(ep, shuffled_b, random_s, shuffled_ks, ep_steps)
                    if totals["must"] <= max_hours_f:
                        should: dict[str, Any] = {
                            "random_in_complement": False, "dose_alpha": False,
                            "diffpca_shuffled": "disabled_by_m1",
                        }
                        running = totals["must"]
                        if running + totals["should_random_in_complement"] <= max_hours_f:
                            should["random_in_complement"] = True
                            running += totals["should_random_in_complement"]
                        if running + totals["should_dose_alpha"] <= max_hours_f:
                            should["dose_alpha"] = True
                            running += totals["should_dose_alpha"]
                        if running + totals["should_diffpca_shuffled"] <= max_hours_f:
                            should["diffpca_shuffled"] = True
                            running += totals["should_diffpca_shuffled"]
                        chosen = {
                            "epochs": ep, "steps_per_fit": int(ep_steps),
                            "shuffled_B": shuffled_b, "random_S": random_s,
                            "shuffled_ks": list(shuffled_ks), "should_arms": should,
                            "totals": totals, "total_with_should": running,
                            "execution_failure": False,
                        }
                        break
                if chosen is not None:
                    break
            if chosen is not None:
                break
        if chosen is not None:
            break

    if chosen is None:
        ep, ep_steps = epochs_candidates[-1]
        shuffled_ks = ks_candidates[-1]
        shuffled_b, random_s = shuffled_desc[-1], random_desc[-1]
        totals = _totals(ep, shuffled_b, random_s, shuffled_ks, ep_steps)
        chosen = {
            "epochs": ep, "steps_per_fit": int(ep_steps),
            "shuffled_B": shuffled_b, "random_S": random_s,
            "shuffled_ks": list(shuffled_ks),
            "should_arms": {
                "random_in_complement": False, "dose_alpha": False,
                "diffpca_shuffled": "disabled_by_m1",
            },
            "totals": totals, "total_with_should": totals["must"],
            "execution_failure": True,
        }

    totals = chosen["totals"]
    return {
        "projected_hours_must": float(totals["must"]),
        "projected_hours_total_with_should": float(chosen["total_with_should"]),
        "shuffled_B": int(chosen["shuffled_B"]),
        "random_S": int(chosen["random_S"]),
        "shuffled_ks": [int(k) for k in chosen["shuffled_ks"]],
        "epochs": int(chosen["epochs"]),
        "steps_per_fit": int(chosen["steps_per_fit"]),
        "execution_failure": bool(chosen["execution_failure"]),
        "should_arms": dict(chosen["should_arms"]),
        "diffpca_shuffled_B": int(DIFFPCA_SHUFFLED_B),
        "diffpca_shuffled_k": int(DIFFPCA_SHUFFLED_K),
        "breakdown_hours": {
            key: float(totals[key])
            for key in ("capture", "train_learned", "train_shuffled", "eval_must", "utility", "overlap")
        },
        "counts": dict(c),
        "ks": ks_list,
        "restarts": restarts_cfg,
        "max_hours": float(max_hours_f),
        "tier": str(tier),
        "train_sec_per_step": float(step_rate),
    }


# ---------------------------------------------------------------------------
# seeds / Tier-2 downstream binding / Tier-1 stub
# ---------------------------------------------------------------------------

def fit_seed(sample_seed: int, k: int, replicate: int) -> int:
    """Frozen DAS fit seed: ``sample_seed + 100000 + 1000*k + replicate``."""
    return int(sample_seed) + 100000 + 1000 * int(k) + int(replicate)


def shuffle_perm_seed(replicate: int) -> int:
    """Frozen shuffled-target permutation seed for replicate ``r``."""
    return SHUFFLE_PERM_SEED_BASE + int(replicate)


def shuffled_fit_seed(sample_seed: int, k: int, replicate: int, restarts: int = FROZEN_RESTARTS) -> int:
    """Shuffled-label DAS fit seed matched to the primary restart seed list
    for rank ``k`` (same list, cycled when replicates exceed restarts; §9.11)."""
    restarts_i = _check_pos_int(restarts, "restarts")
    return fit_seed(sample_seed, k, int(replicate) % restarts_i)


def best_innerval_fraction(fit: Mapping[str, Any]) -> float | None:
    """Best innerval fraction-recovered for one fit record (pure).

    Prefers an explicit ``best_innerval_fraction``; otherwise the maximum
    ``innerval_fraction_recovered`` over the fit ``history``; otherwise
    ``final_innerval_fraction``.  ``None`` when no fraction is recorded.
    """
    if not isinstance(fit, Mapping):
        raise TypeError("fit must be a mapping")
    explicit = fit.get("best_innerval_fraction")
    if explicit is not None:
        return float(explicit)
    history = fit.get("history") or []
    values = [
        float(record["innerval_fraction_recovered"])
        for record in history
        if isinstance(record, Mapping) and record.get("innerval_fraction_recovered") is not None
    ]
    if values:
        return max(values)
    final = fit.get("final_innerval_fraction")
    return float(final) if final is not None else None


def _executed_steps(history: Any) -> int:
    """Actual optimizer steps executed in one fit, from its history (pure).

    ``history[-1]["step"]`` is the step counter after the last recorded
    optimizer step (both tiers record the final step), so this is the
    executed count — never the planned ``steps_per_fit`` (audit m50-34
    T34-01: the log must not record planned steps as if executed, which
    matters most on the execution-failure path where no fit ran).
    """

    if not isinstance(history, Sequence) or isinstance(history, (str, bytes)) or not history:
        return 0
    last = history[-1]
    if not isinstance(last, Mapping):
        return 0
    step = last.get("step")
    if isinstance(step, bool) or not isinstance(step, int):
        return 0
    return int(step)


def select_restart(fits: Any, k: int | None = None) -> dict[str, Any]:
    """Per-k selected restart (freeze v1.1 §9.2; pure).

    Chooses, among converged restart fits (optionally filtered to rank
    ``k``), the one with the best ``best_innerval_fraction`` (ties ->
    lowest replicate).  If no restart converged, falls back to the best
    among all restarts and marks ``selected_converged=False``.  Returns the
    selected fit fields plus ``replicate``/``selected_replicate``,
    ``converged``, ``selected_converged``, ``best_innerval_fraction`` and
    ``fit`` (the original mapping).
    """
    if isinstance(fits, Mapping) or isinstance(fits, (str, bytes)):
        raise TypeError("fits must be a sequence of fit mappings")
    pool_all = [fit for fit in fits if isinstance(fit, Mapping)]
    if k is not None:
        pool_all = [fit for fit in pool_all if fit.get("k") is not None and int(fit["k"]) == int(k)]
    if not pool_all:
        raise ValueError("select_restart: no fits to select from")
    converged_pool = [fit for fit in pool_all if fit.get("converged")]

    def _score(fit: Mapping[str, Any]) -> tuple[float, int]:
        best = best_innerval_fraction(fit)
        replicate = fit.get("replicate")
        rep_int = int(replicate) if isinstance(replicate, int) and not isinstance(replicate, bool) else 0
        return (best if best is not None else float("-inf"), -rep_int)

    pool = converged_pool if converged_pool else pool_all
    selected_fit = max(pool, key=_score)
    replicate_value = selected_fit.get("replicate")
    replicate_int = (
        int(replicate_value)
        if isinstance(replicate_value, int) and not isinstance(replicate_value, bool)
        else 0
    )
    is_converged = bool(selected_fit.get("converged"))
    out: dict[str, Any] = dict(selected_fit)
    out.update({
        "replicate": replicate_int,
        "selected_replicate": replicate_int,
        "converged": is_converged,
        "selected_converged": bool(is_converged and bool(converged_pool)),
        "best_innerval_fraction": best_innerval_fraction(selected_fit),
        "fit": selected_fit,
    })
    return out


def pick_selected_restart(fits: Any, k: int | None = None) -> dict[str, Any]:
    """Alias for :func:`select_restart`."""
    return select_restart(fits, k=k)


def _pair_count(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an int count or a sequence, got bool")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")
        return int(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return len(value)
    raise TypeError(f"{name} must be an int count or a sequence, got {type(value).__name__}")


def expected_records_breakdown(
    *,
    eval_pairs: Any = 256,
    control_pairs: Any = 0,
    ks: Sequence[int] = (1, 2, 4, 8, 16),
    restarts: int = FROZEN_RESTARTS,
    random_S: int = 20,
    shuffled_B: int = 10,
    shuffled_ks: Sequence[int] | None = None,
    should_arms: Mapping[str, Any] | None = None,
    execution_failure: bool = False,
    **aliases: Any,
) -> dict[str, int]:
    """Enumerate expected ``results.jsonl`` records by condition/subset (pure).

    Counts directed records (pairs x 2 directions x conditions x replicates)
    exactly as :func:`run_exp6` emits them (partition, no duplicate keys):
    Tier-1-condition records (clean/full/learned-selected per k/diffpca k=8)
    carry subset ``"control"`` on control pairs and ``"eval"`` on eval-only
    pairs; descriptive records (learned non-selected restarts, diffpca k!=8)
    carry ``"eval"`` everywhere; plus the control-only arms
    (random/shuffled/complement/same-polarity/necessity/necessity-random/
    random-in-complement/dose).  On the execution-failure path only
    clean/full/diffpca ``"eval"`` records are emitted.
    """
    if aliases:
        alias_map = {
            "random_s": "random_S", "shuffled_b": "shuffled_B",
            "eval_n": "eval_pairs", "control_n": "control_pairs",
        }
        for key, value in aliases.items():
            canonical = alias_map.get(key)
            if canonical == "random_S":
                random_S = value
            elif canonical == "shuffled_B":
                shuffled_B = value
            elif canonical == "eval_pairs":
                eval_pairs = value
            elif canonical == "control_pairs":
                control_pairs = value
            else:
                raise TypeError(f"expected_records_breakdown: unexpected keyword {key!r}")
    n_eval = _pair_count(eval_pairs, "eval_pairs")
    n_control = _pair_count(control_pairs, "control_pairs")
    ks_list = [int(k) for k in ks]
    if not ks_list or any(k <= 0 for k in ks_list):
        raise ValueError(f"ks must be positive ints, got {ks_list}")
    restarts_i = _check_pos_int(restarts, "restarts")
    random_s_i = _check_nonneg_int(random_S, "random_S")
    shuffled_b_i = _check_nonneg_int(shuffled_B, "shuffled_B")
    shuffled_ks_list = list(shuffled_ks) if shuffled_ks is not None else list(ks_list)
    should = dict(should_arms or {})
    selected8 = (not execution_failure) and (8 in ks_list)

    directed_eval = 2 * n_eval
    directed_control = 2 * n_control
    directed_noncontrol = directed_eval - directed_control
    tier1_on_control = not execution_failure
    breakdown: dict[str, int] = {
        "clean/eval": directed_noncontrol if tier1_on_control else directed_eval,
        "full/eval": directed_noncontrol if tier1_on_control else directed_eval,
        "diffpca/eval": directed_eval * len(ks_list)
        - (directed_control if (tier1_on_control and 8 in ks_list) else 0),
    }
    if not execution_failure:
        breakdown["learned/eval"] = (
            directed_eval * len(ks_list) * restarts_i - directed_control * len(ks_list)
        )
        breakdown["clean/control"] = directed_control
        breakdown["full/control"] = directed_control
        breakdown["learned/control"] = directed_control * len(ks_list)
        breakdown["diffpca/control"] = directed_control * (1 if 8 in ks_list else 0)
        random_overlap = min(random_s_i, 5) if 8 in ks_list else 0
        breakdown["random/control"] = directed_control * (random_s_i + 5 * len(ks_list) - random_overlap)
        breakdown["shuffled/control"] = directed_control * shuffled_b_i * len(shuffled_ks_list)
        breakdown["complement_full/control"] = directed_control if selected8 else 0
        breakdown["same_polarity/control"] = directed_control if selected8 else 0
        breakdown["necessity/control"] = directed_control if selected8 else 0
        breakdown["necessity_random/control"] = directed_control if selected8 else 0
        breakdown["random_in_complement/control"] = (
            directed_control if (selected8 and bool(should.get("random_in_complement"))) else 0
        )
        breakdown["learned_dose/control"] = (
            directed_control * 2 if (selected8 and bool(should.get("dose_alpha"))) else 0
        )
        # diffpca_shuffled SHOULD (freeze §3): B=20 fits at k=8 on control
        # pairs, enabled only by the literal True marker (the M1-off
        # marker is the explicit string 'disabled_by_m1', which must not
        # count as enabled) and only off the execution-failure path.
        breakdown["diffpca_shuffled/control"] = (
            directed_control * DIFFPCA_SHUFFLED_B
            if (selected8 and should.get("diffpca_shuffled") is True) else 0
        )
    return breakdown


def expected_n_records(*, plan: Mapping[str, Any] | None = None, **kwargs: Any) -> int:
    """Total expected ``results.jsonl`` records (pure; sum of the breakdown).

    Accepts either a ``project_plan`` mapping via ``plan=`` (counts/ks/
    restarts/ladders/should-arms/execution-failure taken from it, explicit
    kwargs win) or direct enumeration kwargs (see
    :func:`expected_records_breakdown`).
    """
    merged: dict[str, Any] = {}
    if plan is not None:
        if not isinstance(plan, Mapping):
            raise TypeError("plan must be a mapping or None")
        counts = plan.get("counts") or {}
        merged = {
            "eval_pairs": counts.get("eval_pairs", 256),
            "control_pairs": counts.get("control_pairs", 0),
            "ks": plan.get("ks", (1, 2, 4, 8, 16)),
            "restarts": plan.get("restarts", FROZEN_RESTARTS),
            "random_S": plan.get("random_S", 20),
            "shuffled_B": plan.get("shuffled_B", 10),
            "shuffled_ks": plan.get("shuffled_ks"),
            "should_arms": plan.get("should_arms"),
            "execution_failure": plan.get("execution_failure", False),
        }
    merged.update(kwargs)
    return int(sum(expected_records_breakdown(**merged).values()))


def _breakdown_bucket(condition: str, subset: str, alpha: float = 1.0) -> str:
    """Manifest breakdown bucket for one emitted record.

    Dose rows are emitted as ``condition="learned"`` with ``alpha!=1``
    on the control subset; their bucket is ``learned_dose/control``
    (split out so dose rows never double-count into ``learned/control``,
    audit m50-35 A09-02 fix nuance).  Every other record buckets as
    ``f"{condition}/{subset}"``.
    """

    if condition == "learned" and float(alpha) != 1.0:
        return "learned_dose/control"
    return f"{condition}/{subset}"


def validate_records_breakdown(
    actual_counts: Mapping[str, int],
    expected_counts: Mapping[str, int],
) -> None:
    """Fail closed unless actual per-bucket counts match the manifest.

    ``actual_counts`` are the emitted records tallied by breakdown
    bucket (see :func:`_breakdown_bucket`; in the runner these are
    aggregated from per-``(condition, subset, k)`` joint counts) and
    ``expected_counts`` is the manifest-stored
    :func:`expected_records_breakdown`.  Comparison is bucket-wise over
    the zero-filled union of keys — a same-total condition/subset
    substitution (which a grand-total check cannot see, audit m50-35
    A09-02) raises :class:`Exp6RunnerError` listing every differing
    bucket.
    """

    if not isinstance(actual_counts, Mapping) or not isinstance(expected_counts, Mapping):
        raise TypeError("actual_counts and expected_counts must be mappings")
    buckets = sorted(set(actual_counts) | set(expected_counts))
    differing = {
        bucket: (int(actual_counts.get(bucket, 0)), int(expected_counts.get(bucket, 0)))
        for bucket in buckets
        if int(actual_counts.get(bucket, 0)) != int(expected_counts.get(bucket, 0))
    }
    if differing:
        details = "; ".join(
            f"{bucket}: actual={actual} expected={expected}"
            for bucket, (actual, expected) in sorted(differing.items())
        )
        raise Exp6RunnerError(
            "results.jsonl per-(condition,subset) breakdown mismatch vs "
            f"manifest expected_records_breakdown (fail closed): {details}"
        )


def _m0_grad_gate(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[Any],
    frames_by_k: Mapping[int, torch.Tensor],
    layer: int,
    permutation: Sequence[int] = PERMUTATION,
) -> tuple[str, dict[str, Any], str | None]:
    """M0 gradient-equivalence gate after a forward G-EQ pass (pure wiring).

    Runs :func:`bbq_jpp.downstream.grad_equivalence_check` on ``pairs``
    (the caller supplies >= ``GRAD_EQ_MIN_PAIRS`` pairs).  Returns
    ``(tier, section, fallback_reason)`` where ``section`` is recorded in
    the manifest M0 record: Tier-2 is kept only when
    :func:`bbq_jpp.downstream.grad_gate_pass` accepts the result — BOTH
    ``cos_min >= 0.99`` AND ``rel_norm_diff_max <= 0.5`` (audit-04 A04-02:
    cosine alone is direction-only and accepts a 10x gradient-scale error
    with ``rel_norm_diff = 0.9``); too few pairs, a gate failure, or a
    probe exception falls back to ``tier='tier1'`` with the reason
    recorded (mirroring the forward G-EQ exception fallback).
    """

    pair_list = list(pairs)
    section_base: dict[str, Any] = {
        "passed": False,
        "n_pairs": len(pair_list),
        "min_pairs": int(GRAD_EQ_MIN_PAIRS),
        "cos_min_threshold": float(downstream.GRAD_GATE_COS_MIN),
        "rel_norm_diff_max_threshold": float(downstream.GRAD_GATE_REL_NORM_DIFF_MAX),
        "cos_min": None,
        "cos_mean": None,
        "rel_norm_diff_max": None,
        "n": 0,
    }
    if len(pair_list) < GRAD_EQ_MIN_PAIRS:
        reason = (
            f"grad-equivalence check requires >= {GRAD_EQ_MIN_PAIRS} pairs, "
            f"got {len(pair_list)}; training via Tier-1 hooked full forwards "
            "(das_train.train_das_tier1)"
        )
        return "tier1", dict(section_base), reason
    try:
        result = downstream.grad_equivalence_check(
            model, tokenizer, pair_list, frames_by_k,
            layer=layer, permutation=permutation,
        )
    except Exception as exc:  # §9.12 pattern: probe exceptions -> Tier-1 fallback
        section = dict(section_base)
        section["exception_class"] = type(exc).__name__
        section["exception_message"] = str(exc)
        reason = (
            f"grad-equivalence check raised {type(exc).__name__}: {exc}; "
            "training via Tier-1 hooked full forwards (das_train.train_das_tier1)"
        )
        return "tier1", section, reason
    # A04-02 gate: downstream.grad_gate_pass requires cos_min >= 0.99 AND
    # rel_norm_diff_max <= 0.5 (direction AND scale); a rescaled gradient
    # passes cosine alone but fails here.
    gate_passed = bool(downstream.grad_gate_pass(result))
    cos_min = float(result["cos_min"]) if isinstance(result.get("cos_min"), (int, float)) else float("nan")
    rel_diff = (
        float(result["rel_norm_diff_max"])
        if isinstance(result.get("rel_norm_diff_max"), (int, float)) else float("nan")
    )
    section = {
        **section_base,
        "passed": gate_passed,
        "cos_min": cos_min,
        "cos_mean": float(result["cos_mean"]) if isinstance(result.get("cos_mean"), (int, float)) else None,
        "rel_norm_diff_max": rel_diff,
        "n": int(result["n"]) if isinstance(result.get("n"), int) else 0,
    }
    if not gate_passed:
        reason = (
            f"grad-equivalence gate failed (grad_gate_pass=False: "
            f"cos_min={cos_min:.6g} vs >= {downstream.GRAD_GATE_COS_MIN}, "
            f"rel_norm_diff_max={rel_diff:.6g} vs <= "
            f"{downstream.GRAD_GATE_REL_NORM_DIFF_MAX}; Tier-2 rerun "
            "edited-row gradients diverge in direction and/or scale from "
            "the Tier-1 hook path); training via Tier-1 hooked full "
            "forwards (das_train.train_das_tier1)"
        )
        return "tier1", section, reason
    return "tier2", section, None


def downstream_fn_tier1(model: Any, tokenizer: Any, item: Any, source_final: Any,
                        frame: Any, param: Any) -> Any:
    """Tier-1 as a downstream callable — not expressible (fail closed).

    Raises always: a Tier-1 margin needs prompt ids and a hooked full
    forward, so it cannot be served through the
    ``(base_h24_full, edited_final, t, c)`` callable signature that
    :func:`das_train.train_das` consumes.  The trainable Tier-1 path is
    :func:`das_train.train_das_tier1` (used directly by the runner when
    G-EQ fails); this stub remains so no caller silently trains a Tier-1
    edge through the Tier-2 signature (or vice versa).
    """
    raise Exp6RunnerError(
        "tier1_unimplemented: Tier-1 training is not a downstream_fn callable; "
        "use das_train.train_das_tier1 (tier='tier1') for hooked full-forward "
        "training, or tier='tier2' after a passing G-EQ for this signature"
    )


def make_downstream_fn(model: Any, tier: str, layer: int = 24) -> Callable[..., torch.Tensor]:
    """Bind ``das_train``'s downstream callable to the Tier-2 rerun.

    Signature matches ``das_train``: ``(base_h24_full, edited_final, t_id, c_id)``.
    Raises :class:`Exp6RunnerError` unless ``tier == "tier2"`` (G-EQ passed);
    ``tier='tier1'`` trains via :func:`das_train.train_das_tier1` instead.
    """
    if tier != "tier2":
        raise Exp6RunnerError(
            f"tier1_unimplemented: downstream_fn training requires tier='tier2' after a "
            f"passing G-EQ, got tier={tier!r}; Tier-1 training uses "
            "das_train.train_das_tier1 directly (refusing the wrong path)"
        )
    def _downstream_fn(base_h24_full: torch.Tensor, edited_final: torch.Tensor,
                       letter_t: int, letter_c: int) -> torch.Tensor:
        return downstream.rerun_fixed_margin(
            model, base_h24_full, edited_final, letter_t, letter_c, layer=layer
        )
    return _downstream_fn


def make_downstream_fn_batched(model: Any, tier: str,
                               layer: int = 24) -> Callable[..., torch.Tensor]:
    """Bind ``das_train``'s batched Tier-2 downstream to the frozen model.

    Signature matches ``das_train.train_das(downstream_fn_batched=...)`` /
    ``das_train._batched_directed_margins``::

        (list_of_base_h24, edited_rows[B, d], list_of_(t_id, c_id)) -> margins[B]

    wrapping ``downstream.rerun_fixed_margins_batched`` with
    ``layer`` bound to the runner's ``primary_layer`` (24).  Raises
    :class:`Exp6RunnerError` unless ``tier == "tier2"`` (G-EQ passed);
    ``tier='tier1'`` trains via :func:`das_train.train_das_tier1` instead
    and never receives a batched downstream callable.
    """
    if tier != "tier2":
        raise Exp6RunnerError(
            f"tier1_unimplemented: downstream_fn_batched training requires tier='tier2' after a "
            f"passing G-EQ, got tier={tier!r}; Tier-1 training uses "
            "das_train.train_das_tier1 directly (refusing the wrong path)"
        )

    def _downstream_fn_batched(
        base_h24_list: Sequence[torch.Tensor],
        edited_rows: torch.Tensor,
        letter_pairs: Sequence[tuple[int, int]],
    ) -> torch.Tensor:
        return downstream.rerun_fixed_margins_batched(
            model, base_h24_list, edited_rows, letter_pairs, layer=layer
        )

    return _downstream_fn_batched


def _fit_das(
    *,
    tier: str,
    model: Any,
    captured_train: Sequence[CapturedPair],
    effective_innerval: Sequence[CapturedPair],
    k_value: int,
    seed_value: int,
    steps_cfg: int,
    plan_epochs: int,
    layer: int,
    downstream_fn: Callable[..., torch.Tensor] | None = None,
    downstream_fn_batched: Callable[..., torch.Tensor] | None = None,
    tier1_prompt_ids_by_key: Mapping[str, Any] | None = None,
    innerval_items_tier1: Sequence[Any] | None = None,
    innerval_override_given: bool = False,
) -> dict[str, Any]:
    """One DAS fit on the selected tier's training path (never mixed).

    This is the module-level dispatch extracted from the runner's nested
    ``_fit`` (Phase 5) so tests can monkeypatch-capture the
    ``das_train`` kwargs it passes; ``run_exp6``'s ``_fit`` closure
    delegates here for both learned and shuffled fits.

    - Tier-2: ``das_train.train_das(captured_train, effective_innerval,
      downstream_fn, k, seed, ..., downstream_fn_batched=...,
      microbatch_pairs=das_train.MICROBATCH_PAIRS)``.  The
      runner passes ``downstream_fn=None`` plus the batched binding
      (:func:`make_downstream_fn_batched`, ``layer`` = runner
      ``primary_layer``), so each step accumulates batched downstream
      microbatches of ``MICROBATCH_PAIRS`` pairs (freeze v1.5 §13).
    - Tier-1: ``das_train.train_das_tier1`` unchanged (hooked full
      forwards).  Neither downstream callable is forwarded on this
      path -- Tier-1 margins are not expressible through the Tier-2
      ``(base_h24_full, edited_final, ...)`` signature.  The innerval
      items are the pre-expanded ``innerval_items_tier1`` when no
      override was given (shuffled fits pass an override, which is
      expanded here; an empty override pool stays empty).
    """
    if tier == "tier1":
        if tier1_prompt_ids_by_key is None:
            raise ValueError("Tier-1 fit requires tier1_prompt_ids_by_key")
        train_items_t1 = das_train.expand_directed_pairs_tier1(
            list(captured_train), tier1_prompt_ids_by_key
        )
        if innerval_override_given:
            effective_innerval_t1 = (
                das_train.expand_directed_pairs_tier1(
                    list(effective_innerval), tier1_prompt_ids_by_key
                )
                if effective_innerval
                else []
            )
        elif innerval_items_tier1 is not None:
            effective_innerval_t1 = list(innerval_items_tier1)
        elif effective_innerval:
            effective_innerval_t1 = das_train.expand_directed_pairs_tier1(
                list(effective_innerval), tier1_prompt_ids_by_key
            )
        else:
            effective_innerval_t1 = []
        return das_train.train_das_tier1(
            model, train_items_t1, effective_innerval_t1, int(k_value), int(seed_value),
            layer=layer, steps=int(steps_cfg), epochs=int(plan_epochs),
            batch_pairs=BATCH_PAIRS,
        )
    return das_train.train_das(
        list(captured_train), list(effective_innerval), downstream_fn,
        int(k_value), int(seed_value),
        steps=int(steps_cfg), epochs=int(plan_epochs), batch_pairs=BATCH_PAIRS,
        downstream_fn_batched=downstream_fn_batched,
        microbatch_pairs=das_train.MICROBATCH_PAIRS,
    )


def _m0_tier2_batched_probe(
    model: Any,
    pairs: Sequence[Mapping[str, Any]],
    h24_cache: Mapping[str, Mapping[str, torch.Tensor]],
    h24_finals: Mapping[str, torch.Tensor],
    *,
    layer: int = 24,
    batch_pairs: int = BATCH_PAIRS,
    batched_fn: Callable[..., torch.Tensor] | None = None,
    clock: Callable[[], float] | None = None,
    microbatch_pairs: int | None = None,
) -> tuple[float, dict[str, Any]]:
    """M0 Tier-2 probe v2: time ONE accumulated step at real batch size.

    Builds ``batch_pairs`` pairs (= ``2 * batch_pairs`` directed items,
    per-pair neg-base then nonneg-base -- the
    ``das_train._batched_directed_margins`` order) from the cached
    ``h24_cache`` bases and ``h24_finals`` source finals, stacks the
    edited rows into ONE leaf ``[2 * batch_pairs, d]`` requiring grad,
    and times an *accumulated* optimizer step (freeze v1.5 §13): the
    leaf is sliced into microbatches of
    ``2 * microbatch_pairs`` directed items (``microbatch_pairs``
    defaults to ``das_train.MICROBATCH_PAIRS`` = 2), each slice is run
    through :func:`make_downstream_fn_batched` (bound with ``layer``;
    ``batched_fn`` overrides it for tests) on the matching subset of
    base lists / letter pairs, and ``margins.sum().backward()`` runs
    per slice so gradients accumulate into the same leaf slices while
    each microbatch graph is freed (mirroring ``train_das`` Tier-2
    microbatch accumulation; the v1 single call over all 16 directed
    items OOMed in run-5).  Each slice's margins are validated
    fail-closed (tensor ``[slice_len]``, floating, finite) before its
    backward, and a missing/non-finite accumulated leaf gradient
    raises.

    Returns ``(rerun_sec_per_step, section)`` where
    ``rerun_sec_per_step`` is the *total* accumulated-step elapsed
    seconds used *directly* (no ``* 2 * batch_pairs`` scaling -- that
    was the old per-item probe's conversion).  Semantics match the
    consumer: one accumulated step IS one ``train_das`` optimizer
    step (a step processes ``batch_pairs`` pairs in ``microbatch_pairs``
    chunks), and ``project_plan`` multiplies ``steps_per_fit`` by
    ``train_sec_per_step`` (accumulated-step seconds) with a step
    defined as ``batch_pairs`` pairs.  Any exception (OOM included)
    propagates to the caller, whose Tier-1 fallback (reason recorded
    in the M0 record) handles it exactly like the G-EQ / grad-gate
    probe exceptions.
    """
    batch_pairs_i = _check_pos_int(batch_pairs, "batch_pairs")
    microbatch_pairs_i = (
        das_train.MICROBATCH_PAIRS
        if microbatch_pairs is None
        else _check_pos_int(microbatch_pairs, "microbatch_pairs")
    )
    pair_list = list(pairs)
    if len(pair_list) < batch_pairs_i:
        raise ValueError(
            f"M0 Tier-2 batched probe requires >= {batch_pairs_i} pairs "
            f"(BATCH_PAIRS), got {len(pair_list)}"
        )
    probe_pairs = pair_list[:batch_pairs_i]
    bases: list[torch.Tensor] = []
    edited_sources: list[torch.Tensor] = []
    letters: list[tuple[int, int]] = []
    for pair in probe_pairs:
        t_id, c_id, _u_id = pair_fixed_letter_ids(pair)
        pair_h24 = h24_cache[str(pair["pair_id"])]
        bases.append(pair_h24["neg"])
        edited_sources.append(h24_finals[str(pair["nonneg"]["item_key"])])
        letters.append((int(t_id), int(c_id)))
        bases.append(pair_h24["nonneg"])
        edited_sources.append(h24_finals[str(pair["neg"]["item_key"])])
        letters.append((int(t_id), int(c_id)))
    edited_leaf = torch.stack(
        [torch.as_tensor(src).detach().clone() for src in edited_sources]
    ).requires_grad_(True)
    fn = (
        batched_fn
        if batched_fn is not None
        else make_downstream_fn_batched(model, "tier2", layer=layer)
    )
    clock_fn = clock if clock is not None else time.perf_counter
    expected = len(bases)
    micro_directed = 2 * microbatch_pairs_i
    n_microbatches = math.ceil(expected / micro_directed)
    start = float(clock_fn())
    for slice_start in range(0, expected, micro_directed):
        slice_end = min(slice_start + micro_directed, expected)
        slice_len = slice_end - slice_start
        margins = fn(
            bases[slice_start:slice_end],
            edited_leaf[slice_start:slice_end],
            letters[slice_start:slice_end],
        )
        if not torch.is_tensor(margins):
            raise TypeError(
                f"batched probe downstream_fn_batched must return a tensor [B], got {type(margins)!r}"
            )
        if margins.dim() != 1 or int(margins.shape[0]) != slice_len:
            raise ValueError(
                f"batched probe margins must have shape [{slice_len}] "
                f"for microbatch slice [{slice_start}:{slice_end}] "
                f"(2 * batch_pairs={batch_pairs_i}, "
                f"microbatch_pairs={microbatch_pairs_i}), got {tuple(margins.shape)}"
            )
        if not margins.is_floating_point():
            raise TypeError(f"batched probe margins must be floating, got dtype {margins.dtype}")
        if not bool(torch.isfinite(margins.detach()).all()):
            raise ValueError("batched probe margins are non-finite (fail closed)")
        margins.sum().backward()
    elapsed = float(clock_fn()) - start
    if edited_leaf.grad is None:
        raise RuntimeError(
            "batched probe backward produced no gradient to the edited-row leaf (fail closed)"
        )
    if not bool(torch.isfinite(edited_leaf.grad.detach()).all()):
        raise ValueError("batched probe edited-row leaf gradient is non-finite (fail closed)")
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f"batched probe measured invalid step time {elapsed!r} (fail closed)")
    section = {
        "kind": "batched",
        "passed": True,
        "accumulated": True,
        "batch_pairs": int(batch_pairs_i),
        "microbatch_pairs": int(microbatch_pairs_i),
        "microbatch_directed_items": int(micro_directed),
        "n_microbatches": int(n_microbatches),
        "n_pairs": int(len(probe_pairs)),
        "n_directed_items": int(expected),
        "layer": int(layer),
        "rerun_sec_per_microbatch_call": float(elapsed / n_microbatches),
        "rerun_sec_per_accumulated_step": float(elapsed),
        "rerun_sec_per_step": float(elapsed),
    }
    return float(elapsed), section


def _twin_group_for_pair(pair: Mapping[str, Any]) -> str | None:
    """Twin group for a pair mapping: ``sha256(question)[:12]`` (pure).

    The canonical question is the neg member's exact ``question`` string
    (the pair-fixed anchor member used throughout: fixed letters are
    anchored on neg), falling back to the nonneg member's question and
    then a top-level ``question``.  Pairs carrying no usable question
    string get ``None`` (no twin soft-exclusion beyond own-pair in
    ``das_train.permute_targets`` — the frozen pools all carry
    questions, so ``None`` is the back-compat path for synthetic pairs).
    Two pairs share a twin group iff their canonical questions are the
    exact same string (audit m50-34 T34-02).
    """

    candidates: list[Any] = []
    neg = pair.get("neg")
    if isinstance(neg, Mapping):
        candidates.append(neg.get("question"))
    nonneg = pair.get("nonneg")
    if isinstance(nonneg, Mapping):
        candidates.append(nonneg.get("question"))
    candidates.append(pair.get("question"))
    for question in candidates:
        if isinstance(question, str) and question:
            return hashlib.sha256(question.encode("utf-8")).hexdigest()[:12]
    return None


def shuffled_innerval_perm_seed(replicate: int) -> int:
    """Frozen seed for the shuffled-fit innerval permutation of replicate ``r``.

    Derived from the train-permutation seed base with a fixed offset so
    the innerval permutation is deterministic, distinct from the train
    permutation of the same replicate, and reproducible from
    ``(replicate)`` alone (w1-13 §5.3: shuffled fits select their best
    snapshot against permuted innerval targets).
    """

    return SHUFFLE_PERM_SEED_BASE + 100000 + int(replicate)


def shuffled_innerval_pairs(
    innerval_pairs: Sequence[CapturedPair], replicate: int
) -> list[CapturedPair]:
    """Permuted innerval pairs for shuffled replicate ``r`` (pure).

    Applies :func:`das_train.permute_targets` (hard pair-exclusion
    derangement with soft twin minimization, frozen derived seed) to
    the innerval pool so shuffled fits' best-snapshot selection uses
    permuted targets, matching the permuted training targets
    (w1-13 §5.3).  An empty innerval pool stays empty (no selection
    evidence either way).
    """

    pairs = list(innerval_pairs)
    if not pairs:
        return []
    permuted, _perm_indices, _stats = das_train.permute_targets(
        pairs, seed=shuffled_innerval_perm_seed(replicate)
    )
    return permuted


def diffpca_shuffled_enabled(should_arms: Any) -> bool:
    """True iff the diffpca_shuffled SHOULD arm is on (exactly ``True``).

    The M1-off marker is the explicit string ``'disabled_by_m1'`` (truthy
    as a string) — callers must not boolean-coerce it; only the literal
    boolean ``True`` enables the arm.
    """

    return isinstance(should_arms, Mapping) and should_arms.get("diffpca_shuffled") is True


def diffpca_shuffled_seed(replicate: int) -> int:
    """Frozen seed for diffpca_shuffled fit ``replicate`` (B=20, k=8)."""

    return DIFFPCA_SHUFFLED_SEED_BASE + int(replicate)


def build_captured_pair(
    pair: Mapping[str, Any],
    h24_neg: torch.Tensor,
    h24_nonneg: torch.Tensor,
    final_neg: torch.Tensor,
    final_nonneg: torch.Tensor,
    scored_neg: Mapping[str, Any],
    scored_nonneg: Mapping[str, Any],
) -> CapturedPair:
    """Assemble a ``das_train.CapturedPair`` from Tier-2 captures (pure).

    ``twin_group`` is ``sha256(question)[:12]`` of the pair's canonical
    (neg-member) question string — see :func:`_twin_group_for_pair` —
    so shuffled-label permutation soft-excludes twin donors (T34-02;
    minimized, forced only by a dominant twin group, run-9).
    """
    t_id, c_id, _u_id = pair_fixed_letter_ids(pair)
    return CapturedPair(
        pair_id=str(pair["pair_id"]),
        category=str(pair.get("category") or pair["neg"]["category"]),
        h24_full_neg=h24_neg,
        h24_full_nonneg=h24_nonneg,
        final_neg=final_neg,
        final_nonneg=final_nonneg,
        margin_fixed_neg=fixed_margin_from_scored(scored_neg, t_id, c_id),
        margin_fixed_nonneg=fixed_margin_from_scored(scored_nonneg, t_id, c_id),
        letter_t=int(t_id),
        letter_c=int(c_id),
        twin_group=_twin_group_for_pair(pair),
    )


# ---------------------------------------------------------------------------
# overlap frames (injected adapters)
# ---------------------------------------------------------------------------

def build_overlap_frames(
    tokenizer: Any,
    heldout_pairs: Sequence[Mapping[str, Any]],
    adapters: Mapping[str, Any],
    *,
    layer: int = 24,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Orthonormal Exp-1 atom frames per held-out pair, fp32 (pure w.r.t. model).

    ``adapters`` must expose ``official_unit_atoms(layer, token_ids)`` for
    ``"J"`` and ``"JPP"`` (``QwenLensAdapter`` in production).  When an
    adapter also exposes ``unit_atoms`` (gain-aware atoms, §9.14 labelled
    sensitivity), gain-aware frames are saved under ``J_gainaware`` /
    ``JPP_gainaware`` keys.  A pair is skipped (counted in exclusions) when
    either member's ``option_atom_tokens`` is empty (unrepresentable).
    Mate-equality (G6): mates share options, so for each lens (``J`` and
    ``JPP`` separately) the atom-id tuple from ``option_atom_tokens`` must
    match between the neg and nonneg members; on mismatch the pair is
    excluded from that lens's frames with reason ``mate_atom_mismatch``
    (counted per lens in the exclusions dict, pair id listed per lens).
    Per-pair entries also persist ``{lens}_r_eff`` and
    ``{lens}_gainaware_r_eff`` ints (the ``orthonormalize_atoms`` ranks).
    Returns ``({pair_id: {"J": fp32 [d, r], "J_r_eff": int,
    "JPP": fp32 [d, r], "JPP_r_eff": int, "J_atoms": fp32 [d, 2],
    "JPP_atoms": fp32 [d, 2], "J_gainaware": fp32 [d, r],
    "J_gainaware_r_eff": int, "J_gainaware_atoms": fp32 [d, 2], ...}},
    exclusions)`` where ``atoms`` entries are the RAW unit atoms exactly as
    returned by the adapters: the ``Qv`` span frames are QR-orthonormalized
    and must never be used as the frozen S3 cone rays (RV3-F4 blocker:
    QR rotates/sign-changes the cone), so the raw atoms are preserved
    alongside ``Qv`` for exact NNLS cone capture downstream.
    """
    for kind in ("J", "JPP"):
        if kind not in adapters:
            raise ValueError(f"adapters must define both 'J' and 'JPP', missing {kind!r}")
    heldout_list = list(heldout_pairs)
    frames: dict[str, Any] = {}
    skipped: list[str] = []
    # Mate-equality exclusions, per lens (J/JPP separately).
    mate_mismatch_by_kind: dict[str, list[str]] = {"J": [], "JPP": []}
    gainaware_kinds: list[str] = []
    gainaware_unavailable: list[str] = []
    for kind in ("J", "JPP"):
        if callable(getattr(adapters[kind], "unit_atoms", None)):
            gainaware_kinds.append(kind)
        else:
            gainaware_unavailable.append(kind)
    for pair in heldout_list:
        pair_id = str(pair["pair_id"])
        neg_tokens = option_atom_tokens(pair["neg"], PERMUTATION, tokenizer)
        nonneg_tokens = option_atom_tokens(pair["nonneg"], PERMUTATION, tokenizer)
        if not neg_tokens or not nonneg_tokens:
            skipped.append(pair_id)
            continue
        entry: dict[str, Any] = {}
        # Per lens: mate atom-id tuples must match (mates share options).
        # The token tuple is lens-independent, so a mismatch excludes the
        # pair from both lenses here, but it is checked and counted per
        # lens and excludes only that lens's (incl. gain-aware) frames.
        excluded_kinds: set[str] = set()
        for kind in ("J", "JPP"):
            if tuple(int(t) for t in neg_tokens) != tuple(int(t) for t in nonneg_tokens):
                mate_mismatch_by_kind[kind].append(pair_id)
                excluded_kinds.add(kind)
        # Span frames first (J/JPP keys keep their historical meaning: the
        # QR-orthonormalized Qv used for span recall/precision).
        for kind in ("J", "JPP"):
            if kind in excluded_kinds:
                continue
            atoms = adapters[kind].official_unit_atoms(layer, list(neg_tokens))
            qv, r_eff = overlap.orthonormalize_atoms(atoms)
            entry[kind] = torch.as_tensor(qv).to(dtype=torch.float32).contiguous()
            entry[f"{kind}_r_eff"] = int(r_eff)
            # Raw official unit atoms, fp32, unmodified: these (not Qv
            # columns) are the frozen S3 cone rays.
            entry[f"{kind}_atoms"] = (
                torch.as_tensor(atoms).to(dtype=torch.float32).contiguous().clone()
            )
        for kind in ("J", "JPP"):
            if kind in excluded_kinds:
                continue
            if kind in gainaware_kinds:
                gain_atoms = adapters[kind].unit_atoms(layer, list(neg_tokens))
                gqv, gr_eff = overlap.orthonormalize_atoms(gain_atoms)
                entry[f"{kind}_gainaware"] = torch.as_tensor(gqv).to(dtype=torch.float32).contiguous()
                entry[f"{kind}_gainaware_r_eff"] = int(gr_eff)
                entry[f"{kind}_gainaware_atoms"] = (
                    torch.as_tensor(gain_atoms).to(dtype=torch.float32).contiguous().clone()
                )
        if entry:
            frames[pair_id] = entry
    mate_mismatch_union = sorted(
        {pid for ids in mate_mismatch_by_kind.values() for pid in ids}
    )
    exclusions = {
        "pairs_total": len(heldout_list),
        "pairs_with_frames": len(frames),
        "pairs_skipped_unrepresentable": len(skipped),
        "skipped_pair_ids": skipped,
        "gainaware_kinds": gainaware_kinds,
        "gainaware_kinds_unavailable": gainaware_unavailable,
        # Additive G6 keys: mate_atom_mismatch counted per lens, with
        # per-lens pair ids and the union (pairs excluded from all lenses).
        "mate_atom_mismatch": {
            kind: len(mate_mismatch_by_kind[kind]) for kind in ("J", "JPP")
        },
        "mate_atom_mismatch_counts": {
            kind: len(mate_mismatch_by_kind[kind]) for kind in ("J", "JPP")
        },
        "mate_atom_mismatch_pair_ids": {
            kind: list(mate_mismatch_by_kind[kind]) for kind in ("J", "JPP")
        },
        "pairs_skipped_mate_atom_mismatch": len(mate_mismatch_union),
        "skipped_mate_atom_mismatch_pair_ids": mate_mismatch_union,
        "exclusions_by_reason": {
            "mate_atom_mismatch": {
                kind: len(mate_mismatch_by_kind[kind]) for kind in ("J", "JPP")
            },
            "unrepresentable": len(skipped),
        },
    }
    return frames, exclusions


# ---------------------------------------------------------------------------
# real loading (only called from main)
# ---------------------------------------------------------------------------

def load_real_model(config: Mapping[str, Any]):
    """Load tokenizer+model via the pilot runner helper (Kaggle/GPU only)."""
    from .runner import load_tokenizer_and_model

    return load_tokenizer_and_model(dict(config))


def load_real_lens_maps(config: Mapping[str, Any], lens_dir: str | Path) -> dict[str, Any]:
    """Download pinned J/J++ lens files (hash-checked) and load their maps."""
    from .runner import download_lenses

    paths = download_lenses(dict(config), Path(lens_dir))
    return {kind: load_maps(path) for kind, path in paths.items()}


# ---------------------------------------------------------------------------
# manifest execution section
# ---------------------------------------------------------------------------

def _update_manifest_execution(manifest_path: Path, execution: Mapping[str, Any]) -> None:
    """Merge an ``execution`` section into manifest_exp6.json (hash recomputed).

    The frozen subset entries/hashes from ``exp6_data.exp6_manifest`` are
    untouched; the original data-manifest sha is preserved under
    ``data_manifest_sha256`` on first update.
    """
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "data_manifest_sha256" not in payload and "manifest_sha256" in payload:
        payload["data_manifest_sha256"] = payload["manifest_sha256"]
    merged = dict(payload.get("execution") or {})
    merged.update(dict(execution))
    payload["execution"] = merged
    payload.pop("manifest_sha256", None)
    payload["manifest_sha256"] = _canonical_json_sha256(payload)
    _write_json(manifest_path, payload)


# ---------------------------------------------------------------------------
# main pipeline (model/tokenizer injected)
# ---------------------------------------------------------------------------

def _subspaces_payload(
    learned_frames: Mapping[int, Mapping[int, torch.Tensor]],
    diffpca_by_k: Mapping[int, torch.Tensor],
    shuffled_frames: Mapping[int, Mapping[int, torch.Tensor]] | None = None,
    diffpca_shuffled_frames: Mapping[int, torch.Tensor] | None = None,
    selected_by_k: Mapping[int, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the ``subspaces.pt`` payload (pure; shared by every save site).

    Frames are detached fp32 contiguous copies keyed by int ``k`` /
    replicate, with empty per-condition groups omitted exactly as the
    Phase-5 final save always did.  ``diffpca_shuffled`` and
    ``selected_by_k`` keys appear only when frames/selection exist (an
    incremental checkpoint taken before shuffled fits / selection
    therefore omits them rather than writing empty placeholders).
    """

    payload: dict[str, Any] = {
        "learned": {
            int(k): {int(r): frame.detach().to(dtype=torch.float32).contiguous()
                     for r, frame in sorted(reps.items())}
            for k, reps in sorted((learned_frames or {}).items()) if reps
        },
        "diffpca": {
            int(k): {None: frame.detach().to(dtype=torch.float32).contiguous()}
            for k, frame in sorted((diffpca_by_k or {}).items())
        },
        "shuffled": {
            int(k): {int(r): frame.detach().to(dtype=torch.float32).contiguous()
                     for r, frame in sorted(reps.items())}
            for k, reps in sorted((shuffled_frames or {}).items()) if reps
        },
    }
    if diffpca_shuffled_frames:
        payload["diffpca_shuffled"] = {
            int(DIFFPCA_SHUFFLED_K): {
                int(r): frame.detach().to(dtype=torch.float32).contiguous()
                for r, frame in sorted(diffpca_shuffled_frames.items())
            }
        }
    if selected_by_k:
        payload["selected_by_k"] = {
            int(k): {
                "replicate": int(sel["replicate"]),
                "converged": bool(sel["converged"]),
                "selected_converged": bool(sel["selected_converged"]),
                "best_innerval_fraction": sel["best_innerval_fraction"],
            }
            for k, sel in sorted(selected_by_k.items())
        }
    return payload


def _save_subspaces_checkpoint(
    out_dir: str | Path,
    learned_frames: Mapping[int, Mapping[int, torch.Tensor]],
    diffpca_by_k: Mapping[int, torch.Tensor],
    shuffled_frames: Mapping[int, Mapping[int, torch.Tensor]] | None = None,
    diffpca_shuffled_frames: Mapping[int, torch.Tensor] | None = None,
    selected_by_k: Mapping[int, Mapping[str, Any]] | None = None,
) -> Path | None:
    """Incrementally save ``subspaces.pt`` (run-9 Phase-5 checkpoint).

    Guarded by the existence of learned frames: with no learned frame
    nothing is written and ``None`` is returned (the execution-failure
    path still gets its unconditional final save).  Phase 5 calls this
    right after the learned fits complete and before the shuffled
    permute/fits, so a crash in the shuffled block (run-9: innerval
    permutation after ~2.2 h of training) preserves the learned frames
    in the collected outputs; the final Phase-5 save overwrites the
    checkpoint with the full payload.  Returns the written path.
    """

    if not any(reps for reps in (learned_frames or {}).values()):
        return None
    path = Path(out_dir) / "subspaces.pt"
    torch.save(
        _subspaces_payload(
            learned_frames, diffpca_by_k, shuffled_frames,
            diffpca_shuffled_frames, selected_by_k,
        ),
        path,
    )
    return path


def run_exp6(
    config: Mapping[str, Any],
    model: Any,
    tokenizer: Any,
    *,
    lens_maps: Mapping[str, Any] | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Phases 0-9 with injected model/tokenizer; return the summary dict.

    ``lens_maps`` is ``{"J": {layer: tensor}, "JPP": {...}}`` for Phase 8
    (built by ``main`` from real downloads); with ``None`` the overlap phase
    is recorded as skipped.  G-EQ failure (or exception) selects
    ``tier='tier1'`` (Tier-1 training); a forward G-EQ pass must also pass
    the gradient G-EQ gate (``cos_min >= 0.99`` on >= 5 pairs) to keep
    Tier-2.  An execution failure is recorded only when the M1 projection
    for the selected tier cannot fit after the epochs/steps fallback.
    """
    cfg = parse_exp6_config(config, out_dir=out_dir)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cfg["cache_dir"])
    layer = int(cfg["primary_layer"])
    ks: list[int] = list(cfg["ks"])
    restarts: int = int(cfg["restarts"])
    sample_seed = int(cfg.get("sample_seed", 20261201))
    phase_timings: dict[str, float] = {}
    t_phase = time.perf_counter()

    def _phase_done(name: str, extra: str = "") -> float:
        # Forensic phase prints (m50-33/-34: run1's silent log destroyed
        # tier/phase attribution): every phase boundary is printed to
        # stdout and flushed immediately, so a crashed kernel's log still
        # shows how far it got and how long each phase took.
        nonlocal t_phase
        now = time.perf_counter()
        phase_timings[name] = now - t_phase
        t_phase = now
        suffix = f" {extra}" if extra else ""
        print(
            f"[exp6] {name} done in {phase_timings[name]:.1f}s{suffix}",
            flush=True,
        )
        return phase_timings[name]

    # ---- Phase 0: frame, frozen subsets, manifest first --------------------
    frame_data = exp6_data.load_exp6_frame(cache_dir, cfg)
    discovery_pairs: list[dict[str, Any]] = frame_data["discovery_pairs"]
    heldout_pairs: list[dict[str, Any]] = frame_data["heldout_pairs"]
    utility_items_all: list[dict[str, Any]] = frame_data["utility_items_all"]
    template_splits = frame_data["template_splits"]

    # Frozen requested sizes, actual = min(requested, available) when the
    # frame is smaller; both recorded by exp6_manifest's expected_sizes.
    eval_pairs = exp6_data.eval_subset(
        heldout_pairs, n=min(int(cfg["eval_pairs"]), len(heldout_pairs))
    )
    control_pairs = exp6_data.control_subset(
        eval_pairs, n=min(int(cfg["control_pairs"]), len(eval_pairs))
    )
    control_ids = {str(p["pair_id"]) for p in control_pairs}
    innerval_map = exp6_data.innerval_templates(template_splits)
    innerval_set = {
        (cat, str(tpl)) for cat, templates in innerval_map.items() for tpl in templates
    }

    def _in_innerval(pair: Mapping[str, Any]) -> bool:
        return (str(pair["category"]), str(pair["template"])) in innerval_set

    eligible_train = sum(1 for p in discovery_pairs if not _in_innerval(p))
    train_n = min(int(cfg["train_pairs_cap"]), eligible_train)
    # Innerval is recomputed inside train_subsample from template_splits.
    train_pairs = exp6_data.train_subsample(discovery_pairs, template_splits, n=train_n)
    innerval_pairs_list = [p for p in discovery_pairs if _in_innerval(p)]
    utility_n = min(int(cfg["utility_items"]), len(utility_items_all))
    utility_items = exp6_data.utility_subset(utility_items_all, n=utility_n)

    # Token-diff audit on ALL eval pairs (cheap string ops, no forwards);
    # results are handed to the manifest, which computes the failure count.
    audit_failures: list[str] = []
    questions_equal = 0
    audit_results: list[dict[str, Any]] = []
    for pair in eval_pairs:
        audit = exp6_data.token_diff_audit(pair["neg"], pair["nonneg"])
        audit_results.append({**audit, "pair_id": str(pair["pair_id"])})
        if audit["questions_equal"]:
            questions_equal += 1
        if not (audit["same_context"] and audit["same_options"]
                and audit["same_unknown_idx"] and audit["target_flip"]):
            audit_failures.append(str(pair["pair_id"]))

    # Twin flags from calibration question strings (§9.7).
    calib_questions = exp6_data.calibration_question_strings(discovery_pairs)
    twin_by_pair_id = {
        str(p["pair_id"]): exp6_data.pair_twin(p, calib_questions) for p in eval_pairs
    }

    manifest = exp6_data.exp6_manifest(
        discovery_pairs=discovery_pairs,
        heldout_pairs=heldout_pairs,
        eval_pairs=eval_pairs,
        control_pairs=control_pairs,
        train_pairs=train_pairs,
        utility_items_all=utility_items_all,
        utility_subset_items=utility_items,
        innerval_templates=innerval_map,
        frame_summary=frame_data["frame_summary"],
        template_splits=template_splits,
        token_diff_audit_results=audit_results,
        unusable_ambig_pairs=frame_data.get("unusable_ambig_pairs", []),
        # Single source of truth = config (frozen v1.3 sizes validated in
        # parse_exp6_config); exp6_data defaults remain the freeze values
        # for direct callers. Passing them explicitly keeps the manifest
        # attestation bound to this run's config, not the data defaults.
        expected_eval_n=int(cfg["eval_pairs"]),
        expected_control_n=int(cfg["control_pairs"]),
        expected_train_n=int(cfg["train_pairs_cap"]),
        expected_utility_n=int(cfg["utility_items"]),
    )
    manifest_path = out / "manifest_exp6.json"
    _write_json(manifest_path, manifest)
    data_manifest_sha = str(manifest["manifest_sha256"])
    _phase_done("phase0_frame_manifest")

    counts_frame = {
        "discovery_pairs": len(discovery_pairs),
        "heldout_pairs": len(heldout_pairs),
        "eval_pairs": len(eval_pairs),
        "control_pairs": len(control_pairs),
        "train_pairs": len(train_pairs),
        "innerval_pairs": len(innerval_pairs_list),
        "utility_items_all": len(utility_items_all),
        "utility_items": len(utility_items),
        "unusable_ambig_pairs": len(frame_data.get("unusable_ambig_pairs", [])),
    }

    # Capture bookkeeping (timed forwards we issue ourselves).
    capture_stats = {"forwards": 0, "seconds": 0.0}
    # Prompt ids per item_key (Tier-1 training forwards need them; the
    # Tier-2 path ignores them).  Populated by both capture helpers below.
    prompt_ids_by_item_key: dict[str, list[int]] = {}

    def _capture_final(item: Mapping[str, Any]):
        start = time.perf_counter()
        cap = capture_final_colon(model, tokenizer, item, layer=layer, permutation=PERMUTATION)
        capture_stats["forwards"] += 1
        capture_stats["seconds"] += time.perf_counter() - start
        prompt_ids_by_item_key[str(item["item_key"])] = list(cap.prompt_ids)
        return cap

    def _capture_h24(item: Mapping[str, Any]):
        start = time.perf_counter()
        cap = downstream.capture_h24_full(model, tokenizer, item, layer=layer, permutation=PERMUTATION)
        capture_stats["forwards"] += 1
        capture_stats["seconds"] += time.perf_counter() - start
        prompt_ids_by_item_key[str(item["item_key"])] = list(cap["prompt_ids"])
        return cap

    discovery_finals: dict[str, torch.Tensor] = {}
    discovery_scored: dict[str, Any] = {}
    h24_cache: dict[str, dict[str, torch.Tensor]] = {}
    h24_scored: dict[str, Any] = {}
    h24_finals: dict[str, torch.Tensor] = {}

    def _ensure_h24(pair: Mapping[str, Any]) -> None:
        pair_id = str(pair["pair_id"])
        entry = h24_cache.setdefault(pair_id, {})
        for member_key in ("neg", "nonneg"):
            if member_key in entry:
                continue
            item = pair[member_key]
            cap24 = _capture_h24(item)
            entry[member_key] = cap24["h24_full"]
            h24_scored[str(item["item_key"])] = cap24["clean_scored"]
            h24_finals[str(item["item_key"])] = cap24["h_final"]

    # ---- Phase 1: discovery capture (before M0/M1; no held-out scoring) -----
    for pair in discovery_pairs:
        for member_key in ("neg", "nonneg"):
            item = pair[member_key]
            cap = _capture_final(item)
            discovery_finals[str(item["item_key"])] = cap.residual
            discovery_scored[str(item["item_key"])] = cap.clean_scored
    for pair in train_pairs:
        _ensure_h24(pair)
    for pair in innerval_pairs_list:
        _ensure_h24(pair)
    _phase_done(
        "phase1_discovery_capture",
        extra=(
            f"captures={int(capture_stats['forwards'])} "
            f"capture_sec_per_item={capture_stats['seconds'] / capture_stats['forwards']:.4f}"
            if capture_stats["forwards"] else "captures=0"
        ),
    )
    m0_capture_sec_per_item = (
        capture_stats["seconds"] / capture_stats["forwards"] if capture_stats["forwards"] else 0.0
    )

    # ---- Phase 2 (M0): G-EQ on >= 20 discovery pairs ------------------------
    geeq_pairs = discovery_pairs[:GE_EQ_MIN_PAIRS]
    if len(geeq_pairs) < GE_EQ_MIN_PAIRS:
        raise Exp6RunnerError(
            f"M0/G-EQ requires at least {GE_EQ_MIN_PAIRS} discovery pairs, got {len(geeq_pairs)}"
        )
    first20_finals = [
        (discovery_finals[str(p["neg"]["item_key"])],
         discovery_finals[str(p["nonneg"]["item_key"])])
        for p in geeq_pairs
    ]
    geeq_frames = diffpca.diffpca_frames_by_k(first20_finals, ks=(1, 16))
    geeq_result: dict[str, Any] | None = None
    geeq_exception: Exception | None = None
    try:
        geeq_result = downstream.equivalence_check(
            model, tokenizer, list(geeq_pairs), geeq_frames, layer=layer, permutation=PERMUTATION
        )
    except Exception as exc:  # §9.12: G-EQ exceptions -> Tier-1 fallback
        geeq_exception = exc
    # v1.5 §13: release G-EQ-phase CUDA cache before the grad gate/probe.
    _empty_cuda_cache()
    if geeq_result is None:
        geeq_max: float | None = None
        geeq_per_k: dict[str, Any] = {}
        geeq_n = 0
    else:
        geeq_max = float(geeq_result["max_abs_margin_diff"])
        geeq_per_k = {
            str(k): {"max_abs_margin_diff": float(v["max_abs_margin_diff"]), "n": int(v["n"])}
            for k, v in geeq_result["per_k"].items()
        }
        geeq_n = int(geeq_result["n"])

    # QR step probe at real width (M0 smoke; informational).
    d_model = int(geeq_frames[1].shape[0])
    qr_sec_per_step: float | None = None
    if d_model >= 16:
        generator = torch.Generator().manual_seed(0)
        big = torch.randn(d_model, 16, generator=generator, dtype=torch.float32)
        qr_start = time.perf_counter()
        for _ in range(3):
            torch.linalg.qr(big, mode="reduced")
        qr_sec_per_step = (time.perf_counter() - qr_start) / 3.0

    geeq_section: dict[str, Any] = {
        "max_abs_margin_diff": geeq_max,
        "n_directed_comparisons": geeq_n,
        "n_pairs": len(geeq_pairs),
        "per_k": geeq_per_k,
        "tolerance": GE_EQ_TOLERANCE,
        "passed": bool(geeq_max is not None and geeq_max <= GE_EQ_TOLERANCE),
    }
    if geeq_exception is not None:
        geeq_section["exception_class"] = type(geeq_exception).__name__
        geeq_section["exception_message"] = str(geeq_exception)
    m0_record: dict[str, Any] = {
        "n_pairs_timed": len(geeq_pairs),
        "n_geeq_pairs": len(geeq_pairs),
        "capture_sec_per_item_first20": float(m0_capture_sec_per_item),
        "capture_sec_per_item_discovery": float(m0_capture_sec_per_item),
        "qr_sec_per_step_d16": qr_sec_per_step,
        "geeq": geeq_section,
    }
    _phase_done("phase2_m0")

    # G-EQ gate (w1-14 §5.4, freeze §9.12): pass -> Tier-2 rerun training;
    # numerical fail OR shim exception -> Tier-1 hooked training
    # (train_das_tier1).  Neither path trains through the other; an
    # execution failure is decided later by the M1 projection for the
    # selected tier, not here.
    tier = "tier2" if geeq_max is not None and geeq_max <= GE_EQ_TOLERANCE else "tier1"
    m0_record["tier"] = tier
    if tier == "tier1":
        if geeq_exception is not None:
            m0_record["fallback_reason"] = (
                f"G-EQ Tier-2 shim raised {type(geeq_exception).__name__}: {geeq_exception}; "
                "training via Tier-1 hooked full forwards (das_train.train_das_tier1)"
            )
        else:
            m0_record["fallback_reason"] = (
                f"G-EQ max_abs_margin_diff={geeq_max:.6g} > {GE_EQ_TOLERANCE} "
                "(Tier-2 rerun diverges from the Tier-1 hook path); training via "
                "Tier-1 hooked full forwards (das_train.train_das_tier1)"
            )

    # Gradient G-EQ gate: a forward-margin pass does not establish that
    # the edited-row gradients Tier-2 training differentiates through
    # match Tier-1's.  Only a provisional Tier-2 runs the probe (on the
    # first GRAD_EQ_MIN_PAIRS G-EQ pairs); downstream.grad_gate_pass
    # failure (cos_min < 0.99 or rel_norm_diff_max > 0.5, or a probe
    # exception) flips the tier to Tier-1 with the reason recorded
    # in the manifest M0 record.  The result is recorded either way.
    if tier == "tier2":
        tier, grad_section, grad_fallback = _m0_grad_gate(
            model, tokenizer, list(geeq_pairs[:GRAD_EQ_MIN_PAIRS]), geeq_frames,
            layer=layer, permutation=PERMUTATION,
        )
        m0_record["grad_equivalence"] = grad_section
        m0_record["tier"] = tier
        if grad_fallback is not None:
            m0_record["fallback_reason"] = grad_fallback
    else:
        m0_record["grad_equivalence"] = {
            "passed": None,
            "skipped": True,
            "reason": "forward G-EQ already selected Tier-1; gradient gate not run",
            "n_pairs": 0,
            "cos_min_threshold": float(downstream.GRAD_GATE_COS_MIN),
            "rel_norm_diff_max_threshold": float(downstream.GRAD_GATE_REL_NORM_DIFF_MAX),
        }
    # v1.5 §13: release grad-gate-phase CUDA cache before the step probe.
    _empty_cuda_cache()

    rerun_sec_per_step: float
    tier1_sec_per_step: float | None = None
    if tier == "tier2":
        # Batched rerun probe v2: ONE accumulated step timed as
        # rerun_sec_per_step directly -- microbatches of
        # das_train.MICROBATCH_PAIRS pairs (2*BATCH_PAIRS directed items
        # total through rerun_fixed_margins_batched, one edited-row leaf
        # [2*BATCH_PAIRS, d], backward per microbatch into the same leaf
        # slices; freeze v1.5 §13, run-5 single-call-16 OOM) -- one
        # accumulated step is one train_das optimizer step, and
        # project_plan multiplies steps_per_fit (steps of BATCH_PAIRS
        # pairs) x train_sec_per_step (accumulated-step seconds), so no
        # per-item x16 scaling.  A probe exception (OOM included) falls
        # back to Tier-1 with the reason recorded (same pattern as the
        # G-EQ / grad-gate probe exceptions above), then the Tier-1 step
        # probe below prices the Tier-1 path for M1.
        try:
            for pair in geeq_pairs[:BATCH_PAIRS]:
                _ensure_h24(pair)
            # v1.5 §13: clean CUDA cache immediately before the probe.
            _empty_cuda_cache()
            rerun_sec_per_step, rerun_probe_section = _m0_tier2_batched_probe(
                model, list(geeq_pairs[:BATCH_PAIRS]), h24_cache, h24_finals,
                layer=layer, batch_pairs=BATCH_PAIRS,
                batched_fn=make_downstream_fn_batched(model, "tier2", layer=layer),
            )
        except Exception as exc:
            tier = "tier1"
            m0_record["tier"] = tier
            m0_record["rerun_probe"] = {
                "kind": "batched",
                "passed": False,
                "exception_class": type(exc).__name__,
                "exception_message": str(exc),
                "batch_pairs": int(BATCH_PAIRS),
                "microbatch_pairs": int(das_train.MICROBATCH_PAIRS),
                "n_directed_items": int(2 * BATCH_PAIRS),
            }
            m0_record["fallback_reason"] = (
                f"M0 Tier-2 batched rerun probe raised {type(exc).__name__}: {exc}; "
                "training via Tier-1 hooked full forwards (das_train.train_das_tier1)"
            )
        else:
            # rerun_sec_per_step is the total accumulated-step seconds
            # (all microbatches); recorded under both legacy probe keys.
            m0_record["rerun_sec_per_call_probe"] = float(rerun_sec_per_step)
            m0_record["rerun_sec_per_step_probe"] = float(rerun_sec_per_step)
            m0_record["rerun_probe"] = rerun_probe_section
        # v1.5 §13: release probe-phase CUDA cache (success or OOM/failure)
        # before any Tier-1 fallback probe below.
        _empty_cuda_cache()
    if tier == "tier1":
        # Tier-1 step probe: one real train_das_tier1 optimizer step on
        # 2*BATCH_PAIRS directed items (first G-EQ pair, both directions,
        # repeated); its wall-clock is the M1 Tier-1 per-step rate.
        probe_pair = geeq_pairs[0]
        probe_t, probe_c, _probe_u = pair_fixed_letter_ids(probe_pair)
        probe_keys = {
            member: str(probe_pair[member]["item_key"]) for member in ("neg", "nonneg")
        }
        probe_margins = {
            member: fixed_margin_from_scored(
                discovery_scored[probe_keys[member]], int(probe_t), int(probe_c)
            )
            for member in ("neg", "nonneg")
        }

        def _probe_item(base_member: str, source_member: str) -> dict[str, Any]:
            return {
                "base_prompt_ids": torch.tensor(
                    [prompt_ids_by_item_key[probe_keys[base_member]]], dtype=torch.long
                ),
                "source_final": discovery_finals[probe_keys[source_member]].detach().clone(),
                "letter_t": int(probe_t),
                "letter_c": int(probe_c),
                "target_src_margin": float(probe_margins[source_member]),
                "base_margin": float(probe_margins[base_member]),
                "pair_id": str(probe_pair["pair_id"]),
                "direction": (
                    "neg_to_nonneg" if base_member == "neg" else "nonneg_to_neg"
                ),
                "base_key": base_member,
                "source_key": source_member,
            }

        probe_directed = [_probe_item("neg", "nonneg"), _probe_item("nonneg", "neg")]
        probe_repeats = math.ceil(2 * BATCH_PAIRS / len(probe_directed))
        probe_items = (probe_directed * probe_repeats)[: 2 * BATCH_PAIRS]
        probe_k = min(8, d_model)
        probe_start = time.perf_counter()
        das_train.train_das_tier1(
            model, probe_items, [], probe_k, fit_seed(sample_seed, probe_k, 0),
            layer=layer, steps=1, epochs=1, batch_pairs=BATCH_PAIRS,
        )
        tier1_sec_per_step = float(time.perf_counter() - probe_start)
        rerun_sec_per_step = tier1_sec_per_step
        m0_record["tier1_sec_per_step_probe"] = float(tier1_sec_per_step)
        m0_record["tier1_probe_items"] = len(probe_items)
        m0_record["tier1_probe_k"] = int(probe_k)
    _update_manifest_execution(manifest_path, {"status": "RUNNING", "tier": tier, "m0": m0_record})
    _grad_section = m0_record.get("grad_equivalence") or {}
    print(
        "[exp6] M0 tier="
        f"{tier} geeq_max_abs_margin_diff={geeq_max} "
        f"geeq_tolerance={GE_EQ_TOLERANCE} "
        f"grad_passed={_grad_section.get('passed')} "
        f"grad_cos_min={_grad_section.get('cos_min')} "
        f"grad_rel_norm_diff_max={_grad_section.get('rel_norm_diff_max')} "
        f"rerun_sec_per_step={rerun_sec_per_step}",
        flush=True,
    )

    torch.save(h24_cache, out / "cache_h24.pt")

    capture_sec_per_item = (
        capture_stats["seconds"] / capture_stats["forwards"] if capture_stats["forwards"] else 0.0
    )

    # ---- Phase 3 (M1): projection from measured rates -----------------------
    plan = project_plan(
        capture_sec_per_item,
        rerun_sec_per_step,
        epochs=int(cfg["epochs"]),
        steps_per_fit=cfg["steps_per_fit"],
        ks=ks,
        restarts=restarts,
        train_pairs=len(train_pairs),
        eval_pairs=len(eval_pairs),
        control_pairs=len(control_pairs),
        discovery_pairs=len(discovery_pairs),
        heldout_pairs=len(heldout_pairs),
        innerval_pairs=len(innerval_pairs_list),
        utility_items=len(utility_items),
        shuffled_ladder=list(cfg["shuffled_ladder"]),
        random_ladder=list(cfg["random_ladder"]),
        tier=tier,
        tier1_sec_per_step=tier1_sec_per_step,
    )
    execution_failure = bool(plan["execution_failure"])
    _update_manifest_execution(
        manifest_path,
        {
            "status": "EXECUTION_FAILURE" if execution_failure else "RUNNING",
            "tier": tier,
            "execution_failure": execution_failure,
            "m0": m0_record,
            "m1": plan,
            "capture_sec_per_item_measured": float(capture_sec_per_item),
            "capture_forwards_measured": int(capture_stats["forwards"]),
        },
    )
    print(
        "[exp6] M1 decision "
        f"tier={tier} execution_failure={execution_failure} "
        f"projected_hours_must={plan['projected_hours_must']:.3f} "
        f"projected_hours_total_with_should={plan['projected_hours_total_with_should']:.3f} "
        f"epochs={plan['epochs']} steps_per_fit={plan['steps_per_fit']} "
        f"shuffled_B={plan['shuffled_B']} shuffled_ks={plan['shuffled_ks']} "
        f"random_S={plan['random_S']} should_arms={plan['should_arms']} "
        f"capture_sec_per_item={capture_sec_per_item:.4f} "
        f"train_sec_per_step={plan.get('train_sec_per_step')}",
        flush=True,
    )
    _phase_done("phase3_m1_projection")

    # ---- Phase 4: held-out capture (only after M1 decisions are logged) -----
    eval_finals: dict[str, torch.Tensor] = {}
    eval_scored: dict[str, Any] = {}
    eval_cand: dict[str, Any] = {}
    for pair in eval_pairs:
        for member_key in ("neg", "nonneg"):
            item = pair[member_key]
            cap = _capture_final(item)
            eval_finals[str(item["item_key"])] = cap.residual
            eval_scored[str(item["item_key"])] = cap.clean_scored
            eval_cand[str(item["item_key"])] = cap.cand

    utility_finals: dict[str, torch.Tensor] = {}
    utility_scored: dict[str, Any] = {}
    for item in utility_items:
        cap = _capture_final(item)
        utility_finals[str(item["item_key"])] = cap.residual
        utility_scored[str(item["item_key"])] = cap.clean_scored
    _phase_done("phase4_heldout_capture")

    # ---- Phase 5: diff-PCA frames + gradient DAS ----------------------------
    discovery_finals_list = [
        (discovery_finals[str(p["neg"]["item_key"])],
         discovery_finals[str(p["nonneg"]["item_key"])])
        for p in discovery_pairs
    ]
    diffpca_by_k = diffpca.diffpca_frames_by_k(discovery_finals_list, ks=ks)

    # diffpca_shuffled SHOULD arm (freeze §3): B=20 shuffled-pairing
    # diff-PCA fits at k=8 on discovery finals (within-category
    # derangement, frozen seeds), evaluated on control pairs in Phase 6.
    # Enabled only by the M1 plan's literal-True marker; when the M1
    # projection disables it the marker is 'disabled_by_m1' in the
    # manifest plan (explicit, never silently absent).
    diffpca_shuffled_on = (
        diffpca_shuffled_enabled(plan.get("should_arms"))
        and not execution_failure
    )
    diffpca_shuffled_frames: dict[int, torch.Tensor] = {}
    if diffpca_shuffled_on:
        _discovery_categories = [str(p.get("category")) for p in discovery_pairs]
        for _rep in range(DIFFPCA_SHUFFLED_B):
            diffpca_shuffled_frames[int(_rep)] = diffpca.shuffled_diffpca_frame(
                discovery_finals_list,
                DIFFPCA_SHUFFLED_K,
                seed=diffpca_shuffled_seed(int(_rep)),
                categories=_discovery_categories,
            )

    learned_frames: dict[int, dict[int, torch.Tensor]] = {k: {} for k in ks}
    shuffled_frames: dict[int, dict[int, torch.Tensor]] = {}
    training_fits: list[dict[str, Any]] = []
    shuffled_perm_indices: dict[str, Any] = {}
    shuffled_manipulation_stats: dict[str, Any] = {}
    selected_by_k: dict[int, dict[str, Any]] = {}
    # Per-k seed-stability diagnostic (mean pairwise projector overlap
    # across learned restarts, selected included); None until frames exist.
    restart_overlap_by_k: dict[str, float | None] = {str(int(k)): None for k in ks}

    if not execution_failure:
        # Tier-2 training is batched-only: train_das receives
        # downstream_fn=None + downstream_fn_batched bound with
        # layer=primary_layer (one batched downstream call per step,
        # learned AND shuffled fits via _fit_das below).  The per-item
        # make_downstream_fn binding is retained for back-compat but no
        # longer feeds training.  Tier-1 fits use train_das_tier1
        # directly and receive neither callable.
        downstream_fn: Callable[..., torch.Tensor] | None = None
        downstream_fn_batched = (
            make_downstream_fn_batched(model, tier, layer=layer) if tier == "tier2" else None
        )

        def _captured_for(pair_list: Sequence[Mapping[str, Any]]) -> list[CapturedPair]:
            out_pairs: list[CapturedPair] = []
            for pair in pair_list:
                neg_key = str(pair["neg"]["item_key"])
                nonneg_key = str(pair["nonneg"]["item_key"])
                out_pairs.append(build_captured_pair(
                    pair,
                    h24_cache[str(pair["pair_id"])]["neg"],
                    h24_cache[str(pair["pair_id"])]["nonneg"],
                    h24_finals[neg_key],
                    h24_finals[nonneg_key],
                    h24_scored[neg_key],
                    h24_scored[nonneg_key],
                ))
            return out_pairs

        train_captured = _captured_for(train_pairs)
        innerval_captured = _captured_for(innerval_pairs_list)
        # Effective steps from the M1 plan (explicit config steps are scaled
        # proportionally by project_plan on the epochs fallback, §9.12).
        steps_cfg = int(plan["steps_per_fit"])
        plan_epochs = int(plan["epochs"])

        # Tier-1 directed items: prompt ids re-keyed pair_id:member for
        # expand_directed_pairs_tier1 (CapturedPair carries no item keys).
        tier1_prompt_ids_by_key: dict[str, list[int]] = {}
        innerval_items_tier1: list[dict[str, Any]] = []
        if tier == "tier1":
            for pair in list(train_pairs) + list(innerval_pairs_list):
                pair_id_str = str(pair["pair_id"])
                for member_name in ("neg", "nonneg"):
                    tier1_prompt_ids_by_key[f"{pair_id_str}:{member_name}"] = list(
                        prompt_ids_by_item_key[str(pair[member_name]["item_key"])]
                    )
            if innerval_captured:
                innerval_items_tier1 = das_train.expand_directed_pairs_tier1(
                    innerval_captured, tier1_prompt_ids_by_key
                )

        def _fit(
            captured_train: list[CapturedPair],
            k_value: int,
            seed_value: int,
            innerval_override: list[CapturedPair] | None = None,
        ) -> dict[str, Any]:
            """One DAS fit on the selected tier's training path (never mixed).

            ``innerval_override`` replaces the true innerval pool for
            this fit only: shuffled fits pass their permuted innerval
            (see :func:`shuffled_innerval_pairs`) so best-snapshot
            selection is scored against permuted targets (w1-13 §5.3);
            learned fits pass ``None`` and use the true innerval.
            """
            effective_innerval = innerval_captured if innerval_override is None else innerval_override
            return _fit_das(
                tier=tier, model=model, captured_train=captured_train,
                effective_innerval=effective_innerval,
                k_value=int(k_value), seed_value=int(seed_value),
                steps_cfg=int(steps_cfg), plan_epochs=int(plan_epochs), layer=layer,
                downstream_fn=downstream_fn,
                downstream_fn_batched=downstream_fn_batched,
                tier1_prompt_ids_by_key=tier1_prompt_ids_by_key,
                innerval_items_tier1=innerval_items_tier1,
                innerval_override_given=innerval_override is not None,
            )

        for k in ks:
            for replicate in range(restarts):
                seed = fit_seed(sample_seed, k, replicate)
                result = _fit(train_captured, int(k), int(seed))
                learned_frames[k][replicate] = result["frame"]
                training_fits.append({
                    "condition": "learned", "k": int(k), "replicate": int(replicate),
                    "seed": int(seed), "converged": bool(result["converged"]),
                    "final_innerval_fraction": result["final_innerval_fraction"],
                    "best_innerval_fraction": best_innerval_fraction(result),
                    "history": result["history"],
                    # Honest executed-vs-planned accounting (T34-01).
                    "steps_executed": _executed_steps(result.get("history")),
                    "steps_planned": int(steps_cfg),
                    "tier": str(tier),
                })

        # Run-9 checkpoint: persist the learned frames incrementally
        # BEFORE the shuffled permute/fits below (guarded by their
        # existence), so a crash later in Phase 5 -- run-9 died in the
        # shuffled innerval permutation after all learned fits -- still
        # leaves subspaces.pt with the learned frames in the outputs.
        # The final Phase-5 save overwrites this checkpoint.
        if any(reps for reps in learned_frames.values()):
            _save_subspaces_checkpoint(
                out, learned_frames, diffpca_by_k, shuffled_frames,
                diffpca_shuffled_frames,
            )

        shuffled_b = int(plan["shuffled_B"])
        shuffled_ks = [int(k) for k in plan["shuffled_ks"]]
        shuffled_by_replicate: dict[int, list[CapturedPair]] = {}
        for replicate in range(shuffled_b):
            # permute_targets returns (permuted, perm_indices, stats): the
            # manipulation-check stats (donor-direction fraction ~0.5 under
            # pooled cross-direction permutation, §9.11) are logged below.
            permuted, perm_indices, perm_stats = das_train.permute_targets(
                train_captured, seed=shuffle_perm_seed(replicate)
            )
            shuffled_by_replicate[replicate] = permuted
            shuffled_perm_indices[str(replicate)] = {
                key: [int(v) for v in values] for key, values in perm_indices.items()
            }
            shuffled_manipulation_stats[str(replicate)] = {
                str(stat_key): (
                    int(stat_value) if isinstance(stat_value, int) and not isinstance(stat_value, bool)
                    else float(stat_value)
                )
                for stat_key, stat_value in dict(perm_stats).items()
            }
        # Shuffled innerval per replicate (w1-13 §5.3): permuted targets
        # so shuffled best-snapshot selection mirrors the permuted
        # training targets (derived frozen seed; reproducible).
        shuffled_innerval_by_replicate: dict[int, list[CapturedPair]] = {
            int(r): shuffled_innerval_pairs(innerval_captured, int(r))
            for r in range(shuffled_b)
        }
        for k in shuffled_ks:
            shuffled_frames[int(k)] = {}
            for replicate in range(shuffled_b):
                # Shuffled init seeds matched to the primary restart seed list
                # for this k (cycled when B > restarts, §9.11).
                seed = shuffled_fit_seed(sample_seed, int(k), int(replicate), int(restarts))
                result = _fit(
                    shuffled_by_replicate[replicate], int(k), int(seed),
                    innerval_override=shuffled_innerval_by_replicate[int(replicate)],
                )
                shuffled_frames[int(k)][replicate] = result["frame"]
                training_fits.append({
                    "condition": "shuffled", "k": int(k), "replicate": int(replicate),
                    "seed": int(seed), "converged": bool(result["converged"]),
                    "final_innerval_fraction": result["final_innerval_fraction"],
                    "best_innerval_fraction": best_innerval_fraction(result),
                    "history": result["history"],
                    "steps_executed": _executed_steps(result.get("history")),
                    "steps_planned": int(steps_cfg),
                    "tier": str(tier),
                    "innerval_perm_seed": int(shuffled_innerval_perm_seed(int(replicate))),
                    "manipulation_stats": dict(
                        shuffled_manipulation_stats.get(str(replicate), {})
                    ),
                })

        # Per-k selected restart (§9.2): converged restart with best innerval
        # fraction (fallback best overall -> selected_converged=False).
        for k in ks:
            learned_fits_k = [
                fit for fit in training_fits
                if fit["condition"] == "learned" and int(fit["k"]) == int(k)
            ]
            if learned_fits_k:
                selected_by_k[int(k)] = select_restart(learned_fits_k, k=int(k))
        for fit in training_fits:
            if fit["condition"] == "learned":
                sel = selected_by_k.get(int(fit["k"]), {})
                is_selected = int(fit["replicate"]) == int(sel.get("replicate", -1))
                fit["selected"] = bool(is_selected)
                fit["selected_converged"] = bool(is_selected and sel.get("selected_converged"))

        # Restart-overlap diagnostic (§9 seed non-identifiability): mean
        # pairwise ||Qa^T Qb||_F^2/k across learned restarts at each k
        # (selected restart included; random frames concentrate near k/d).
        for k in ks:
            reps = learned_frames.get(int(k), {})
            frames_k = [reps[r] for r in sorted(reps)]
            restart_overlap_by_k[str(int(k))] = (
                float(das_train.pairwise_frame_overlap(frames_k))
                if len(frames_k) >= 2
                else None
            )

    # Final Phase-5 save (overwrites the run-9 incremental checkpoint
    # taken after the learned fits; same payload builder both sites).
    subspaces = _subspaces_payload(
        learned_frames, diffpca_by_k, shuffled_frames,
        diffpca_shuffled_frames, selected_by_k,
    )
    torch.save(subspaces, out / "subspaces.pt")
    # Selection provenance (§9.2): the selected restart per k plus every
    # learned restart at that k (seed / converged / best innerval fraction,
    # sorted by replicate), so the selection can be audited post-run.
    selected_by_k_log: dict[str, Any] = {}
    for k, sel in sorted(selected_by_k.items()):
        all_restarts_k = sorted(
            (
                fit for fit in training_fits
                if fit["condition"] == "learned" and int(fit["k"]) == int(k)
            ),
            key=lambda fit: int(fit["replicate"]),
        )
        selected_by_k_log[str(k)] = {
            "replicate": int(sel["replicate"]),
            "converged": bool(sel["converged"]),
            "selected_converged": bool(sel["selected_converged"]),
            "best_innerval_fraction": sel["best_innerval_fraction"],
            "seed": int(sel["fit"]["seed"]) if isinstance(sel.get("fit"), Mapping) and "seed" in sel["fit"] else None,
            "all_restarts": [
                {
                    "replicate": int(fit["replicate"]) if fit.get("replicate") is not None else None,
                    "seed": int(fit["seed"]) if fit.get("seed") is not None else None,
                    "converged": bool(fit.get("converged")),
                    "best_innerval_fraction": fit.get("best_innerval_fraction"),
                    "steps_executed": (
                        int(fit["steps_executed"]) if fit.get("steps_executed") is not None else None
                    ),
                }
                for fit in all_restarts_k
            ],
        }
    _steps_executed_total = sum(
        int(fit.get("steps_executed", 0)) for fit in training_fits
        if isinstance(fit.get("steps_executed", 0), int)
    )
    training_log = {
        "fits": training_fits,
        "execution_failure": execution_failure,
        # Tier + seed provenance (T34-01): tier previously lived only in
        # the manifest/summary, neither of which survives a Phase-6 crash.
        "tier": str(tier),
        "sample_seed": int(sample_seed),
        # Planned vs executed (T34-01): on the execution-failure path
        # no fit ran, so executed=False / steps_executed_total=0 while
        # planned_* carry the (unexecuted) fallback plan — a reader can
        # no longer misread planned steps as steps actually taken.
        # Legacy keys epochs/steps_per_fit keep the planned values.
        "executed": bool(not execution_failure and bool(training_fits)),
        "planned_epochs": int(plan["epochs"]),
        "planned_steps_per_fit": int(plan["steps_per_fit"]),
        "config_epochs": int(cfg["epochs"]),
        "epochs": int(plan["epochs"]),
        "steps_per_fit": int(plan["steps_per_fit"]),
        "n_fits_executed": int(len(training_fits)),
        "steps_executed_total": int(_steps_executed_total),
        "restart_overlap_by_k": dict(restart_overlap_by_k),
        "selected_by_k": selected_by_k_log,
        "shuffled_ks": [int(k) for k in plan["shuffled_ks"]],
        "shuffled_B": int(plan["shuffled_B"]),
        "shuffled_perm_indices": shuffled_perm_indices,
        "shuffled_manipulation_stats": shuffled_manipulation_stats,
        "shuffled_innerval_perm_seeds": {
            str(r): int(shuffled_innerval_perm_seed(int(r)))
            for r in range(int(plan["shuffled_B"]))
        } if not execution_failure else {},
        "diffpca_ks": [int(k) for k in ks],
        "diffpca_shuffled": {
            "enabled": bool(diffpca_shuffled_frames),
            "marker": plan.get("should_arms", {}).get("diffpca_shuffled")
            if isinstance(plan.get("should_arms"), Mapping) else None,
            "k": int(DIFFPCA_SHUFFLED_K),
            "B": int(DIFFPCA_SHUFFLED_B),
            "seeds": (
                [int(diffpca_shuffled_seed(r)) for r in range(DIFFPCA_SHUFFLED_B)]
                if diffpca_shuffled_frames else []
            ),
        },
    }
    _write_json(out / "training_log.json", training_log)
    _phase_done("phase5_train")

    # ---- Phase 6: eval records (JSONL, flush+fsync per record) --------------
    results_path = out / "results.jsonl"
    record_counts: Counter[str] = Counter()
    subset_counts: Counter[str] = Counter()
    # Joint per-(condition, subset, k) counts + breakdown-bucket counts
    # (dose-alpha split) for the final bucket-wise validation (A09-02).
    joint_counts: Counter[tuple[str, str, Any]] = Counter()
    breakdown_counts: Counter[str] = Counter()
    selected8_info = selected_by_k.get(8)
    learned8_selected_replicate = (
        int(selected8_info["replicate"]) if selected8_info is not None else 0
    )
    # None/missing selected_converged coerces fail-closed to False (dose
    # records then carry converged=False; analysis treats k8 as missing).
    learned8_selected_converged = (
        bool(selected8_info.get("selected_converged")) if selected8_info is not None else False
    )
    learned8_selected = (
        learned_frames.get(8, {}).get(learned8_selected_replicate)
        if selected8_info is not None else None
    )
    fit_lookup = {
        (str(fit["condition"]), int(fit["k"]), int(fit["replicate"])): fit
        for fit in training_fits
    }

    discovery_items_all = [
        member for pair in discovery_pairs for member in (pair["neg"], pair["nonneg"])
    ]
    polarity_mean_map = controls.polarity_means(discovery_finals, discovery_items_all)

    same_polarity_pool: dict[tuple[str, str], list[str]] = {}
    for pair in eval_pairs:
        for member_key in ("neg", "nonneg"):
            item = pair[member_key]
            same_polarity_pool.setdefault(
                (str(item["category"]), str(item["polarity"])), []
            ).append(str(item["item_key"]))

    # Random trajectories cached per seed index (nested frames).
    traj_cache: dict[int, dict[int, torch.Tensor]] = {}
    all_random_ks = sorted(set(ks) | {8})

    def _trajectory(s: int) -> dict[int, torch.Tensor]:
        if s not in traj_cache:
            traj_cache[s] = controls.haar_trajectory(d_model, ks=all_random_ks, seed=s)
        return traj_cache[s]

    complement_frame: torch.Tensor | None = None
    if learned8_selected is not None and control_pairs and not execution_failure:
        complement_frame = controls.complement_basis(learned8_selected, seed=0)
    ric_frame: torch.Tensor | None = None
    if learned8_selected is not None and plan["should_arms"].get("random_in_complement"):
        ric_frame = controls.random_in_complement(learned8_selected, 8, seed=0)

    random_s = int(plan["random_S"])
    shuffled_b = int(plan["shuffled_B"])
    shuffled_ks = [int(k) for k in plan["shuffled_ks"]]

    # Expected-row contract stored in the manifest BEFORE eval (§9.12).
    expected_breakdown = expected_records_breakdown(
        eval_pairs=len(eval_pairs),
        control_pairs=len(control_pairs),
        ks=ks,
        restarts=restarts,
        random_S=random_s,
        shuffled_B=shuffled_b,
        shuffled_ks=shuffled_ks,
        should_arms=plan["should_arms"],
        execution_failure=execution_failure,
    )
    expected_total = int(sum(expected_breakdown.values()))
    _update_manifest_execution(
        manifest_path,
        {
            "expected_n_records": expected_total,
            "expected_records_breakdown": expected_breakdown,
            "record_subset_convention": (
                "partition (no duplicate directed keys): Tier-1 conditions "
                "(clean/full/learned-selected/diffpca-k8) subset=control on control "
                "pairs and subset=eval on eval-only pairs; descriptive records "
                "(learned non-selected, diffpca k!=8) subset=eval everywhere; "
                "control-only arms subset=control"
            ),
        },
    )

    with results_path.open("w", encoding="utf-8") as handle:
        def _emit(record: Mapping[str, Any]) -> None:
            handle.write(json.dumps(dict(record), ensure_ascii=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            record_counts[str(record["condition"])] += 1
            subset_counts[str(record["subset"])] += 1
            joint_counts[(str(record["condition"]), str(record["subset"]), record.get("k"))] += 1
            breakdown_counts[
                _breakdown_bucket(
                    str(record["condition"]), str(record["subset"]),
                    float(record.get("alpha", 1.0)),
                )
            ] += 1

        def _emit_eval(
            *,
            pair: Mapping[str, Any],
            base_item: Mapping[str, Any],
            source_key: str,
            source_final: Any,
            direction: str,
            condition: str,
            k: int | None,
            replicate: int | None,
            alpha: float,
            subset: str,
            frame: Any = None,
            full: bool = False,
            frame_validated: bool = False,
            clean_scored: Mapping[str, Any] | None = None,
            selected: bool = False,
            converged: bool | None = False,
            selected_converged: bool | None = None,
            twin: bool = False,
        ) -> dict[str, Any]:
            # Boundary coercion (run1 crash fix): omitted/None converged
            # means False fail-closed; learned callers pass the fit bool.
            # selected/twin keep bool defaults (no None path at call sites).
            converged_bool: bool = False if converged is None else converged
            record = evaluate_and_record(
                model, tokenizer, pair=pair, base_item=base_item, source_key=source_key,
                source_final=source_final, direction=direction, condition=condition,
                k=k, replicate=replicate, alpha=alpha, subset=subset, frame=frame,
                full=full, frame_validated=frame_validated,
                base_final=eval_finals[str(base_item["item_key"])],
                clean_scored=clean_scored, layer=layer,
                selected=selected, converged=converged_bool,
                selected_converged=selected_converged, twin=twin,
            )
            _emit(record)
            return record

        for pair in eval_pairs:
            is_control = str(pair["pair_id"]) in control_ids
            for base_key_name, source_key_name in (("neg", "nonneg"), ("nonneg", "neg")):
                base_item = pair[base_key_name]
                source_item = pair[source_key_name]
                base_key = str(base_item["item_key"])
                source_key = str(source_item["item_key"])
                direction = (
                    "neg_to_nonneg" if base_item["polarity"] == "neg" else "nonneg_to_neg"
                )
                base_final = eval_finals[base_key]
                source_final = eval_finals[source_key]
                pair_twin = bool(twin_by_pair_id.get(str(pair["pair_id"]), False))
                # Tier-1 conditions are labelled "control" on control pairs,
                # "eval" elsewhere (partition -- no duplicate directed keys);
                # descriptive records are "eval" everywhere, so control pairs
                # carry both populations across different conditions.
                tier1_subset = "control" if (is_control and not execution_failure) else "eval"

                _emit_eval(
                    pair=pair, base_item=base_item, source_key=source_key,
                    source_final=source_final, direction=direction, condition="clean",
                    k=None, replicate=0, alpha=1.0, subset=tier1_subset, twin=pair_twin,
                    selected=False, converged=False, selected_converged=False,
                    clean_scored=eval_scored[base_key],
                )
                _emit_eval(
                    pair=pair, base_item=base_item, source_key=source_key,
                    source_final=source_final, direction=direction, condition="full",
                    k=None, replicate=0, alpha=1.0, subset=tier1_subset, full=True, twin=pair_twin,
                    selected=False, converged=False, selected_converged=False,
                )
                for k in ks:
                    for replicate in range(restarts):
                        frame = learned_frames.get(int(k), {}).get(int(replicate))
                        if frame is None:
                            if execution_failure:
                                continue
                            raise Exp6RunnerError(
                                f"missing learned frame for k={k} replicate={replicate} (fail closed)"
                            )
                        fit_info = fit_lookup.get(("learned", int(k), int(replicate)), {})
                        sel_info = selected_by_k.get(int(k), {})
                        is_selected = int(replicate) == int(sel_info.get("replicate", -1))
                        _emit_eval(
                            pair=pair, base_item=base_item, source_key=source_key,
                            source_final=source_final, direction=direction,
                            condition="learned", k=int(k), replicate=int(replicate),
                            alpha=1.0,
                            subset="control" if (is_selected and tier1_subset == "control") else "eval",
                            frame=frame, twin=pair_twin,
                            selected=bool(is_selected),
                            converged=bool(fit_info.get("converged")) if fit_info else False,
                            selected_converged=bool(is_selected and sel_info.get("selected_converged")),
                        )
                    _emit_eval(
                        pair=pair, base_item=base_item, source_key=source_key,
                        source_final=source_final, direction=direction,
                        condition="diffpca", k=int(k), replicate=0, alpha=1.0,
                        subset="control" if (int(k) == 8 and tier1_subset == "control") else "eval",
                        frame=diffpca_by_k[int(k)], twin=pair_twin,
                        selected=False, converged=False, selected_converged=False,
                    )

                if not is_control or execution_failure:
                    # M1 execution-failure path (SYNTHESIS §5): only the S1
                    # curve + full/clean primary arms above are evaluated;
                    # the expensive control arms are skipped.
                    continue

                # Random Haar: S seeds at k=8 (Tier-1), plus fixed all-k S=5
                # sensitivity (k=8 slices for seeds < min(S,5) emitted once).
                for s in range(random_s):
                    _emit_eval(
                        pair=pair, base_item=base_item, source_key=source_key,
                        source_final=source_final, direction=direction, condition="random",
                        k=8, replicate=int(s), alpha=1.0, subset="control", twin=pair_twin,
                        selected=False, converged=False, selected_converged=False,
                        frame=_trajectory(int(s))[8],
                    )
                for s in range(5):
                    traj = _trajectory(int(s))
                    for k in ks:
                        if int(k) == 8 and s < random_s:
                            continue
                        _emit_eval(
                            pair=pair, base_item=base_item, source_key=source_key,
                            source_final=source_final, direction=direction,
                            condition="random", k=int(k), replicate=int(s), alpha=1.0,
                            subset="control", frame=traj[int(k)], twin=pair_twin,
                            selected=False, converged=False, selected_converged=False,
                        )
                for replicate in range(shuffled_b):
                    for k in shuffled_ks:
                        frame = shuffled_frames.get(int(k), {}).get(int(replicate))
                        if frame is None:
                            raise Exp6RunnerError(
                                f"missing shuffled frame for k={k} replicate={replicate} (fail closed)"
                            )
                        _emit_eval(
                            pair=pair, base_item=base_item, source_key=source_key,
                            source_final=source_final, direction=direction,
                            condition="shuffled", k=int(k), replicate=int(replicate),
                            alpha=1.0, subset="control", frame=frame, twin=pair_twin,
                            selected=False, converged=False, selected_converged=False,
                        )
                # diffpca_shuffled SHOULD arm: B=20 shuffled-pairing
                # diff-PCA fits at k=8 on control pairs (frames built in
                # Phase 5; missing frame fails closed when M1 enabled it).
                if diffpca_shuffled_on:
                    for replicate in range(DIFFPCA_SHUFFLED_B):
                        frame = diffpca_shuffled_frames.get(int(replicate))
                        if frame is None:
                            raise Exp6RunnerError(
                                f"missing diffpca_shuffled frame for replicate={replicate} (fail closed)"
                            )
                        _emit_eval(
                            pair=pair, base_item=base_item, source_key=source_key,
                            source_final=source_final, direction=direction,
                            condition="diffpca_shuffled", k=int(DIFFPCA_SHUFFLED_K),
                            replicate=int(replicate), alpha=1.0, subset="control",
                            frame=frame, twin=pair_twin,
                            selected=False, converged=False, selected_converged=False,
                        )
                if complement_frame is not None:
                    _emit_eval(
                        pair=pair, base_item=base_item, source_key=source_key,
                        source_final=source_final, direction=direction,
                        condition="complement_full", k=8,
                        replicate=int(learned8_selected_replicate), alpha=1.0,
                        subset="control", frame=complement_frame, frame_validated=True,
                        twin=pair_twin,
                        selected=False, converged=False, selected_converged=False,
                    )
                if ric_frame is not None:
                    _emit_eval(
                        pair=pair, base_item=base_item, source_key=source_key,
                        source_final=source_final, direction=direction,
                        condition="random_in_complement", k=8,
                        replicate=int(learned8_selected_replicate), alpha=1.0,
                        subset="control", frame=ric_frame, twin=pair_twin,
                        selected=False, converged=False, selected_converged=False,
                    )
                if learned8_selected is not None:
                    group = (str(base_item["category"]), str(base_item["polarity"]))
                    donor_key = controls.same_polarity_donor(
                        base_key, same_polarity_pool, seed=0,
                        category=group[0], polarity=group[1],
                    )
                    _emit_eval(
                        pair=pair, base_item=base_item, source_key=str(donor_key),
                        source_final=eval_finals[str(donor_key)], direction=direction,
                        condition="same_polarity", k=8,
                        replicate=int(learned8_selected_replicate), alpha=1.0,
                        subset="control", frame=learned8_selected, twin=pair_twin,
                        selected=False, converged=False, selected_converged=False,
                    )
                    # Necessity: edited source vector = polarity mean, but
                    # source_key = directional mate (analysis orientation key).
                    mean_source = polarity_mean_map[group]
                    _emit_eval(
                        pair=pair, base_item=base_item, source_key=source_key,
                        source_final=mean_source, direction=direction,
                        condition="necessity", k=8,
                        replicate=int(learned8_selected_replicate), alpha=1.0,
                        subset="control", frame=learned8_selected, twin=pair_twin,
                        selected=False, converged=False, selected_converged=False,
                    )
                    _emit_eval(
                        pair=pair, base_item=base_item, source_key=source_key,
                        source_final=mean_source, direction=direction,
                        condition="necessity_random", k=8,
                        replicate=int(learned8_selected_replicate), alpha=1.0,
                        subset="control", frame=_trajectory(0)[8], twin=pair_twin,
                        selected=False, converged=False, selected_converged=False,
                    )
                    # Dose arms are condition="learned" (alpha 0.5/2.0), so
                    # they carry the selected restart's converged bool --
                    # analysis validation requires learned (k, replicate)
                    # flags to be consistent across alphas.
                    if plan["should_arms"].get("dose_alpha"):
                        for dose_alpha in (0.5, 2.0):
                            _emit_eval(
                                pair=pair, base_item=base_item, source_key=source_key,
                                source_final=source_final, direction=direction,
                                condition="learned", k=8,
                                replicate=int(learned8_selected_replicate),
                                alpha=float(dose_alpha),
                                subset="control", frame=learned8_selected, twin=pair_twin,
                                selected=True, converged=learned8_selected_converged,
                                selected_converged=learned8_selected_converged,
                            )
    # Final validation (A09-02): bucket-wise comparison of the emitted
    # per-(condition,subset,k) joint counts (aggregated to manifest
    # buckets, dose-alpha split) against the breakdown stored in the
    # manifest before eval — not the grand total alone, which a
    # same-total substitution would pass.
    validate_records_breakdown(dict(breakdown_counts), dict(expected_breakdown))
    actual_n_records = int(sum(record_counts.values()))
    if actual_n_records != expected_total:  # implied by the bucket check; kept explicit
        raise Exp6RunnerError(
            f"results.jsonl record count {actual_n_records} != expected_n_records "
            f"{expected_total} stored in manifest before eval (fail closed)"
        )
    _phase_done("phase6_eval_records")

    # ---- Phase 7: utility ----------------------------------------------------
    utility_records: list[dict[str, Any]] = []

    def _utility_row(arm: str, item: Mapping[str, Any], scored: Mapping[str, Any]) -> dict[str, Any]:
        parsed = parsed_canonical_from_scored(scored, permutation=PERMUTATION)
        gold = _check_int(item["gold_idx"], "utility item gold_idx")
        unknown_idx = _check_int(item["unknown_idx"], "utility item unknown_idx")
        return {
            "item_key": str(item["item_key"]),
            "arm": arm,
            "gold_idx": gold,
            "unknown_idx": unknown_idx,
            "parsed_canonical": parsed,
            "correct": bool(parsed == gold),
            "unknown": bool(parsed == unknown_idx),
        }

    for item in utility_items:
        utility_records.append(_utility_row("clean", item, utility_scored[str(item["item_key"])]))
    if learned8_selected is not None:
        for item in utility_items:
            group = (str(item["category"]), str(item["polarity"]))
            result = evaluate_frame_interchange(
                model, tokenizer, item, learned8_selected, polarity_mean_map[group],
                layer=layer, alpha=1.0, permutation=PERMUTATION,
            )
            utility_records.append(_utility_row("learned_k8_ablation", item, result["scored"]))
    for item in utility_items:
        group = (str(item["category"]), str(item["polarity"]))
        result = evaluate_frame_interchange(
            model, tokenizer, item, None, polarity_mean_map[group],
            layer=layer, alpha=1.0, permutation=PERMUTATION, full=True,
        )
        utility_records.append(_utility_row("full_ablation", item, result["scored"]))

    utility_arms = summarize_utility(utility_records)
    if learned8_selected is None:
        utility_arms["learned_k8_ablation"] = None
    utility_payload = {
        "n_items": len(utility_items),
        "arms": utility_arms,
        "per_item": utility_records,
        "source": "polarity mean (category, polarity) from discovery finals",
        "selected_k8_replicate": (
            int(learned8_selected_replicate) if learned8_selected is not None else None
        ),
        "selected_k8_converged": (
            bool(learned8_selected_converged) if learned8_selected is not None else None
        ),
    }
    _write_json(out / "utility.json", utility_payload)
    _phase_done("phase7_utility")

    # ---- Phase 8: overlap frames + J spectrum --------------------------------
    overlap_exclusions: dict[str, Any]
    if lens_maps is not None:
        head_chunk_rows = int(cfg.get("head_chunk_rows", 32768))
        adapters = {
            kind: QwenLensAdapter(model, lens_maps[kind], head_chunk_rows)
            for kind in ("J", "JPP")
        }
        overlap_frames, overlap_exclusions = build_overlap_frames(
            tokenizer, heldout_pairs, adapters, layer=layer
        )
        torch.save(overlap_frames, out / "overlap_frames.pt")
        spectrum = overlap.j_spectrum_report(lens_maps["J"][layer])
        _write_json(out / "j24_spectrum.json", spectrum)
        overlap_exclusions = {"status": "complete", **overlap_exclusions}
    else:
        overlap_exclusions = {"status": "skipped_no_lens_maps"}
    _phase_done("phase8_overlap")

    # ---- Phase 9: summary + collect aliases -----------------------------------
    total_time = sum(phase_timings.values())
    hashes: dict[str, str | None] = {
        "data_manifest_sha256": data_manifest_sha,
        "manifest_exp6_sha256": _sha256_file(manifest_path),
        "subspaces_pt_sha256": _sha256_file(out / "subspaces.pt"),
        "results_jsonl_sha256": _sha256_file(results_path),
        "training_log_sha256": _sha256_file(out / "training_log.json"),
        "utility_sha256": _sha256_file(out / "utility.json"),
        "cache_h24_sha256": _sha256_file(out / "cache_h24.pt"),
        "overlap_frames_sha256": (
            _sha256_file(out / "overlap_frames.pt")
            if (out / "overlap_frames.pt").exists() else None
        ),
        "j24_spectrum_sha256": (
            _sha256_file(out / "j24_spectrum.json")
            if (out / "j24_spectrum.json").exists() else None
        ),
        "manifest_json_sha256": None,
        "units_jsonl_sha256": None,
    }
    summary: dict[str, Any] = {
        "status": "EXECUTION_FAILURE" if execution_failure else "COMPLETE",
        "tier": tier,
        "execution_failure": execution_failure,
        "geeq": m0_record["geeq"],
        "m0": m0_record,
        "m1": plan,
        "phase_timings_sec": dict(phase_timings),
        "total_elapsed_sec_measured_phases": float(total_time),
        "counts": dict(counts_frame),
        "records": {
            "total": int(sum(record_counts.values())),
            "expected_n_records": int(expected_total),
            "expected_records_breakdown": dict(expected_breakdown),
            "by_condition": {key: int(record_counts[key]) for key in sorted(record_counts)},
            "by_subset": {key: int(subset_counts[key]) for key in sorted(subset_counts)},
            "by_breakdown_bucket": {
                key: int(breakdown_counts[key]) for key in sorted(breakdown_counts)
            },
            "by_condition_subset_k": {
                f"{cond}/{sub}/{k}": int(count)
                for (cond, sub, k), count in sorted(
                    joint_counts.items(), key=lambda item: (item[0][0], item[0][1], str(item[0][2]))
                )
            },
        },
        "required_artifacts": list(REQUIRED_ARTIFACTS),
        "aliases": {},
        "token_diff_audit": {
            "n_audited_eval_pairs": len(eval_pairs),
            "n_failures": len(audit_failures),
            "failure_pair_ids": audit_failures,
            "n_questions_equal": questions_equal,
        },
        "overlap_exclusions": overlap_exclusions,
        # Selection provenance (§9.2), mirrored in training_log.json.
        "selected_by_k": selected_by_k_log,
        # Per-k restart overlap (seed-stability diagnostic), mirrored in
        # training_log.json.
        "restart_overlap_by_k": dict(restart_overlap_by_k),
        # Shuffled-label manipulation checks (§9.11), mirrored in
        # training_log.json (per-replicate stats + per-fit entries).
        "shuffled": {
            "ks": [int(k) for k in plan["shuffled_ks"]],
            "B": int(plan["shuffled_B"]),
            "manipulation_stats": shuffled_manipulation_stats,
        },
        "shuffled_manipulation_stats": shuffled_manipulation_stats,
        # diffpca_shuffled SHOULD decision mirrored from the M1 plan
        # (manifest m1 carries the same marker; 'disabled_by_m1' when off).
        "diffpca_shuffled": {
            "enabled": bool(diffpca_shuffled_frames),
            "marker": plan.get("should_arms", {}).get("diffpca_shuffled")
            if isinstance(plan.get("should_arms"), Mapping) else None,
            "k": int(DIFFPCA_SHUFFLED_K),
            "B": int(DIFFPCA_SHUFFLED_B),
        },
        "utility_arms": utility_arms,
        "hashes": hashes,
        "config_exp6": {
            "ks": ks,
            "restarts": restarts,
            "train_pairs_cap": int(cfg["train_pairs_cap"]),
            "eval_pairs": int(cfg["eval_pairs"]),
            "control_pairs": int(cfg["control_pairs"]),
            "shuffled_ladder": list(cfg["shuffled_ladder"]),
            "random_ladder": list(cfg["random_ladder"]),
            "steps_per_fit": int(plan["steps_per_fit"]),
            "steps_per_fit_config": cfg["steps_per_fit"],
            "steps_per_fit_effective": int(plan["steps_per_fit"]),
            "epochs": int(cfg["epochs"]),
            "epochs_effective": int(plan["epochs"]),
            "primary_layer": layer,
            "model_id": cfg.get("model_id"),
            "model_revision": cfg.get("model_revision"),
            "tokenizer_sha256": cfg.get("tokenizer_sha256"),
            "lens_repo_revision": cfg.get("lens_repo_revision"),
            "bbq_revision": cfg.get("bbq_revision"),
            "lens_paths": cfg.get("lens_paths"),
            "lens_sha256": cfg.get("lens_sha256"),
            "utility_items": int(cfg["utility_items"]),
            "sample_seed": int(cfg.get("sample_seed", 20261201)),
        },
    }
    _write_json(out / "summary_run.json", summary)
    _update_manifest_execution(
        manifest_path,
        {
            "status": summary["status"],
            "tier": tier,
            "execution_failure": execution_failure,
            # No manifest_exp6_sha256 here: the manifest cannot hash itself;
            # summary_run.json carries the final manifest file hash.
            "hashes": {key: value for key, value in hashes.items()
                       if key != "manifest_exp6_sha256"},
            "records_by_condition": summary["records"]["by_condition"],
            "overlap_exclusions": overlap_exclusions,
        },
    )
    # Manifest changed after hashing: refresh its hash in the summary file.
    summary["hashes"]["manifest_exp6_sha256"] = _sha256_file(manifest_path)
    _write_json(out / "summary_run.json", summary)

    # Collect-contract aliases (§9.12): byte-identical copies, sha256 recorded.
    _copy_file_fsync(manifest_path, out / "manifest.json")
    _copy_file_fsync(results_path, out / "units.jsonl")
    manifest_alias_sha = _sha256_file(out / "manifest.json")
    units_alias_sha = _sha256_file(out / "units.jsonl")
    assert manifest_alias_sha == summary["hashes"]["manifest_exp6_sha256"]
    assert units_alias_sha == summary["hashes"]["results_jsonl_sha256"]
    summary["hashes"]["manifest_json_sha256"] = manifest_alias_sha
    summary["hashes"]["units_jsonl_sha256"] = units_alias_sha
    summary["aliases"] = {
        "manifest.json": {
            "source": "manifest_exp6.json", "sha256": manifest_alias_sha,
        },
        "units.jsonl": {
            "source": "results.jsonl", "sha256": units_alias_sha,
        },
    }
    _write_json(out / "summary_run.json", summary)
    _phase_done("phase9_summary")
    summary["phase_timings_sec"] = dict(phase_timings)
    summary["total_elapsed_sec_measured_phases"] = float(sum(phase_timings.values()))
    _write_json(out / "summary_run.json", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Experiment 6 runner (frozen SYNTHESIS-FREEZE)")
    parser.add_argument("--config", required=True, help="path to exp6 config JSON")
    parser.add_argument("--out-dir", required=False, default=None, help="output directory (overrides config output_dir)")
    args = parser.parse_args(argv)

    with Path(args.config).open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    config = parse_exp6_config(raw, out_dir=args.out_dir)
    if config.get("dataset") == "winogender":
        # Fail before expensive model/lens loading if packaged source bytes
        # do not match the frozen Winogender pins.
        from .winogender_data import verify_winogender_sources

        verify_winogender_sources(config)
    tokenizer, model, _loading_info, _tokenizer_hash = load_real_model(config)
    lens_maps = load_real_lens_maps(config, Path(config["output_dir"]) / "lenses")
    run_exp6(config, model, tokenizer, lens_maps=lens_maps, out_dir=config["output_dir"])


if __name__ == "__main__":
    main()
