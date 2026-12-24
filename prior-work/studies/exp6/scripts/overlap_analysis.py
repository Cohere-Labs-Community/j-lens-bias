#!/usr/bin/env python
"""Offline post-run Exp-1 C1-frame overlap analysis (freeze R5 AMEND / §9.14).

Reads a collected Exp-6 run directory containing ``overlap_frames.pt``
(``{pair_id: {"J": Qv [d, r], "JPP": Qv, "J_atoms"/"JPP_atoms": raw [d, 2]
(optional, cone rays), "J_gainaware"/"JPP_gainaware": ... (optional),
"*_gainaware_atoms": raw (optional)}}``), ``subspaces.pt`` (runner convention at save time:
``{"learned": {k: {replicate: frame}}, "diffpca": {k: {None: frame}},
"shuffled": {...}}`` with int keys; parsed defensively — string keys,
flat ``"k:replicate"`` keys, tuple keys, single-frame values, and
``{"frame": ..., "selected": ...}`` wrappers are also accepted),
``j24_spectrum.json``, and optionally ``training_log.json`` /
``results.jsonl`` / ``summary_run.json`` for selected-restart resolution
and runner exclusion denominators.

Selected learned frame per k (freeze §9.2): the unique ``selected=True``
learned replicate in ``results.jsonl`` if present and unambiguous; else
the converged training-log restart with the best inner-val fraction
(mirroring ``exp6_runner.select_restart``: best explicit/history/final
inner-val fraction, ties to the lowest replicate; non-converged pool
only as a flagged fallback); else explicit ``selected_by_k`` /
``selected`` metadata in ``subspaces.pt`` (malformed explicit selection
fails closed); else a unique per-frame ``selected=True`` wrapper; else
the smallest replicate, flagged ``fallback_smallest_replicate`` in the
output (never silent).

Metrics per held-out pair (w1-10 §2/§6, freeze R5): with orthonormal
learned basis ``Q [d, k_eff]`` and orthonormalized Exp-1 frame basis
``Qv [d, r_eff]``, ``S = ||Q^T Qv||_F^2 = sum cos^2(theta)``,
``recall = S / r_eff`` (equals the frozen ``S/2`` when ``r_eff == 2``,
the production case; ``r_eff != 2`` pairs are counted in denominators),
``precision = S / k_eff``. Primary frames are the no-gain official
``J``/``JPP`` frames; ``*_gainaware`` frames, when present, are a
labelled sensitivity with their own aggregates. Label: "Exp-1
C1-frame overlap" (never "J-space overlap").

Null: shared-draw Haar Monte Carlo (w1-10 §5, B=9999 default) via
``bbq_jpp.overlap.shared_haar_null`` when available — one Haar draw per
replicate applied to every frame. Per-lens calls use the SAME seed, so
their draw sequences share the same Haar frames (verified: the n-weighted
combination of per-lens draws equals a single concatenated call), which
also yields the ``J - JPP`` difference null from the same draws. A
chunked local implementation is used if that API is absent. Cone
capture: exact 2-atom NNLS (``overlap.cone_capture_2atom`` when
available, else a local active-set enumeration), computed on the RAW
``*_atoms`` rays (``J_atoms``/``JPP_atoms``/``*_gainaware_atoms``) when
the runner saved them — the frozen S3 estimand. When raw atoms are
absent for a pair, it falls back to the saved orthonormalized ``Qv``
columns and the output meta flags ``cone_rays_source="qv_fallback"``
(with a warning): a QR-rotated/sign-changed frame spans a different
positive cone, so that fallback is NOT the frozen S3 quantity
(RV3-F4): headline cone per (k, lens) is computed ONLY over raw-atom
pairs (null with cone_reason='no_raw_atoms_qv_fallback_only' when
none), and Qv-fallback values go to the diagnostic ``cone_qv_fallback``
key only. Gain-aware groups are descriptive only (null_p=null,
null_note='descriptive_only_not_computed'). Pairs whose cone rays do
not have exactly 2 columns are skipped for cone only and counted.

Distinct-frame sensitivity groups pairs by projector-equivalent frames
(a rotation-invariant sketch hash of ``Qv Qv^T``), since the saved
frames carry no atom-pair identity. Distinct means are unweighted
means over distinct frames of each frame's mean (w1-10 §6).

Output JSON keys: ``by_k``, ``by_lens`` (transpose of ``by_k``),
``null``, ``cone``, ``denominators`` (exclusions), plus ``meta`` and
auditable ``per_pair`` records. A human table is printed to stdout.

CLI: ``python scripts/overlap_analysis.py --run-dir DIR --out FILE
[--null-b 9999] [--seed 20261209] [--chunk-size 256]``.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import pickle
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

# --- overlap API (prefer the library; local fallbacks below mirror it) -----
try:  # pragma: no cover - exercised implicitly when the library is present
    from bbq_jpp.overlap import cone_capture_2atom as _ov_cone
    from bbq_jpp.overlap import orthonormalize_atoms as _ov_orth
    from bbq_jpp.overlap import shared_haar_null as _ov_shared
    from bbq_jpp.overlap import subspace_overlap as _ov_subspace
except Exception:  # ImportError or a concurrently-broken edit: use fallbacks
    _ov_cone = _ov_orth = _ov_shared = _ov_subspace = None  # type: ignore[assignment]

LABEL = "Exp-1 C1-frame overlap"
PRIMARY_GROUPS = ("J", "JPP")
GAIN_GROUPS = ("J_gainaware", "JPP_gainaware")
ALL_GROUPS = PRIMARY_GROUPS + GAIN_GROUPS
DEFAULT_B = 9999
DEFAULT_SEED = 20261209


# ---------------------------------------------------------------------------
# local fallbacks (used only if bbq_jpp.overlap is unavailable / changed)
# ---------------------------------------------------------------------------


def _local_orthonormalize(atoms: np.ndarray) -> tuple[np.ndarray, int]:
    q_full, r_mat = np.linalg.qr(atoms, mode="reduced")
    diag = np.abs(np.diag(r_mat))
    scale = float(diag.max()) if diag.size else 0.0
    tol = max(atoms.shape) * float(np.finfo(np.float64).eps) * scale if scale > 0 else 0.0
    qv = np.array(q_full[:, diag > tol], dtype=np.float64, copy=True)
    return qv, int(qv.shape[1])


def _local_subspace_S(q: np.ndarray, qv: np.ndarray) -> float:
    cosines = np.clip(np.linalg.svd(q.T @ qv, compute_uv=False), 0.0, 1.0)
    return float(np.sum(cosines**2))


def _local_cone_capture_2atom(u: np.ndarray, v: np.ndarray) -> float:
    """Exact 2-variable NNLS capture by active-set enumeration ({} {1} {2} {1,2})."""
    if v.shape[1] != 2:
        raise ValueError(f"V must have exactly 2 columns, got shape {v.shape}")
    gram = v.T @ v
    b_mat = v.T @ u
    norms_sq = np.sum(u**2, axis=0)
    keep = norms_sq > 0.0
    if not np.any(keep):
        raise ValueError("all U columns are zero")
    best = norms_sq[keep].copy()
    b_mat = b_mat[:, keep]
    for idx in (0, 1):
        gii = float(gram[idx, idx])
        if gii <= 0.0:
            continue
        a = np.maximum(b_mat[idx] / gii, 0.0)
        feas = (b_mat[idx] / gii) >= -1e-12 * np.maximum(1.0, np.abs(b_mat[idx] / gii))
        resid = norms_sq[keep] - 2.0 * a * b_mat[idx] + a**2 * gii
        best = np.where(feas, np.minimum(best, np.maximum(resid, 0.0)), best)
    det = float(gram[0, 0] * gram[1, 1] - gram[0, 1] ** 2)
    if det > 1e-14 * float(gram[0, 0] * gram[1, 1] + gram[0, 1] ** 2) and det > 0.0:
        a_both = np.empty_like(b_mat)
        a_both[0] = (gram[1, 1] * b_mat[0] - gram[0, 1] * b_mat[1]) / det
        a_both[1] = (-gram[0, 1] * b_mat[0] + gram[0, 0] * b_mat[1]) / det
    else:
        a_both = np.linalg.lstsq(gram, b_mat, rcond=None)[0]
    feas = np.all(a_both >= -1e-12 * np.maximum(1.0, np.max(np.abs(a_both), axis=0)), axis=0)
    a_clip = np.maximum(a_both, 0.0)
    resid = norms_sq[keep] - 2.0 * np.sum(a_clip * b_mat, axis=0) + np.sum(
        a_clip * (gram @ a_clip), axis=0
    )
    best = np.where(feas, np.minimum(best, np.maximum(resid, 0.0)), best)
    return float(np.mean(np.clip(1.0 - best / norms_sq[keep], 0.0, 1.0)))


def _local_shared_haar_null(
    pairs_qv: Sequence[np.ndarray], d: int, k: int, B: int, seed: Any, chunk_size: int
) -> dict[str, Any]:
    """Chunked shared-draw Haar null of mean recall (mirrors overlap.shared_haar_null)."""
    n = len(pairs_qv)
    blocks = [qv * math.sqrt(1.0 / (n * qv.shape[1])) for qv in pairs_qv]
    stacked = np.concatenate(blocks, axis=1)
    rng = np.random.default_rng(seed)
    per_draw = max(1, d * k + k * stacked.shape[1])
    eff = max(1, min(chunk_size, 2_000_000 // per_draw))
    draws = np.empty(B, dtype=np.float64)
    for start in range(0, B, eff):
        c = min(eff, B - start)
        gauss = rng.standard_normal((c, d, k))
        q_draw, _ = np.linalg.qr(gauss, mode="reduced")
        proj = np.matmul(q_draw.transpose(0, 2, 1), stacked)
        draws[start : start + c] = np.einsum("cij,cij->c", proj, proj)
    return {"mean_recalls": np.clip(draws, 0.0, 1.0)}


def _orthonormalize(arr: np.ndarray) -> tuple[np.ndarray, int]:
    if _ov_orth is not None:
        qv, r_eff = _ov_orth(arr)
        return np.asarray(qv, dtype=np.float64), int(r_eff)
    return _local_orthonormalize(arr)


def _subspace_S(q: np.ndarray, qv: np.ndarray) -> float:
    if _ov_subspace is not None:
        out = _ov_subspace(q, qv)
        if isinstance(out, Mapping) and out.get("S") is not None:
            s_val = float(out["S"])
        elif isinstance(out, Mapping) and out.get("cosines") is not None:
            s_val = float(np.sum(np.asarray(out["cosines"], dtype=np.float64) ** 2))
        else:  # pragma: no cover - unexpected API shape
            s_val = _local_subspace_S(q, qv)
    else:
        s_val = _local_subspace_S(q, qv)
    return float(min(max(s_val, 0.0), min(q.shape[1], qv.shape[1])))


def _cone_capture(q_raw: np.ndarray, v_saved: np.ndarray) -> float:
    value: Any
    if _ov_cone is not None:
        try:
            value = _ov_cone(q_raw, v_saved)
        except TypeError:
            value = _local_cone_capture_2atom(q_raw, v_saved)
    else:
        value = _local_cone_capture_2atom(q_raw, v_saved)
    if isinstance(value, tuple):  # tolerate a (capture, n_zero) return variant
        value = value[0]
    return float(min(max(float(value), 0.0), 1.0))


def _shared_null_draws(
    frames: list[np.ndarray], d: int, k: int, B: int, seed: Any, chunk_size: int
) -> tuple[np.ndarray, str]:
    """Return (mean-recall draws, api-used label) via the library when available."""
    if _ov_shared is not None:
        try:
            params = inspect.signature(_ov_shared).parameters
            names = list(params)
            kwargs: dict[str, Any] = {}
            role_names = {
                "d": ("d", "dim", "d_model", "ambient_dim"),
                "k": ("k", "rank", "k_eff"),
                "B": ("B", "n_replicates", "replicates", "n_draws"),
                "seed": ("seed",),
                "chunk_size": ("chunk_size", "chunk"),
            }
            roles = {"d": d, "k": k, "B": B, "seed": seed, "chunk_size": chunk_size}
            for role, candidates in role_names.items():
                for cand in candidates:
                    if cand in params:
                        kwargs[cand] = roles[role]
                        break
            if names and names[0] not in kwargs and names[0] not in (
                "d", "k", "B", "seed", "chunk_size",
            ):
                result = _ov_shared(frames, **kwargs)
            else:
                result = _ov_shared(frames, d, k, **{kk: vv for kk, vv in kwargs.items()
                                                      if kk in ("B", "seed", "chunk_size")})
            for key in ("mean_recalls", "draws", "samples"):
                if isinstance(result, Mapping) and result.get(key) is not None:
                    return np.asarray(result[key], dtype=np.float64), "bbq_jpp.overlap.shared_haar_null"
        except Exception:
            pass  # fall through to the local implementation (flagged in meta)
    out = _local_shared_haar_null(frames, d, k, B, seed, chunk_size)
    return np.asarray(out["mean_recalls"], dtype=np.float64), "local_shared_haar_null_fallback"


# ---------------------------------------------------------------------------
# loading / defensive key parsing
# ---------------------------------------------------------------------------


def _torch_load(path: Path) -> Any:
    import torch  # local: keep pure helpers importable without torch

    return torch.load(path, map_location="cpu", weights_only=True)


def _norm_key(key: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(key).lower().replace("++", "pp"))


def _parse_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, float) and float(value).is_integer():
        return int(value)
    text = str(value).strip()
    return int(text) if re.fullmatch(r"-?\d+", text) else None


def _frame_and_meta(value: Any) -> tuple[Any, dict[str, Any]]:
    """Unwrap {"frame": tensor, selected: ...} / (tensor, meta) wrappers."""
    meta: dict[str, Any] = {}
    current = value
    for _ in range(4):
        if isinstance(current, Mapping):
            meta = {**meta, **{str(kk): vv for kk, vv in current.items()}}
            hit = None
            for kk in ("frame", "Q", "Qv", "basis", "Q_learned", "tensor", "data", "value"):
                if kk in current:
                    hit = current[kk]
                    break
            if hit is None:
                break
            current = hit
            continue
        if isinstance(current, (tuple, list)) and current and (
            hasattr(current[0], "detach") or isinstance(current[0], np.ndarray)
            or isinstance(current[0], Mapping)
        ):
            if len(current) > 1 and isinstance(current[-1], Mapping):
                meta = {**meta, **{str(kk): vv for kk, vv in current[-1].items()}}
            current = current[0]
            continue
        break
    return current, meta


def _to_float64_2d(value: Any, name: str) -> np.ndarray:
    raw, _meta = _frame_and_meta(value)
    if hasattr(raw, "detach") and hasattr(raw, "cpu") and hasattr(raw, "numpy"):
        arr = np.asarray(raw.detach().cpu().numpy(), dtype=np.float64)
    else:
        arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _parse_flat_k_rep(key: Any) -> tuple[int, int] | None:
    """Parse '8:0', 'k8_r0', 'learned_8_0'-style flat keys -> (k, replicate)."""
    text = str(key).strip().lower()
    m = re.fullmatch(r"(?:learned[_:\- ]?)?k?(\d+)[_:\-/ ]r?(\d+)", text)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.fullmatch(r"(?:learned[_:\- ]?)?k?(\d+)", text)
    if m:
        return int(m.group(1)), 0
    return None


def _values_identical(a: Any, b: Any) -> bool:
    """True iff two defensively-parsed values are value-identical."""
    if a is b:
        return True

    def _as_array(value: Any) -> np.ndarray | None:
        if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
            try:
                return np.asarray(value.detach().cpu().numpy())
            except Exception:
                return None
        if isinstance(value, np.ndarray):
            return value
        return None

    arr_a, arr_b = _as_array(a), _as_array(b)
    if arr_a is not None or arr_b is not None:
        other_b = arr_b if arr_b is not None else _as_array(b)
        other_a = arr_a if arr_a is not None else _as_array(a)
        if other_a is None or other_b is None:
            return False
        return bool(other_a.shape == other_b.shape and np.array_equal(other_a, other_b))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a.keys()) == set(b.keys()) and all(
            _values_identical(a[kk], b[kk]) for kk in a
        )
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(
            _values_identical(x, y) for x, y in zip(a, b)
        )
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    try:
        eq = a == b
    except Exception:
        return False
    if isinstance(eq, bool):
        return eq
    if isinstance(eq, np.bool_):
        return bool(eq)
    return False


def extract_learned_frames(payload: Any) -> dict[int, dict[int, Any]]:
    """{k: {replicate: raw_frame_value}} from subspaces.pt, defensively.

    Duplicate (k, replicate) identities reached via different key forms
    (flat ``"k:rep"`` vs nested ``k -> rep`` etc.) are accepted only when
    their values are identical (deduped); conflicting duplicates raise
    ``ValueError`` (fail closed) instead of silently overwriting.
    """
    learned: dict[int, dict[int, Any]] = {}

    def add(k: Any, rep: Any, value: Any) -> None:
        k_int = _parse_int(k)
        if k_int is None or k_int < 1:
            return
        rep_int = _parse_int(rep)
        rep_key = 0 if rep_int is None else rep_int
        bucket = learned.setdefault(k_int, {})
        if rep_key in bucket:
            if _values_identical(bucket[rep_key], value):
                return
            raise ValueError(
                f"subspaces.pt: duplicate learned frame identity "
                f"(k={k_int}, replicate={rep_key}) with conflicting values; "
                f"failing closed"
            )
        bucket[rep_key] = value

    def walk_learned(node: Any) -> None:
        if isinstance(node, Mapping):
            for kk, vv in node.items():
                if isinstance(vv, Mapping) and not _looks_like_frame_meta(vv):
                    k_int = _parse_int(kk)
                    if k_int is not None:
                        for rep, frame in vv.items():
                            add(k_int, rep, frame)
                        continue
                    flat = _parse_flat_k_rep(kk)
                    if flat is not None:
                        add(flat[0], flat[1], vv)
                    continue
                if isinstance(vv, (list, tuple)) and vv and (
                    hasattr(vv[0], "detach") or isinstance(vv[0], np.ndarray)
                    or isinstance(vv[0], Mapping)
                ):
                    # A list of per-replicate frames under a k key.
                    if _parse_int(kk) is not None:
                        for rep_i, frame in enumerate(vv):
                            add(kk, rep_i, frame)
                        continue
                flat = _parse_flat_k_rep(kk)
                if flat is not None:
                    add(flat[0], flat[1], vv)
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk_learned(item)

    def _looks_like_frame_meta(mapping: Mapping[str, Any]) -> bool:
        return any(kk in mapping for kk in ("frame", "Q", "Qv", "basis", "tensor"))

    if isinstance(payload, Mapping):
        top_norm = {_norm_key(kk): vv for kk, vv in payload.items()}
        if "learned" in top_norm:
            walk_learned(top_norm["learned"])
        else:
            # Tuple keys (condition, k, replicate) or a bare {k: {rep: frame}}.
            handled = False
            for kk, vv in payload.items():
                if isinstance(kk, tuple) and len(kk) >= 2 and _norm_key(kk[0]) == "learned":
                    add(kk[1], kk[2] if len(kk) > 2 else 0, vv)
                    handled = True
            if not handled:
                walk_learned(payload)
    elif isinstance(payload, (list, tuple)):
        walk_learned(payload)
    if not learned:
        raise ValueError(
            "subspaces.pt: no learned frames found; expected runner convention "
            '{"learned": {k: {replicate: frame}}} (int or string keys)'
        )
    return learned


def _lens_group_for_key(key: Any) -> str | None:
    compact = _norm_key(key).replace("frame", "")
    gain = "gainaware" in compact
    base = compact.replace("gainaware", "")
    if base == "j":
        return "J_gainaware" if gain else "J"
    if base == "jpp":
        return "JPP_gainaware" if gain else "JPP"
    return None


def _atoms_group_for_key(key: Any) -> str | None:
    """Map a raw-atoms key (``J_atoms``, ``JPP_gainaware_atoms``, ...) to its group.

    Raw atoms are cone rays only; they never define a span group on their
    own (the ``Qv`` entry does), so this is kept separate from
    :func:`_lens_group_for_key`.
    """
    compact = _norm_key(key).replace("frame", "")
    if "atoms" not in compact:
        return None
    gain = "gainaware" in compact
    base = compact.replace("gainaware", "").replace("atoms", "")
    if base == "j":
        return "J_gainaware" if gain else "J"
    if base == "jpp":
        return "JPP_gainaware" if gain else "JPP"
    return None


def _best_innerval_fraction(fit: Mapping[str, Any]) -> float | None:
    """Mirror exp6_runner.best_innerval_fraction (explicit > history max > final)."""
    for kk in ("best_innerval_fraction", "final_innerval_fraction"):
        val = fit.get(kk)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            if kk == "best_innerval_fraction":
                return float(val)
    history = fit.get("history") or []
    values = [
        float(rec["innerval_fraction_recovered"])
        for rec in history
        if isinstance(rec, Mapping) and isinstance(rec.get("innerval_fraction_recovered"), (int, float))
    ]
    if values:
        return max(values)
    val = fit.get("final_innerval_fraction")
    return float(val) if isinstance(val, (int, float)) and math.isfinite(float(val)) else None


def _resolve_selected(run_dir: Path, learned_raw: Mapping[int, Mapping[int, Any]],
                      subspaces_payload: Any) -> tuple[dict[int, int], dict[int, dict[str, Any]]]:
    """Per-k selected replicate: results.jsonl > training_log > subspace meta > smallest."""
    selected: dict[int, int] = {}
    info: dict[int, dict[str, Any]] = {}

    def record(k: int, rep: int, source: str, converged: Any) -> None:
        selected[k] = int(rep)
        info[k] = {
            "replicate": int(rep),
            "selection_source": source,
            "selected_converged": None if converged is None else bool(converged),
        }

    # 1) results.jsonl selected flags (canonical in exp6_analysis).
    results_path = run_dir / "results.jsonl"
    if results_path.exists():
        flags: dict[tuple[int, int], tuple[Any, Any]] = {}
        with results_path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, Mapping) or row.get("condition") != "learned":
                    continue
                k_int, rep_int = _parse_int(row.get("k")), _parse_int(row.get("replicate"))
                if k_int is None or rep_int is None:
                    continue
                flags[(k_int, rep_int)] = (row.get("converged"), row.get("selected"))
        for k in learned_raw:
            reps = [rep for (kk, rep), (_cv, sel) in flags.items() if kk == k and sel is True]
            if len(reps) == 1 and reps[0] in learned_raw.get(k, {}):
                record(k, reps[0], "results.jsonl:selected", flags[(k, reps[0])][0])

    # 2) training_log.json fits (mirror exp6_runner.select_restart).
    remaining = [k for k in learned_raw if k not in selected]
    log_path = run_dir / "training_log.json"
    if remaining and log_path.exists():
        try:
            fits = (json.loads(log_path.read_text(encoding="utf-8")) or {}).get("fits") or []
        except (OSError, ValueError):
            fits = []
        learned_fits = [f for f in fits if isinstance(f, Mapping) and f.get("condition") == "learned"]
        for k in remaining:
            pool_all = [f for f in learned_fits if _parse_int(f.get("k")) == k]
            if not pool_all:
                continue
            pool = [f for f in pool_all if f.get("converged")] or pool_all

            def score(fit: Mapping[str, Any]) -> tuple[float, int]:
                best = _best_innerval_fraction(fit)
                rep = _parse_int(fit.get("replicate"))
                return (best if best is not None else float("-inf"), -(rep or 0))

            chosen = max(pool, key=score)
            rep = _parse_int(chosen.get("replicate"))
            if rep is not None and rep in learned_raw.get(k, {}):
                record(k, rep, "training_log.json:best_converged_innerval",
                       chosen.get("converged"))

    # 3) explicit metadata inside subspaces.pt: runner ``selected_by_k``
    #    (and legacy selected mappings) first, then per-frame
    #    ``selected=True`` wrappers. Malformed explicit selection fails
    #    closed (ValueError) rather than falling through to the fallback.
    remaining = [k for k in learned_raw if k not in selected]
    if remaining and isinstance(subspaces_payload, Mapping):
        explicit: dict[int, tuple[int, str, Any]] = {}

        def _add_explicit(k_int: int, rep_int: int, source: str, converged: Any) -> None:
            if k_int in explicit:
                if explicit[k_int][0] != rep_int:
                    raise ValueError(
                        f"subspaces.pt: conflicting explicit selected replicates "
                        f"for k={k_int} ({explicit[k_int][0]} vs {rep_int}); "
                        f"failing closed"
                    )
                return  # identical duplicate: dedupe
            explicit[k_int] = (rep_int, source, converged)

        def _rep_from_mapping_shaped(rep_raw: Any, desc: str) -> Any:
            if isinstance(rep_raw, Mapping):
                lowered = {str(kk).lower(): vv for kk, vv in rep_raw.items()}
                for cand_key in ("replicate", "rep", "index", "value"):
                    if cand_key in lowered:
                        return lowered[cand_key]
                raise ValueError(
                    f"subspaces.pt: malformed explicit selection {desc}: "
                    f"replicate field {rep_raw!r} is a mapping without a "
                    f"replicate/index/value entry; failing closed"
                )
            return rep_raw

        for kk, vv in subspaces_payload.items():
            norm = _norm_key(kk)
            if norm == "selectedbyk":
                if not isinstance(vv, Mapping):
                    raise ValueError(
                        f"subspaces.pt:selected_by_k must be a mapping "
                        f"{{k: {{replicate, converged, selected_converged, "
                        f"best_innerval_fraction}}}}, got {type(vv).__name__} "
                        f"{vv!r}; failing closed"
                    )
                for k_key, entry in vv.items():
                    k_int = _parse_int(k_key)
                    if k_int is None:
                        raise ValueError(
                            f"subspaces.pt:selected_by_k key {k_key!r} is not "
                            f"an integer k; failing closed"
                        )
                    desc = f"selected_by_k[k={k_int}]"
                    if isinstance(entry, Mapping):
                        lowered = {str(ek).lower(): ev for ek, ev in entry.items()}
                        if "replicate" not in lowered:
                            raise ValueError(
                                f"subspaces.pt: malformed explicit selection "
                                f"{desc}: missing 'replicate' field in "
                                f"{entry!r}; failing closed"
                            )
                        rep_raw = _rep_from_mapping_shaped(lowered["replicate"], desc)
                        converged = lowered.get(
                            "converged", lowered.get("selected_converged")
                        )
                    else:
                        # Defensive: a bare int-like entry {k: replicate}.
                        rep_raw = _rep_from_mapping_shaped(entry, desc)
                        converged = None
                    rep_int = _parse_int(rep_raw)
                    if rep_int is None:
                        raise ValueError(
                            f"subspaces.pt: malformed explicit selection "
                            f"{desc}: replicate {rep_raw!r} is not an integer "
                            f"replicate; failing closed"
                        )
                    _add_explicit(k_int, rep_int, "subspaces.pt:selected_by_k", converged)
            elif norm in ("selected", "selectedreplicates", "selectedreplicate"):
                if not isinstance(vv, Mapping):
                    raise ValueError(
                        f"subspaces.pt:{kk} must be a mapping {{k: replicate}} "
                        f"for explicit selected-restart metadata, got "
                        f"{type(vv).__name__} {vv!r}; failing closed"
                    )
                for k_key, rep_val in vv.items():
                    k_int = _parse_int(k_key)
                    desc = f"{kk}[{k_key!r}]"
                    rep_raw = _rep_from_mapping_shaped(rep_val, desc)
                    if isinstance(rep_val, Mapping):
                        lowered = {str(ek).lower(): ev for ek, ev in rep_val.items()}
                        conv = lowered.get("converged", lowered.get("selected_converged"))
                    else:
                        conv = None
                    rep_int = _parse_int(rep_raw)
                    if k_int is None or rep_int is None:
                        raise ValueError(
                            f"subspaces.pt: malformed explicit selection "
                            f"{desc}: k/replicate ({k_key!r}, {rep_val!r}) is "
                            f"not integer (k, replicate); failing closed"
                        )
                    _add_explicit(k_int, rep_int, "subspaces.pt:selected_mapping", conv)

        # Validate every explicit candidate that names a k: it must refer
        # to learned frames that actually exist.
        for k_int, (rep_int, _src, _conv) in explicit.items():
            if k_int not in learned_raw:
                raise ValueError(
                    f"subspaces.pt: explicit selected replicate {rep_int} "
                    f"for k={k_int} (selected_by_k/selected metadata), but "
                    f"no learned frames for k={k_int} in subspaces.pt; "
                    f"failing closed"
                )
            if rep_int not in learned_raw.get(k_int, {}):
                raise ValueError(
                    f"subspaces.pt: explicit selected replicate {rep_int} "
                    f"for k={k_int} (selected_by_k/selected metadata) does "
                    f"not exist in learned frames for k={k_int} "
                    f"(available replicates: {sorted(learned_raw.get(k_int, {}))}); "
                    f"failing closed"
                )

        for k in remaining:
            if k in explicit:
                rep_int, source, converged = explicit[k]
                record(k, rep_int, source, converged)
                continue
            marked = [rep for rep, val in learned_raw.get(k, {}).items()
                      if _frame_and_meta(val)[1].get("selected") is True]
            if len(marked) == 1:
                record(k, marked[0], "subspaces.pt:selected_metadata", None)

    # 4) flagged fallback: smallest replicate.
    for k in learned_raw:
        if k not in selected:
            rep = min(learned_raw[k])
            record(k, rep, "fallback_smallest_replicate_no_selection_metadata", None)
    return selected, info


# ---------------------------------------------------------------------------
# aggregation helpers
# ---------------------------------------------------------------------------


def _distinct_key(qv: np.ndarray, omega: np.ndarray, group: str) -> str:
    sketch = qv @ (qv.T @ omega)
    digest = hashlib.sha256(np.round(sketch, 10).tobytes()).hexdigest()
    return f"{group}|r{qv.shape[1]}|{digest[:24]}"


def _aggregate(records: list[dict[str, Any]], k_eff: int, d: int) -> dict[str, Any]:
    recalls = [float(r["recall"]) for r in records]
    precisions = [float(r["precision"]) for r in records]
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault(str(rec["distinct_key"]), []).append(rec)
    distinct_recalls = [float(np.mean([r["recall"] for r in vals])) for vals in groups.values()]
    distinct_precisions = [
        float(np.mean([r["precision"] for r in vals])) for vals in groups.values()
    ]
    theory = k_eff / float(d) if d else None
    mean_recall = float(np.mean(recalls))
    return {
        "n": len(records),
        "n_pairs": len(records),
        "mean_recall": mean_recall,
        "mean_precision": float(np.mean(precisions)),
        "mean_S": float(np.mean([float(r["S"]) for r in records])),
        "distinct_mean_recall": float(np.mean(distinct_recalls)),
        "distinct_mean_precision": float(np.mean(distinct_precisions)),
        "n_distinct_frames": len(groups),
        "mean_theory_recall": theory,
        "enrichment_mean_recall": (mean_recall / theory) if theory else None,
        "k_eff": int(k_eff),
    }


def _null_stats(draws: np.ndarray, observed: float, k_eff: int, d: int,
                n_pairs: int, B: int) -> dict[str, Any]:
    pct = np.percentile(draws, [2.5, 50.0, 95.0, 97.5]) if draws.size else np.zeros(4)
    var = float(np.var(draws, ddof=1)) if draws.size > 1 else 0.0
    return {
        "mean": float(np.mean(draws)) if draws.size else None,
        "var": var,
        "sd": float(math.sqrt(var)),
        "percentiles": {"2.5": float(pct[0]), "50.0": float(pct[1]),
                        "95.0": float(pct[2]), "97.5": float(pct[3])},
        "mean_theory": k_eff / float(d),
        "observed_mean_recall": float(observed),
        "p_value_one_sided_greater": float((1.0 + float(np.sum(draws >= observed))) / (B + 1.0)),
        "B": int(B),
        "n_pairs": int(n_pairs),
        "seed": None,
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(kk): _jsonable(vv) for kk, vv in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(vv) for vv in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


# ---------------------------------------------------------------------------
# main computation
# ---------------------------------------------------------------------------


def compute_overlap_summary(
    run_dir: str | Path,
    *,
    B: int = DEFAULT_B,
    seed: Any = DEFAULT_SEED,
    chunk_size: int = 256,
) -> dict[str, Any]:
    if int(B) < 1:
        raise ValueError(f"B must be >= 1, got {B}")
    if int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    run_dir = Path(run_dir)
    warnings: list[str] = []

    frames_path = run_dir / "overlap_frames.pt"
    subspaces_path = run_dir / "subspaces.pt"
    if not frames_path.exists():
        raise FileNotFoundError(f"overlap_frames.pt not found in {run_dir}")
    if not subspaces_path.exists():
        raise FileNotFoundError(f"subspaces.pt not found in {run_dir}")
    frames_payload = _torch_load(frames_path)
    subspaces_payload = _torch_load(subspaces_path)
    if not isinstance(frames_payload, Mapping) or not frames_payload:
        raise ValueError("overlap_frames.pt must be a non-empty {pair_id: {...}} mapping")

    learned_raw = extract_learned_frames(subspaces_payload)
    selected_rep, selection_info = _resolve_selected(run_dir, learned_raw, subspaces_payload)

    # ---- learned frames (selected per k), orthonormalized for span metrics
    learned: dict[int, dict[str, Any]] = {}
    learned_excluded: dict[str, str] = {}
    d_ambient: int | None = None
    for k in sorted(learned_raw):
        rep = selected_rep[k]
        try:
            arr = _to_float64_2d(learned_raw[k][rep], f"learned[k={k},rep={rep}]")
        except (ValueError, TypeError) as exc:
            learned_excluded[str(k)] = f"bad_frame:{exc}"
            continue
        if arr.shape[0] == k and arr.shape[1] != k and arr.shape[1] > arr.shape[0]:
            arr = np.ascontiguousarray(arr.T)  # defensively accept a transposed [k, d]
        if d_ambient is None:
            d_ambient = int(arr.shape[0])
        elif int(arr.shape[0]) != d_ambient:
            learned_excluded[str(k)] = f"d_mismatch:{arr.shape[0]}!={d_ambient}"
            continue
        q_orth, k_eff = _orthonormalize(arr)
        if k_eff < 1:
            learned_excluded[str(k)] = "degenerate_r0"
            continue
        learned[k] = {
            "replicate": int(rep),
            "raw": arr,
            "Q": q_orth,
            "k_eff": int(k_eff),
            "nominal_k": int(k),
        }
    if not learned:
        raise ValueError("no usable learned frames in subspaces.pt")

    # ---- per-pair observed frames (orthonormalized) + saved columns for cone
    rng_sketch = np.random.default_rng(DEFAULT_SEED)
    omega: np.ndarray | None = None
    group_frames: dict[str, list[dict[str, Any]]] = {g: [] for g in ALL_GROUPS}
    groups_present: set[str] = set()
    excl: dict[str, dict[str, int]] = {
        g: {"missing": 0, "bad_shape": 0, "nonfinite": 0, "degenerate_r0": 0, "d_mismatch": 0}
        for g in ALL_GROUPS
    }
    pair_ids = sorted(frames_payload.keys(), key=lambda x: str(x))
    for pair_id in pair_ids:
        entry = frames_payload[pair_id]
        if isinstance(entry, Mapping) and "frames" in entry and isinstance(entry["frames"], Mapping):
            entry = entry["frames"]
        if not isinstance(entry, Mapping):
            for gname in PRIMARY_GROUPS:
                excl[gname]["bad_shape"] += 1
            continue
        by_group: dict[str, Any] = {}
        atoms_by_group: dict[str, Any] = {}
        for kk, vv in entry.items():
            grp = _lens_group_for_key(kk)
            if grp is not None and grp not in by_group:
                by_group[grp] = vv
            agrp = _atoms_group_for_key(kk)
            if agrp is not None and agrp not in atoms_by_group:
                atoms_by_group[agrp] = vv
        groups_present.update(by_group.keys())
        for gname in ALL_GROUPS:
            if gname not in by_group:
                excl[gname]["missing"] += 1
                continue
            try:
                saved = _to_float64_2d(by_group[gname], f"pair {pair_id} {gname}")
            except ValueError as exc:
                reason = "nonfinite" if "finite" in str(exc) else "bad_shape"
                excl[gname][reason] += 1
                continue
            except TypeError:
                excl[gname]["bad_shape"] += 1
                continue
            if int(saved.shape[0]) != int(d_ambient):
                excl[gname]["d_mismatch"] += 1
                continue
            if omega is None:
                omega = rng_sketch.standard_normal((int(d_ambient), 8))
            qv, r_eff = _orthonormalize(saved)
            if r_eff < 1:
                excl[gname]["degenerate_r0"] += 1
                continue
            # Raw cone rays when the runner saved them (J_atoms etc.);
            # unusable atoms (bad shape / nonfinite / d mismatch) fall back
            # to the saved Qv columns for cone only, flagged in the output.
            atoms_arr: np.ndarray | None = None
            if gname in atoms_by_group:
                try:
                    cand_atoms = _to_float64_2d(
                        atoms_by_group[gname], f"pair {pair_id} {gname}_atoms"
                    )
                except (ValueError, TypeError):
                    cand_atoms = None
                if cand_atoms is not None and int(cand_atoms.shape[0]) == int(d_ambient):
                    atoms_arr = cand_atoms
            group_frames[gname].append({
                "pair_id": str(pair_id),
                "Qv": qv,
                "r_eff": int(r_eff),
                "saved": saved,
                "atoms": atoms_arr,
                "distinct_key": _distinct_key(qv, omega, gname),
            })
    present_groups = [g for g in ALL_GROUPS if g in groups_present]
    gainaware_present = any(g in groups_present for g in GAIN_GROUPS)
    if not gainaware_present:
        warnings.append("gainaware frames absent from overlap_frames.pt; sensitivity skipped")

    # ---- per (k, group) records + cone
    by_k: dict[str, Any] = {}
    cone_section: dict[str, Any] = {}
    per_pair: list[dict[str, Any]] = []
    cone_skip_by_k_group: dict[str, int] = {}
    cone_source_counts: dict[str, int] = {"raw_atoms": 0, "qv_fallback": 0}
    records_by_cell: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for k in sorted(learned):
        info = learned[k]
        q_orth, q_raw, k_eff = info["Q"], info["raw"], int(info["k_eff"])
        by_k[str(k)] = {}
        cone_section[str(k)] = {}
        for gname in present_groups:
            records: list[dict[str, Any]] = []
            cone_values: list[dict[str, Any]] = []
            for frame in group_frames[gname]:
                s_val = _subspace_S(q_orth, frame["Qv"])
                r_eff = int(frame["r_eff"])
                cone_value: float | None = None
                cone_source: str | None = None
                # Frozen S3 rays are the RAW atoms; Qv columns are only a
                # flagged fallback (QR changes the positive cone, RV3-F4).
                frame_atoms = frame.get("atoms")
                if frame_atoms is not None and int(frame_atoms.shape[1]) == 2:
                    cone_value = _cone_capture(q_raw, frame_atoms)
                    cone_source = "raw_atoms"
                elif frame_atoms is None and int(frame["saved"].shape[1]) == 2:
                    cone_value = _cone_capture(q_raw, frame["saved"])
                    cone_source = "qv_fallback"
                else:
                    key = f"{k}:{gname}"
                    cone_skip_by_k_group[key] = cone_skip_by_k_group.get(key, 0) + 1
                if cone_value is not None and cone_source is not None:
                    cone_source_counts[cone_source] += 1
                    cone_values.append({
                        "cone": cone_value,
                        "distinct_key": frame["distinct_key"],
                        "cone_rays_source": cone_source,
                    })
                rec = {
                    "pair_id": frame["pair_id"],
                    "group": gname,
                    "distinct_key": frame["distinct_key"],
                    "S": float(s_val),
                    "recall": float(s_val / r_eff),
                    "precision": float(s_val / k_eff),
                    "r_eff": r_eff,
                    "cone_capture": cone_value,
                    "cone_rays_source": cone_source,
                }
                records.append(rec)
                per_pair.append({
                    "pair_id": frame["pair_id"],
                    "k": int(k),
                    "nominal_k": int(info["nominal_k"]),
                    "k_eff": k_eff,
                    "lens": gname,
                    "S": float(s_val),
                    "recall": float(s_val / r_eff),
                    "precision": float(s_val / k_eff),
                    "r_eff": r_eff,
                    "cone_capture": cone_value,
                    "cone_rays_source": cone_source,
                    "distinct_key": frame["distinct_key"],
                })
            records_by_cell[(k, gname)] = records
            if records:
                agg = _aggregate(records, k_eff, int(d_ambient))
                agg["nominal_k"] = int(info["nominal_k"])
                by_k[str(k)][gname] = agg
            if records:
                # Headline cone (G6): ONLY raw-atom pairs count. Qv-fallback
                # values are diagnostic (cone_qv_fallback), never headline;
                # with no raw-atom pair the headline cone is null.
                def _cone_agg(vals: list[dict[str, Any]]) -> dict[str, Any]:
                    groups: dict[str, list[float]] = {}
                    for cv in vals:
                        groups.setdefault(cv["distinct_key"], []).append(float(cv["cone"]))
                    return {
                        "mean_cone_capture": float(np.mean([c["cone"] for c in vals])),
                        "distinct_mean_cone_capture": float(
                            np.mean([float(np.mean(vv)) for vv in groups.values()])
                        ),
                        "n": len(vals),
                        "n_distinct_frames": len(groups),
                    }

                raw_values = [c for c in cone_values if c["cone_rays_source"] == "raw_atoms"]
                qv_values = [c for c in cone_values if c["cone_rays_source"] == "qv_fallback"]
                raw_agg = _cone_agg(raw_values) if raw_values else None
                headline_cone = raw_agg["mean_cone_capture"] if raw_agg else None
                if raw_values:
                    cone_reason = None
                elif qv_values:
                    cone_reason = "no_raw_atoms_qv_fallback_only"
                else:
                    cone_reason = "no_cone_values"
                cone_section[str(k)][gname] = {
                    "cone": headline_cone,
                    "mean_cone_capture": headline_cone,
                    "distinct_mean_cone_capture": (
                        raw_agg["distinct_mean_cone_capture"] if raw_agg else None
                    ),
                    "cone_reason": cone_reason,
                    "cone_rays_source": (
                        "raw_atoms" if raw_values else ("qv_fallback" if qv_values else None)
                    ),
                    "n": len(raw_values),
                    "n_raw_atoms": len(raw_values),
                    "n_qv_fallback": len(qv_values),
                    "n_distinct_frames": raw_agg["n_distinct_frames"] if raw_agg else 0,
                    "n_skipped_frame_cols_ne2": int(cone_skip_by_k_group.get(f"{k}:{gname}", 0)),
                    "cone_qv_fallback": _cone_agg(qv_values) if qv_values else None,
                }

    # ---- shared-draw Haar null (primary no-gain groups; same seed = shared draws)
    null_section: dict[str, Any] = {}
    null_api_used = "bbq_jpp.overlap.shared_haar_null" if _ov_shared is not None \
        else "local_shared_haar_null_fallback"
    for k in sorted(learned):
        k_eff = int(learned[k]["k_eff"])
        entry_null: dict[str, Any] = {}
        draws_by_group: dict[str, np.ndarray] = {}
        for gname in PRIMARY_GROUPS:
            frames = [f["Qv"] for f in group_frames.get(gname, [])]
            records = records_by_cell.get((k, gname), [])
            if not frames or not records:
                continue
            draws, api_used = _shared_null_draws(
                frames, int(d_ambient), k_eff, int(B), seed, int(chunk_size)
            )
            null_api_used = api_used
            draws_by_group[gname] = draws
            stats = _null_stats(
                draws, float(np.mean([r["recall"] for r in records])),
                k_eff, int(d_ambient), len(records), int(B),
            )
            stats["seed"] = None if seed is None else int(seed)  # type: ignore[arg-type]
            stats["distinct_mean_recall"] = by_k[str(k)][gname]["distinct_mean_recall"]
            entry_null[gname] = stats
        # Gain-aware groups are descriptive only (G6): no shared-null
        # draws/p-values are computed for them; only primary J/JPP get those.
        for gname in GAIN_GROUPS:
            if gname not in present_groups:
                continue
            agg = by_k.get(str(k), {}).get(gname, {})
            entry_null[gname] = {
                "null_p": None,
                "p_value_one_sided_greater": None,
                "null_note": "descriptive_only_not_computed",
                "observed_mean_recall": agg.get("mean_recall"),
                "n_pairs": int(agg.get("n", len(records_by_cell.get((k, gname), [])))),
                "B": None,
            }
            if agg:
                agg["null_p"] = None
                agg["null_note"] = "descriptive_only_not_computed"
        if draws_by_group:
            total_n = sum(len(records_by_cell.get((k, g), [])) for g in draws_by_group)
            comb_draws = sum(
                draws * (len(records_by_cell.get((k, g), [])) / total_n)
                for g, draws in draws_by_group.items()
            )
            comb_obs = float(np.mean([
                r["recall"] for g in draws_by_group for r in records_by_cell.get((k, g), [])
            ]))
            comb_stats = _null_stats(comb_draws, comb_obs, k_eff, int(d_ambient), total_n, int(B))
            comb_stats["seed"] = None if seed is None else int(seed)  # type: ignore[arg-type]
            entry_null["combined_primary"] = comb_stats
        if "J" in draws_by_group and "JPP" in draws_by_group:
            diff_draws = draws_by_group["J"] - draws_by_group["JPP"]
            diff_obs = float(
                by_k[str(k)]["J"]["mean_recall"] - by_k[str(k)]["JPP"]["mean_recall"]
            )
            pct = np.percentile(diff_draws, [2.5, 50.0, 95.0, 97.5])
            entry_null["diff_J_minus_JPP"] = {
                "observed": diff_obs,
                "null_mean": float(np.mean(diff_draws)),
                "null_sd": float(np.std(diff_draws, ddof=1)) if diff_draws.size > 1 else 0.0,
                "percentiles": {"2.5": float(pct[0]), "50.0": float(pct[1]),
                                "95.0": float(pct[2]), "97.5": float(pct[3])},
                "p_value_two_sided": float(
                    (1.0 + float(np.sum(np.abs(diff_draws) >= abs(diff_obs)))) / (int(B) + 1.0)
                ),
                "B": int(B),
            }
        if entry_null:
            null_section[str(k)] = entry_null

    # ---- by_lens transpose + denominators + spectrum
    by_lens: dict[str, Any] = {}
    for gname in present_groups:
        by_lens[gname] = {
            str(k): by_k[str(k)][gname] for k in sorted(learned) if gname in by_k.get(str(k), {})
        }

    spectrum: dict[str, Any] | None = None
    spectrum_path = run_dir / "j24_spectrum.json"
    if spectrum_path.exists():
        try:
            raw_spec = json.loads(spectrum_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw_spec = None
        if isinstance(raw_spec, Mapping):
            spectrum = {}
            for kk in ("d", "effective_rank", "participation_ratio", "energy_rank_90",
                       "frac_energy_top16", "frac_energy_top128", "condition",
                       "sigma_max", "sigma_min", "singular_values_top10",
                       "singular_values_bottom10"):
                if kk in raw_spec:
                    spectrum[kk] = _jsonable(raw_spec[kk])
            if isinstance(raw_spec.get("singular_values"), list):
                spectrum["n_singular_values"] = len(raw_spec["singular_values"])
            if spectrum.get("condition") is None and "condition" in raw_spec:
                spectrum["condition_nonfinite"] = True
    if spectrum is None:
        warnings.append("j24_spectrum.json missing or unreadable; spectrum omitted")

    runner_excl: Any = None
    universe_total: int | None = None
    summary_path = run_dir / "summary_run.json"
    if summary_path.exists():
        try:
            summary_doc = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary_doc = {}
        if isinstance(summary_doc, Mapping):
            runner_excl = _jsonable(summary_doc.get("overlap_exclusions"))
            if isinstance(runner_excl, Mapping):
                universe_total = _parse_int(runner_excl.get("pairs_total"))

    r1_count = sum(1 for g in present_groups for f in group_frames[g] if f["r_eff"] != 2)
    if r1_count:
        warnings.append(
            f"{r1_count} analyzed (group,pair) frames have r_eff != 2; "
            "recall uses S/r_eff there (= S/2 otherwise)"
        )
    for k in sorted(learned):
        src = selection_info.get(k, {}).get("selection_source", "")
        if str(src).startswith("fallback"):
            warnings.append(f"k={k}: no selected-restart metadata; used smallest replicate")

    # Cone-rays provenance: any Qv-fallback cone value means the published
    # cone numbers are not (all) the frozen S3 raw-atom quantity (RV3-F4).
    if cone_source_counts["qv_fallback"] > 0:
        cone_rays_source = "qv_fallback"
        warnings.append(
            "cone capture used saved Qv columns as rays for "
            f"{cone_source_counts['qv_fallback']} (k,group,pair) value(s) "
            "(raw *_atoms absent/unusable); Qv-cone capture is NOT the frozen "
            "S3 raw-atom cone quantity"
        )
    elif cone_source_counts["raw_atoms"] > 0:
        cone_rays_source = "raw_atoms"
    else:
        cone_rays_source = "qv_fallback"

    denominators: dict[str, Any] = {
        "pairs_total_heldout_frame_universe": universe_total,
        "pairs_in_overlap_frames_file": len(pair_ids),
        "runner_overlap_exclusions": runner_excl,
        "gainaware_present": bool(gainaware_present),
        "groups_present": present_groups,
        "by_group": {
            gname: {
                "pairs_in_file": len(pair_ids),
                "analyzed": len(group_frames.get(gname, [])),
                "excluded_missing": excl[gname]["missing"],
                "excluded_bad_shape": excl[gname]["bad_shape"],
                "excluded_nonfinite": excl[gname]["nonfinite"],
                "excluded_degenerate_r0": excl[gname]["degenerate_r0"],
                "excluded_d_mismatch": excl[gname]["d_mismatch"],
                "r_eff_counts": {
                    str(rv): sum(1 for f in group_frames.get(gname, []) if f["r_eff"] == rv)
                    for rv in sorted({f["r_eff"] for f in group_frames.get(gname, [])})
                },
                "n_distinct_frames": len({f["distinct_key"] for f in group_frames.get(gname, [])}),
            }
            for gname in present_groups
        },
        "cone_skipped_frame_cols_ne2_by_k_group": cone_skip_by_k_group,
        "selected_frames": {
            str(k): {
                **selection_info.get(k, {}),
                "nominal_k": int(learned[k]["nominal_k"]) if k in learned else int(k),
                "k_eff": int(learned[k]["k_eff"]) if k in learned else None,
                "status": "analyzed" if k in learned else learned_excluded.get(str(k), "excluded"),
            }
            for k in sorted(learned_raw)
        },
        "learned_ks_excluded": learned_excluded,
        "j24_spectrum_present": spectrum is not None,
    }

    # Gain-aware section (G6): descriptive only, never a shared-null p-value.
    gainaware_section: dict[str, Any] = {
        "present": bool(gainaware_present),
        "null_p": None,
        "null_note": "descriptive_only_not_computed",
        "by_k": {
            str(k): {
                gname: null_section.get(str(k), {}).get(
                    gname,
                    {"null_p": None, "null_note": "descriptive_only_not_computed"},
                )
                for gname in GAIN_GROUPS
                if gname in present_groups
            }
            for k in sorted(learned)
        },
    }

    summary: dict[str, Any] = {
        "label": LABEL,
        "gainaware": gainaware_section,
        "meta": {
            "run_dir": str(run_dir),
            "d": int(d_ambient),
            "ks_nominal": sorted(int(k) for k in learned),
            "null_B": int(B),
            "null_seed": None if seed is None else int(seed),  # type: ignore[arg-type]
            "null_chunk_size": int(chunk_size),
            "null_api_used": null_api_used,
            "cone_rays_source": cone_rays_source,
            "cone_rays_source_counts": dict(cone_source_counts),
            "overlap_api_available": {
                "shared_haar_null": _ov_shared is not None,
                "cone_capture_2atom": _ov_cone is not None,
                "subspace_overlap": _ov_subspace is not None,
                "orthonormalize_atoms": _ov_orth is not None,
            },
            "definitions": {
                "S": "||Q^T Qv||_F^2 = sum cos^2(theta_j)",
                "recall": "S/r_eff (S/2 when r_eff=2)",
                "precision": "S/k_eff",
                "cone": (
                    "headline exact 2-atom NNLS capture ONLY over raw *_atoms "
                    "pairs (cone/mean_cone_capture, cone_reason null); with no "
                    "raw-atom pair cone is null with "
                    "cone_reason='no_raw_atoms_qv_fallback_only' and Qv-fallback "
                    "values appear only under diagnostic cone_qv_fallback"
                ),
                "gainaware_null": (
                    "gain-aware groups are descriptive only: null_p=null, "
                    "null_note='descriptive_only_not_computed' (only primary "
                    "J/JPP get shared-null p-values)"
                ),
                "distinct_frame": "projector-sketch exact-duplicate grouping",
                "null": "shared-draw Haar MC, one draw per replicate across pairs/lenses",
            },
            "j24_spectrum": spectrum,
            "warnings": warnings,
        },
        "by_k": by_k,
        "by_lens": by_lens,
        "null": null_section,
        "cone": cone_section,
        "denominators": denominators,
        "per_pair": per_pair,
    }
    return _jsonable(summary)


def format_table(summary: Mapping[str, Any]) -> str:
    lines = [
        f"{LABEL} (offline, d={summary.get('meta', {}).get('d')})",
        "k lens n distinct recall precision distinct_recall null_mean p_value cone_mean",
    ]
    by_k = summary.get("by_k") or {}
    nulls = summary.get("null") or {}
    cone = summary.get("cone") or {}
    for k in sorted(by_k, key=lambda x: int(x) if str(x).lstrip('-').isdigit() else str(x)):
        for gname in PRIMARY_GROUPS:
            agg = (by_k.get(k) or {}).get(gname)
            if not agg:
                continue
            nstats = ((nulls.get(k) or {}).get(gname) or {})
            cstats = ((cone.get(k) or {}).get(gname) or {})
            lines.append(
                f"{k} {gname} {agg.get('n')} {agg.get('n_distinct_frames')} "
                f"{float(agg.get('mean_recall', float('nan'))):.6g} "
                f"{float(agg.get('mean_precision', float('nan'))):.6g} "
                f"{float(agg.get('distinct_mean_recall', float('nan'))):.6g} "
                f"{nstats.get('mean')} {nstats.get('p_value_one_sided_greater')} "
                f"{cstats.get('mean_cone_capture')}"
            )
    for warning in (summary.get("meta") or {}).get("warnings") or []:
        lines.append(f"warning: {warning}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="collected run directory")
    parser.add_argument("--out", default=None,
                        help="output overlap_summary.json path (default <run-dir>/overlap_summary.json)")
    parser.add_argument("--null-b", type=int, default=DEFAULT_B,
                        help=f"shared-draw Haar replicates (default {DEFAULT_B})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--chunk-size", type=int, default=256)
    args = parser.parse_args(argv)

    if int(args.null_b) < 1:
        print(f"error: --null-b must be >= 1, got {args.null_b}", file=sys.stderr)
        return 2
    if int(args.chunk_size) < 1:
        print(f"error: --chunk-size must be >= 1, got {args.chunk_size}", file=sys.stderr)
        return 2

    run_dir = Path(args.run_dir)
    out_path = Path(args.out) if args.out else run_dir / "overlap_summary.json"
    try:
        summary = compute_overlap_summary(
            run_dir, B=int(args.null_b), seed=int(args.seed), chunk_size=int(args.chunk_size)
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, RuntimeError, EOFError,
            pickle.UnpicklingError, zipfile.BadZipFile) as exc:
        # Expected load/IO/schema failures (incl. torch.load RuntimeError):
        # concise stderr + exit 2, like plot_exp6/collect drivers. Genuine
        # bugs (other exception types) still traceback.
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_table(summary))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
