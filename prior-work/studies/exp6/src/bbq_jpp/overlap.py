"""Exp-6 frame overlap: learned subspace vs Exp-1 atom frames.

Frozen definitions (``research/exp6/SYNTHESIS-FREEZE.md`` R5 AMEND / §3
and §9.14, ``w1-10-overlap-math.md``, w1-03 §6.1):

* Primary label is **"Exp-1 C1-frame overlap"** (the frozen label for
  ``span(V)`` overlap; no other span-equals-cone label is licensed).
* For a learned orthonormal frame ``Q [d,k]`` and an orthonormalized
  Exp-1 atom frame ``Qv [d,r]`` (``r <= 2`` for two atoms), with
  ``P_k = Q Q^T`` and ``P_V = Qv Qv^T``::

      S        = ||P_k P_V||_F^2 = ||Q^T Qv||_F^2 = sum_j cos^2(theta_j)
      recall   = S / r      (primary; E = k/d under the Haar null)
      precision= S / k      (E = r/d under the Haar null)

  ``cos(theta_j)`` are the singular values (principal-angle cosines) of
  ``Q^T Qv``, descending. ``S = min(k,r)`` iff the smaller subspace is
  contained in the larger.
* Haar null (single fixed frame): ``E[S] = k r / d`` and
  ``Var(S) = 2 k r (d-k)(d-r) / (d^2 (d-1)(d+2))`` (w1-10 §4).

pinv ≡ QR projector: for a full-rank frame ``V``,
``V V^+ = V (V^T V)^{-1} V^T = Q Q^T`` for ``Q`` from reduced QR, and the
Exp-1 clamp subtracts exactly ``V V^+ h = P_V h``. Overlap metrics are
functions of the projector only, so they are computed from the QR basis
``Qv`` (never ``V^+`` for the span metrics), in float64. The cheap
2-atom cone capture is exact 2-variable NNLS by active-set enumeration
(see :func:`cone_capture_2atom`); it is **not** clipped ``pinv(V) @ U``
coordinates.

Shared-draw null: :func:`shared_haar_null` draws ONE Haar ``k``-frame per
replicate and applies it to every pair frame, giving the null distribution
of the *mean* recall. Its variance is generally not the single-frame
variance divided by ``N`` (see that function's docstring).

Only NumPy is required. Inputs may be NumPy arrays, array-likes, or
CPU-transferable torch tensors (duck-typed, so torch stays optional here).
All computation is float64: fp16/fp32 inputs are accepted warning-free and
cast to float64 internally (see :func:`validate_frame_dtype`). Casting does
not restore orthonormality lost in low-precision storage; re-orthonormalize
upstream if a frame was stored in fp16.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Iterable, Mapping, Tuple

import numpy as np

__all__ = [
    "validate_frame_dtype",
    "orthonormalize_atoms",
    "subspace_overlap",
    "haar_null_recall",
    "shared_haar_null",
    "aggregate_overlap",
    "j_spectrum_report",
    "cone_capture_2atom",
]

_EPS = float(np.finfo(np.float64).eps)
# Cap on elements held in one Monte Carlo chunk (Gaussian frame + its QR
# factor are each this large; ~2M float64 ~= 16 MB per array).
_HAAR_TARGET_ELEMS = 2_000_000


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _as_float64_2d(value: Any, name: str) -> np.ndarray:
    """Convert an array-like / torch tensor to a finite float64 2-D array."""
    # Duck-type torch tensors without importing torch.
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        try:
            value = value.detach().cpu().numpy()
        except Exception as exc:  # pragma: no cover - exotic tensor-likes
            raise TypeError(f"{name} could not be converted to a NumPy array") from exc
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a numeric 2-D array") from exc
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def validate_frame_dtype(value: Any, name: str = "frame") -> np.dtype:
    """Validate a frame's dtype, accepting fp16/fp32 warning-free.

    This is a dtype gate only: it inspects the input dtype without
    converting or copying, so fp16 and fp32 arrays pass with no warning
    (NumPy only warns on lossy *down*casts, which never happen here).
    The computational functions in this module then cast float16 /
    float32 / float64 inputs to float64 internally via
    :func:`_as_float64_2d`, so all arithmetic (QR, SVD, Gram matrices)
    runs at float64 accuracy regardless of storage dtype.

    Parameters
    ----------
    value:
        Array-like, NumPy array, or CPU-transferable torch tensor.
    name:
        Label used in the error message.

    Returns
    -------
    np.dtype
        The input's dtype (kind ``"f"``). Note ``np.dtype(np.float16) ==
        "float16"`` is True, so string comparisons also work.

    Raises
    ------
    TypeError
        If the dtype is not floating point (e.g. int/complex/bool/object).
        Shape and finiteness are *not* checked here; the computational
        functions check those after casting to float64.
    """
    raw_dtype: Any = None
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        # Torch-like tensor: read dtype without a host transfer.
        raw_dtype = getattr(value, "dtype", None)
        if raw_dtype is None:  # pragma: no cover - exotic tensor-likes
            try:
                raw_dtype = value.detach().cpu().numpy().dtype
            except Exception as exc:
                raise TypeError(f"{name} could not be converted to a NumPy array") from exc
    else:
        try:
            raw_dtype = np.asarray(value).dtype
        except Exception as exc:
            raise TypeError(f"{name} must be a numeric array") from exc
    try:
        dtype = np.dtype(raw_dtype)
    except TypeError:
        # Torch dtypes may stringify as e.g. "torch.float16".
        text = str(raw_dtype).lower()
        mapping = {
            "float16": np.float16,
            "half": np.float16,
            "float32": np.float32,
            "float": np.float32,
            "float64": np.float64,
            "double": np.float64,
        }
        for key, target in mapping.items():
            if text.endswith(key):
                dtype = np.dtype(target)
                break
        else:  # pragma: no cover - unrecognised dtype spellings
            raise TypeError(f"{name} has unrecognised dtype {raw_dtype!r}")
    if dtype.kind != "f":
        raise TypeError(
            f"{name} must have a floating dtype (float16/float32/float64), "
            f"got {dtype}"
        )
    return dtype


# ---------------------------------------------------------------------------
# 1. orthonormalize atoms
# ---------------------------------------------------------------------------


def orthonormalize_atoms(
    atoms: Any, tol: float | None = None
) -> Tuple[np.ndarray, int]:
    """Orthonormal basis of ``span(atoms)`` via greedy orthogonalization.

    Columns are processed in original order: each column has its
    projections onto the already-accepted orthonormal set subtracted
    (twice, for numerical stability), and is accepted -- normalized --
    iff the residual norm exceeds ``tol``. Zero and (near-)dependent
    columns are skipped *wherever they occur*: a zero leading or
    intermediate column never hides a later independent column, and
    duplicate columns contribute no new direction. (An unpivoted QR
    diagonal rule cannot guarantee this: after a zero pivot,
    Householder QR can report a zero diagonal residual for a later
    independent column.)

    Parameters
    ----------
    atoms:
        ``[d, r_in]`` array of unit columns (the Exp-1 case is ``r_in=2``),
        possibly near-parallel. Non-unit finite columns are accepted; the
        default rank tolerance is scale-relative. All-zero columns have
        residual norm 0 and are dropped.
    tol:
        Absolute threshold on the residual norm after projecting out the
        accepted set: columns with residual norm ``<= tol`` are dropped.
        Default (``None``) follows the standard ``matrix_rank`` rule
        ``tol = max(d, r_in) * eps_float64 * scale`` with
        ``scale = max_j ||atoms[:, j]||`` (cf. w1-10 §3.2, there stated
        for SVD singular values).

    Returns
    -------
    (Qv, r_eff):
        ``Qv`` is ``[d, r_eff]`` float64 with orthonormal columns spanning
        the retained directions, in original column order;
        ``r_eff == Qv.shape[1]`` (0 only when no column passes the rule,
        e.g. an all-zero input). ``Qv Qv^T`` equals the pinv projector
        ``atoms @ pinv(atoms)`` whenever the dropped columns are exact
        zero/dependent combinations (see module docstring); when a
        near-parallel column is dropped by ``tol`` it is the projector
        onto the effectively-independent directions only.

    Notes
    -----
    For two unit atoms this is exactly: a second atom within ``tol`` of
    parallel to the first gives ``r_eff = 1``. Moderately near-parallel
    frames (e.g. ``|cos| = 0.999``, residual norm ``~= 0.045``) are
    *kept* at the default tolerance, matching w1-10 §3.2 (primary
    includes rank-2 frames; report/exclude near-parallel ones only as a
    labelled sensitivity).
    """
    arr = _as_float64_2d(atoms, "atoms")
    d, n_cols = arr.shape
    if d < 1 or n_cols < 1:
        raise ValueError(f"atoms must have shape [d, r] with d, r >= 1, got {arr.shape}")
    if tol is not None:
        if isinstance(tol, bool) or not isinstance(tol, (int, float, np.integer, np.floating)):
            raise TypeError("tol must be a real number or None")
        tol = float(tol)
        if not np.isfinite(tol) or tol < 0.0:
            raise ValueError(f"tol must be finite and >= 0, got {tol}")

    if tol is None:
        scale = float(np.max(np.linalg.norm(arr, axis=0))) if n_cols else 0.0
        tol_val = max(arr.shape) * _EPS * scale if scale > 0.0 else 0.0
    else:
        tol_val = tol

    accepted: list[np.ndarray] = []
    for j in range(n_cols):
        residual = np.array(arr[:, j], dtype=np.float64, copy=True)
        # Twice-is-enough reorthogonalization against the accepted set.
        for _ in range(2):
            for q in accepted:
                residual -= q * float(q @ residual)
        residual_norm = float(np.linalg.norm(residual))
        if residual_norm > tol_val:
            accepted.append(residual / residual_norm)
    if accepted:
        qv = np.column_stack(accepted).astype(np.float64, copy=False)
    else:
        qv = np.empty((d, 0), dtype=np.float64)
    return qv, int(qv.shape[1])


# ---------------------------------------------------------------------------
# 2. subspace overlap
# ---------------------------------------------------------------------------


def subspace_overlap(Q_learned: Any, Qv: Any) -> Dict[str, Any]:
    """Overlap between a learned frame and an orthonormal atom frame.

    Parameters
    ----------
    Q_learned:
        ``[d, k]`` orthonormal learned frame (precondition; columns are
        *not* re-orthonormalized here, so a non-orthonormal input silently
        changes the meaning of ``S`` — orthonormalize upstream, e.g. via
        :func:`orthonormalize_atoms` / the DAS Stiefel parameterization).
    Qv:
        ``[d, r]`` orthonormal basis of the Exp-1 atom span.

    Returns
    -------
    dict with ``S``, ``recall`` (= ``S/r``, primary), ``precision``
    (= ``S/k``), ``cosines`` (principal-angle cosines = singular values
    of ``Q^T Qv``, descending, clipped to ``[0, 1]``, float64 ndarray),
    ``k``, ``r``, plus aliases ``R``/``P``/``A`` (= ``S/min(k,r)``,
    the BRIEF-R5 affinity) and ``affinity``. Computation is float64.
    """
    q = _as_float64_2d(Q_learned, "Q_learned")
    v = _as_float64_2d(Qv, "Qv")
    if q.shape[0] != v.shape[0]:
        raise ValueError(
            f"Q_learned and Qv must share d, got {q.shape[0]} and {v.shape[0]}"
        )
    k = int(q.shape[1])
    r = int(v.shape[1])
    if k < 1 or r < 1:
        raise ValueError(f"Q_learned and Qv need >= 1 column, got k={k}, r={r}")

    m = q.T @ v
    cosines = np.clip(np.linalg.svd(m, compute_uv=False), 0.0, 1.0).astype(
        np.float64, copy=False
    )
    s_val = float(np.sum(cosines**2))
    recall = s_val / r
    precision = s_val / k
    affinity = s_val / min(k, r)
    return {
        "S": s_val,
        "recall": float(recall),
        "precision": float(precision),
        "cosines": cosines,
        "k": k,
        "r": r,
        "R": float(recall),
        "P": float(precision),
        "A": float(affinity),
        "affinity": float(affinity),
    }


# ---------------------------------------------------------------------------
# 3. Haar null for one fixed frame
# ---------------------------------------------------------------------------


def haar_null_recall(
    d: int,
    k: int,
    r: int,
    B: int = 9999,
    seed: Any = 20261209,
    chunk_size: int = 256,
) -> Dict[str, Any]:
    """Monte Carlo Haar null distribution of recall ``R = S/r`` for one frame.

    One fixed ``r``-frame vs a Haar ``k``-frame. By rotational invariance
    the distribution of ``S = ||U_k^T Qv||_F^2`` is identical to fixing the
    ``k``-frame at the first ``k`` canonical axes and drawing a Haar
    ``r``-frame ``W`` instead, giving ``S = sum_{i<=k, j<=r} W_ij^2``.
    Each draw is therefore a Gaussian ``[d, r]`` reduced QR — cheaper than
    drawing the ``k``-frame when ``r < k`` (the Exp-6 case, ``r <= 2``).

    Chunking / cost: draws are processed in chunks of at most
    ``chunk_size`` (further capped so one chunk holds
    ``<= _HAAR_TARGET_ELEMS`` Gaussian elements, ~16 MB float64, plus the
    same again for its QR ``Q``). No ``[d, d]`` projector is ever formed.
    Cost is ``O(B * d * r^2)`` for the QRs plus ``O(B * d * r)`` Gaussian
    generation; e.g. ``B=9999, d=2560, r=2`` is 9999 tiny ``[2560, 2]`` QRs
    (seconds in NumPy, no model forwards) and ~16 MB working set.
    Only the ``B`` scalar recalls are retained.

    Shared draws across pairs/lenses (w1-10 §5: one Haar draw per replicate
    applied to every frame) are *not* what this function computes — it is
    the single-frame marginal null and its analytic cross-checks. Use
    :func:`shared_haar_null` for the frozen shared-draw null of the mean
    recall over the actual pair frames.

    Returns
    -------
    dict with ``mean`` (MC mean recall), ``mean_theory`` (= ``k/d``),
    ``var_theory`` (= ``Var(S) = 2kr(d-k)(d-r)/(d^2 (d-1)(d+2))``),
    ``var_recall_theory`` (= ``var_theory / r^2``), ``var`` (MC variance of
    recall, ``ddof=1``; 0 if ``B == 1``), ``percentiles`` (dict mapping
    ``2.5 / 50.0 / 95.0 / 97.5`` to recall quantiles), ``B``, ``d``, ``k``,
    ``r``, ``seed`` (echoed; ``None`` allowed).
    """
    d = _check_int("d", d, 2)
    k = _check_int("k", k, 1)
    r = _check_int("r", r, 1)
    B = _check_int("B", B, 1)
    chunk_size = _check_int("chunk_size", chunk_size, 1)
    if k > d:
        raise ValueError(f"k must be <= d, got k={k}, d={d}")
    if r > d:
        raise ValueError(f"r must be <= d, got r={r}, d={d}")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
    ):
        raise TypeError("seed must be an int or None")

    var_s_theory = (
        2.0 * k * r * (d - k) * (d - r) / (float(d) ** 2 * (d - 1) * (d + 2))
    )
    var_recall_theory = var_s_theory / float(r) ** 2
    max_recall = min(k, r) / float(r)

    rng = np.random.default_rng(seed)
    eff_chunk = max(1, min(chunk_size, _HAAR_TARGET_ELEMS // (d * r)))
    recalls = np.empty(B, dtype=np.float64)
    for start in range(0, B, eff_chunk):
        c = min(eff_chunk, B - start)
        gauss = rng.standard_normal((c, d, r))
        q_frame, _ = np.linalg.qr(gauss, mode="reduced")
        top = q_frame[:, :k, :]
        s_chunk = np.einsum("cij,cij->c", top, top)
        recalls[start : start + c] = s_chunk / float(r)
        del gauss, q_frame, top
    np.clip(recalls, 0.0, max_recall, out=recalls)

    pct = np.percentile(recalls, [2.5, 50.0, 95.0, 97.5])
    mean = float(np.mean(recalls))
    var_mc = float(np.var(recalls, ddof=1)) if B > 1 else 0.0
    return {
        "mean": mean,
        "mean_theory": k / float(d),
        "var_theory": float(var_s_theory),
        "var_recall_theory": float(var_recall_theory),
        "var": var_mc,
        "percentiles": {
            2.5: float(pct[0]),
            50.0: float(pct[1]),
            95.0: float(pct[2]),
            97.5: float(pct[3]),
        },
        "B": int(B),
        "d": int(d),
        "k": int(k),
        "r": int(r),
        "seed": None if seed is None else int(seed),
    }


def shared_haar_null(
    pairs_Qv: Any,
    d: int | None = None,
    k: int | None = None,
    B: int = 9999,
    seed: Any = 20261209,
    chunk_size: int = 256,
) -> Dict[str, Any]:
    """Shared-draw Haar null for the MEAN recall over the actual pair frames.

    Frozen primary null (Freeze R5 AMEND / §9.14, w1-10 §5): for each
    replicate ``b = 1..B`` draw ONE Haar ``k``-frame ``U^(b)`` (Gaussian
    ``[d, k]`` -> reduced QR) and apply that *same* draw to every pair
    frame in ``pairs_Qv``::

        R_i^(b) = ||U^(b)T Qv_i||_F^2 / r_i,   T^(b) = mean_i R_i^(b)

    Returns the distribution of the mean recall ``T^(b)`` over replicates.

    **Variance trap (w1-10 §4.3).** Because one ``U`` is shared by all
    pairs within a replicate, the per-pair recalls are correlated:
    ``Var(mean_i R_i) = (1/N^2) sum_i sum_j Cov(R_i, R_j)``, which is in
    general **not** ``Var(S)/N`` (nor ``Var(R)/N``). Cross-covariances are
    proportional to ``tr(P_i P_j) - r_i r_j / d``; for identical frames
    ``Cov = Var`` and ``Var(mean) = Var(R)`` exactly (averaging buys
    nothing, ratio ``N`` vs the naive ``/N``), while for mutually Haar-
    random distinct frames the ratio is ~1. Real Exp-1 C1 frames sit
    between (repeated atom pairs are exact repeats). Never divide a
    single-frame SD by ``sqrt(N)``; this Monte Carlo on the actual frame
    set is the frozen way to get ``SD(mean)``. A pair bootstrap answers a
    different (population-sampling) question and is not a substitute.

    Implementation / cost. Exact-duplicate frames are grouped with count
    weights (repeated atom pairs are common, w1-10 §1 fact 1), and the
    weighted frames are stacked into one matrix ``A`` so a draw's mean
    recall is ``||U^T A||_F^2`` — one batched matmul per chunk in place of
    a loop over pairs. Draws are processed in chunks (at most
    ``chunk_size``, further capped so a chunk's Gaussian + projection
    arrays hold ``<= _HAAR_TARGET_ELEMS`` elements each, ~16 MB float64);
    only the ``B`` scalar mean recalls are retained, so percentiles are
    exact. Chunking bounds memory, not flops: cost is
    ``O(B * (d k^2 + d k M))`` for ``M`` stacked distinct-frame columns
    (``M <= sum r_i``, smaller after dedup: 2560x16 QRs dominate at
    ``B=9999``, on the order of tens of seconds of NumPy CPU time; no
    model forwards). Tests should use small ``d``/``B``.

    Parameters
    ----------
    pairs_Qv:
        List of per-pair orthonormal bases ``Qv_i [d, r_i]`` (e.g. from
        :func:`orthonormalize_atoms`; orthonormality is a precondition,
        as in :func:`subspace_overlap`). ``r_i`` may vary. A single 2-D
        array is accepted as a one-frame list.
    d:
        Ambient dimension; inferred from the frames if None, otherwise
        must match every frame's row count.
    k:
        Learned-frame rank (required; there's no way to infer it).
    B, seed, chunk_size:
        Replicates (default 9999 per the freeze), RNG seed (None allowed),
        and max draws per chunk.

    Returns
    -------
    dict with ``mean``/``var`` (``ddof=1``; 0 if ``B == 1``)/``sd`` of the
    mean-recall draws, ``percentiles`` (``2.5/50.0/95.0/97.5``),
    ``mean_theory`` (= ``k/d``; each ``R_i`` has Haar mean ``k/d``
    regardless of ``r_i``, so the mean does too), ``mean_recalls``
    (float64 ``[B]`` draws, for empirical p-values), ``B``, ``d``, ``k``,
    ``r`` (common ``r_i`` or None if they vary), ``n_pairs``, ``n_frames``
    (alias), ``n_distinct_frames``, ``seed`` (echoed).
    """
    # --- collect and validate frames -------------------------------------
    if isinstance(pairs_Qv, np.ndarray) and pairs_Qv.ndim == 2:
        frame_inputs = [pairs_Qv]
    elif isinstance(pairs_Qv, Mapping) or isinstance(pairs_Qv, (str, bytes)):
        raise TypeError("pairs_Qv must be an iterable of [d, r] frames")
    else:
        try:
            frame_inputs = list(pairs_Qv)
        except TypeError as exc:
            raise TypeError("pairs_Qv must be an iterable of [d, r] frames") from exc
    if not frame_inputs:
        raise ValueError("pairs_Qv is empty; shared null is undefined (n=0)")

    if d is not None:
        d = _check_int("d", d, 2)
    if k is None:
        raise TypeError("k is required (learned-frame rank cannot be inferred)")
    k = _check_int("k", k, 1)
    B = _check_int("B", B, 1)
    chunk_size = _check_int("chunk_size", chunk_size, 1)
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
    ):
        raise TypeError("seed must be an int or None")

    frames: list[np.ndarray] = []
    for i, frame in enumerate(frame_inputs):
        qv = _as_float64_2d(frame, f"pairs_Qv[{i}]")
        if qv.shape[1] < 1:
            raise ValueError(f"pairs_Qv[{i}] needs >= 1 column, got shape {qv.shape}")
        frames.append(qv)
    d_frames = int(frames[0].shape[0])
    if d is None:
        d = d_frames
    elif d != d_frames:
        raise ValueError(f"d={d} does not match frame row count {d_frames}")
    if any(qv.shape[0] != d for qv in frames):
        raise ValueError("all pairs_Qv frames must share the same d")
    if k > d:
        raise ValueError(f"k must be <= d, got k={k}, d={d}")
    rs = [int(qv.shape[1]) for qv in frames]
    if any(r > d for r in rs):
        raise ValueError("every r must be <= d")

    n_pairs = len(frames)
    # Group exact-duplicate frames with count weights (order-preserving).
    groups: Dict[Tuple[int, bytes], list] = {}
    for qv in frames:
        key = (int(qv.shape[1]), qv.tobytes())
        entry = groups.get(key)
        if entry is None:
            groups[key] = [1, qv]
        else:
            entry[0] += 1
    # Stacked weighted matrix A: mean_i ||U^T Qv_i||_F^2 / r_i = ||U^T A||_F^2
    # with block scale sqrt(count_g / (N r_g)) on each distinct frame.
    blocks: list[np.ndarray] = []
    for count, qv in groups.values():
        r_g = int(qv.shape[1])
        blocks.append(qv * np.sqrt(count / (n_pairs * r_g)))
    stacked = np.concatenate(blocks, axis=1)  # [d, M]
    m_cols = int(stacked.shape[1])

    # --- chunked shared draws ---------------------------------------------
    rng = np.random.default_rng(seed)
    per_draw_elems = max(1, d * k + k * m_cols)
    eff_chunk = max(1, min(chunk_size, _HAAR_TARGET_ELEMS // per_draw_elems))
    mean_recalls = np.empty(B, dtype=np.float64)
    for start in range(0, B, eff_chunk):
        c = min(eff_chunk, B - start)
        gauss = rng.standard_normal((c, d, k))
        q_draw, _ = np.linalg.qr(gauss, mode="reduced")
        proj = np.matmul(q_draw.transpose(0, 2, 1), stacked)  # [c, k, M]
        mean_recalls[start : start + c] = np.einsum("cij,cij->c", proj, proj)
        del gauss, q_draw, proj
    np.clip(mean_recalls, 0.0, 1.0, out=mean_recalls)

    pct = np.percentile(mean_recalls, [2.5, 50.0, 95.0, 97.5])
    var_mc = float(np.var(mean_recalls, ddof=1)) if B > 1 else 0.0
    return {
        "mean": float(np.mean(mean_recalls)),
        "var": var_mc,
        "sd": float(np.sqrt(var_mc)),
        "percentiles": {
            2.5: float(pct[0]),
            50.0: float(pct[1]),
            95.0: float(pct[2]),
            97.5: float(pct[3]),
        },
        "mean_theory": k / float(d),
        "mean_recalls": mean_recalls,
        "B": int(B),
        "d": int(d),
        "k": int(k),
        "r": int(rs[0]) if len(set(rs)) == 1 else None,
        "n_pairs": int(n_pairs),
        "n_frames": int(n_pairs),
        "n_distinct_frames": int(len(groups)),
        "seed": None if seed is None else int(seed),
    }


# ---------------------------------------------------------------------------
# 4. aggregate per-pair records
# ---------------------------------------------------------------------------


def _frame_key(record: Mapping[str, Any], index: int) -> Tuple[Any, ...]:
    """Distinct-frame key for a record: its unordered atom-pair set if given."""
    for key in (
        "atom_pair",
        "atom_pair_key",
        "frame_key",
        "distinct_frame_key",
        "atom_pair_set",
        "atoms",
        "atom_tokens",
    ):
        if key in record and record[key] is not None:
            value = record[key]
            if isinstance(value, (str, bytes, int, float, bool)) or not isinstance(
                value, (list, tuple, set, frozenset)
            ):
                items = [value]
            else:
                items = list(value)
            # Unordered set semantics; deterministic even for mixed types.
            normalized = []
            for tok in items:
                try:
                    hash(tok)
                    normalized.append(tok)
                except TypeError:
                    normalized.append(repr(tok))
            try:
                ordered = tuple(sorted(normalized))
            except TypeError:
                ordered = tuple(sorted(normalized, key=repr))
            return ordered
    # No atom-pair identity supplied: every record is its own frame.
    return ("__record__", index)


def _record_value(record: Mapping[str, Any], index: int, kind: str) -> float:
    if kind == "recall":
        for key in ("recall", "R", "Recall"):
            if key in record and record[key] is not None:
                value = record[key]
                break
        else:
            if "S" in record and "r" in record:
                value = float(record["S"]) / float(record["r"])
            else:
                raise ValueError(
                    f"record {index} has no recall (need 'recall'/'R' or 'S' with 'r')"
                )
    else:  # precision
        for key in ("precision", "P", "Precision"):
            if key in record and record[key] is not None:
                value = record[key]
                break
        else:
            if "S" in record and "k" in record:
                value = float(record["S"]) / float(record["k"])
            else:
                raise ValueError(
                    f"record {index} has no precision "
                    "(need 'precision'/'P' or 'S' with 'k')"
                )
    if isinstance(value, bool):
        raise ValueError(f"record {index} {kind} must be a finite number")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"record {index} {kind} must be a finite number") from exc
    if not np.isfinite(value):
        raise ValueError(f"record {index} {kind} must be finite, got {value}")
    return value


def aggregate_overlap(
    per_pair_records: Iterable[Mapping[str, Any]],
    shared_null: Any = None,
    *,
    pairs_Qv: Any = None,
    k: int | None = None,
    B: int = 9999,
    seed: Any = 20261209,
    chunk_size: int = 256,
) -> Dict[str, Any]:
    """Mean recall/precision over per-pair records + distinct-frame sensitivity.

    Each record is a mapping holding at least a recall value and a
    precision value — either directly (``recall``/``precision``, the
    :func:`subspace_overlap` output) or derivable from ``S`` with ``r``
    (recall) / ``k`` (precision). Distinct-frame identity is the
    unordered atom-pair set under any of ``atom_pair``, ``atom_pair_key``,
    ``frame_key``, ``distinct_frame_key``, ``atom_pair_set``, ``atoms``,
    ``atom_tokens`` (order-insensitive, so ``("a","b")`` and ``("b","a")``
    are one frame — w1-10 §1 fact 2). Records without any such key each
    count as their own distinct frame.

    The distinct-frame sensitivity is the unweighted mean over distinct
    frames of each frame's mean (w1-10 §6): repeated atom pairs (identical
    frames, §1 fact 1) are not double-weighted. Exact denominators are
    reported: ``n`` records/pairs and ``n_distinct_frames``.

    Optional shared-draw Haar null integration (Freeze §9.14). Three ways,
    all off by default (default output is unchanged):

    * ``shared_null=<dict from shared_haar_null>``: embed a sanitized copy
      (raw draws stripped) under ``shared_null``, copy its ``mean`` /
      ``var`` / ``percentiles`` to ``shared_null_mean`` /
      ``shared_null_var`` / ``shared_null_percentiles``, and — when the
      dict carries draws under ``mean_recalls`` — add the one-sided
      empirical p-value ``shared_null_p_value = (1 + #{draw >=
      mean_recall}) / (B + 1)`` (w1-10 §5) against the observed
      ``mean_recall``.
    * ``pairs_Qv=[...], k=...`` (with ``B``/``seed``/``chunk_size``):
      compute :func:`shared_haar_null` internally on those frames and
      integrate it as above. ``k`` may be omitted only if every record
      carries the same ``k``. Pass one frame per record, in the same
      unweighted population as the records, for the p-value to compare
      like with like.
    * ``shared_null=True``: compute the null from ``pairs_Qv`` if given,
      else from frames carried on the records themselves under ``Qv`` /
      ``Qv_frame`` / ``Qv_basis`` / ``frame`` (all records must carry one).

    Returns dict with ``n``/``n_pairs``, ``mean_recall``,
    ``mean_precision`` (aliases ``recall_mean``/``precision_mean``),
    ``distinct_mean_recall``/``distinct_mean_precision`` (aliases
    ``distinct_recall_mean``/``distinct_precision_mean``),
    ``n_distinct_frames``/``n_distinct_atom_pairs``,
    ``distinct_frame_counts`` (frame key -> count, insertion order),
    ``mean_S`` when every record carries ``S``, and the shared-null
    fields above when a null was requested.
    """
    if isinstance(per_pair_records, Mapping):
        raise TypeError("per_pair_records must be an iterable of records, not one mapping")
    records = list(per_pair_records)
    if not records:
        raise ValueError("per_pair_records is empty; means are undefined (n=0)")

    recalls: list[float] = []
    precisions: list[float] = []
    groups: "OrderedDict[Tuple[Any, ...], list]" = OrderedDict()
    all_have_s = True
    s_values: list[float] = []
    for i, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {i} must be a mapping, got {type(record).__name__}")
        rec = _record_value(record, i, "recall")
        prec = _record_value(record, i, "precision")
        recalls.append(rec)
        precisions.append(prec)
        key = _frame_key(record, i)
        groups.setdefault(key, []).append((rec, prec))
        if "S" in record and record["S"] is not None:
            s_values.append(float(record["S"]))
        else:
            all_have_s = False

    distinct_recalls = [
        float(np.mean([rp[0] for rp in vals])) for vals in groups.values()
    ]
    distinct_precisions = [
        float(np.mean([rp[1] for rp in vals])) for vals in groups.values()
    ]
    mean_recall = float(np.mean(recalls))
    mean_precision = float(np.mean(precisions))
    distinct_mean_recall = float(np.mean(distinct_recalls))
    distinct_mean_precision = float(np.mean(distinct_precisions))
    result: Dict[str, Any] = {
        "n": int(len(records)),
        "n_pairs": int(len(records)),
        "mean_recall": mean_recall,
        "mean_precision": mean_precision,
        "recall_mean": mean_recall,
        "precision_mean": mean_precision,
        "distinct_mean_recall": distinct_mean_recall,
        "distinct_mean_precision": distinct_mean_precision,
        "distinct_recall_mean": distinct_mean_recall,
        "distinct_precision_mean": distinct_mean_precision,
        "n_distinct_frames": int(len(groups)),
        "n_distinct_atom_pairs": int(len(groups)),
        "distinct_frame_counts": {key: int(len(vals)) for key, vals in groups.items()},
    }
    if all_have_s:
        result["mean_S"] = float(np.mean(s_values))

    # --- optional shared-draw Haar null integration -----------------------
    null_result: Dict[str, Any] | None = None
    if isinstance(shared_null, Mapping):
        null_result = dict(shared_null)
    elif shared_null is True or pairs_Qv is not None:
        if shared_null is not None and shared_null is not True:
            raise TypeError("shared_null must be a mapping, True, False, or None")
        frames_for_null = pairs_Qv
        if frames_for_null is None:
            extracted: list[Any] = []
            for i, record in enumerate(records):
                frame_value = None
                for fkey in ("Qv", "Qv_frame", "Qv_basis", "frame"):
                    if fkey in record and record[fkey] is not None:
                        frame_value = record[fkey]
                        break
                if frame_value is None:
                    raise ValueError(
                        f"record {i} carries no frame (Qv/Qv_frame/Qv_basis/frame); "
                        "pass pairs_Qv explicitly to compute the shared null"
                    )
                extracted.append(frame_value)
            frames_for_null = extracted
        null_k = k
        if null_k is None:
            record_ks = {
                int(record["k"])
                for record in records
                if "k" in record and record["k"] is not None
            }
            if len(record_ks) != 1:
                raise ValueError(
                    "k is required to compute the shared null "
                    "(records do not carry one common k)"
                )
            null_k = record_ks.pop()
        null_result = shared_haar_null(
            frames_for_null, None, null_k, B=B, seed=seed, chunk_size=chunk_size
        )
    elif shared_null is not None and shared_null is not False:
        raise TypeError("shared_null must be a mapping, True, False, or None")

    if null_result is not None:
        draws = None
        for draw_key in ("mean_recalls", "draws", "samples"):
            if draw_key in null_result and null_result[draw_key] is not None:
                draws = np.asarray(null_result[draw_key], dtype=np.float64)
                break
        embedded = {
            key: value
            for key, value in null_result.items()
            if key not in ("mean_recalls", "draws", "samples")
        }
        result["shared_null"] = embedded
        if "mean" in embedded:
            result["shared_null_mean"] = embedded["mean"]
        if "var" in embedded:
            result["shared_null_var"] = embedded["var"]
        if "percentiles" in embedded:
            result["shared_null_percentiles"] = embedded["percentiles"]
        if draws is not None and draws.size:
            result["shared_null_p_value"] = float(
                (1.0 + float(np.sum(draws >= mean_recall))) / (draws.size + 1.0)
            )
    return result


# ---------------------------------------------------------------------------
# 5. Jacobian spectrum
# ---------------------------------------------------------------------------


def j_spectrum_report(J24: Any) -> Dict[str, Any]:
    """Singular spectrum summary of a square Jacobian ``J24 [d, d]``.

    Computed with singular values only (``svd`` with ``compute_uv=False``,
    i.e. ``svdvals``) after upcasting to float64, so a float32 input
    cannot overflow in the squared sums (float32 max ~3.4e38 squares into
    float64 range) and the SVD itself runs at float64 accuracy.
    ``[2560, 2560]`` float64 is ~52 MB plus SVD workspace; that cost is
    inherent to a full spectrum and no ``[d, d]`` product is formed beyond
    the SVD itself.

    Returns dict with:

    * ``singular_values``: full spectrum, descending, list of floats;
    * ``singular_values_top10`` / ``singular_values_bottom10``: first /
      last ten singular values (each still descending; for ``d < 10``
      both hold the whole spectrum);
    * ``effective_rank`` (alias ``participation_ratio``): the singular-value
      participation ratio ``(sum sigma)^2 / sum sigma^2`` (``d`` for
      identity, ``1`` for a rank-1 matrix, ``0`` for the zero matrix). This
      is a soft spectral-concentration summary, **not** a numerical rank:
      it is not a count of ``sigma`` above any tolerance, does not settle
      full-rank-ness, and is not a cone dimensionality;
    * ``energy_rank_90`` (alias ``energy_rank``): the smallest ``r`` such
      that the top ``r`` singular values capture >= 90% of the squared
      (energy/Frobenius) mass, ``sum_{i<=r} sigma_i^2 >= 0.90 *
      sum_all sigma_i^2`` (``0`` for the zero matrix). Unlike the
      participation ratio it is an integer count tied to a stated
      cumulative-energy threshold;
    * ``frac_energy_top16`` / ``frac_energy_top128``:
      ``sum_{i<=16|128} sigma_i^2 / sum_all sigma_i^2`` (0 for zero matrix);
    * ``condition`` (alias ``condition_number``): ``sigma_max / sigma_min``,
      ``inf`` when ``sigma_min == 0``;
    * ``sigma_max``, ``sigma_min``, ``d``.
    """
    arr = _as_float64_2d(J24, "J24")
    d, d2 = arr.shape
    if d != d2 or d < 1:
        raise ValueError(f"J24 must be square [d, d], got shape {arr.shape}")

    sig = np.linalg.svd(arr, compute_uv=False).astype(np.float64, copy=False)
    if not np.all(np.isfinite(sig)):  # pragma: no cover - finite input guard
        raise ValueError("J24 singular values are not finite")
    sum_sigma = float(np.sum(sig))
    sum_sq = float(np.sum(sig**2))
    effective_rank = (sum_sigma**2 / sum_sq) if sum_sq > 0.0 else 0.0

    def _frac_energy(n: int) -> float:
        if sum_sq <= 0.0:
            return 0.0
        return float(np.sum(sig[:n] ** 2) / sum_sq)

    if sum_sq > 0.0:
        cumulative_energy = np.cumsum(sig**2)
        energy_rank_90 = int(
            np.argmax(cumulative_energy >= 0.90 * sum_sq) + 1
        )
    else:
        energy_rank_90 = 0

    sigma_max = float(sig[0])
    sigma_min = float(sig[-1])
    condition = (sigma_max / sigma_min) if sigma_min > 0.0 else float("inf")
    top10 = sig[:10].tolist()
    bottom10 = sig[-10:].tolist()
    return {
        "singular_values": sig.tolist(),
        "singular_values_top10": top10,
        "singular_values_bottom10": bottom10,
        "effective_rank": float(effective_rank),
        "participation_ratio": float(effective_rank),
        "energy_rank_90": int(energy_rank_90),
        "energy_rank": int(energy_rank_90),
        "frac_energy_top16": _frac_energy(16),
        "frac_energy_top128": _frac_energy(128),
        "condition": float(condition),
        "condition_number": float(condition),
        "sigma_max": sigma_max,
        "sigma_min": sigma_min,
        "d": int(d),
    }


# ---------------------------------------------------------------------------
# 6. cheap 2-atom cone capture (S3 secondary, sign-aware)
# ---------------------------------------------------------------------------


def cone_capture_2atom(
    U: Any, V: Any, *, return_zero_count: bool = False
) -> float | Tuple[float, int]:
    """Exact 2-atom positive-cone (NNLS) capture of a learned basis (S3).

    For each learned basis column ``u_j`` this solves the exact
    two-variable non-negative least-squares problem

        ``a*_j = argmin_{a >= 0} ||u_j - V a||^2``

    by active-set enumeration over the four subsets ``{}``, ``{1}``,
    ``{2}``, ``{1, 2}``: on each active set the closed-form solution of
    the (reduced) normal equations is computed and kept only if it is
    feasible (``a >= 0``, up to a ``1e-12`` relative tolerance, with
    tiny negatives clipped to 0); the feasible candidate with the
    smallest residual wins. Per-column capture is

        ``capture_j = 1 - resid^2_j / ||u_j||^2``  clipped to ``[0, 1]``

    (the empty set is always feasible with ``resid^2 = ||u_j||^2``, so
    the unclipped value already lies in ``[0, 1]``; clipping only guards
    rounding). The return value is the mean of ``capture_j`` over the
    nonzero columns, hence always ``<= 1``.

    This is **not** clipped pinv coordinates: ``V @ relu(pinv(V) @ u)``
    clips the unconstrained coordinates without re-solving the surviving
    one, which for non-orthogonal atoms is a different quantity and can
    exceed 1 (the r3-c5 counterexample returns ~3.95 under clipping but
    ~0 under exact NNLS). Here every candidate is re-solved on its
    active set, per the frozen S3 definition (Freeze §9.14, w1-03 S3).

    Zero columns (``||u_j|| = 0``) are skipped and counted: they are
    excluded from the mean (capture is ``0/0`` there). If every column
    is zero the mean is undefined and ``ValueError`` is raised.

    Parameters
    ----------
    U:
        ``[d, k]`` learned basis columns (sign-aware: see below).
    V:
        ``[d, 2]`` two atom columns (need not be orthonormal/unit).
    return_zero_count:
        If True, return ``(mean_capture, n_zero_columns_skipped)``;
        otherwise return just the float mean (default, backward
        compatible).

    Returns
    -------
    float mean capture in ``[0, 1]`` (or tuple, see above).

    Notes
    -----
    * It is **sign-aware**, unlike span overlap: flipping a learned
      basis column flips the NNLS problem (a basis inside the positive
      cone gives 1; the flipped C5-style basis gives ~0; a single-atom
      basis gives 1). Learned-basis orientation must therefore be
      pre-registered before interpreting this number (w1-03 §5.4).
    * Label: "Exp-1 2-atom cone capture" — secondary only (Freeze R5
      AMEND / §9.14), not the paper's full-vocabulary sparse
      non-negative cone.
    * Singular Gram matrices (parallel/zero atoms) fall back to a
      least-squares (minimum-norm) active-set solve; the singleton
      subsets still enumerate the cone's extreme rays exactly.
    """
    if not isinstance(return_zero_count, bool):
        raise TypeError("return_zero_count must be a bool")
    u = _as_float64_2d(U, "U")
    v = _as_float64_2d(V, "V")
    if u.shape[0] != v.shape[0]:
        raise ValueError(f"U and V must share d, got {u.shape[0]} and {v.shape[0]}")
    if v.shape[1] != 2:
        raise ValueError(f"V must have exactly 2 atom columns, got shape {v.shape}")
    if u.shape[1] < 1:
        raise ValueError("U must have >= 1 column")

    norms_sq_all = np.sum(u**2, axis=0)
    nonzero = norms_sq_all > 0.0
    n_zero = int(np.sum(~nonzero))
    if not np.any(nonzero):
        raise ValueError(
            "all U columns are zero (no nonzero columns); "
            "mean cone capture is undefined"
        )
    u_valid = u[:, nonzero]
    norms_sq = norms_sq_all[nonzero]

    gram = v.T @ v  # [2, 2]
    b_mat = v.T @ u_valid  # [2, k_valid]
    g00, g01, g11 = float(gram[0, 0]), float(gram[0, 1]), float(gram[1, 1])

    # Empty set is always feasible.
    best_resid_sq = norms_sq.copy()

    # Singleton active sets {1} and {2}: closed form a_i = b_i / g_ii.
    for idx, gii in ((0, g00), (1, g11)):
        if gii <= 0.0:
            continue  # zero atom: no ray to enumerate
        a_i = b_mat[idx] / gii
        tol_i = 1e-12 * np.maximum(1.0, np.abs(a_i))
        feasible = a_i >= -tol_i
        a_clip = np.maximum(a_i, 0.0)
        resid_sq = norms_sq - 2.0 * a_clip * b_mat[idx] + a_clip**2 * gii
        resid_sq = np.maximum(resid_sq, 0.0)
        best_resid_sq = np.where(feasible, np.minimum(best_resid_sq, resid_sq), best_resid_sq)

    # Both-active set {1, 2}: solve the 2x2 normal equations in closed
    # form when the Gram matrix is safely nonsingular, else least-squares.
    det = g00 * g11 - g01 * g01
    det_scale = g00 * g11 + g01 * g01
    if det > 1e-14 * det_scale and det_scale > 0.0:
        a_both = np.empty_like(b_mat)
        a_both[0] = (g11 * b_mat[0] - g01 * b_mat[1]) / det
        a_both[1] = (-g01 * b_mat[0] + g00 * b_mat[1]) / det
    else:
        a_both = np.linalg.lstsq(gram, b_mat, rcond=None)[0]
    tol_both = 1e-12 * np.maximum(1.0, np.max(np.abs(a_both), axis=0))
    feasible_both = np.all(a_both >= -tol_both, axis=0)
    a_clip_both = np.maximum(a_both, 0.0)
    # resid^2 = ||u||^2 - 2 a.b + a^T G a (direct form; robust to det~0).
    resid_both = (
        norms_sq
        - 2.0 * np.sum(a_clip_both * b_mat, axis=0)
        + np.sum(a_clip_both * (gram @ a_clip_both), axis=0)
    )
    resid_both = np.maximum(resid_both, 0.0)
    best_resid_sq = np.where(
        feasible_both, np.minimum(best_resid_sq, resid_both), best_resid_sq
    )

    per_col = np.clip(1.0 - best_resid_sq / norms_sq, 0.0, 1.0)
    mean_capture = float(np.mean(per_col))
    if return_zero_count:
        return mean_capture, n_zero
    return mean_capture
