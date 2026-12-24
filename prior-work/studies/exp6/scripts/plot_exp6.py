#!/usr/bin/env python
"""Plot the Exp-6 rank-k fraction-recovered curve from a summary JSON.

Reads the W2-09 summary schema (verdict/subtype/strong/gates/curve/controls/
denominators) and writes ``curve.png`` and/or ``curve.pdf`` to ``--out-dir``.
Frozen thresholds (SYNTHESIS-FREEZE section 4): SUPPORT tau_L=0.80, control
cap=0.30, D floor 0.25 logp. Missing/null quantities are annotated
"not estimable"; nothing is imputed or fabricated.

Subset contract (audit M2): the primary learned curve uses the Tier-1 fields
(``f_pool_tier1``/``ci95_tier1`` when present in summary curve rows, as
written by ``exp6_analysis.summarize_records`` alongside the legacy eval
``curve``); the eval curve is then only a secondary descriptive series.
When no Tier-1 fields are present the eval curve is plotted as descriptive
ONLY. Every series is labelled by subset (Tier-1 vs eval vs Tier-1/control)
in title/legend/annotations, and the thresholds are annotated as Tier-1 gates.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

TAU_L = 0.80
TAU_C = 0.30
D_FLOOR = 0.25
PRIMARY_K = 8

_CONTROL_ALIASES = {
    "random": "random",
    "haar": "random",
    "randomhaar": "random",
    "shuffled": "shuffled",
    "shuffledlabel": "shuffled",
    "shuffledlabels": "shuffled",
    "diffpca": "diffpca",
}
_CI_LO_KEYS = ("lo", "low", "lower", "ci_lo", "ci95_lo", "ci95_low", "lower95")
_CI_HI_KEYS = ("hi", "high", "upper", "ci_hi", "ci95_hi", "ci95_high", "upper95")
_TAIL_F_KEYS = ("q95_f", "tail95_f", "p95_f", "tail_f", "q95_fraction", "tail95_fraction")
_SCATTER_F_KEYS = (
    "replicate_f", "replicate_fs", "replicates_f", "f_replicates",
    "scatter_f", "fractions", "replicate_fractions",
)
_SCATTER_DELTA_KEYS = ("replicate_delta", "replicate_deltas", "delta_replicates", "deltas")
_TAIL_PLAIN_KEYS = ("q95", "p95", "tail95", "tail")


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _get_ci(entry: Mapping[str, Any]) -> tuple[float, float] | None:
    raw = entry.get("ci95", entry.get("ci", entry.get("confidence_interval")))
    lo = hi = None
    if isinstance(raw, Mapping):
        for key in _CI_LO_KEYS:
            if key in raw:
                lo = _num(raw[key])
                break
        for key in _CI_HI_KEYS:
            if key in raw:
                hi = _num(raw[key])
                break
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        lo, hi = _num(raw[0]), _num(raw[1])
    if lo is None:
        lo = _num(entry.get("ci95_lo", entry.get("ci_low")))
    if hi is None:
        hi = _num(entry.get("ci95_hi", entry.get("ci_high")))
    if lo is None or hi is None or hi < lo:
        return None
    return (lo, hi)


def _get_ci_tier1(entry: Mapping[str, Any]) -> tuple[float, float] | None:
    """Tier-1 CI from ``ci95_tier1``/``ci_tier1`` fields (schema-mirroring _get_ci)."""
    raw = entry.get("ci95_tier1", entry.get("ci_tier1"))
    pseudo: dict[str, Any] = {"ci95": raw}
    for src, dst in (
        ("ci95_tier1_lo", "ci95_lo"), ("ci95_tier1_low", "ci95_lo"),
        ("ci_tier1_lo", "ci95_lo"), ("ci95_tier1_hi", "ci95_hi"),
        ("ci95_tier1_high", "ci95_hi"), ("ci_tier1_hi", "ci95_hi"),
    ):
        if src in entry:
            pseudo[dst] = entry[src]
    return _get_ci(pseudo)


def _pass_value(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, Mapping):
        for key in ("pass", "passed", "ok", "satisfied", "met"):
            if isinstance(value.get(key), bool):
                return bool(value[key])
        return None
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("pass", "passed", "true", "yes"):
            return True
        if low in ("fail", "failed", "false", "no"):
            return False
    return None


def _gate_status(summary: Mapping[str, Any], aliases: Sequence[str]) -> bool | None:
    gates = summary.get("gates")
    candidates: list[Any] = []
    if isinstance(gates, Mapping):
        lowered = {str(k).lower(): v for k, v in gates.items()}
        for alias in aliases:
            if alias.lower() in lowered:
                candidates.append(lowered[alias.lower()])
    elif isinstance(gates, (list, tuple)):
        for item in gates:
            if isinstance(item, Mapping) and str(item.get("name", "")).lower() in aliases:
                candidates.append(item)
    for cand in candidates:
        status = _pass_value(cand)
        if status is not None:
            return status
    return None


def _strong_status(summary: Mapping[str, Any]) -> bool | None:
    for key in ("strong", "STRONG", "is_strong"):
        if key in summary:
            status = _pass_value(summary[key])
            if status is not None:
                return status
            if isinstance(summary[key], str) and summary[key].strip().upper() == "STRONG":
                return True
            return None
    return _gate_status(summary, ("strong",))


def _verdict_parts(summary: Mapping[str, Any]) -> tuple[str, Any, bool | None]:
    verdict: Any = summary.get("verdict", summary.get("VERDICT"))
    subtype: Any = summary.get("subtype")
    if isinstance(verdict, Mapping):
        subtype = verdict.get("subtype", subtype)
        verdict = verdict.get("verdict", verdict.get("label"))
    if verdict is None:
        verdict = summary.get("result")
    return (str(verdict) if verdict is not None else "unknown"), subtype, _strong_status(summary)


def _norm_key(key: Any) -> str:
    return "".join(ch for ch in str(key).lower() if ch.isalnum())


def _control_entry(controls: Any, arm: str) -> Mapping[str, Any] | None:
    if not isinstance(controls, Mapping):
        return None
    found = None
    for key, value in controls.items():
        if _CONTROL_ALIASES.get(_norm_key(key)) == arm:
            found = value
            break
    if not isinstance(found, Mapping):
        return None
    for key in (PRIMARY_K, str(PRIMARY_K), "k8", "k=8"):
        if isinstance(found.get(key), Mapping):
            return found[key]
    if "f" in found or "delta" in found:
        return found
    return None


def _percentile(values: Sequence[float], q: float) -> float | None:
    vals = sorted(values)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    rank = q * (len(vals) - 1)
    lo, hi = math.floor(rank), math.ceil(rank)
    if lo == hi:
        return vals[int(rank)]
    return vals[lo] + (vals[hi] - vals[lo]) * (rank - lo)


def _numbers_from_list(raw: Any) -> list[float]:
    out: list[float] = []
    if isinstance(raw, (list, tuple)):
        for item in raw:
            num = _num(item.get("f") if isinstance(item, Mapping) else item)
            if num is not None:
                out.append(num)
    return out


def _replicate_info(
    entry: Mapping[str, Any], delta_full: float | None
) -> tuple[list[float], float | None]:
    """Return (replicate fractions for scatter, q95 fraction or None)."""
    mean_f, mean_delta = _num(entry.get("f")), _num(entry.get("delta"))
    scatter: list[float] = []
    for key in _SCATTER_F_KEYS:
        scatter = _numbers_from_list(entry.get(key))
        if scatter:
            break
    if not scatter:
        raw = entry.get("replicates", entry.get("replicate_values", entry.get("values")))
        if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], Mapping):
            if any("f" in item for item in raw if isinstance(item, Mapping)):
                scatter = _numbers_from_list(raw)
            elif delta_full is not None and delta_full > 0:
                scatter = [
                    num / delta_full
                    for item in raw
                    if isinstance(item, Mapping)
                    for num in [_num(item.get("delta"))]
                    if num is not None
                ]
        elif isinstance(raw, (list, tuple)):
            nums = _numbers_from_list(raw)
            if nums:
                mean = sum(nums) / len(nums)
                as_delta = (
                    mean_delta is not None and mean_f is not None
                    and delta_full is not None and delta_full > 0
                    and abs(mean - mean_delta) < abs(mean - mean_f)
                )
                scatter = [n / delta_full for n in nums] if as_delta else nums  # type: ignore[operator]
    if not scatter:
        for key in _SCATTER_DELTA_KEYS:
            nums = _numbers_from_list(entry.get(key))
            if nums and delta_full is not None and delta_full > 0:
                scatter = [n / delta_full for n in nums]
                break
    tail: float | None = None
    for key in _TAIL_F_KEYS:
        tail = _num(entry.get(key))
        if tail is not None:
            break
    if tail is None:
        for key in _TAIL_PLAIN_KEYS:
            cand = _num(entry.get(key))
            if cand is None:
                continue
            if mean_f is not None and mean_delta is not None and delta_full is not None and delta_full > 0:
                tail = cand / delta_full if abs(cand - mean_delta) < abs(cand - mean_f) else cand
            elif mean_delta is not None and mean_f is None and delta_full is not None and delta_full > 0:
                tail = cand / delta_full
            else:
                tail = cand
            break
    if tail is None and len(scatter) >= 2:
        tail = _percentile(scatter, 0.95)
    return scatter, tail


def _row_from(item: Mapping[str, Any]) -> dict[str, Any] | None:
    """Curve row with Tier-1 primary fields when present, eval otherwise.

    ``exp6_analysis.summarize_records`` enriches legacy eval ``curve`` rows
    with ``f_pool_tier1``/``ci95_tier1``/``delta_pool_tier1``/
    ``delta_full_pool_tier1`` (and ``f_pool_eval``...). Presence of the
    Tier-1 f field selects Tier-1 as primary (``f``/``ci``/``delta``/
    ``delta_full``) even when its value is null — the eval value must not
    silently mask a non-estimable Tier-1 gate quantity. Eval values are
    retained under ``*_eval`` keys for the labelled secondary/descriptive
    series. ``has_tier1``/``subset_primary`` record which subset ``f`` is.
    """
    k_num = _num(item.get("k"))
    if k_num is None or k_num <= 0:
        return None
    per_cat = item.get("per_category")
    has_tier1_f = any(key in item for key in ("f_pool_tier1", "f_tier1"))
    has_tier1_ci = any(key in item for key in ("ci95_tier1", "ci_tier1"))
    has_tier1_delta = any(key in item for key in ("delta_pool_tier1", "delta_tier1"))
    has_tier1_full = any(
        key in item for key in ("delta_full_pool_tier1", "delta_full_tier1")
    )
    f_eval = _num(item.get("f_pool_eval", item.get("f_pool", item.get("f"))))
    f_tier1 = _num(item.get("f_pool_tier1", item.get("f_tier1"))) if has_tier1_f else None
    ci_eval = _get_ci(item)
    ci_tier1 = _get_ci_tier1(item) if has_tier1_ci else None
    delta_eval = _num(item.get("delta_pool_eval", item.get("delta_pool", item.get("delta"))))
    delta_tier1 = (
        _num(item.get("delta_pool_tier1", item.get("delta_tier1"))) if has_tier1_delta else None
    )
    delta_full_eval = _num(item.get("delta_full_pool", item.get("delta_full")))
    delta_full_tier1 = (
        _num(item.get("delta_full_pool_tier1", item.get("delta_full_tier1")))
        if has_tier1_full else None
    )
    return {
        "k": int(k_num),
        # Primary (gate-aligned) fields: Tier-1 when its field is present,
        # else the eval curve (descriptive fallback, labelled as such).
        "f": f_tier1 if has_tier1_f else f_eval,
        "ci": ci_tier1 if has_tier1_ci else (None if has_tier1_f else ci_eval),
        "delta": delta_tier1 if has_tier1_delta else delta_eval,
        "delta_full": delta_full_tier1 if has_tier1_full else delta_full_eval,
        "f_tier1": f_tier1,
        "f_pool_tier1": f_tier1,
        "ci_tier1": ci_tier1,
        "ci95_tier1": ci_tier1,
        "delta_tier1": delta_tier1,
        "delta_pool_tier1": delta_tier1,
        "delta_full_tier1": delta_full_tier1,
        "delta_full_pool_tier1": delta_full_tier1,
        "f_eval": f_eval,
        "f_pool_eval": f_eval,
        "ci_eval": ci_eval,
        "delta_eval": delta_eval,
        "delta_full_eval": delta_full_eval,
        "has_tier1": bool(has_tier1_f or has_tier1_ci),
        "subset_primary": "tier1" if has_tier1_f else "eval",
        "per_category": per_cat if isinstance(per_cat, Mapping) else {},
    }


def _gate_tail_info(
    summary: Mapping[str, Any], arm: str, entry: Mapping[str, Any], delta_full: float | None
) -> tuple[list[float], float | None]:
    """Fallback scatter/q95 (fractions) from gates.T replicate pooled deltas."""
    gates = summary.get("gates")
    t_gate = gates.get("T") if isinstance(gates, Mapping) else None
    if not isinstance(t_gate, Mapping):
        return [], None
    denom = _num(entry.get("delta_full_pool", entry.get("delta_full"))) or delta_full
    if denom is None or denom <= 0:
        return [], None
    scatter: list[float] = []
    pooled = t_gate.get(f"replicate_pooled_{arm}")
    if isinstance(pooled, Mapping):
        scatter = [v / denom for v in (_num(x) for x in pooled.values()) if v is not None]
    elif isinstance(pooled, (list, tuple)):
        scatter = [v / denom for v in (_num(x) for x in pooled) if v is not None]
    tail = None
    q95 = _num(t_gate.get(f"q95_{arm}", t_gate.get(f"q95_{arm}_delta")))
    if q95 is not None:
        tail = q95 / denom
    elif len(scatter) >= 2:
        tail = _percentile(scatter, 0.95)
    return scatter, tail


def _curve_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = summary.get("curve")
    rows: list[dict[str, Any]] = []
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, Mapping):
                row = _row_from(item)
                if row is not None:
                    rows.append(row)
    elif isinstance(raw, Mapping):
        for key, item in raw.items():
            if isinstance(item, Mapping):
                merged = dict(item)
                merged.setdefault("k", key)
                row = _row_from(merged)
                if row is not None:
                    rows.append(row)
    rows.sort(key=lambda r: r["k"])
    return rows


def _full_delta(summary: Mapping[str, Any], rows: Sequence[dict[str, Any]]) -> float | None:
    for row in rows:
        if row["k"] == PRIMARY_K and row["delta_full"] is not None:
            return row["delta_full"]
    for row in rows:
        if row["delta_full"] is not None:
            return row["delta_full"]
    for key in ("delta_full_pool", "delta_full", "full_delta"):
        val = _num(summary.get(key))
        if val is not None:
            return val
    return None


def _denominators_text(summary: Mapping[str, Any]) -> str:
    den = summary.get("denominators")
    if not isinstance(den, Mapping) or not den:
        return "denominators: not reported"
    parts = [
        f"{key}={den[key] if not isinstance(den[key], (Mapping, list)) else '...'}"
        for key in sorted(den, key=str)
    ]
    return ("denominators: " + ", ".join(parts))[:180]


def _fmt(value: float | None, spec: str = ".2f") -> str:
    return "not estimable" if value is None else format(value, spec)


def load_summary(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("summary JSON must be an object")
    return data


def build_figure(summary: Mapping[str, Any]):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory

    rows = _curve_rows(summary)
    delta_full = _full_delta(summary, rows)
    verdict, subtype, strong = _verdict_parts(summary)
    d_status = _gate_status(summary, ("d", "denominator", "d_pass", "pass_d"))
    row8 = next((r for r in rows if r["k"] == PRIMARY_K), None)
    delta8 = row8["delta"] if row8 else None
    controls = summary.get("controls")

    primary_is_tier1 = any(r.get("has_tier1") and r.get("subset_primary") == "tier1" for r in rows)
    primary_subset = "Tier-1" if primary_is_tier1 else "eval"
    primary_label = (
        "Tier-1 primary (f_pool_tier1/ci95_tier1)"
        if primary_is_tier1
        else "eval-subset descriptive ONLY (no Tier-1 curve fields in summary)"
    )

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=[3, 2], height_ratios=[3, 2], hspace=0.45, wspace=0.22)
    ax_main = fig.add_subplot(gs[0, :])
    ax_cat = fig.add_subplot(gs[1, 0])
    ax_delta = fig.add_subplot(gs[1, 1])
    fig.suptitle(
        f"Experiment 6 — fraction of full effect recovered vs rank k "
        f"(learned, pooled, {primary_subset} primary)",
        fontsize=13,
    )

    def xpos(k: int) -> float:
        return math.log2(k)

    # ---- Panel 1: main curve -------------------------------------------------
    xs = [xpos(r["k"]) for r in rows]
    finite_f = [(x, r["f"]) for x, r in zip(xs, rows) if r["f"] is not None]
    primary_curve_label = (
        "learned Tier-1 (pooled) f_k — primary"
        if primary_is_tier1
        else "learned eval (pooled) f_k — descriptive ONLY (eval subset)"
    )
    if finite_f:
        ax_main.plot([x for x, _ in finite_f], [y for _, y in finite_f],
                     color="#1f4e79", linewidth=2, marker="o", markersize=6,
                     label=primary_curve_label, zorder=5)
    if primary_is_tier1:
        # Eval curve as a labelled secondary descriptive series only.
        finite_eval = [(x, r["f_eval"]) for x, r in zip(xs, rows) if r.get("f_eval") is not None]
        if finite_eval:
            ax_main.plot([x for x, _ in finite_eval], [y for _, y in finite_eval],
                         color="#616161", linewidth=1.2, linestyle="--", marker="o", markersize=4,
                         label="learned eval (pooled) f_k — secondary descriptive (eval subset)",
                         zorder=3)
    # CI band per adjacent finite pair + whiskers per point.
    for (x1, r1), (x2, r2) in zip(zip(xs, rows), list(zip(xs, rows))[1:]):
        if r1["f"] is not None and r2["f"] is not None and r1["ci"] and r2["ci"]:
            ax_main.fill_between([x1, x2], [r1["ci"][0], r2["ci"][0]],
                                 [r1["ci"][1], r2["ci"][1]], color="#1f4e79", alpha=0.18, zorder=2)
    for x, r in zip(xs, rows):
        if r["f"] is not None and r["ci"] is not None:
            lo, hi = r["ci"]
            ax_main.errorbar([x], [r["f"]], yerr=[[max(0.0, r["f"] - lo)], [max(0.0, hi - r["f"])]],
                             color="#1f4e79", ecolor="#1f4e79", capsize=4, linewidth=1.2, zorder=4)

    ax_main.axhline(TAU_L, color="#2e7d32", linestyle="--", linewidth=1.4)
    ax_main.axhline(TAU_C, color="#c62828", linestyle="--", linewidth=1.4)
    ax_main.axhline(1.0, color="grey", linestyle=":", linewidth=1.0)
    ax_main.axhline(0.0, color="grey", linestyle="-", linewidth=0.8)
    ax_main.axvline(xpos(PRIMARY_K), color="grey", linestyle=":", linewidth=1.0, alpha=0.7)
    _thresh_tf = blended_transform_factory(ax_main.transAxes, ax_main.transData)
    ax_main.text(0.99, TAU_L + 0.02, "Tier-1 gate SUPPORT tau_L = 0.80", color="#2e7d32", ha="right", va="bottom", fontsize=9,
                 transform=_thresh_tf)
    ax_main.text(0.99, TAU_C - 0.02, "Tier-1 gate control cap = 0.30", color="#c62828", ha="right", va="top", fontsize=9,
                 transform=_thresh_tf)

    # Controls at k=8: replicate mean, scatter, q95 tail marker.
    control_styles = {
        "random": {"xoff": -0.22, "color": "#6a1b9a", "marker": "s", "label": "random Tier-1/control (replicate mean)"},
        "shuffled": {"xoff": 0.0, "color": "#ef6c00", "marker": "^", "label": "shuffled Tier-1/control (replicate mean)"},
        "diffpca": {"xoff": 0.22, "color": "#616161", "marker": "D", "label": "diffPCA Tier-1/control k=8 (sensitivity)"},
    }
    missing_control_notes: list[str] = []
    for arm, style in control_styles.items():
        entry = _control_entry(controls, arm)
        xc = xpos(PRIMARY_K) + style["xoff"]
        if entry is None:
            if arm in ("random", "shuffled"):
                missing_control_notes.append(f"{arm}@k=8: not reported")
            continue
        f_val = _num(entry.get("f"))
        scatter, tail = _replicate_info(entry, delta_full)
        if arm in ("random", "shuffled") and (not scatter or tail is None):
            g_scatter, g_tail = _gate_tail_info(summary, arm, entry, delta_full)
            scatter = scatter or g_scatter
            tail = tail if tail is not None else g_tail
        if scatter:
            n = len(scatter)
            offsets = [((i - (n - 1) / 2) * 0.03) for i in range(n)]
            ax_main.scatter([xc + o for o in offsets], scatter, s=28, color=style["color"], alpha=0.55, zorder=4)
        # Controls are Tier-1/control in the analysis schema; honour an
        # explicit eval subset marker if a summary carries one.
        _subset_raw = str(entry.get("subset", "")).strip().lower()
        _control_label = style["label"]
        if _subset_raw == "eval":
            _control_label = _control_label.replace("Tier-1/control", "eval")
        if f_val is not None:
            ax_main.scatter([xc], [f_val], s=130, marker=style["marker"], color=style["color"],
                            edgecolors="black", linewidths=0.8, zorder=6, label=_control_label)
        else:
            missing_control_notes.append(f"{arm}@k=8 f: not estimable")
        if tail is not None:
            ax_main.scatter([xc], [tail], s=90, marker="v", color=style["color"],
                            edgecolors="black", linewidths=0.8, zorder=6)
            ax_main.annotate(" q95", (xc, tail), textcoords="offset points", xytext=(3, 3),
                             fontsize=7, color=style["color"], va="bottom", ha="left")

    # Missing / non-estimable curve points.
    blended = blended_transform_factory(ax_main.transData, ax_main.transAxes)
    not_estimable_ks: list[str] = []
    _xmin = min(xs) if xs else 0.0
    _xmax = max(xs) if xs else 0.0
    for x, r in zip(xs, rows):
        if r["f"] is None:
            not_estimable_ks.append(f"k={r['k']} f")
            _xt = x + (0.10 if x == _xmin else -0.10 if x == _xmax else 0.0)
            ax_main.text(_xt, 0.03, "not estimable", transform=blended, rotation=90,
                         ha="center", va="bottom", fontsize=8, color="#b71c1c", clip_on=False)
        elif r["ci"] is None:
            not_estimable_ks.append(f"k={r['k']} CI")
            ax_main.annotate("CI not estimable", (x, r["f"]), textcoords="offset points",
                             xytext=(0, 10), ha="center", fontsize=8, color="#b71c1c")
    if not rows:
        ax_main.text(0.5, 0.5, "not estimable: no curve data in summary", transform=ax_main.transAxes,
                     ha="center", va="center", fontsize=11, color="#b71c1c")
    elif missing_control_notes:
        ax_main.text(0.5, 0.94, "; ".join(missing_control_notes), transform=ax_main.transAxes,
                     ha="center", va="top", fontsize=8, color="#b71c1c",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="none"))

    # Verdict textbox + full-effect annotation.
    strong_text = "STRONG" if strong is True else ("not STRONG" if strong is False else "STRONG: not reported")
    d_text = {True: "PASS", False: "FAIL"}.get(d_status, "unknown")
    subtype_text = str(subtype) if subtype is not None else "—"
    info = (
        f"Verdict: {verdict}\n"
        f"Subtype: {subtype_text}\n"
        f"{strong_text}\n"
        f"Primary curve: {primary_label}\n"
        f"Controls: Tier-1/control · Thresholds: Tier-1 gates\n"
        f"Delta_full,pool {_fmt(delta_full)} logp · D gate: {d_text}\n"
        f"{_denominators_text(summary)}"
    )
    ax_main.text(0.01, 0.97, info, transform=ax_main.transAxes, ha="left", va="top", fontsize=9,
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9, edgecolor="#999999"), zorder=10)

    ax_main.set_ylabel(f"f_k = Delta_k / Delta_full (pooled, {primary_subset})")
    ax_main.set_xlabel("rank k")
    ax_main.set_title(
        (
            "Learned Tier-1 pooled fraction recovered vs k (primary Tier-1, 95% CI; "
            "eval secondary descriptive; controls Tier-1/control at k=8; thresholds Tier-1 gates)"
            if primary_is_tier1
            else "Learned eval pooled fraction recovered vs k — eval descriptive ONLY "
                 "(95% CI; controls Tier-1/control at k=8; thresholds Tier-1 gates)"
        ),
        fontsize=11,
    )
    tick_ks = sorted({r["k"] for r in rows} | ({PRIMARY_K} if controls else set()))
    if tick_ks:
        ax_main.set_xticks([xpos(k) for k in tick_ks])
        ax_main.set_xticklabels([str(k) for k in tick_ks])
    handles = [Line2D([0], [0], color="#2e7d32", linestyle="--", label=f"Tier-1 gate SUPPORT tau_L = {TAU_L:.2f}"),
               Line2D([0], [0], color="#c62828", linestyle="--", label=f"Tier-1 gate control cap = {TAU_C:.2f}")]
    main_handles, main_labels = ax_main.get_legend_handles_labels()
    ax_main.legend(handles=main_handles + handles, labels=main_labels + [h.get_label() for h in handles],
                   fontsize=8, loc="center right", framealpha=0.9)
    ax_main.grid(True, axis="y", alpha=0.25)

    # ---- Panel 2: per-category fractions -------------------------------------
    cats: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        for cat, val in (r["per_category"] or {}).items():
            f_val = _num(val.get("f") if isinstance(val, Mapping) else val)
            if f_val is not None:
                cats.setdefault(str(cat), []).append((xpos(r["k"]), f_val))
    from matplotlib import colormaps

    colors = colormaps["tab10"]
    if cats:
        for idx, cat in enumerate(sorted(cats)):
            pts = sorted(cats[cat])
            # per_category in legacy curve rows is the eval-subset series.
            ax_cat.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", linewidth=1.6,
                        color=colors(idx % 10), label=f"{cat} (eval)")
    else:
        ax_cat.text(0.5, 0.5, "not estimable: no per-category f reported", transform=ax_cat.transAxes,
                    ha="center", va="center", fontsize=10, color="#b71c1c")
    ax_cat.axhline(TAU_L, color="#2e7d32", linestyle="--", linewidth=1.1)
    ax_cat.axhline(TAU_C, color="#c62828", linestyle="--", linewidth=1.1)
    ax_cat.axhline(1.0, color="grey", linestyle=":", linewidth=0.9)
    ax_cat.axhline(0.0, color="grey", linestyle="-", linewidth=0.8)
    ax_cat.set_title("Per-category f_k (learned, eval subset — descriptive)", fontsize=11)
    ax_cat.set_ylabel("f_k per category (eval subset)")
    ax_cat.set_xlabel("rank k")
    if tick_ks:
        ax_cat.set_xticks([xpos(k) for k in tick_ks])
        ax_cat.set_xticklabels([str(k) for k in tick_ks])
    if cats:
        ax_cat.legend(fontsize=8)
    ax_cat.grid(True, axis="y", alpha=0.25)

    # ---- Panel 3: Delta (logp) learned vs full at k=8 -------------------------
    labels3, values3 = [], []
    if delta8 is not None:
        labels3.append(f"learned Δ8\n(pool, {primary_subset})")
        values3.append(delta8)
    if delta_full is not None:
        labels3.append(f"full Δ\n(pool, {primary_subset})")
        values3.append(delta_full)
    if values3:
        bars = ax_delta.bar(labels3, values3, color=["#1f4e79", "#90a4ae"], edgecolor="black", linewidth=0.8)
        for bar, val in zip(bars, values3):
            ax_delta.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}", ha="center",
                          va="bottom" if val >= 0 else "top", fontsize=9)
        ax_delta.axhline(0.0, color="black", linewidth=0.9)
        _lo = min(0.0, min(values3))
        _hi = max(D_FLOOR, max(values3))
        _pad = max(0.08, 0.12 * (_hi - _lo))
        ax_delta.set_ylim(_lo - _pad, _hi + _pad)
        ax_delta.axhline(D_FLOOR, color="#c62828", linestyle="--", linewidth=1.0)
        ax_delta.text(0.98, D_FLOOR, "Tier-1 gate D floor 0.25", color="#c62828", fontsize=8, va="bottom", ha="right",
                      transform=blended_transform_factory(ax_delta.transAxes, ax_delta.transData))
    else:
        ax_delta.text(0.5, 0.5, "not estimable: Δ8 / Δfull not reported", transform=ax_delta.transAxes,
                      ha="center", va="center", fontsize=10, color="#b71c1c")
        ax_delta.axhline(0.0, color="black", linewidth=0.9)
    ax_delta.set_title(f"Δ (logp) at k=8: learned vs full ({primary_subset})", fontsize=11)
    ax_delta.set_ylabel(f"Δ (logp, pooled, {primary_subset})")

    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.08, top=0.92)
    return fig


def render(summary: Mapping[str, Any], out_dir: str | Path, fmt: str = "both") -> list[Path]:
    if fmt not in ("png", "pdf", "both"):
        raise ValueError(f"fmt must be png, pdf, or both, got {fmt!r}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig = build_figure(summary)
    written: list[Path] = []
    try:
        for suffix in ("png", "pdf") if fmt == "both" else (fmt,):
            path = out / f"curve.{suffix}"
            fig.savefig(path, dpi=200, bbox_inches="tight")
            written.append(path)
    finally:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return written


render_figure = render
plot_summary = render


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, help="path to Exp-6 summary JSON")
    parser.add_argument("--out-dir", required=True, help="directory for curve.png/curve.pdf")
    parser.add_argument("--format", choices=("png", "pdf", "both"), default="both")
    args = parser.parse_args(argv)
    try:
        summary = load_summary(args.summary)
        written = render(summary, args.out_dir, fmt=args.format)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"ok": True, "outputs": [str(p) for p in written]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
