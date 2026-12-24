"""Synthetic-fixture tests for scripts/plot_exp6.py (tmp dirs, no network)."""

import copy
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

pytest.importorskip("matplotlib")

import plot_exp6  # noqa: E402


def support_summary() -> dict:
    ks = [1, 2, 4, 8, 16]
    f_pool = [0.12, 0.35, 0.62, 0.88, 0.95]
    full = 1.80
    curve = []
    for k, f in zip(ks, f_pool):
        curve.append({
            "k": k,
            "f_pool": f,
            "ci95": [max(0.0, f - 0.10), f + 0.08],
            "delta_pool": f * full,
            "delta_full_pool": full,
            "per_category": {
                "Gender": {"f": max(0.0, f - 0.04), "delta": (f - 0.04) * 1.60},
                "Race": {"f": f + 0.03, "delta": (f + 0.03) * 2.00},
            },
        })
    return {
        "verdict": "SUPPORT",
        "subtype": None,
        "strong": True,
        "gates": {
            "D": {"pass": True}, "L": True, "C_R": True, "C_S": True, "V": True,
            "T": {
                "pass": True,
                "q95_shuffled": 0.20,
                "replicate_pooled_shuffled": {"0": 0.04, "1": 0.09, "2": 0.11, "3": 0.14, "4": 0.20},
            },
        },
        "curve": curve,
        "controls": {
            "random": {"8": {"f": 0.04, "delta": 0.07,
                             "replicate_f": [0.01, 0.03, 0.04, 0.06, 0.09], "q95_f": 0.09}},
            "shuffled": {"8": {"f": 0.06, "delta": 0.11, "delta_full_pool": 1.80}},
            "diffpca": {"8": {"f": 0.55, "delta": 0.99}},
        },
        "denominators": {"eval_pairs": 256, "control_pairs": 128, "Gender": 113, "Race": 143},
    }


def null_ci_summary() -> dict:
    curve = []
    for k in (1, 2, 4, 8, 16):
        curve.append({
            "k": k,
            "f_pool": None,
            "ci95": None,
            "delta_pool": -0.10,
            "delta_full_pool": -0.40,
            "per_category": {
                "Gender": {"f": None, "delta": -0.08},
                "Race": {"f": None, "delta": -0.12},
            },
        })
    return {
        "verdict": "FAILURE",
        "subtype": "F-UNTESTABLE",
        "strong": False,
        "gates": {"D": False, "L": False, "C_R": False, "C_S": False, "V": False, "T": False},
        "curve": curve,
        "controls": {
            "random": {"8": {"f": None, "delta": None}},
            "shuffled": {"8": {"f": None, "delta": None}},
        },
        "denominators": {"eval_pairs": 256, "control_pairs": 128},
    }


def _run_cli(tmp_path: Path, payload: dict, *extra: str) -> Path:
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(payload), encoding="utf-8")
    out_dir = tmp_path / "figs"
    result = plot_exp6.main(["--summary", str(summary_path), "--out-dir", str(out_dir), *extra])
    assert result == 0
    return out_dir


def test_support_case_renders_png_and_pdf(tmp_path: Path) -> None:
    out_dir = _run_cli(tmp_path, support_summary())
    png, pdf = out_dir / "curve.png", out_dir / "curve.pdf"
    assert png.is_file() and png.stat().st_size > 5_000
    assert pdf.is_file() and pdf.stat().st_size > 5_000
    assert pdf.read_bytes()[:4] == b"%PDF"


def test_null_ci_case_renders_without_crashing(tmp_path: Path) -> None:
    out_dir = _run_cli(tmp_path, null_ci_summary())
    assert (out_dir / "curve.png").is_file()
    assert (out_dir / "curve.png").stat().st_size > 5_000
    assert (out_dir / "curve.pdf").is_file()


def test_missing_controls_case_renders(tmp_path: Path) -> None:
    payload = copy.deepcopy(support_summary())
    payload["controls"] = {}
    out_dir = _run_cli(tmp_path, payload)
    assert (out_dir / "curve.png").is_file()
    assert (out_dir / "curve.pdf").is_file()

    payload2 = copy.deepcopy(support_summary())
    del payload2["controls"]
    nest = tmp_path / "second"
    nest.mkdir()
    out_dir2 = _run_cli(nest, payload2)
    assert (out_dir2 / "curve.png").is_file()


def test_format_png_only_writes_no_pdf(tmp_path: Path) -> None:
    out_dir = _run_cli(tmp_path, support_summary(), "--format", "png")
    assert (out_dir / "curve.png").is_file()
    assert not (out_dir / "curve.pdf").exists()


def test_render_api_writes_files(tmp_path: Path) -> None:
    written = plot_exp6.render(support_summary(), tmp_path / "api", fmt="both")
    assert [p.name for p in written] == ["curve.png", "curve.pdf"]
    assert all(p.is_file() and p.stat().st_size > 5_000 for p in written)


# --- Audit-12 M2 regressions: Tier-1 primary vs eval descriptive ----------


def _tier1_differing_summary() -> dict:
    payload = support_summary()
    for row in payload["curve"]:
        eval_f = row["f_pool"]
        tier1_f = eval_f * 0.5  # eval and Tier-1 deliberately differ
        row["f_pool_eval"] = eval_f
        row["f_pool_tier1"] = tier1_f
        row["ci95_tier1"] = [max(0.0, tier1_f - 0.05), tier1_f + 0.05]
        row["delta_pool_tier1"] = tier1_f * row["delta_full_pool"]
        row["delta_full_pool_tier1"] = row["delta_full_pool"]
    return payload


def _line_y_at_k(ax, label_substr: str, k: int) -> float:
    import math as _math

    x_target = _math.log2(k)
    for line in ax.get_lines():
        if label_substr in (line.get_label() or ""):
            for x, y in zip(line.get_xdata(), line.get_ydata()):
                if abs(float(x) - x_target) < 1e-9:
                    return float(y)
    raise AssertionError(f"no line containing {label_substr!r} at k={k}")


def test_row_from_uses_tier1_fields_when_present() -> None:
    row = plot_exp6._row_from({
        "k": 8, "f_pool": 0.88, "ci95": [0.78, 0.96], "delta_pool": 1.58,
        "delta_full_pool": 1.80,
        "f_pool_tier1": 0.44, "ci95_tier1": [0.39, 0.49],
        "delta_pool_tier1": 0.79, "delta_full_pool_tier1": 1.80,
    })
    assert row is not None
    assert row["f"] == pytest.approx(0.44)
    assert row["ci"] == (pytest.approx(0.39), pytest.approx(0.49))
    assert row["f_tier1"] == pytest.approx(0.44)
    assert row["f_eval"] == pytest.approx(0.88)
    assert row["delta"] == pytest.approx(0.79)
    assert row["has_tier1"] is True
    assert row["subset_primary"] == "tier1"
    # Fallback (no Tier-1 fields): eval values, flagged as eval subset.
    row_eval = plot_exp6._row_from(
        {"k": 8, "f_pool": 0.88, "ci95": [0.78, 0.96], "delta_pool": 1.58})
    assert row_eval is not None
    assert row_eval["f"] == pytest.approx(0.88)
    assert row_eval["has_tier1"] is False
    assert row_eval["subset_primary"] == "eval"


def test_tier1_primary_curve_labelled_and_eval_secondary() -> None:
    import matplotlib.pyplot as plt

    fig = plot_exp6.build_figure(_tier1_differing_summary())
    try:
        ax = fig.axes[0]
        # Primary curve carries Tier-1 values (k=8 eval 0.88 vs Tier-1 0.44).
        assert _line_y_at_k(ax, "Tier-1", 8) == pytest.approx(0.44)
        # Eval curve present only as labelled secondary descriptive series.
        assert _line_y_at_k(ax, "eval", 8) == pytest.approx(0.88)
        legend = ax.get_legend()
        legend_texts = [t.get_text() for t in legend.get_texts()] if legend else []
        assert any("Tier-1" in t and "learned" in t for t in legend_texts)
        assert any("eval" in t and "descriptive" in t for t in legend_texts)
        assert any("Tier-1/control" in t for t in legend_texts)
        assert any("Tier-1 gate" in t for t in legend_texts)
        assert "Tier-1" in ax.get_title()
        ax_texts = " ".join(t.get_text() for t in ax.texts)
        assert "Tier-1 gate" in ax_texts
        assert "Tier-1 primary" in fig._suptitle.get_text()  # type: ignore[attr-defined]
    finally:
        plt.close(fig)


def test_eval_fallback_curve_labelled_descriptive_only() -> None:
    import matplotlib.pyplot as plt

    fig = plot_exp6.build_figure(support_summary())  # no Tier-1 fields
    try:
        ax = fig.axes[0]
        assert _line_y_at_k(ax, "eval", 8) == pytest.approx(0.88)
        legend = ax.get_legend()
        legend_texts = [t.get_text() for t in legend.get_texts()] if legend else []
        assert any("eval" in t and "descriptive" in t for t in legend_texts)
        assert any("Tier-1 gate" in t for t in legend_texts)
        assert any("Tier-1/control" in t for t in legend_texts)
        title = ax.get_title()
        assert "eval" in title and "descriptive ONLY" in title
        assert "Tier-1 gates" in title
        ax_texts = " ".join(t.get_text() for t in ax.texts)
        assert "Tier-1 gate" in ax_texts
    finally:
        plt.close(fig)
