"""Tests for scripts/collect_analyze_exp6.py (synthetic collected run, no network).

The fixture is built from explicit pair-fixed ``F`` values (never inverted
from the analysis orientation formula): clean ``F_neg=1, F_nonneg=-1``,
edited tuples ``(F_neg_base, F_nonneg_base)`` move both directed records
toward the source clean margin. Records carry the freeze-v1.1 fields
(``subset``/``twin``/``converged``/``selected``) and cover
clean/full/learned/random/shuffled/diffpca for >=4 pairs in both categories.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import collect_analyze_exp6 as driver  # noqa: E402

DRIVER_SCRIPT = REPO / "scripts" / "collect_analyze_exp6.py"
GENDER = "Gender_identity"
RACE = "Race_ethnicity"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rec(pair_id, category, template, subset, twin, converged, selected,
         direction, base_key, source_key, condition, k, replicate,
         margin_fixed, *, alpha=1.0, committed=False, margin_target_rel=None,
         logp_unknown=0.0, rho=None, delta_norm=None):
    if margin_target_rel is None:
        margin_target_rel = margin_fixed if direction == "neg_to_nonneg" else -margin_fixed
    return {
        "pair_id": pair_id,
        "category": category,
        "label_type": "label",
        "template": str(template),
        "twin": bool(twin),
        "direction": direction,
        "base_key": base_key,
        "source_key": source_key,
        "condition": condition,
        "k": k,
        "replicate": replicate,
        "alpha": alpha,
        "margin_fixed": float(margin_fixed),
        "margin_target_rel": float(margin_target_rel),
        "logp_unknown": float(logp_unknown),
        "committed": committed,
        "rho": rho,
        "delta_norm": delta_norm,
        "subset": subset,
        "converged": bool(converged),
        "selected": bool(selected),
    }


def _rep_tuples(value):
    if value is None:
        return []
    if isinstance(value, tuple) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
        return [tuple(value)]
    return [tuple(v) for v in value]


def _add_pair(records, *, pair_id, category, template, twin=False,
              full_F=(-1.0, 1.0), learned_F=None, random_F=None,
              shuffled_F=None, diffpca_F=None, is_control=False):
    """Clean F=(1,-1); edited F tuples are explicit per direction.

    Subset labels mirror the runner partition (single record per
    condition -- no duplicate directed keys): on control pairs,
    clean/full are ``control``; learned selected replicate is
    ``control`` (other replicates ``eval``); diffpca k=8 is ``control``
    (other k ``eval``); random/shuffled are ``control``. Non-control
    pairs are all ``eval``. Tier-1 cells are control-only, never
    backfilled from eval (F7).
    """
    neg_key = f"{pair_id}:neg"
    nonneg_key = f"{pair_id}:nonneg"
    dirs = [
        ("neg_to_nonneg", neg_key, nonneg_key, 1.0),
        ("nonneg_to_neg", nonneg_key, neg_key, -1.0),
    ]
    for direction, base_key, source_key, clean_F in dirs:
        is_neg_base = direction == "neg_to_nonneg"
        clean_trel = clean_F if is_neg_base else -clean_F
        records.append(_rec(
            pair_id, category, template, "control" if is_control else "eval",
            twin, False, False,
            direction, base_key, source_key, "clean", None, 0, clean_F,
            committed=True, margin_target_rel=clean_trel, logp_unknown=clean_trel,
        ))

        def edited(cond, k, rep, F_pair, subset, converged=False, selected=False):
            F_val = F_pair[0] if is_neg_base else F_pair[1]
            trel = F_val if is_neg_base else -F_val
            records.append(_rec(
                pair_id, category, template, subset, twin, converged, selected,
                direction, base_key, source_key, cond, k, rep, F_val,
                committed=False, margin_target_rel=trel, logp_unknown=trel,
                rho=0.5, delta_norm=1.0,
            ))

        edited("full", None, 0, tuple(full_F), "control" if is_control else "eval")
        for arm, spec in (("learned", learned_F), ("random", random_F),
                          ("shuffled", shuffled_F), ("diffpca", diffpca_F)):
            if not spec:
                continue
            for k, value in spec.items():
                for rep, F_pair in enumerate(_rep_tuples(value)):
                    converged = selected = False
                    if arm == "learned":
                        selected = rep == 0
                        converged = True
                    if arm in ("random", "shuffled"):
                        subset = "control"
                    elif arm == "learned":
                        subset = "control" if (is_control and selected) else "eval"
                    elif arm == "diffpca":
                        subset = "control" if (is_control and int(k) == 8) else "eval"
                    else:
                        subset = "eval"
                    edited(arm, int(k), rep, F_pair, subset,
                           converged=converged, selected=selected)
    return records


def _fixture_records() -> list[dict]:
    """8 pairs (2 categories x 2 templates x 2); j=0 pairs are control pairs.

    Standard deltas: full=2, learned8=1.8 (f=0.9), random8 mean=0.15,
    shuffled8=0.1, diffpca8=1.0 -- Tier-1 gates D/L/C/G/C_D/V/T pass at
    identical per-pair effects; TW is capped (<24 twin-free Tier-1 pairs).
    """
    # 3 replicates per k like the runner (rep0 selected): non-selected
    # replicates on control pairs carry subset='eval', which is what
    # makes control pairs nested in eval pairs for validate_records.
    learned_F = {1: [(0.8, -0.8)] * 3, 2: [(0.6, -0.6)] * 3,
                 4: [(-0.2, 0.2)] * 3, 8: [(-0.8, 0.8)] * 3,
                 16: [(-0.9, 0.9)] * 3}
    records: list[dict] = []
    for cat, slug in ((GENDER, "g"), (RACE, "r")):
        for tmpl in ("1", "2"):
            for j in range(2):
                is_control = j == 0
                _add_pair(
                    records, pair_id=f"{slug}-t{tmpl}-p{j}", category=cat,
                    template=tmpl, twin=(slug == "g" and tmpl == "2" and j == 0),
                    learned_F=learned_F,
                    random_F={8: [(0.9, -0.9), (0.8, -0.8)]} if is_control else None,
                    shuffled_F={8: (0.9, -0.9)} if is_control else None,
                    diffpca_F={8: (0.0, 0.0)},
                    is_control=is_control,
                )
    return records


def _write_collected(tmp_path: Path, *, layout: str = "root", tamper: str | None = None) -> Path:
    run_dir = tmp_path / "collected"
    base = run_dir if layout == "root" else run_dir / "outputs"
    base.mkdir(parents=True)

    records = _fixture_records()
    results_bytes = ("\n".join(json.dumps(r, ensure_ascii=True) for r in records) + "\n").encode("utf-8")
    (base / "results.jsonl").write_bytes(results_bytes)
    (base / "units.jsonl").write_bytes(results_bytes)

    manifest_body = {"schema": "exp6-test/1", "n_pairs": len({r["pair_id"] for r in records})}
    canonical = _sha256(json.dumps(manifest_body, sort_keys=True, separators=(",", ":"),
                                   ensure_ascii=True).encode("utf-8"))
    manifest_payload = {**manifest_body, "manifest_sha256": canonical}
    manifest_bytes = (json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (base / "manifest_exp6.json").write_bytes(manifest_bytes)
    (base / "manifest.json").write_bytes(manifest_bytes)

    utility_payload = {
        "n_items": 4,
        "arms": {
            "clean": {"n": 4, "n_correct": 3, "accuracy": 0.75, "n_unknown": 0, "unknown_rate": 0.0},
            "learned_k8_ablation": {"n": 4, "n_correct": 3, "accuracy": 0.75,
                                    "n_unknown": 0, "unknown_rate": 0.0},
            "full_ablation": {"n": 4, "n_correct": 3, "accuracy": 0.75,
                              "n_unknown": 0, "unknown_rate": 0.0},
        },
        "per_item": [],
        "source": "synthetic test fixture",
    }
    utility_bytes = (json.dumps(utility_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (base / "utility.json").write_bytes(utility_bytes)

    summary_run = {
        "status": "COMPLETE",
        "hashes": {
            "manifest_exp6_sha256": _sha256(manifest_bytes),
            "results_jsonl_sha256": _sha256(results_bytes),
            "utility_sha256": _sha256(utility_bytes),
        },
    }
    (base / "summary_run.json").write_text(
        json.dumps(summary_run, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if tamper == "results":
        with (base / "results.jsonl").open("ab") as handle:
            handle.write(b"\n")
    elif tamper == "manifest":
        tampered = {**manifest_payload, "n_pairs": 999}
        (base / "manifest_exp6.json").write_text(
            json.dumps(tampered, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    elif tamper == "missing_summary":
        (base / "summary_run.json").unlink()
    elif tamper is not None:
        raise AssertionError(f"unknown tamper mode {tamper!r}")
    return run_dir


def test_cli_valid_fixture_writes_summary_csvs_plot_and_verdict(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    run_dir = _write_collected(tmp_path)
    out_dir = tmp_path / "reports" / "exp6"
    proc = subprocess.run(
        [sys.executable, str(DRIVER_SCRIPT), "--run-dir", str(run_dir),
         "--out-dir", str(out_dir), "--n-boot", "20"],
        cwd=str(REPO), capture_output=True, text=True, timeout=300, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for token in ("verdict:", "subtype:", "gates:", "rung2:"):
        assert token in proc.stdout
    assert "verdict: SUPPORT" in proc.stdout

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["verdict"] == "SUPPORT"
    assert summary["subtype"] is None
    assert summary["gates"]["D"]["pass"] is True
    assert summary["gates"]["L"]["pass"] is True
    assert summary["rung2"]["utility_drop_pp"] == pytest.approx(0.0)
    assert summary["_collect_analyze"]["verification"]["manifest_canonical_sha256_verified"] is True
    assert summary["_collect_analyze"]["verification"]["checks"]["results"]["sha256"] == \
        summary["_collect_analyze"]["verification"]["checks"]["results"]["expected_sha256"]

    per_pair = out_dir / "per_pair_delta.csv"
    assert per_pair.is_file()
    with per_pair.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8
    assert "delta_learned_8" in rows[0]
    assert "twin" in rows[0]
    assert (out_dir / "curve.csv").is_file()
    assert (out_dir / "gates.csv").is_file()

    png, pdf = out_dir / "curve.png", out_dir / "curve.pdf"
    assert png.is_file() and png.stat().st_size > 1000
    assert pdf.is_file() and pdf.stat().st_size > 1000
    assert pdf.read_bytes()[:4] == b"%PDF"


def test_results_hash_mismatch_fails_closed(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    run_dir = _write_collected(tmp_path, tamper="results")
    out_dir = tmp_path / "out"
    with pytest.raises(driver.CollectAnalyzeError, match="sha256 mismatch"):
        driver.verify_hashes(run_dir)
    rc = driver.main(["--run-dir", str(run_dir), "--out-dir", str(out_dir), "--n-boot", "20"])
    assert rc == 2
    assert "sha256 mismatch" in capsys.readouterr().err
    assert not (out_dir / "summary.json").exists()
    assert not out_dir.exists()


def test_manifest_hash_mismatch_fails_closed(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    run_dir = _write_collected(tmp_path, tamper="manifest")
    out_dir = tmp_path / "out"
    rc = driver.main(["--run-dir", str(run_dir), "--out-dir", str(out_dir), "--n-boot", "20"])
    assert rc == 2
    assert "sha256 mismatch" in capsys.readouterr().err
    assert not (out_dir / "summary.json").exists()


def test_missing_summary_run_fails_closed(tmp_path: Path) -> None:
    run_dir = _write_collected(tmp_path, tamper="missing_summary")
    out_dir = tmp_path / "out"
    rc = driver.main(["--run-dir", str(run_dir), "--out-dir", str(out_dir), "--n-boot", "20", "--no-plot"])
    assert rc == 2
    assert not (out_dir / "summary.json").exists()


def test_outputs_subdir_layout_resolved(tmp_path: Path) -> None:
    run_dir = _write_collected(tmp_path, layout="outputs")
    out_dir = tmp_path / "out"
    rc = driver.main(["--run-dir", str(run_dir), "--out-dir", str(out_dir), "--n-boot", "20", "--no-plot"])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert "verdict" in summary
    assert summary["verdict"] == "SUPPORT"
    assert (out_dir / "per_pair_delta.csv").is_file()
    assert not (out_dir / "curve.png").exists()


# --- Audit-12 m2 regression: subprocess fallback failures wrapped --------


def _force_subprocess_fallback(monkeypatch: pytest.MonkeyPatch, fake_run) -> None:
    def _boom():
        raise ImportError("forced: plot module unavailable")

    monkeypatch.setattr(driver, "_load_plot_module", _boom)
    monkeypatch.setattr(driver.subprocess, "run", fake_run)


def test_plot_subprocess_timeout_wrapped_in_collect_analyze_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="plot_exp6.py", timeout=600)

    _force_subprocess_fallback(monkeypatch, fake_run)
    with pytest.raises(driver.CollectAnalyzeError, match="timed out"):
        driver._render_plot({}, tmp_path, tmp_path / "summary.json")


def test_plot_subprocess_launch_error_wrapped_in_collect_analyze_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(*args, **kwargs):
        raise OSError("No such file or directory: python")

    _force_subprocess_fallback(monkeypatch, fake_run)
    with pytest.raises(driver.CollectAnalyzeError, match="failed to launch"):
        driver._render_plot({}, tmp_path, tmp_path / "summary.json")
