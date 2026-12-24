"""End-to-end tests for scripts/overlap_analysis.py (synthetic tiny-d runs).

Fixtures mimic a collected Exp-6 run dir: overlap_frames.pt
({pair_id: {J/JPP[/gainaware]: fp32 [d,2]}}), subspaces.pt in the runner
convention {"learned": {k: {replicate: frame}}}, j24_spectrum.json, plus
training_log.json / summary_run.json sidecars. d=8, learned frames span
e0-e1 (k=2) and e0 (k=1); pair frames are either the identical span or an
orthogonal span, with one exact duplicate pair for distinct-frame checks.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import overlap_analysis as oa  # noqa: E402

D = 8


def _cols(*idx: int) -> torch.Tensor:
    out = torch.zeros(D, len(idx), dtype=torch.float32)
    for j, i in enumerate(idx):
        out[i, j] = 1.0
    return out


def _write_run_dir(
    root: Path,
    *,
    with_spectrum: bool = True,
    with_sidecars: bool = True,
    with_gainaware: bool = True,
    extra_rank1_pair: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    identical = _cols(0, 1)
    orthogonal = _cols(4, 5)
    frames = {
        "p1": {"J": identical, "JPP": identical.clone()},
        "p2": {"J": orthogonal, "JPP": orthogonal.clone()},
        "p3": {"J": identical.clone(), "JPP": identical.clone()},  # exact duplicate of p1
    }
    if with_gainaware:
        for entry in frames.values():
            entry["J_gainaware"] = entry["J"].clone()
            entry["JPP_gainaware"] = entry["JPP"].clone()
    if extra_rank1_pair:
        frames["p4"] = {"J": _cols(0), "JPP": _cols(0)}
    torch.save(frames, root / "overlap_frames.pt")

    subspaces = {
        "learned": {
            # rep0 is orthogonal (wrong on purpose); training_log selects rep1.
            2: {0: orthogonal.clone(), 1: identical.clone()},
            1: {0: _cols(0)},
        },
        "diffpca": {8: {None: _cols(0, 1, 2, 3, 4, 5, 6, 7)[:, :8]}},
        "shuffled": {2: {0: _cols(2, 3)}},
    }
    torch.save(subspaces, root / "subspaces.pt")

    if with_spectrum:
        (root / "j24_spectrum.json").write_text(json.dumps({
            "d": D,
            "singular_values": [2.0, 1.5, 1.0, 0.5, 0.4, 0.3, 0.2, 0.1],
            "singular_values_top10": [2.0, 1.5, 1.0, 0.5, 0.4, 0.3, 0.2, 0.1],
            "singular_values_bottom10": [2.0, 1.5, 1.0, 0.5, 0.4, 0.3, 0.2, 0.1],
            "effective_rank": 4.0,
            "participation_ratio": 4.0,
            "energy_rank_90": 3,
            "frac_energy_top16": 1.0,
            "frac_energy_top128": 1.0,
            "condition": 20.0,
            "sigma_max": 2.0,
            "sigma_min": 0.1,
        }), encoding="utf-8")
    if with_sidecars:
        (root / "training_log.json").write_text(json.dumps({
            "fits": [
                {"condition": "learned", "k": 2, "replicate": 0, "converged": True,
                 "final_innerval_fraction": 0.1},
                {"condition": "learned", "k": 2, "replicate": 1, "converged": True,
                 "final_innerval_fraction": 0.9},
            ]
        }), encoding="utf-8")
        (root / "summary_run.json").write_text(json.dumps({
            "overlap_exclusions": {
                "status": "complete",
                "pairs_total": 4,
                "pairs_with_frames": 3,
                "pairs_skipped_unrepresentable": 1,
                "skipped_pair_ids": ["p_unrepresentable"],
            }
        }), encoding="utf-8")
    return root


def _compute(root: Path, B: int = 199) -> dict:
    return oa.compute_overlap_summary(root, B=B, seed=20261209, chunk_size=16)


def test_identical_frame_recall_one_orthogonal_zero(tmp_path: Path) -> None:
    summary = _compute(_write_run_dir(tmp_path / "run"))
    per_pair = {(r["pair_id"], r["k"], r["lens"]): r for r in summary["per_pair"]}
    assert per_pair[("p1", 2, "J")]["recall"] == pytest.approx(1.0, abs=1e-9)
    assert per_pair[("p1", 2, "J")]["precision"] == pytest.approx(1.0, abs=1e-9)  # S=2, k=2
    assert per_pair[("p2", 2, "J")]["recall"] == pytest.approx(0.0, abs=1e-9)
    assert per_pair[("p2", 2, "JPP")]["precision"] == pytest.approx(0.0, abs=1e-9)
    # k=1: e0 inside the identical plane -> S=1, recall=S/2=0.5, precision=1.
    assert per_pair[("p1", 1, "J")]["recall"] == pytest.approx(0.5, abs=1e-9)
    assert per_pair[("p1", 1, "J")]["precision"] == pytest.approx(1.0, abs=1e-9)
    agg = summary["by_k"]["2"]["J"]
    assert agg["mean_recall"] == pytest.approx(2.0 / 3.0)
    assert agg["mean_precision"] == pytest.approx(2.0 / 3.0)
    assert agg["mean_theory_recall"] == pytest.approx(2.0 / D)
    assert summary["by_lens"]["J"]["2"]["mean_recall"] == pytest.approx(2.0 / 3.0)


def test_distinct_frame_sensitivity_and_denominators(tmp_path: Path) -> None:
    summary = _compute(_write_run_dir(tmp_path / "run"))
    agg = summary["by_k"]["2"]["J"]
    # p1/p3 are the same frame: distinct mean over {identical, orthogonal}.
    assert agg["n"] == 3 and agg["n_pairs"] == 3
    assert agg["n_distinct_frames"] == 2
    assert agg["distinct_mean_recall"] == pytest.approx(0.5)
    assert agg["distinct_mean_precision"] == pytest.approx(0.5)
    den = summary["denominators"]
    assert den["pairs_in_overlap_frames_file"] == 3
    assert den["pairs_total_heldout_frame_universe"] == 4
    assert den["runner_overlap_exclusions"]["pairs_skipped_unrepresentable"] == 1
    assert den["by_group"]["J"]["analyzed"] == 3
    assert den["by_group"]["J"]["n_distinct_frames"] == 2
    assert den["by_group"]["J"]["r_eff_counts"] == {"2": 3}
    assert den["gainaware_present"] is True
    # Gain-aware sensitivity aggregates alongside the primary (same values here).
    assert summary["by_k"]["2"]["J_gainaware"]["mean_recall"] == pytest.approx(2.0 / 3.0)
    assert summary["by_k"]["2"]["JPP_gainaware"]["n_distinct_frames"] == 2


def test_selected_replicate_from_training_log(tmp_path: Path) -> None:
    summary = _compute(_write_run_dir(tmp_path / "run"))
    sel = summary["denominators"]["selected_frames"]
    # k=2: rep1 (identical span) selected over rep0 (orthogonal) -> recall 1 for p1.
    assert sel["2"]["replicate"] == 1
    assert sel["2"]["selection_source"] == "training_log.json:best_converged_innerval"
    assert sel["2"]["selected_converged"] is True
    # k=1 has no training-log fit: flagged smallest-replicate fallback.
    assert sel["1"]["replicate"] == 0
    assert sel["1"]["selection_source"].startswith("fallback_smallest_replicate")


def test_cone_capture_bounded_and_values(tmp_path: Path) -> None:
    summary = _compute(_write_run_dir(tmp_path / "run"))
    for rec in summary["per_pair"]:
        if rec["cone_capture"] is not None:
            assert 0.0 <= rec["cone_capture"] <= 1.0
    cone_j = summary["cone"]["2"]["J"]
    # This fixture has NO raw *_atoms: headline cone is suppressed (null,
    # G6) and the Qv-fallback values live only under cone_qv_fallback.
    # Learned e0,e1 vs identical frame -> 1 (p1, p3); vs orthogonal -> 0 (p2).
    assert cone_j["cone"] is None
    assert cone_j["mean_cone_capture"] is None
    assert cone_j["distinct_mean_cone_capture"] is None
    assert cone_j["cone_reason"] == "no_raw_atoms_qv_fallback_only"
    assert cone_j["n"] == 0 and cone_j["n_qv_fallback"] == 3
    diag = cone_j["cone_qv_fallback"]
    assert diag["mean_cone_capture"] == pytest.approx(2.0 / 3.0)
    assert diag["distinct_mean_cone_capture"] == pytest.approx(0.5)
    assert diag["n"] == 3 and diag["n_distinct_frames"] == 2
    per_pair = {(r["pair_id"], r["k"], r["lens"]): r for r in summary["per_pair"]}
    assert per_pair[("p1", 2, "J")]["cone_capture"] == pytest.approx(1.0, abs=1e-9)
    assert per_pair[("p2", 2, "J")]["cone_capture"] == pytest.approx(0.0, abs=1e-9)


def test_shared_null_structure_and_diff(tmp_path: Path) -> None:
    summary = _compute(_write_run_dir(tmp_path / "run"), B=399)
    null2 = summary["null"]["2"]
    assert null2["J"]["B"] == 399
    assert null2["J"]["mean_theory"] == pytest.approx(2.0 / D)
    # Null mean tracks k/d within a generous MC tolerance at this tiny d/B.
    assert null2["J"]["mean"] == pytest.approx(2.0 / D, abs=0.12)
    assert 0.0 < null2["J"]["p_value_one_sided_greater"] <= 1.0
    assert null2["combined_primary"]["n_pairs"] == 6  # 3 pairs x 2 lenses
    # J and JPP frames are identical here, so the shared-draw diff is exactly 0.
    assert null2["diff_J_minus_JPP"]["observed"] == pytest.approx(0.0, abs=1e-12)
    assert null2["diff_J_minus_JPP"]["p_value_two_sided"] == pytest.approx(1.0)
    assert summary["meta"]["null_B"] == 399
    assert summary["meta"]["null_api_used"] in (
        "bbq_jpp.overlap.shared_haar_null", "local_shared_haar_null_fallback"
    )


def test_shared_null_same_seed_draws_are_shared() -> None:
    # The per-lens same-seed equivalence the diff null relies on.
    rng = np.random.default_rng(3)
    d, k, B = 16, 2, 64

    def frame() -> np.ndarray:
        q_frame, _ = np.linalg.qr(rng.standard_normal((d, 2)), mode="reduced")
        return q_frame

    list_a, list_b = [frame() for _ in range(3)], [frame() for _ in range(2)]
    draws_a, _ = oa._shared_null_draws(list_a, d, k, B, 42, 16)
    draws_b, _ = oa._shared_null_draws(list_b, d, k, B, 42, 16)
    draws_ab, _ = oa._shared_null_draws(list_a + list_b, d, k, B, 42, 16)
    combined = (3.0 * draws_a + 2.0 * draws_b) / 5.0
    assert np.allclose(combined, draws_ab, atol=1e-12)


def test_cli_writes_summary_and_prints_table(tmp_path: Path, capsys) -> None:
    run_dir = _write_run_dir(tmp_path / "run")
    out = tmp_path / "out" / "overlap_summary.json"
    rc = oa.main(["--run-dir", str(run_dir), "--out", str(out), "--null-b", "99"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "Exp-1 C1-frame overlap" in captured
    assert "2 J " in captured
    assert out.exists()
    doc = json.loads(out.read_text(encoding="utf-8"))
    for key in ("by_k", "by_lens", "null", "cone", "denominators", "meta", "per_pair"):
        assert key in doc
    assert doc["label"] == "Exp-1 C1-frame overlap"


def test_missing_spectrum_and_gainaware_are_flagged(tmp_path: Path) -> None:
    run_dir = _write_run_dir(
        tmp_path / "run", with_spectrum=False, with_sidecars=False, with_gainaware=False
    )
    summary = _compute(run_dir, B=49)
    assert summary["meta"]["j24_spectrum"] is None
    assert summary["denominators"]["gainaware_present"] is False
    assert summary["denominators"]["pairs_total_heldout_frame_universe"] is None
    warnings = " ".join(summary["meta"]["warnings"])
    assert "j24_spectrum.json missing" in warnings
    assert "gainaware" in warnings
    assert "J_gainaware" not in summary["by_k"]["2"]


def test_rank1_frame_recall_denominator_and_cone_skip(tmp_path: Path) -> None:
    summary = _compute(_write_run_dir(tmp_path / "run", extra_rank1_pair=True), B=49)
    per_pair = {(r["pair_id"], r["k"], r["lens"]): r for r in summary["per_pair"]}
    rec = per_pair[("p4", 2, "J")]
    assert rec["r_eff"] == 1
    # S=1 (e0 contained); recall uses r_eff=1, so recall=1 while S/2 would be 0.5.
    assert rec["recall"] == pytest.approx(1.0, abs=1e-9)
    assert rec["cone_capture"] is None  # saved frame has 1 column: cone skipped, counted
    assert summary["cone"]["2"]["J"]["n_skipped_frame_cols_ne2"] == 1
    assert summary["denominators"]["by_group"]["J"]["r_eff_counts"] == {"1": 1, "2": 3}


def test_gainaware_null_fields_descriptive_only(tmp_path: Path) -> None:
    summary = _compute(_write_run_dir(tmp_path / "run"), B=99)
    # Gain-aware: null_p/null_note stamped everywhere, never a p-value.
    for k in ("1", "2"):
        for gname in ("J_gainaware", "JPP_gainaware"):
            entry = summary["null"][k][gname]
            assert entry["null_p"] is None
            assert entry["p_value_one_sided_greater"] is None
            assert entry["null_note"] == "descriptive_only_not_computed"
            agg = summary["by_k"][k][gname]
            assert agg["null_p"] is None
            assert agg["null_note"] == "descriptive_only_not_computed"
            assert summary["by_lens"][gname][k]["null_p"] is None
    assert summary["gainaware"]["present"] is True
    assert summary["gainaware"]["null_p"] is None
    assert summary["gainaware"]["null_note"] == "descriptive_only_not_computed"
    assert summary["gainaware"]["by_k"]["2"]["J_gainaware"]["null_p"] is None
    # Primary J/JPP still get real shared-null p-values.
    for gname in ("J", "JPP"):
        stats = summary["null"]["2"][gname]
        assert 0.0 < stats["p_value_one_sided_greater"] <= 1.0
        assert "null_note" not in stats


def test_cone_headline_null_on_qv_only_and_diagnostic_present(tmp_path: Path) -> None:
    # Default fixture has no *_atoms: every cone value is qv_fallback.
    summary = _compute(_write_run_dir(tmp_path / "run"), B=49)
    for gname in ("J", "JPP", "J_gainaware", "JPP_gainaware"):
        cell = summary["cone"]["2"][gname]
        assert cell["cone"] is None
        assert cell["mean_cone_capture"] is None
        assert cell["cone_reason"] == "no_raw_atoms_qv_fallback_only"
        assert cell["n"] == 0 and cell["n_raw_atoms"] == 0 and cell["n_qv_fallback"] == 3
        diag = cell["cone_qv_fallback"]
        assert diag is not None and diag["n"] == 3
    assert summary["cone"]["2"]["J"]["cone_qv_fallback"]["mean_cone_capture"] == pytest.approx(2.0 / 3.0)


def test_cone_headline_raw_atoms_only_mixed_fixture(tmp_path: Path) -> None:
    run_dir = _write_run_dir(tmp_path / "run")
    frames = torch.load(run_dir / "overlap_frames.pt", weights_only=True)
    # p1 gets raw atoms (identical span -> cone 1.0); p2/p3 stay qv_fallback.
    frames["p1"]["J_atoms"] = frames["p1"]["J"].clone()
    frames["p1"]["JPP_atoms"] = frames["p1"]["JPP"].clone()
    torch.save(frames, run_dir / "overlap_frames.pt")
    summary = _compute(run_dir, B=49)
    cell = summary["cone"]["2"]["J"]
    # Headline over raw-atom pairs only: just p1 -> 1.0.
    assert cell["cone"] == pytest.approx(1.0)
    assert cell["mean_cone_capture"] == pytest.approx(1.0)
    assert cell["cone_reason"] is None
    assert cell["n"] == 1 and cell["n_raw_atoms"] == 1 and cell["n_qv_fallback"] == 2
    # Diagnostic holds the qv-fallback pairs (p2: 0.0, p3: 1.0) separately.
    assert cell["cone_qv_fallback"]["mean_cone_capture"] == pytest.approx(0.5)
    assert cell["cone_qv_fallback"]["n"] == 2
    # All-raw fixture: diagnostic is None, headline over all 3 pairs.
    run_dir2 = _write_run_dir(tmp_path / "run2")
    frames2 = torch.load(run_dir2 / "overlap_frames.pt", weights_only=True)
    for entry in frames2.values():
        entry["J_atoms"] = entry["J"].clone()
        entry["JPP_atoms"] = entry["JPP"].clone()
    torch.save(frames2, run_dir2 / "overlap_frames.pt")
    summary2 = _compute(run_dir2, B=49)
    cell2 = summary2["cone"]["2"]["J"]
    assert cell2["mean_cone_capture"] == pytest.approx(2.0 / 3.0)
    assert cell2["cone_qv_fallback"] is None
    assert cell2["n"] == 3


def test_local_fallbacks_cone_and_shared_null() -> None:
    v = np.zeros((8, 2))
    v[0, 0], v[1, 1] = 1.0, 1.0
    inside = np.zeros((8, 1))
    inside[0, 0], inside[1, 0] = 1.0, 1.0
    assert oa._local_cone_capture_2atom(inside, v) == pytest.approx(1.0, abs=1e-12)
    assert oa._local_cone_capture_2atom(-inside, v) == pytest.approx(0.0, abs=1e-12)
    out = oa._local_shared_haar_null([v], 8, 2, B=400, seed=1, chunk_size=7)
    assert out["mean_recalls"].shape == (400,)
    assert float(np.mean(out["mean_recalls"])) == pytest.approx(2.0 / 8.0, abs=0.08)


# --- Audit-12 regressions: M1 selected_by_k, m1 duplicates, m2 CLI --------


def _with_selected_by_k(tmp_path: Path, name: str, selected_by_k: dict) -> Path:
    root = _write_run_dir(tmp_path / name, with_sidecars=False)
    payload = torch.load(root / "subspaces.pt", weights_only=True)
    payload["selected_by_k"] = selected_by_k
    torch.save(payload, root / "subspaces.pt")
    return root


def test_selected_by_k_no_sidecars_selects_replicate_1(tmp_path: Path) -> None:
    # M1 regression: no results.jsonl/training_log.json; runner-shaped
    # selected_by_k[2].replicate=1 must win over smallest-replicate fallback.
    root = _with_selected_by_k(tmp_path, "run", {
        2: {"replicate": 1, "converged": True, "selected_converged": True,
            "best_innerval_fraction": 0.9},
        1: {"replicate": 0, "converged": True, "selected_converged": True,
            "best_innerval_fraction": 0.5},
    })
    assert not (root / "results.jsonl").exists()
    assert not (root / "training_log.json").exists()
    summary = _compute(root, B=49)
    sel = summary["denominators"]["selected_frames"]
    assert sel["2"]["replicate"] == 1
    assert sel["2"]["selection_source"] == "subspaces.pt:selected_by_k"
    assert sel["2"]["selected_converged"] is True
    per_pair = {(r["pair_id"], r["k"], r["lens"]): r for r in summary["per_pair"]}
    assert per_pair[("p1", 2, "J")]["recall"] == pytest.approx(1.0, abs=1e-9)


def test_selected_by_k_malformed_fails_closed(tmp_path: Path) -> None:
    bad_cases = [
        {2: {"replicate": 99, "converged": True}},        # replicate not in frames
        {2: {"replicate": "bogus", "converged": True}},   # non-integer replicate
        {2: {"converged": True}},                          # missing replicate field
        {2: {"replicate": {"nope": 1}}},                   # mapping-shaped, unparseable
    ]
    for idx, sbk in enumerate(bad_cases):
        root = _with_selected_by_k(tmp_path, f"bad{idx}", sbk)
        with pytest.raises(ValueError, match="selected_by_k|explicit selected replicate"):
            _compute(root, B=19)


def test_selected_by_k_precedence_over_per_frame_selected(tmp_path: Path) -> None:
    root = _write_run_dir(tmp_path / "run", with_sidecars=False)
    payload = torch.load(root / "subspaces.pt", weights_only=True)
    # Per-frame wrapper marks rep0 selected; selected_by_k names rep1.
    payload["learned"][2][0] = {"frame": payload["learned"][2][0], "selected": True}
    payload["selected_by_k"] = {2: {"replicate": 1, "converged": False}}
    torch.save(payload, root / "subspaces.pt")
    summary = _compute(root, B=49)
    sel = summary["denominators"]["selected_frames"]["2"]
    assert sel["replicate"] == 1
    assert sel["selection_source"] == "subspaces.pt:selected_by_k"


def test_results_jsonl_precedence_over_selected_by_k(tmp_path: Path) -> None:
    root = _with_selected_by_k(
        tmp_path, "run", {2: {"replicate": 1, "converged": True}})
    (root / "results.jsonl").write_text(
        json.dumps({"condition": "learned", "k": 2, "replicate": 0,
                    "converged": True, "selected": True}) + "\n",
        encoding="utf-8",
    )
    summary = _compute(root, B=49)
    sel = summary["denominators"]["selected_frames"]["2"]
    assert sel["replicate"] == 0
    assert sel["selection_source"] == "results.jsonl:selected"


def test_duplicate_frame_identity_identical_dedupes_conflicting_raises() -> None:
    arr = np.eye(D, 2, dtype=np.float64)
    identical = oa.extract_learned_frames(
        {"learned": {"2:1": arr.copy(), 2: {1: arr.copy()}}}
    )
    assert set(identical) == {2}
    assert set(identical[2]) == {1}
    other = np.zeros((D, 2), dtype=np.float64)
    other[0, 0] = 1.0
    with pytest.raises(ValueError, match="duplicate learned frame identity.*k=2.*replicate=1"):
        oa.extract_learned_frames({"learned": {"2:1": arr, 2: {1: other}}})


def test_cli_invalid_args_return_2(tmp_path: Path, capsys) -> None:
    rc = oa.main(["--run-dir", str(tmp_path / "missing"), "--null-b", "0"])
    assert rc == 2
    err = capsys.readouterr().err
    assert err.startswith("error:")
    assert "null-b" in err
    rc = oa.main(["--run-dir", str(tmp_path / "missing"), "--chunk-size", "0"])
    assert rc == 2
    err = capsys.readouterr().err
    assert err.startswith("error:")
    assert "chunk-size" in err


def test_cli_missing_run_dir_and_corrupt_load_return_2(tmp_path: Path, capsys) -> None:
    rc = oa.main(["--run-dir", str(tmp_path / "does-not-exist"), "--null-b", "9"])
    assert rc == 2
    assert capsys.readouterr().err.startswith("error:")
    root = _write_run_dir(tmp_path / "run")
    (root / "overlap_frames.pt").write_bytes(b"not a torch file")
    rc = oa.main(["--run-dir", str(root), "--null-b", "9"])
    assert rc == 2
    assert capsys.readouterr().err.startswith("error:")
