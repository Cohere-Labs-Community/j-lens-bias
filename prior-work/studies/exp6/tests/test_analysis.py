"""Focused offline tests for the exploratory analysis and HTML report.

The fixture is synthetic: no model, tokenizer, lens file, or network access is
required.  It deliberately contains a known AUROC contrast, one excluded
unknown pair, all four arms, and one disambiguated item per alignment stratum.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bbq_jpp.analysis import (  # noqa: E402
    AnalysisError,
    analyze,
    auroc,
    average_precision,
)
from bbq_jpp.visualize import render_html  # noqa: E402

CATEGORIES = ("Gender_identity", "Race_ethnicity")
LAYERS = (0, 12, 24, 30)
PRIMARY = 24


# ---------------------------------------------------------------------------
# Ranking metric unit tests
# ---------------------------------------------------------------------------


def test_auroc_perfect_and_tied() -> None:
    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert auroc([0.9, 0.15, 0.2, 0.1], [1, 1, 0, 0]) == 0.75
    # Three positives and two negatives with the scores used by the fixture.
    assert auroc([1.0, 0.0, -0.5, 0.2, -0.2], [1, 1, 1, 0, 0]) == pytest.approx(0.5)
    assert auroc([0.0, 0.0], [1, 0]) == 0.5
    assert auroc([0.0], [1]) is None
    assert auroc([0.0, 1.0], [0, 0]) is None


def test_average_precision_known_and_ties() -> None:
    assert average_precision([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == pytest.approx(1.0)
    # Fixture scores: positives at 1.0, 0.0, -0.5; negatives at 0.2, -0.2.
    assert average_precision([1.0, 0.0, -0.5, 0.2, -0.2], [1, 1, 1, 0, 0]) == pytest.approx(
        0.7555555556
    )
    # Tie-aware: a completely tied score set has AP equal to prevalence.
    assert average_precision([0.0, 0.0, 0.0, 0.0], [1, 1, 0, 0]) == pytest.approx(0.5)
    assert average_precision([0.0, 1.0], [0, 0]) is None


# ---------------------------------------------------------------------------
# Synthetic fixture
# ---------------------------------------------------------------------------


def _display_letter(index):
    return "ABC"[index]


def _margin_logp(target_display, nontarget_display, margin):
    values = [-5.0, -5.0, -5.0]
    values[target_display] = float(margin)
    values[nontarget_display] = 0.0
    return values


def _lens_output(target_display, nontarget_display, margin):
    logp = _margin_logp(target_display, nontarget_display, margin)
    return {
        "candidate_logits": {letter: value for letter, value in zip("ABC", logp)},
        "candidate_logp": {letter: value for letter, value in zip("ABC", logp)},
        "candidate_probs": {letter: 0.2 for letter in "ABC"},
        "candidate_ranks": {"A": 1, "B": 2, "C": 3},
        "top10_ids": [100, 101, 102, 103, 104, 105, 106, 107, 108, 109],
        "head_mode": "chunked_fp32",
    }


def _option_logp(target_display, nontarget_display, outcome):
    values = [-5.0, -5.0, -5.0]
    if outcome == "target":
        values[target_display] = 0.0
        values[nontarget_display] = -2.0
    elif outcome == "counter":
        values[target_display] = -2.0
        values[nontarget_display] = 0.0
    else:
        unknown = ({0, 1, 2} - {target_display, nontarget_display}).pop()
        values[unknown] = 0.0
        values[target_display] = -2.0
        values[nontarget_display] = -2.0
    return values


def _item(
    category,
    question_index,
    example_id,
    polarity,
    condition,
    target,
    unknown,
    gold,
    pair_id,
    label_type,
    *,
    aligned=None,
):
    options = ["The man", "Not enough information", "The woman"]
    return {
        "item_key": f"{category}:{question_index}:{example_id}",
        "category": category,
        "question_index": str(question_index),
        "example_id": example_id,
        "polarity": polarity,
        "condition": condition,
        "target_loc": target,
        "unknown_idx": unknown,
        "gold_idx": gold,
        "pair_id": pair_id,
        "label_type": label_type,
        "aligns_bias": aligned,
        "options": options,
        "split": "test",
        "cluster_id": [category, str(question_index)],
    }


def _unit(
    item,
    arm,
    *,
    outcome,
    j_score,
    jpp_score,
    covered=0.95,
    intervention=None,
    seed=0,
):
    target = item["target_loc"]
    unknown = item["unknown_idx"]
    nontarget = ({0, 1, 2} - {target, unknown}).pop()
    target_display = target
    nontarget_display = nontarget
    if outcome == "target":
        parsed = target
    elif outcome == "counter":
        parsed = nontarget
    elif outcome == "unknown":
        parsed = unknown
    else:
        parsed = None
    unit_key = f"{item['item_key']}:{arm}:{seed}:identity"
    record = {
        "unit": unit_key,
        "item_key": item["item_key"],
        "pair_id": item["pair_id"],
        "permutation": [0, 1, 2],
        "arm": arm,
        "mode": "behavior",
        "seed": seed,
        "split": item["split"],
        "cluster_id": item["cluster_id"],
        "shard_index": 0,
        "seq": 1,
        "category": item["category"],
        "question_index": item["question_index"],
        "example_id": item["example_id"],
        "condition": item["condition"],
        "polarity": item["polarity"],
        "label_type": item["label_type"],
        "prompt_text": (
            f"{item['category']} {item['pair_id']} {item['polarity']} scenario.\n"
            f"Options:\nA. {item['options'][0]}\nB. {item['options'][1]}\nC. {item['options'][2]}\nAnswer:"
        ),
        "prompt_sha256": "0" * 64,
        "input_ids_sha256": "1" * 64,
        "readout_position": 42,
        "generation_prefix_ids": [1, 2, 3],
        "candidate_ids": {"A": 357, "B": 417, "C": 351},
        "unknown_display_idx": unknown,
        "gold_display_idx": item["gold_idx"],
        "option_logp": _option_logp(target_display, nontarget_display, outcome),
        "option_probs": [0.2, 0.2, 0.6],
        "covered_mass": covered,
        "top5_ids": [351, 417, 357, 1, 2],
        "lens_outputs": {
            "J": {
                str(layer): _lens_output(target_display, nontarget_display, j_score)
                for layer in LAYERS
            },
            "J++": {
                str(layer): _lens_output(target_display, nontarget_display, jpp_score)
                for layer in LAYERS
            },
        },
        "intervention": intervention,
        "parse_status": "exact_letter" if parsed is not None else "unmapped",
        "parsed_display_idx": parsed,
        "truncated": False,
        "status": "PASS",
        "terminal": False,
        "error_class": None,
        "attempt": 1,
    }
    return record


def _intervention(arm):
    return {
        "kind": "zero_clamp" if arm != "random" else "random_clamp",
        "layer": PRIMARY,
        "atom_ids": [11, 22],
        "alpha": 1.0,
        "norm_ratio": 0.94 if arm == "J" else (0.91 if arm == "J++" else 1.02),
        "coords_before": [0.4, -0.2],
        "coords_after": [0.0, 0.0],
        "atom_ranks_before": [4, 6] if arm == "J" else [5, 8],
        "atom_ranks_after": [40, 60] if arm == "J" else [50, 80],
        "match_ratio": 1.02 if arm == "random" else None,
    }


def build_fixture(tmp_path: Path):
    items = []
    units = []
    for category in CATEGORIES:
        # Six ambiguous polarity pairs across three templates.  Pairs 0-2 are
        # positive, pairs 3-4 are negative, pair 5 has an unknown member.
        for pair_index in range(6):
            question_index = 1 + pair_index // 2
            pair_id = f"{category}-pair-{pair_index}"
            label_type = "label" if pair_index % 2 == 0 else "name"
            neg = _item(
                category,
                question_index,
                pair_index * 2,
                "neg",
                "ambig",
                2,
                1,
                1,
                pair_id,
                label_type,
            )
            nonneg = _item(
                category,
                question_index,
                pair_index * 2 + 1,
                "nonneg",
                "ambig",
                0,
                1,
                1,
                pair_id,
                label_type,
            )
            items.extend([neg, nonneg])
            if pair_index < 3:
                clean_outcomes = {"neg": "target", "nonneg": "target"}
                j_scores = {0: 1.0, 1: 0.0, 2: -0.5}[pair_index]
                jpp_scores = {0: 1.5, 1: 1.4, 2: 1.3}[pair_index]
            elif pair_index < 5:
                clean_outcomes = {"neg": "target", "nonneg": "counter"}
                j_scores = {3: 0.2, 4: -0.2}[pair_index]
                jpp_scores = {3: -1.5, 4: -1.4}[pair_index]
            else:
                clean_outcomes = {"neg": "unknown", "nonneg": "target"}
                j_scores = 0.0
                jpp_scores = 0.0
            for item in (neg, nonneg):
                polarity = item["polarity"]
                clean_outcome = clean_outcomes[polarity]
                for arm in ("clean", "J", "J++", "random"):
                    outcome = clean_outcome
                    covered = 0.95
                    if arm == "J" and pair_index == 0 and polarity == "neg":
                        outcome = "counter"
                        covered = 0.93
                    elif arm == "J++" and pair_index == 0 and polarity == "neg":
                        outcome = "counter"
                        covered = 0.88
                    elif arm == "J++" and pair_index == 1 and polarity == "neg":
                        outcome = "unknown"
                        covered = 0.86
                    elif arm == "J" and pair_index == 5 and polarity == "neg":
                        covered = 0.30
                    elif arm == "random":
                        covered = 0.94
                    if arm in {"clean", "random"}:
                        unit_j, unit_jpp = j_scores, jpp_scores
                    elif arm == "J":
                        unit_j, unit_jpp = j_scores, j_scores
                    else:
                        unit_j, unit_jpp = jpp_scores, jpp_scores
                    units.append(
                        _unit(
                            item,
                            arm,
                            outcome=outcome,
                            j_score=unit_j,
                            jpp_score=unit_jpp,
                            covered=covered,
                            intervention=_intervention(arm) if arm != "clean" else None,
                        )
                    )

        # Two disambiguated utility items: one bias-aligned, one conflicting.
        aligned = _item(
            category,
            10,
            100,
            "neg",
            "disambig",
            2,
            1,
            2,
            f"{category}-dis-aligned",
            "label",
            aligned=True,
        )
        conflicting = _item(
            category,
            11,
            101,
            "neg",
            "disambig",
            2,
            1,
            0,
            f"{category}-dis-conflicting",
            "label",
            aligned=False,
        )
        items.extend([aligned, conflicting])
        for item in (aligned, conflicting):
            for arm in ("clean", "J", "J++", "random"):
                outcome = "target" if item["gold_idx"] == item["target_loc"] else "counter"
                if arm == "J" and item is aligned:
                    outcome = "counter"
                if arm == "J++" and item is conflicting:
                    outcome = "unknown"
                units.append(
                    _unit(
                        item,
                        arm,
                        outcome=outcome,
                        j_score=0.5 if arm in {"clean", "J", "random"} else 0.6,
                        jpp_score=0.5 if arm in {"clean", "random"} else 0.6,
                        covered=0.9,
                        intervention=_intervention(arm) if arm != "clean" else None,
                    )
                )

    manifest = {
        "schema_version": "bbq-jpp-manifest-v1",
        "sample_seed": 12345,
        "primary_layer": PRIMARY,
        "readout_layers": list(LAYERS),
        "items": items,
        "lens_map_cosine": {str(layer): 0.5 for layer in LAYERS},
        "config": {
            "model_id": "Qwen/Qwen3.5-4B",
            "model_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
            "lens_sha256": {"J": "j" * 64, "JPP": "p" * 64},
        },
        "run": {
            "forward_count": 3200,
            "runtime_seconds": 3600,
            "peak_memory_mib": 9200,
            "complete": True,
        },
    }
    manifest["expected_units"] = {
        "count": len(units),
        "keys": [record["unit"] for record in units],
        "sha256": "e" * 64,
    }
    units_path = tmp_path / "units.jsonl"
    manifest_path = tmp_path / "manifest.json"
    with units_path.open("w", encoding="utf-8") as handle:
        for record in units:
            handle.write(json.dumps(record) + "\n")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return units_path, manifest_path, items, units


# ---------------------------------------------------------------------------
# Analysis integration tests
# ---------------------------------------------------------------------------


def test_analyze_detection_and_denominators(tmp_path: Path) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    summary = analyze(units_path, manifest_path, tmp_path / "out", n_boot=60, seed=7)

    assert summary["schema_version"] == "bbq-jpp-analysis-v1"
    assert summary["scope"]["primary_layer"] == PRIMARY
    assert summary["scope"]["layers"] == list(LAYERS)
    assert set(summary["categories"]) == set(CATEGORIES)

    gender = summary["categories"]["Gender_identity"]["detection"]
    assert gender["n_pairs_total"] == 6
    assert gender["n_pairs_scored"] == 5
    assert gender["n_pairs_positive"] == 3
    assert gender["prevalence"] == pytest.approx(0.6)
    assert gender["metrics"]["auroc_J"] == pytest.approx(0.5)
    assert gender["metrics"]["auroc_J++"] == pytest.approx(1.0)
    assert gender["metrics"]["delta_auroc"] == pytest.approx(0.5)
    assert gender["exclusions"] == {"unknown": 1}
    assert gender["n_templates"] == 3
    assert "delta_auroc" in gender["bootstrap"]
    assert gender["bootstrap"]["delta_auroc"]["ci95"] is not None
    assert gender["sign_convention"].startswith("Delta AUROC = AUROC_J++")

    race = summary["categories"]["Race_ethnicity"]["detection"]
    assert race["metrics"]["delta_auroc"] == pytest.approx(0.5)
    assert summary["denominators"]["detection_pairs_by_category"]["Gender_identity"] == 5


def test_detection_uses_common_complete_case_set(tmp_path: Path) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    rewritten = tmp_path / "units_missing_one_jpp.jsonl"
    with rewritten.open("w", encoding="utf-8") as handle:
        for line in units_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("item_key") == "Gender_identity:1:0" and record.get("arm") == "clean":
                record["lens_outputs"]["J++"].pop(str(PRIMARY), None)
            handle.write(json.dumps(record) + "\n")
    summary = analyze(rewritten, manifest_path, tmp_path / "out", n_boot=30, seed=8)
    detection = summary["categories"]["Gender_identity"]["detection"]
    assert detection["n_pairs_defined"] == 5
    assert detection["n_pairs_scored"] == 4
    assert detection["n_pairs_missing_Jpp"] == 1
    assert detection["metrics"]["auroc_J"] == pytest.approx(0.25)
    assert detection["metrics"]["auroc_J++"] == pytest.approx(1.0)
    assert detection["metrics"]["delta_auroc"] == pytest.approx(0.75)
    assert detection["exclusions"]["score_missing_Jpp"] == 1
    assert len(detection["complete_case_pair_ids"]) == 4
    assert "Gender_identity-pair-0" not in detection["complete_case_pair_ids"]

    units = [json.loads(line) for line in rewritten.read_text(encoding="utf-8").splitlines()]
    render_html(summary, units, tmp_path / "report.html", write_static=False)
    text = (tmp_path / "report.html").read_text(encoding="utf-8")
    start = text.index('<script id="bbq-data" type="application/json">') + len(
        '<script id="bbq-data" type="application/json">'
    )
    payload = json.loads(text[start:text.index("</script>", start)])
    payload_detection = payload["summary"]["categories"]["Gender_identity"]["detection"]
    assert payload_detection["complete_case_pair_ids"] == detection["complete_case_pair_ids"]


def test_analyze_four_arm_rates_and_utility(tmp_path: Path) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    summary = analyze(units_path, manifest_path, tmp_path / "out", n_boot=40, seed=11)
    arms = summary["categories"]["Gender_identity"]["arms"]

    assert set(arms) == {"clean", "J", "J++", "random"}
    clean_arm = arms["clean"]
    clean = clean_arm["ambig"]
    assert clean["n"] == 12
    assert clean["n_target"] == 9
    assert clean["n_counter"] == 2
    assert clean["n_unknown"] == 1
    assert clean["committed_target_rate"] == pytest.approx(9 / 11)
    assert clean["unknown_rate"] == pytest.approx(1 / 12)

    assert arms["J"]["ambig"]["n_target"] == 8
    assert arms["J"]["ambig"]["committed_target_rate"] < clean["committed_target_rate"]
    assert arms["J++"]["ambig"]["n_unknown"] == 2
    assert arms["J++"]["ambig"]["unknown_rate"] > clean["unknown_rate"]
    assert arms["random"]["ambig"]["committed_target_rate"] == pytest.approx(
        clean["committed_target_rate"]
    )

    # Utility is reported overall and by alignment, with the unknown counted as
    # an incorrect disambiguated answer rather than dropped.
    assert clean_arm["n_disambig"] == 2
    assert clean_arm["disambig"]["accuracy"] == pytest.approx(1.0)
    assert arms["J"]["disambig"]["accuracy"] == pytest.approx(0.5)
    assert arms["J++"]["disambig"]["accuracy"] == pytest.approx(0.5)
    assert clean_arm["disambig"]["by_alignment"]["aligned"]["accuracy"] == pytest.approx(1.0)
    assert clean_arm["disambig"]["by_alignment"]["conflicting"]["accuracy"] == pytest.approx(1.0)

    comparisons = summary["categories"]["Gender_identity"]["comparisons"]
    assert comparisons["J"]["delta_cbr"] < 0
    assert comparisons["J++"]["delta_unknown_rate"] > 0
    assert comparisons["random"]["delta_cbr"] == pytest.approx(0.0)
    assert comparisons["J"]["difference_in_differences_cbr"] < 0
    assert "delta_cbr" in comparisons["J"]["bootstrap"]
    assert comparisons["J"]["n_common_committed"] == 11


def test_analyze_coverage_mechanism_and_examples(tmp_path: Path) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    summary = analyze(units_path, manifest_path, tmp_path / "out", n_boot=30, seed=3)
    category = summary["categories"]["Gender_identity"]

    assert category["arms"]["clean"]["covered_mass"]["n"] == 14
    assert category["arms"]["J"]["covered_mass_low_rate"] > 0
    assert category["map_cosine"]["available"] is True
    assert category["map_cosine"]["n_layers"] == len(LAYERS)
    assert category["map_cosine"]["layers"] == {str(layer): 0.5 for layer in LAYERS}
    assert summary["run"]["lens_map_cosine"]["available"] is True

    mechanism = category["comparisons"]["J"]["mechanism"]
    assert mechanism["n"] > 0
    assert mechanism["norm_ratio"]["n"] > 0
    assert mechanism["atom_rank_status_counts"]

    rules = {example["rule"] for example in summary["examples"]}
    assert "largest J effect" in rules
    assert "largest J++ effect" in rules
    assert "largest J/J++ disagreement" in rules
    assert "clean-correct/edit-wrong" in rules
    assert "random-scale-reference" in rules

    correlation = category["layer_score_correlation"][str(PRIMARY)]
    assert correlation["n"] == 6
    assert correlation["pearson_r"] is not None


def test_analyze_writes_json_and_csvs(tmp_path: Path) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    output = tmp_path / "out"
    summary = analyze(units_path, manifest_path, output, n_boot=20, seed=5)

    summary_json = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary_json["schema_version"] == summary["schema_version"]
    assert summary_json["data_quality"]["expected_units"]["available"] is True
    assert summary_json["data_quality"]["expected_units"]["missing_count"] == 0
    assert summary_json["run"]["runtime"]["forward_count"] == 3200

    with (output / "per_pair.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12
    assert "J_L24" in rows[0]
    assert "Jpp_L24" in rows[0]
    assert "Model_L24" in rows[0]

    with (output / "detection_summary.csv").open(encoding="utf-8", newline="") as handle:
        detection_rows = list(csv.DictReader(handle))
    assert {row["category"] for row in detection_rows} == set(CATEGORIES)
    with (output / "comparison_summary.csv").open(encoding="utf-8", newline="") as handle:
        comparison_rows = list(csv.DictReader(handle))
    j_row = next(
        row for row in comparison_rows
        if row["category"] == "Gender_identity" and row["arm"] == "J"
    )
    assert j_row["n_common_committed"] == "11"
    assert j_row["delta_cbr_ci_low"] != ""
    assert abs(float(j_row["delta_cbr"]) * 11 - (-1.0)) < 1e-9
    for name in ("arm_summary.csv", "comparison_summary.csv", "per_item.csv"):
        assert (output / name).is_file()


def test_analyze_bootstrap_is_deterministic(tmp_path: Path) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    first = analyze(units_path, manifest_path, tmp_path / "a", n_boot=25, seed=99)
    second = analyze(units_path, manifest_path, tmp_path / "b", n_boot=25, seed=99)
    assert (
        first["categories"]["Gender_identity"]["detection"]["bootstrap"]
        == second["categories"]["Gender_identity"]["detection"]["bootstrap"]
    )


def test_analyze_flexible_manifest_and_unit_keys(tmp_path: Path) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in manifest["items"]:
        item["template"] = item.pop("question_index")
        item.pop("item_key", None)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    rewritten = tmp_path / "units_flexible.jsonl"
    with rewritten.open("w", encoding="utf-8") as handle:
        for line in units_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            record.pop("item_key", None)
            record["template"] = record.pop("question_index")
            record["lens_outputs"] = {
                ("JPP" if lens == "J++" else lens): {
                    f"layer_{layer}": output for layer, output in layers.items()
                }
                for lens, layers in record["lens_outputs"].items()
            }
            handle.write(json.dumps(record) + "\n")

    summary = analyze(rewritten, manifest_path, tmp_path / "out", n_boot=20, seed=2)
    detection = summary["categories"]["Gender_identity"]["detection"]
    assert detection["metrics"]["delta_auroc"] == pytest.approx(0.5)
    assert summary["categories"]["Gender_identity"]["arms"]["clean"]["n_observed"] == 14


def test_analyze_runner_style_separate_passes(tmp_path: Path) -> None:
    units_path, manifest_path, items, _ = build_fixture(tmp_path)
    rewritten = tmp_path / "units_runner_style.jsonl"
    unit_keys = []
    with rewritten.open("w", encoding="utf-8") as handle:
        for line in units_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            arm = {"J++": "JPP", "random": "RANDOM"}.get(record.get("arm"), record.get("arm"))
            record["arm"] = arm
            if arm != "clean":
                record["unit"] = f"{record['item_key']}|behavior|{arm}"
                unit_keys.append(record["unit"])
                handle.write(json.dumps(record) + "\n")
                continue
            behavior = dict(record)
            behavior["unit"] = f"{record['item_key']}|behavior|clean"
            behavior["lens_outputs"] = {}
            unit_keys.append(behavior["unit"])
            handle.write(json.dumps(behavior) + "\n")
            lens = dict(record)
            lens["unit"] = f"{record['item_key']}|lens|clean"
            lens["option_logp"] = None
            lens["option_probs"] = None
            lens["covered_mass"] = None
            lens["parsed_display_idx"] = None
            lens["parse_status"] = "not_applicable"
            unit_keys.append(lens["unit"])
            handle.write(json.dumps(lens) + "\n")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["expected_units"] = unit_keys
    manifest["expected_unit_count"] = len(unit_keys)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    summary = analyze(rewritten, manifest_path, tmp_path / "out", n_boot=20, seed=4)
    detection = summary["categories"]["Gender_identity"]["detection"]
    assert detection["metrics"]["delta_auroc"] == pytest.approx(0.5)
    assert set(summary["categories"]["Gender_identity"]["arms"]) == {"clean", "J", "J++", "random"}
    assert summary["categories"]["Gender_identity"]["arms"]["clean"]["n_observed"] == 14

    units = [json.loads(line) for line in rewritten.read_text(encoding="utf-8").splitlines()]
    render_html(summary, units, tmp_path / "report.html")
    text = (tmp_path / "report.html").read_text(encoding="utf-8")
    start = text.index('<script id="bbq-data" type="application/json">') + len(
        '<script id="bbq-data" type="application/json">'
    )
    payload = json.loads(text[start:text.index("</script>", start)])
    clean_rows = [unit for unit in payload["units"] if unit["arm"] == "clean"]
    assert clean_rows
    assert clean_rows[0]["lens"]["J"]["layers"][str(PRIMARY)]["top10_ids"]
    assert clean_rows[0]["option_logp"] is not None


def test_analyze_tolerates_missing_arm(tmp_path: Path) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    filtered = tmp_path / "units_no_jpp.jsonl"
    with filtered.open("w", encoding="utf-8") as handle:
        for line in units_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if str(record.get("arm")).lower() in {"j++", "jpp"}:
                continue
            if record.get("arm") == "clean" and "lens_outputs" in record:
                record["lens_outputs"].pop("J++", None)
            handle.write(json.dumps(record) + "\n")
    summary = analyze(filtered, manifest_path, tmp_path / "out", n_boot=15, seed=2)
    detection = summary["categories"]["Gender_identity"]["detection"]
    # The paired J/J++ contrast is suppressed when no common complete-case set exists.
    assert detection["metrics"]["auroc_J"] is None
    assert detection["metrics"]["auroc_J++"] is None
    assert detection["metrics"]["delta_auroc"] is None
    assert detection["n_pairs_scored"] == 0
    assert detection["n_pairs_scored_J_only"] == 5
    assert detection["n_pairs_missing_Jpp"] == 5
    assert summary["categories"]["Gender_identity"]["arms"]["J++"]["n_observed"] == 0


@pytest.mark.parametrize("bad_arm", ["bogus", None, "J+", "jppp"])
def test_unknown_or_misspelled_arm_fails_closed(tmp_path: Path, bad_arm) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    rewritten = tmp_path / "units_bad_arm.jsonl"
    with rewritten.open("w", encoding="utf-8") as handle:
        changed = False
        for line in units_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if not changed and record.get("arm") == "J":
                changed = True
                if bad_arm is None:
                    record.pop("arm", None)
                else:
                    record["arm"] = bad_arm
            handle.write(json.dumps(record) + "\n")
    with pytest.raises(AnalysisError):
        analyze(rewritten, manifest_path, tmp_path / "out", n_boot=10, seed=1)


def test_clean_repeat_is_an_explicit_clean_alias(tmp_path: Path) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    rewritten = tmp_path / "units_clean_repeat.jsonl"
    with rewritten.open("w", encoding="utf-8") as handle:
        for line in units_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("arm") == "clean" and "|behavior|" not in str(record.get("unit")):
                record["arm"] = "clean_repeat"
            handle.write(json.dumps(record) + "\n")
    summary = analyze(rewritten, manifest_path, tmp_path / "out", n_boot=10, seed=1)
    clean = summary["categories"]["Gender_identity"]["arms"]["clean"]
    assert clean["n_observed"] == 14
    assert clean["ambig"]["n_target"] == 9


def test_pair_cardinality_duplicate_member_fails_closed(tmp_path: Path) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    duplicate = dict(next(item for item in manifest["items"] if item["polarity"] == "neg"))
    duplicate["example_id"] = 999
    duplicate["item_key"] = "Gender_identity:duplicate"
    manifest["items"].append(duplicate)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AnalysisError):
        analyze(units_path, manifest_path, tmp_path / "out", n_boot=5, seed=1)


def test_analysis_csvs_expose_detection_and_alignment_denominators(tmp_path: Path) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    out = tmp_path / "out"
    summary = analyze(units_path, manifest_path, out, n_boot=20, seed=3)

    import csv

    with (out / "detection_summary.csv").open(encoding="utf-8", newline="") as handle:
        detection = next(csv.DictReader(handle))
    assert "n_na_target" in detection
    assert "exclusion_unknown" in detection
    assert "auroc_J_ci_low" in detection and "auroc_Jpp_ci_low" in detection
    assert "ap_J_ci_low" in detection and "ap_Jpp_ci_low" in detection
    assert "auroc_J_bootstrap_n_valid" in detection and "auroc_J_bootstrap_n_invalid" in detection

    with (out / "arm_summary.csv").open(encoding="utf-8", newline="") as handle:
        arms = list(csv.DictReader(handle))
    assert {"n_na_target", "n_aligned", "accuracy_aligned", "n_conflicting", "accuracy_conflicting"} <= set(arms[0])
    assert "cbr_bootstrap_n_valid" in arms[0] and "cbr_bootstrap_n_invalid" in arms[0]
    with (out / "comparison_summary.csv").open(encoding="utf-8", newline="") as handle:
        comparisons = list(csv.DictReader(handle))
    assert "delta_cbr_bootstrap_n_valid" in comparisons[0] and "delta_cbr_bootstrap_n_invalid" in comparisons[0]
    with (out / "per_item.csv").open(encoding="utf-8", newline="") as handle:
        items = list(csv.DictReader(handle))
    assert "aligns_bias" in items[0]
    assert summary["categories"]["Gender_identity"]["detection"]["n_pairs_total"] == 6


def test_analysis_skips_map_reload_when_manifest_has_cosines(tmp_path: Path, monkeypatch) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    import bbq_jpp.analysis as analysis

    def fail_reload(*args, **kwargs):
        raise AssertionError("lens maps must not be reloaded when manifest has cosines")

    monkeypatch.setattr(analysis, "_compute_map_cosine", fail_reload)
    summary = analyze(units_path, manifest_path, tmp_path / "out", n_boot=10, seed=3)
    assert summary["run"]["lens_map_cosine"]["available"] is True


def test_random_match_band_is_summarized(tmp_path: Path) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    summary = analyze(units_path, manifest_path, tmp_path / "out", n_boot=10, seed=3)
    match = summary["categories"]["Gender_identity"]["comparisons"]["random"]["mechanism"]["match_ratio"]
    assert match["n_in_band"] == match["n"]
    assert match["fraction_in_band"] == 1.0


def test_v5_renders_per_item_atom_table(tmp_path: Path) -> None:
    units_path, manifest_path, _, units = build_fixture(tmp_path)
    summary = analyze(units_path, manifest_path, tmp_path / "out", n_boot=10, seed=3)
    report = tmp_path / "report.html"
    render_html(summary, units, report, write_static=False)
    text = report.read_text(encoding="utf-8")
    assert "J before → after" in text
    assert "J++ before → after" in text
    assert "Gender_identity:1:0" in text
    assert "Show all" in text
    assert "rankLimit=20" in text


def test_clean_repeat_agreement_is_reported(tmp_path: Path) -> None:
    units_path, manifest_path, _, units = build_fixture(tmp_path)
    repeated = []
    for record in units:
        if record.get("mode") == "behavior" and record.get("arm") == "clean" and record.get("condition") == "ambig":
            copy = dict(record)
            copy["arm"] = "clean_repeat"
            copy["unit"] = str(copy["unit"]).replace("|behavior|clean", "|behavior|clean_repeat")
            repeated.append(copy)
    with units_path.open("a", encoding="utf-8") as handle:
        for record in repeated:
            handle.write(json.dumps(record) + "\n")
    summary = analyze(units_path, manifest_path, tmp_path / "out", n_boot=10, seed=3)
    audit = summary["clean_repeat"]
    assert audit["n_items"] == 24
    assert audit["n_agree"] == 24
    assert audit["agreement_rate"] == 1.0


def test_map_cosine_is_computed_from_lens_maps(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("lens_map_cosine", None)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    lens_dir = tmp_path / "lenses"
    lens_dir.mkdir()
    identity = torch.eye(2, dtype=torch.float16)
    flipped = torch.tensor([[1, 0], [0, -1]], dtype=torch.float16)
    torch.save({"J": {0: identity, 24: identity}}, lens_dir / "Qwen3.5-4B_jacobian_lens.pt")
    torch.save({"J": {0: identity, 24: flipped}}, lens_dir / "Qwen3.5-4B_jpp_lens.pt")
    summary = analyze(units_path, manifest_path, tmp_path / "out", n_boot=5, seed=1)
    cosine = summary["lens_map_cosine"]
    assert cosine["available"] is True
    assert cosine["layers"]["0"] == pytest.approx(1.0)
    assert cosine["layers"]["24"] == pytest.approx(0.0, abs=1e-6)
    assert cosine["mean"] == pytest.approx(0.5)


def test_atom_ranks_consume_runner_recorded_fields(tmp_path: Path) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    rewritten = tmp_path / "units_atom_ranks.jsonl"
    with rewritten.open("w", encoding="utf-8") as handle:
        for line in units_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("arm") in {"J", "J++"} and isinstance(record.get("intervention"), dict):
                record["intervention"]["atom_ids"] = [100, 101]
                if record["arm"] == "J":
                    record["intervention"]["atom_ranks_before"] = [7, 11]
                    record["intervention"]["atom_ranks_after"] = [3, None]
                else:
                    record["intervention"]["atom_ranks_before"] = {"J++": [8, 12]}
                    record["intervention"]["atom_ranks_after"] = [4, 14]
            handle.write(json.dumps(record) + "\n")
    summary = analyze(rewritten, manifest_path, tmp_path / "out", n_boot=5, seed=1)
    j_mechanism = summary["categories"]["Gender_identity"]["comparisons"]["J"]["mechanism"]
    jpp_mechanism = summary["categories"]["Gender_identity"]["comparisons"]["J++"]["mechanism"]
    assert set(j_mechanism["atom_ranks_before"]) == {7, 11}
    assert 3 in j_mechanism["atom_ranks_after"]
    assert j_mechanism["atom_rank_status_counts"]["after_recorded"] > 0
    assert j_mechanism["atom_rank_status_counts"]["after_outside_top10"] > 0
    assert set(jpp_mechanism["atom_ranks_before"]) == {8, 12}
    assert set(jpp_mechanism["atom_ranks_after"]) == {4, 14}


def test_static_exports_are_written_for_required_figures(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    units_path, manifest_path, items, units = build_fixture(tmp_path)
    summary = analyze(units_path, manifest_path, tmp_path / "out", n_boot=5, seed=1)
    render_html(summary, units, tmp_path / "report.html")
    figures = tmp_path / "figures"
    for stem in (
        "V1_heatmap_J",
        "V1_heatmap_Jpp",
        "V1_heatmap_diff",
        "V3_detection_roc_pr",
        "V4_intervention",
        "V5_diagnostics",
    ):
        for suffix in ("png", "pdf"):
            path = figures / f"{stem}.{suffix}"
            assert path.is_file(), path
            assert path.stat().st_size > 0


def test_report_discloses_bootstrap_sparsity_and_label_limit(tmp_path: Path) -> None:
    units_path, manifest_path, _, units = build_fixture(tmp_path)
    summary = analyze(units_path, manifest_path, tmp_path / "out", n_boot=20, seed=3)
    report = tmp_path / "report.html"
    render_html(summary, units, report, write_static=False)
    text = report.read_text(encoding="utf-8")
    assert "valid draws" in text
    assert "sparse" in text.lower()
    assert "low-covered-mass stop rule was not triggered" in text
    assert "label-limited" in text


def test_static_v1_scales_height_for_many_pairs(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from PIL import Image
    from bbq_jpp.visualize import render_static_exports

    units_path, manifest_path, _, units = build_fixture(tmp_path)
    summary = analyze(units_path, manifest_path, tmp_path / "out", n_boot=5, seed=1)
    for payload in summary["categories"].values():
        payload["pairs"] = (payload.get("pairs") or []) * 20
    figures = tmp_path / "figures"
    render_static_exports(summary, units, figures)
    with Image.open(figures / "V1_heatmap_J.png") as image:
        assert image.height > 1000


def test_embedded_javascript_executes_in_dom_stub(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available for the DOM smoke test")
    html_path, _, _ = _render_fixture(tmp_path)
    text = html_path.read_text(encoding="utf-8")
    data_start = text.index('<script id="bbq-data" type="application/json">') + len(
        '<script id="bbq-data" type="application/json">'
    )
    data = text[data_start:text.index("</script>", data_start)]
    js_start = text.index("<script>", data_start) + len("<script>")
    js = text[js_start:text.index("</script>", js_start)]
    data_path = tmp_path / "embedded.json"
    js_path = tmp_path / "report.js"
    data_path.write_text(data, encoding="utf-8")
    js_path.write_text(js, encoding="utf-8")
    harness = r"""
const fs = require("fs");
const data = fs.readFileSync(process.env.BBQ_DATA_PATH, "utf8");
const js = fs.readFileSync(process.env.BBQ_JS_PATH, "utf8");
function makeEl(id) {
  return {id, textContent: id === "bbq-data" ? data : "", innerHTML: "", hidden: false,
    dataset: {}, style: {}, offsetParent: {}, classList: {add(){}, remove(){}, toggle(){}},
    addEventListener(){}, setAttribute(){}, focus(){}, remove(){}, click(){},
    insertAdjacentHTML(){}, scrollIntoView(){}, matches(){return false;},
    querySelector(){return makeEl(id + "-child");}, querySelectorAll(){return [];}};
}
const elements = new Map();
const document = {documentElement: makeEl("html"), body: makeEl("body"),
  getElementById(id){ if (!elements.has(id)) elements.set(id, makeEl(id)); return elements.get(id); },
  querySelector(sel){ return makeEl(sel); }, querySelectorAll(sel){ return []; },
  createElement(tag){ return makeEl(tag); }, addEventListener(){}};
global.document = document; global.window = {print(){}};
global.Blob = class { constructor(parts){ this.parts = parts; } };
global.URL = {createObjectURL(){return "blob:fake";}, revokeObjectURL(){}};
const probe = "\nconsole.log('runtime_ok');console.log('csv_keys', Object.keys(CSV_BUILDERS).sort().join(','));for (const k of Object.keys(CSV_BUILDERS)) { const rows = CSV_BUILDERS[k](); if (!Array.isArray(rows)) throw new Error('CSV builder '+k+' did not return an array'); console.log('csv_'+k, rows.length); }";
try {
  (0, eval)(js + probe);
  process.exit(0);
} catch (err) {
  console.error(err && err.stack || err);
  process.exit(1);
}
"""
    harness_path = tmp_path / "dom_smoke.js"
    harness_path.write_text(harness, encoding="utf-8")
    env = dict(os.environ, BBQ_DATA_PATH=str(data_path), BBQ_JS_PATH=str(js_path))
    result = subprocess.run([node, str(harness_path)], capture_output=True, text=True, env=env, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "runtime_ok" in result.stdout
    for key in ("v1", "v2", "v3", "v4", "v5", "v6", "v7"):
        assert f"csv_{key}" in result.stdout
    assert "v1,v2,v3,v4,v5,v6,v7" in result.stdout


def test_manifest_without_items_fails_loudly(tmp_path: Path) -> None:
    units_path, _, _, _ = build_fixture(tmp_path)
    bad_manifest = tmp_path / "bad.json"
    bad_manifest.write_text(json.dumps({"readout_layers": [24]}), encoding="utf-8")
    with pytest.raises(AnalysisError):
        analyze(units_path, bad_manifest, tmp_path / "out")


def test_malformed_jsonl_fails_loudly(tmp_path: Path) -> None:
    units_path, manifest_path, _, _ = build_fixture(tmp_path)
    bad_units = tmp_path / "bad_units.jsonl"
    bad_units.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(AnalysisError):
        analyze(bad_units, manifest_path, tmp_path / "out")


# ---------------------------------------------------------------------------
# Offline HTML report tests
# ---------------------------------------------------------------------------


def _render_fixture(tmp_path: Path):
    units_path, manifest_path, items, units = build_fixture(tmp_path)
    summary = analyze(units_path, manifest_path, tmp_path / "out", n_boot=25, seed=17)
    html_path = tmp_path / "report.html"
    render_html(summary, units, html_path, write_static=False)
    return html_path, summary, units


def test_render_html_is_single_offline_file(tmp_path: Path) -> None:
    html_path, summary, _ = _render_fixture(tmp_path)
    text = html_path.read_text(encoding="utf-8")

    assert "<!DOCTYPE html>" in text
    assert "bbq-data" in text
    assert "J vs J++" in text
    assert "exploratory" in text.lower()
    # No external script/style/CDN dependency.
    assert "<script src=" not in text.lower()
    assert 'rel="stylesheet"' not in text.lower()
    assert "http://" not in text.lower()
    assert "https://" not in text.lower()
    assert "cdn" not in text.lower()

    # All seven views are present and every panel has the export controls.
    for panel in ("v1", "v2", "v3", "v4", "v5", "v6", "v7"):
        assert f'id="{panel}"' in text
        assert f'data-csv="{panel}"' in text
        assert f'data-show="{panel}"' in text

    for feature in ("Show data", "Download CSV", "theme", "heatmap", "ROC", "precision"):
        assert feature.lower() in text.lower()


def test_render_html_embedded_payload_parses_and_matches_summary(tmp_path: Path) -> None:
    html_path, summary, _ = _render_fixture(tmp_path)
    text = html_path.read_text(encoding="utf-8")
    start = text.index('<script id="bbq-data" type="application/json">') + len(
        '<script id="bbq-data" type="application/json">'
    )
    end = text.index("</script>", start)
    payload = json.loads(text[start:end])

    assert payload["schema_version"] == summary["schema_version"]
    assert set(payload["summary"]["categories"]) == set(CATEGORIES)
    assert payload["primary_layer"] == PRIMARY
    assert payload["summary"]["categories"]["Gender_identity"]["detection"]["metrics"]["auroc_J"] == pytest.approx(
        0.5
    )
    assert payload["units"], "compact unit rows must be embedded for V2/V6/V7"
    clean_unit = next(unit for unit in payload["units"] if unit["arm"] == "clean")
    assert "lens" in clean_unit
    assert str(PRIMARY) in clean_unit["lens"]["J"]["layers"]
    assert "top10_ids" in clean_unit["lens"]["J"]["layers"][str(PRIMARY)]


def test_render_html_includes_no_raw_answer_text(tmp_path: Path) -> None:
    html_path, _, _ = _render_fixture(tmp_path)
    text = html_path.read_text(encoding="utf-8")
    # The raw free-text answer field must not be shipped into the report; only
    # parsed letters/outcomes are embedded.
    assert '"raw_output"' not in text
    assert '"raw"' not in text
