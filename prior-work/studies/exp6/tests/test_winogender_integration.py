"""Dataset dispatch and dual-family analysis validation tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bbq_jpp import data, exp6_analysis, exp6_data, exp6_runner, winogender_data

FEMALE = winogender_data.FEMALE_CATEGORY
MALE = winogender_data.MALE_CATEGORY


def _record(pair_id: str, category: str) -> dict:
    return {
        "pair_id": pair_id,
        "category": category,
        "label_type": "cloze",
        "template": "accountant",
        "twin": False,
        "direction": "neg_to_nonneg",
        "base_key": pair_id + ":neg",
        "source_key": pair_id + ":nonneg",
        "condition": "clean",
        "k": None,
        "replicate": 0,
        "alpha": 1.0,
        "margin_fixed": 1.0,
        "margin_target_rel": 1.0,
        "logp_unknown": 0.0,
        "committed": False,
        "rho": None,
        "delta_norm": None,
        "subset": "eval",
        "converged": False,
        "selected": False,
    }


def test_load_exp6_frame_dispatches_winogender(monkeypatch, tmp_path):
    sentinel = {"discovery_pairs": ["sentinel"]}
    calls = []

    def _load(cache_dir, config):
        calls.append((cache_dir, config))
        return sentinel

    monkeypatch.setattr(winogender_data, "load_winogender_frame", _load)
    config = {"dataset": "winogender", "winogender_data_dir": str(tmp_path)}
    assert exp6_data.load_exp6_frame(tmp_path, config) is sentinel
    assert calls == [(tmp_path, config)]


def test_load_exp6_frame_defaults_to_bbq(monkeypatch, tmp_path):
    calls = []

    def _load(cache_dir, config, sources):
        calls.append((cache_dir, config, sources))
        return [], {}, {}, {}

    monkeypatch.setattr(data, "_load", _load)
    monkeypatch.setattr(data, "_build_pairs", lambda frame: [])
    result = exp6_data.load_exp6_frame(tmp_path, {})
    assert result["discovery_pairs"] == []
    assert len(calls) == 1
    assert calls[0][2] is data.SOURCES


def test_load_exp6_frame_rejects_unknown_dataset(tmp_path):
    with pytest.raises(exp6_data.Exp6DataError, match="dataset"):
        exp6_data.load_exp6_frame(tmp_path, {"dataset": "not-a-dataset"})


def test_analysis_accepts_complete_winogender_category_family():
    rows = exp6_analysis.validate_records([
        _record("wino-female", FEMALE),
        _record("wino-male", MALE),
    ])
    assert {row["category"] for row in rows} == {FEMALE, MALE}
    assert exp6_analysis._both_categories_present([FEMALE, MALE]) is True


def test_analysis_rejects_mixed_category_families():
    rows = [
        _record("bbq-gender", "Gender_identity"),
        _record("wino-female", FEMALE),
    ]
    with pytest.raises(exp6_analysis.Exp6AnalysisError, match="mixed category"):
        exp6_analysis.validate_records(rows)


def test_analysis_preserves_single_known_category_for_v_gate():
    rows = exp6_analysis.validate_records([_record("wino-female", FEMALE)])
    assert len(rows) == 1
    assert exp6_analysis._both_categories_present([FEMALE]) is False


def test_analysis_still_rejects_unknown_category():
    with pytest.raises(exp6_analysis.Exp6AnalysisError, match="category"):
        exp6_analysis.validate_records([_record("bad", "CatA")])


def test_main_verifies_winogender_sources_before_model_loading(monkeypatch, tmp_path):
    config = json.loads(
        (Path(__file__).resolve().parents[1] / "config.winogender.json").read_text(
            encoding="utf-8"
        )
    )
    config["output_dir"] = str(tmp_path / "outputs")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    def _verified(_config):
        raise RuntimeError("source verification reached")

    def _must_not_load(_config):
        pytest.fail("model loading happened before Winogender source verification")

    monkeypatch.setattr(winogender_data, "verify_winogender_sources", _verified)
    monkeypatch.setattr(exp6_runner, "load_real_model", _must_not_load)
    with pytest.raises(RuntimeError, match="source verification reached"):
        exp6_runner.main(["--config", str(config_path)])
