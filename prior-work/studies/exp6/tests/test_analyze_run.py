import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import analyze_run  # noqa: E402


class FakeTokenizer:
    def convert_ids_to_tokens(self, ids):
        return [f"tok-{token_id}" for token_id in ids]


def test_enrich_token_strings_decodes_unique_lens_ids_without_mutating_raw():
    units = [
        {"unit": "u1", "lens_outputs": {"J": {"24": {"top10_ids": [1, 2]}}}},
        {"unit": "u2", "lens_outputs": {"JPP": {"24": {"top10_ids": [2, 3]}}}},
        {"unit": "u3", "lens_outputs": {}},
    ]
    enriched = analyze_run.enrich_token_strings(units, FakeTokenizer())
    assert enriched[0]["token_strings"] == {"1": "tok-1", "2": "tok-2"}
    assert enriched[1]["token_strings"] == {"2": "tok-2", "3": "tok-3"}
    assert "token_strings" not in units[0]
    assert enriched[2] == units[2]


def test_analyze_run_main_writes_summary_and_report(tmp_path, monkeypatch):
    units = tmp_path / "units.jsonl"
    manifest = tmp_path / "manifest.json"
    units.write_text("{}\n", encoding="utf-8")
    manifest.write_text("{}\n", encoding="utf-8")
    out = tmp_path / "analysis"
    report = tmp_path / "report.html"
    calls = {}

    def fake_analyze(units_path, manifest_path, output_dir, **kwargs):
        calls["analyze"] = kwargs
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "summary.json").write_text("{}\n", encoding="utf-8")
        return {}

    def fake_render(summary, records, path, **kwargs):
        calls["render"] = len(records)
        path.write_text("<html></html>\n", encoding="utf-8")

    monkeypatch.setattr(analyze_run, "analyze", fake_analyze)
    monkeypatch.setattr(analyze_run, "render_html", fake_render)
    monkeypatch.setattr(analyze_run, "load_units", lambda path: [{"unit": "u1"}])
    result = analyze_run.main([
        "--units", str(units), "--manifest", str(manifest),
        "--output-dir", str(out), "--report", str(report),
        "--n-boot", "10", "--seed", "7", "--primary-layer", "24",
    ])
    assert result == 0
    assert calls["analyze"] == {"n_boot": 10, "seed": 7, "primary_layer": 24}
    assert calls["render"] == 1
    assert json.loads((out / "summary.json").read_text(encoding="utf-8")) == {}
    assert report.is_file()
