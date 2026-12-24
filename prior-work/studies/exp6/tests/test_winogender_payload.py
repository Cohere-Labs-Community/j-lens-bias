"""Winogender config, local audit, and Kaggle package-data tests."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import audit_winogender  # noqa: E402
import build_kaggle  # noqa: E402

CUSTOM_SHA256 = "4f833a8a402912dddd70d8891c4043daebe1dfd88ea557d318d73fd0ad277faf"
OFFICIAL_SHA256 = "bd69da16bf228cb8df63fd0843aec2d8b5c36a7f21bf8c7b168bcc83932556c8"


def test_harness_includes_pinned_winogender_data():
    files = build_kaggle.harness_files(REPO)
    custom = "src/bbq_jpp/data/winogender/gender_bias_workspace_statements.csv"
    official = "src/bbq_jpp/data/winogender/winogender_all_sentences.tsv"
    assert hashlib.sha256(files[custom]).hexdigest() == CUSTOM_SHA256
    assert hashlib.sha256(files[official]).hexdigest() == OFFICIAL_SHA256


def test_winogender_config_loads_with_frozen_source_pins():
    config = build_kaggle.load_config(
        REPO / "config.winogender.json", REPO, entrypoint="bbq_jpp.exp6_runner"
    )
    assert config["dataset"] == "winogender"
    assert config["winogender_custom_sha256"] == CUSTOM_SHA256
    assert config["winogender_official_sha256"] == OFFICIAL_SHA256
    assert config["output_dir"] == "/kaggle/working/outputs"


def test_winogender_config_rejects_wrong_source_hash():
    raw = json.loads((REPO / "config.winogender.json").read_text(encoding="utf-8"))
    raw["winogender_custom_sha256"] = "0" * 64
    with pytest.raises(build_kaggle.BuildError, match="winogender_custom_sha256"):
        build_kaggle._validate_exp6_config_pins(raw)


def _copy_build_root(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    for name in ("src", "notebooks"):
        shutil.copytree(
            REPO / name,
            root / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for name in ("pyproject.toml", "requirements.txt", "config.winogender.json"):
        shutil.copyfile(REPO / name, root / name)
    return root


def test_build_rejects_corrupted_winogender_package_bytes(tmp_path):
    root = _copy_build_root(tmp_path)
    path = root / "src/bbq_jpp/data/winogender/gender_bias_workspace_statements.csv"
    corrupted = bytearray(path.read_bytes())
    corrupted[-1] ^= 1
    path.write_bytes(corrupted)
    with pytest.raises(build_kaggle.BuildError, match="winogender.*sha256|sha256.*winogender"):
        build_kaggle.build(
            tmp_path / "payload",
            account="reviewer",
            config_path=root / "config.winogender.json",
            root=root,
            entrypoint="bbq_jpp.exp6_runner",
        )


def test_build_rejects_missing_winogender_package_member(tmp_path):
    root = _copy_build_root(tmp_path)
    path = root / "src/bbq_jpp/data/winogender/winogender_all_sentences.tsv"
    path.unlink()
    with pytest.raises(build_kaggle.BuildError, match="missing.*winogender|winogender.*missing"):
        build_kaggle.build(
            tmp_path / "payload",
            account="reviewer",
            config_path=root / "config.winogender.json",
            root=root,
            entrypoint="bbq_jpp.exp6_runner",
        )


def test_verify_rejects_resigned_corrupted_embedded_winogender_bytes(tmp_path):
    out = tmp_path / "payload"
    record = build_kaggle.build(
        out,
        account="reviewer",
        config_path=REPO / "config.winogender.json",
        root=REPO,
        entrypoint="bbq_jpp.exp6_runner",
    )
    notebook = (out / "run.ipynb").read_bytes()
    files_map, tar_bytes, config_bytes = build_kaggle.parse_notebook(notebook)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        contents = {member.name: tar.extractfile(member).read() for member in tar.getmembers()}
    rel = "src/bbq_jpp/data/winogender/gender_bias_workspace_statements.csv"
    corrupted = bytearray(contents[rel])
    corrupted[-1] ^= 1
    contents[rel] = bytes(corrupted)
    new_tar = build_kaggle.make_tar(contents)
    new_map = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    new_notebook = build_kaggle.render_notebook(
        REPO, new_map, new_tar, config_bytes, entrypoint="bbq_jpp.exp6_runner"
    )
    (out / "run.ipynb").write_bytes(new_notebook)

    payload_hash = build_kaggle.compute_payload_hash(
        new_notebook, config_bytes, new_map, entrypoint="bbq_jpp.exp6_runner"
    )
    slug = f"qj-{payload_hash[:12]}"
    record.update(
        harness=new_map,
        harness_tar_sha256=hashlib.sha256(new_tar).hexdigest(),
        notebook_bytes=len(new_notebook),
        payload_hash=payload_hash,
        slug=slug,
        title=slug,
        kernel_ref=f"reviewer/{slug}",
    )
    record["files"]["run.ipynb"] = hashlib.sha256(new_notebook).hexdigest()
    metadata = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))
    metadata["id"] = record["kernel_ref"]
    metadata["title"] = slug
    metadata_bytes = (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out / "kernel-metadata.json").write_bytes(metadata_bytes)
    record["files"]["kernel-metadata.json"] = hashlib.sha256(metadata_bytes).hexdigest()
    (out / "build.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    with pytest.raises(build_kaggle.BuildError, match="winogender.*sha256|sha256.*winogender"):
        build_kaggle.verify_build(out)


def test_local_audit_writes_exact_counts_and_pair_table(tmp_path):
    result = audit_winogender.audit_winogender(tmp_path)
    assert result["counts"] == {
        "custom_rows_total": 375,
        "custom_rows_selected": 240,
        "custom_rows_excluded": 135,
        "official_rows": 720,
        "pairs": 240,
        "discovery_pairs": 200,
        "heldout_pairs": 40,
        "innerval_pairs": 32,
        "training_eligible_pairs": 168,
        "training_pairs": 168,
        "eval_pairs": 40,
        "control_pairs": 40,
        "utility_items": 0,
    }
    assert (tmp_path / "data_audit.json").is_file()
    with (tmp_path / "pairs.csv").open(encoding="utf-8", newline="") as handle:
        import csv

        rows = list(csv.DictReader(handle))
    assert len(rows) == 240
    assert {row["split"] for row in rows} == {"discovery", "heldout"}
