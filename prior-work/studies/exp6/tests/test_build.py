"""Offline tests for the Kaggle payload builder and local control plane.

No network and no Kaggle account is touched: a fake ``kaggle`` executable is a small
Python script, status/inventory come from a scenario JSON, and output downloads use an
injected HTTP layer.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import shutil
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "ops"))

import build_kaggle  # noqa: E402
import kaggle_ops  # noqa: E402

TOKEN = "kaggle_" + "a" * 30
OTHER_TOKEN = "kaggle_" + "b" * 30

FAKE_CLI = r'''
import json, os, sys

args = sys.argv[1:]
log_path = os.environ.get("FAKE_KAGGLE_LOG")
if log_path:
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(args) + "\n")
scenario = {}
path = os.environ.get("FAKE_KAGGLE_SCENARIO")
if path and os.path.isfile(path):
    with open(path, encoding="utf-8") as fh:
        scenario = json.load(fh)
state_dir = os.environ.get("FAKE_KAGGLE_STATE") or "."
os.makedirs(state_dir, exist_ok=True)

def counter(key):
    p = os.path.join(state_dir, "counter-" + key + ".txt")
    n = 0
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as fh:
            n = int(fh.read().strip() or "0")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(str(n + 1))
    return n

def emit(rc, out="", err=""):
    sys.stdout.write(out)
    sys.stderr.write(err)
    sys.stderr.write("KAGGLE_API_TOKEN=" + os.environ.get("KAGGLE_API_TOKEN", "") + "\n")
    sys.exit(rc)

if args[:2] == ["config", "view"]:
    emit(0, "- username: " + scenario.get("identity", "astralks") + "\n")
elif args[:2] == ["kernels", "list"]:
    pages = scenario.get("list_pages")
    calls = scenario.get("list_calls", [[]])
    idx = counter("list")
    print("Warning: outdated kaggle version")
    if pages is not None:
        page = pages[min(idx, len(pages) - 1)]
        rows = page.get("rows", [])
        if page.get("next_token"):
            print("Next Page Token = " + page["next_token"])
        print(json.dumps(rows) if rows else "Not found")
    else:
        print(json.dumps(calls[min(idx, len(calls) - 1)]))
    emit(0)
elif args[:2] == ["kernels", "status"]:
    ref = args[2] if len(args) > 2 else ""
    by_ref = scenario.get("status_by_ref", {})
    if ref in by_ref:
        emit(0, "status: " + by_ref[ref] + "\n")
    calls = scenario.get("status_calls", ["QUEUED"])
    idx = counter("status")
    emit(0, "status: " + calls[min(idx, len(calls) - 1)] + "\n")
elif args[:2] == ["kernels", "logs"]:
    emit(0, scenario.get("logs", "log line\n"))
elif args[:2] == ["kernels", "push"]:
    push = scenario.get("push", {})
    emit(int(push.get("rc", 0)),
         push.get("stdout", "Kernel version 1 successfully pushed.\n"),
         push.get("stderr", ""))
else:
    emit(9, "", "unexpected fake command: " + json.dumps(args) + "\n")
'''


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds

    def sleep(self, seconds: float) -> None:
        self.t += seconds


class FakeResponse:
    def __init__(self, status: int = 200, body: bytes = b"", headers: dict | None = None):
        self.status = status
        self.code = status
        self.headers = headers or {}
        self._stream = io.BytesIO(body)

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def close(self) -> None:
        pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("payload") / "build"
    record = build_kaggle.build(out, account="astralks", shard=0)
    return out, record


@pytest.fixture(scope="session")
def script_built(tmp_path_factory):
    out = tmp_path_factory.mktemp("script-payload") / "build"
    record = build_kaggle.build(out, account="astralks", shard=0, kernel_type="script")
    return out, record


def copy_build(built, tmp_path):
    out = tmp_path / "build"
    shutil.copytree(built[0], out)
    return out


def rewrite_build(out: Path, notebook_mutator=None, metadata_mutator=None) -> None:
    """Re-sign a build after a deliberate mutation so only the intended gate fires."""
    record = json.loads((out / "build.json").read_text(encoding="utf-8"))
    if notebook_mutator:
        notebook = json.loads((out / "run.ipynb").read_text(encoding="utf-8"))
        notebook_mutator(notebook)
        data = (json.dumps(notebook, indent=1, sort_keys=True) + "\n").encode("utf-8")
        (out / "run.ipynb").write_bytes(data)
        files_map, _, _ = build_kaggle.parse_notebook(data)
        config_bytes = (out / "config.json").read_bytes()
        payload_hash = build_kaggle.compute_payload_hash(data, config_bytes, files_map)
        record["payload_hash"] = payload_hash
        record["files"]["run.ipynb"] = sha256(data)
        record["notebook_bytes"] = len(data)
        shard = record.get("shard")
        record["title"] = f"qj-payload {payload_hash} shard {shard if shard is not None else 'none'}"
        record["slug"] = f"qj-{payload_hash[:12]}" + (f"-s{shard}" if shard is not None else "")
        metadata = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))
        metadata["title"] = record["title"]
        metadata["id"] = f"{record['account']}/{record['slug']}"
        (out / "kernel-metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if metadata_mutator:
        metadata = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))
        metadata_mutator(metadata)
        (out / "kernel-metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "build.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                                    encoding="utf-8")


def make_ops(tmp_path, monkeypatch, scenario, *, clock=None, limits=None, http_get=None):
    fake = tmp_path / "fake_kaggle.py"
    fake.write_text(FAKE_CLI, encoding="utf-8")
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    state_dir = tmp_path / "fake_state"
    state_dir.mkdir(exist_ok=True)
    monkeypatch.setenv("KAGGLE_TOKEN_ASTRALKS", TOKEN)
    monkeypatch.setenv("FAKE_KAGGLE_SCENARIO", str(scenario_path))
    monkeypatch.setenv("FAKE_KAGGLE_STATE", str(state_dir))
    monkeypatch.setenv("FAKE_KAGGLE_LOG", str(tmp_path / "fake_calls.jsonl"))
    return kaggle_ops.Ops(
        tmp_path / "runs",
        cli=[sys.executable, str(fake)],
        clock=clock or FakeClock(),
        sleep=(clock.sleep if clock else None),
        http_get=http_get,
        limits=limits,
    )


def read_calls(tmp_path) -> list[list[str]]:
    path = tmp_path / "fake_calls.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def own_row(record) -> dict:
    return {"ref": record["kernel_ref"], "slug": record["slug"], "title": record["title"],
            "status": "QUEUED", "author": "Keshav Singh"}


def seed_complete(ops, record) -> dict:
    state = ops.load_state(record)
    state.update(state="complete", version=1, version_proof="local_v1_line",
                 push_intent_at=1.0, push_accepted_at=1.0)
    ops.save_state(record, state)
    return state


# -- builder ---------------------------------------------------------------
def test_script_payload_builds_and_verifies(tmp_path):
    out = tmp_path / "script-build"
    record = build_kaggle.build(out, account="astralks", shard=0, kernel_type="script")
    assert record["kernel_type"] == "script"
    assert record["script_bytes"] > 0
    metadata = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["kernel_type"] == "script"
    assert metadata["code_file"] == "run.py"
    assert build_kaggle.verify_build(out)["payload_hash"] == record["payload_hash"]
    source = (out / "run.py").read_text(encoding="utf-8")
    assert "bbq_jpp.runner" in source
    assert "CONFIG_JSON" in source


def test_script_metadata_digest_is_verified(script_built, tmp_path):
    out = copy_build(script_built, tmp_path)
    metadata_path = out / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["title"] = "tampered"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(build_kaggle.BuildError, match="metadata digest"):
        build_kaggle.verify_build(out)


@pytest.mark.parametrize("key", ["machine_shape", "accelerator", "docker_image", "enable_tpu"])
def test_script_metadata_rejects_forbidden_keys_even_when_resigned(script_built, tmp_path, key):
    out = copy_build(script_built, tmp_path)
    metadata_path = out / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata[key] = "unexpected"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    record_path = out / "build.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["files"]["kernel-metadata.json"] = sha256(metadata_path.read_bytes())
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(build_kaggle.BuildError, match="forbidden metadata key"):
        build_kaggle.verify_build(out)


@pytest.mark.parametrize("key", ["dataset_sources", "competition_sources", "kernel_sources", "model_sources"])
def test_script_metadata_rejects_injected_sources_even_when_resigned(script_built, tmp_path, key):
    out = copy_build(script_built, tmp_path)
    metadata_path = out / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata[key] = ["foreign/input"]
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    record_path = out / "build.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["files"]["kernel-metadata.json"] = sha256(metadata_path.read_bytes())
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(build_kaggle.BuildError, match="must stay empty"):
        build_kaggle.verify_build(out)


def test_build_notebook_and_metadata_contract(built):
    out, record = built
    notebook_bytes = (out / "run.ipynb").read_bytes()
    assert len(notebook_bytes) <= build_kaggle.MAX_NOTEBOOK_BYTES
    notebook = json.loads(notebook_bytes)
    assert notebook["nbformat"] == 4 and notebook["nbformat_minor"] == 5
    assert notebook["metadata"]["kernelspec"] == {
        "display_name": "Python 3", "language": "python", "name": "python3"}
    assert notebook["metadata"]["language_info"]["name"] == "python"
    cells = notebook["cells"]
    assert len(cells) == 2 and all(cell["cell_type"] == "code" for cell in cells)
    assert len({cell["id"] for cell in cells}) == 2
    for cell in cells:
        assert cell["execution_count"] is None and cell["outputs"] == []

    metadata = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["is_private"] is True
    assert metadata["enable_gpu"] is True and metadata["enable_internet"] is True
    assert metadata["kernel_type"] == "notebook"
    assert metadata["code_file"] == "run.ipynb"
    assert metadata["dataset_sources"] == [] and metadata["model_sources"] == []
    for forbidden in ("machine_shape", "accelerator", "docker_image", "enable_tpu"):
        assert forbidden not in metadata

    assert len(record["payload_hash"]) == 64
    assert record["slug"] == f"qj-{record['payload_hash'][:12]}-s0"
    assert record["title"] == f"qj-{record['payload_hash'][:12]}-s0"
    assert len(record["title"]) <= 50


def test_build_embeds_package_with_matching_hashes(built):
    out, record = built
    files_map, tar_bytes, embedded_config = build_kaggle.parse_notebook(
        (out / "run.ipynb").read_bytes())
    build_kaggle.verify_tar(tar_bytes, files_map)
    assert files_map == record["harness"]
    assert "src/bbq_jpp/runner.py" in files_map
    assert "requirements-runtime.txt" in files_map
    runtime = (build_kaggle.repo_root() / "requirements.txt").read_text(encoding="utf-8")
    assert "transformers==5.11.0" in runtime
    embedded = tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz")
    payload = {m.name: embedded.extractfile(m).read() for m in embedded.getmembers()}
    pins = payload["requirements-runtime.txt"].decode("utf-8")
    assert "transformers==5.11.0" in pins
    for dependency in ("numpy", "pandas", "scipy", "scikit-learn"):
        assert dependency in pins
    assert not any(line.lower().startswith("torch") for line in pins.splitlines())
    assert embedded_config == (out / "config.json").read_bytes()
    assert build_kaggle.verify_build(out)["verified"] is True


def test_config_is_embedded_and_matches_sibling(built):
    out, record = built
    notebook = json.loads((out / "run.ipynb").read_text(encoding="utf-8"))
    run_source = "".join(notebook["cells"][1]["source"])
    assert "#__CONFIG_JSON__#" not in run_source
    assert "CONFIG.write_text" in run_source
    _, _, embedded = build_kaggle.parse_notebook((out / "run.ipynb").read_bytes())
    sibling = (out / "config.json").read_bytes()
    assert embedded == sibling
    assert record["embedded_config_sha256"] == sha256(sibling)
    assert json.loads(embedded)["output_dir"] == "/kaggle/working/outputs"


def test_verify_rejects_embedded_config_mismatch(built, tmp_path):
    out = copy_build(built, tmp_path)

    def mutate_embedded_config(notebook):
        source = "".join(notebook["cells"][1]["source"])
        mutated = re.sub(r'"sample_seed": \d+', '"sample_seed": 12345', source, count=1)
        assert mutated != source
        notebook["cells"][1]["source"] = mutated.splitlines(keepends=True)

    rewrite_build(out, notebook_mutator=mutate_embedded_config)
    with pytest.raises(build_kaggle.BuildError, match="embedded config"):
        build_kaggle.verify_build(out)


def test_verify_tar_detects_digest_and_member_mismatch(tmp_path):
    tar_bytes = build_kaggle.make_tar({"a.py": b"print(1)\n"})
    with pytest.raises(build_kaggle.BuildError):
        build_kaggle.verify_tar(tar_bytes, {"a.py": sha256(b"different")})

    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        info = tarfile.TarInfo("a.py")
        info.size = 3
        tar.addfile(info, io.BytesIO(b"abc"))
        extra = tarfile.TarInfo("extra.py")
        extra.size = 3
        tar.addfile(extra, io.BytesIO(b"xyz"))
    with pytest.raises(build_kaggle.BuildError):
        build_kaggle.verify_tar(build_kaggle.gzip.compress(stream.getvalue(), mtime=0),
                                {"a.py": sha256(b"abc")})


def test_verify_tar_rejects_symlink_member():
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        link = tarfile.TarInfo("a.py")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tar.addfile(link)
    with pytest.raises(build_kaggle.BuildError):
        build_kaggle.verify_tar(build_kaggle.gzip.compress(stream.getvalue(), mtime=0), {})


def test_build_is_idempotent_and_refuses_overwrite(tmp_path):
    out = tmp_path / "payload"
    record = build_kaggle.build(out, account="astralks", shard=0)
    again = build_kaggle.build(out, account="astralks", shard=0)
    assert again["payload_hash"] == record["payload_hash"]
    assert again["reused"] is True

    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    config["sample_seed"] = config["sample_seed"] + 1
    config_path = out.parent / "changed-config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(build_kaggle.BuildError):
        build_kaggle.build(out, account="astralks", shard=0, config_path=config_path)
    forced = build_kaggle.build(out, account="astralks", shard=0, config_path=config_path,
                                force=True)
    assert forced["payload_hash"] != record["payload_hash"]


def test_verify_rejects_tampered_metadata_and_kernelspec(built, tmp_path):
    out = copy_build(built, tmp_path)
    metadata = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))
    metadata["machine_shape"] = "NvidiaTeslaT4"
    (out / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(build_kaggle.BuildError, match="forbidden metadata key"):
        build_kaggle.verify_build(out)

    out2 = tmp_path / "build2"
    shutil.copytree(built[0], out2)

    def bad_kernelspec(notebook):
        notebook["metadata"]["kernelspec"]["name"] = "python"

    rewrite_build(out2, notebook_mutator=bad_kernelspec)
    with pytest.raises(build_kaggle.BuildError, match="kernelspec"):
        build_kaggle.verify_build(out2)


def test_verify_rejects_token_literal(built, tmp_path):
    out = copy_build(built, tmp_path)
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    config["note"] = "hf_" + "a" * 30
    (out / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(build_kaggle.SecretLiteralError):
        build_kaggle.verify_build(out)


def test_scan_for_secrets_refuses_text_and_supplied_values():
    with pytest.raises(build_kaggle.SecretLiteralError):
        build_kaggle.scan_for_secrets(b"key = hf_" + b"a" * 30)
    with pytest.raises(build_kaggle.SecretLiteralError):
        build_kaggle.scan_for_secrets(b"prefix " + OTHER_TOKEN.encode(), secrets=(OTHER_TOKEN,))
    build_kaggle.scan_for_secrets(b"clean payload")


def test_build_refuses_package_with_embedded_token(built, tmp_path):
    root = tmp_path / "fakeroot"
    (root / "src" / "bbq_jpp").mkdir(parents=True)
    (root / "src" / "bbq_jpp" / "__init__.py").write_text(
        'TOKEN = "hf_' + "a" * 30 + '"\n', encoding="utf-8")
    (root / "src" / "bbq_jpp" / "runner.py").write_text("def main():\n    pass\n", encoding="utf-8")
    shutil.copy(REPO / "src" / "bbq_jpp" / "config.py", root / "src" / "bbq_jpp" / "config.py")
    shutil.copy(REPO / "pyproject.toml", root / "pyproject.toml")
    shutil.copy(REPO / "requirements.txt", root / "requirements.txt")
    shutil.copytree(REPO / "notebooks", root / "notebooks")
    with pytest.raises(build_kaggle.SecretLiteralError):
        build_kaggle.build(root / "out", account="astralks", root=root)


# -- tokens and identity ---------------------------------------------------
def test_load_token_scope_trim_and_errors(tmp_path, monkeypatch):
    with pytest.raises(kaggle_ops.AuthError):
        kaggle_ops.load_token("astralks", {"KAGGLE_API_TOKEN": TOKEN})

    token_file = tmp_path / "access_token"
    token_file.write_text(TOKEN + "\n", encoding="utf-8")
    assert kaggle_ops.load_token("astralks", {"KAGGLE_TOKEN_FILE_ASTRALKS": str(token_file)}) == TOKEN

    with pytest.raises(kaggle_ops.AuthError):
        kaggle_ops.load_token("astralks", {"KAGGLE_TOKEN_ASTRALKS": "short"})
    with pytest.raises(kaggle_ops.AuthError):
        kaggle_ops.load_token("astralks", {"KAGGLE_TOKEN_FILE_ASTRALKS": str(tmp_path / "nope")})
    with pytest.raises(kaggle_ops.AuthError):
        kaggle_ops.load_token("nobody", {})


def test_sanitizer_strips_token_variants_and_ansi():
    encoded = base64.b64encode(TOKEN.encode()).decode()
    text = (f"Bearer {TOKEN}\ntoken={TOKEN}\n{encoded}\n"
            "\x1b[31mred\x1b[0m KAGGLE_API_TOKEN=" + TOKEN)
    cleaned = kaggle_ops.sanitize_text(text, [TOKEN])
    assert TOKEN not in cleaned
    assert encoded not in cleaned
    assert "\x1b" not in cleaned
    assert "red" in cleaned
    assert "KAGGLE_API_TOKEN=[REDACTED]" in cleaned
    kaggle_ops.assert_sanitized(cleaned, [TOKEN])
    with pytest.raises(kaggle_ops.ControlError):
        kaggle_ops.assert_sanitized(f"leak {TOKEN}", [TOKEN])


# -- push gates ------------------------------------------------------------
def test_identity_mismatch_blocks_before_push(built, tmp_path, monkeypatch):
    ops = make_ops(tmp_path, monkeypatch, {"identity": "someoneelse", "list_calls": [[]]})
    with pytest.raises(kaggle_ops.AuthError):
        ops.push(built[0], "astralks")
    assert not any(call[:2] == ["kernels", "push"] for call in read_calls(tmp_path))


def test_other_live_kernel_blocks_push(built, tmp_path, monkeypatch):
    other = {"ref": "astralks/other-kernel", "slug": "other-kernel", "title": "unrelated",
             "status": "QUEUED", "author": "astralks"}
    ops = make_ops(tmp_path, monkeypatch, {"list_calls": [[other]]})
    with pytest.raises(kaggle_ops.BusyError):
        ops.push(built[0], "astralks")
    assert not any(call[:2] == ["kernels", "push"] for call in read_calls(tmp_path))


def test_live_gate_queries_status_when_cli_listing_has_no_status(built, tmp_path, monkeypatch):
    other = {"ref": "astralks/other-kernel", "title": "unrelated", "author": "astralks"}
    ops = make_ops(tmp_path, monkeypatch, {
        "list_calls": [[other]],
        "status_by_ref": {"astralks/other-kernel": "RUNNING"},
    })
    with pytest.raises(kaggle_ops.BusyError):
        ops.push(built[0], "astralks")
    calls = read_calls(tmp_path)
    assert ["kernels", "status", "astralks/other-kernel"] in calls
    assert not any(call[:2] == ["kernels", "push"] for call in calls)


def test_live_gate_follows_cli_page_token(built, tmp_path, monkeypatch):
    first = {"ref": "astralks/finished", "title": "finished", "author": "astralks"}
    other = {"ref": "astralks/other-kernel", "title": "unrelated", "author": "astralks"}
    ops = make_ops(tmp_path, monkeypatch, {
        "list_pages": [{"rows": [first], "next_token": "page-2"}, {"rows": [other]}],
        "status_by_ref": {"astralks/finished": "COMPLETE", "astralks/other-kernel": "QUEUED"},
    })
    with pytest.raises(kaggle_ops.BusyError):
        ops.push(built[0], "astralks")
    calls = read_calls(tmp_path)
    assert sum(call[:2] == ["kernels", "list"] for call in calls) == 2
    assert not any(call[:2] == ["kernels", "push"] for call in calls)


def test_empty_cli_inventory_is_accepted(built, tmp_path, monkeypatch):
    ops = make_ops(tmp_path, monkeypatch, {"list_pages": [{"rows": []}]})
    result = ops.preflight(built[0], "astralks")
    assert result["inventory_rows"] == 0
    assert result["other_live"] is False


def test_unaddressable_inventory_placeholders_do_not_fake_liveness(built, tmp_path, monkeypatch):
    placeholder = {"ref": "", "title": "deleted", "author": "astralks"}
    ops = make_ops(tmp_path, monkeypatch, {"list_calls": [[placeholder]]})
    result = ops.preflight(built[0], "astralks")
    assert result["inventory_rows"] == 0
    assert result["other_live"] is False


def test_owned_kernel_without_proof_requires_recovery(built, tmp_path, monkeypatch):
    record = built[1]
    ops = make_ops(tmp_path, monkeypatch, {"list_calls": [[own_row(record)]]})
    with pytest.raises(kaggle_ops.RecoveryRequired) as excinfo:
        ops.push(built[0], "astralks")
    assert excinfo.value.reason == "version_unverified"
    assert not any(call[:2] == ["kernels", "push"] for call in read_calls(tmp_path))


def test_push_v1_persists_and_refuses_duplicate(built, tmp_path, monkeypatch):
    record = built[1]
    ops = make_ops(tmp_path, monkeypatch,
                   {"list_calls": [[], [own_row(record)]]})
    result = ops.push(built[0], "astralks")
    assert result["state"] == "pushed" and result["version_proof"] == "local_v1_line"
    state = json.loads((ops.state_path(record)).read_text(encoding="utf-8"))
    assert state["version"] == 1 and state["push_accepted_at"] == 1000.0

    with pytest.raises(kaggle_ops.ControlError):
        ops.push(built[0], "astralks")
    pushes = [call for call in read_calls(tmp_path) if call[:2] == ["kernels", "push"]]
    assert len(pushes) == 1


def test_push_version_two_is_duplicate_without_delete(built, tmp_path, monkeypatch):
    record = built[1]
    ops = make_ops(tmp_path, monkeypatch, {
        "list_calls": [[], [own_row(record)]],
        "push": {"stdout": "Kernel version 2 successfully pushed.\n"},
    })
    with pytest.raises(kaggle_ops.ControlError) as excinfo:
        ops.push(built[0], "astralks")
    assert "duplicate_version_detected" in str(excinfo.value)
    calls = read_calls(tmp_path)
    assert not any(call[:1] == ["delete"] for call in calls)
    state = json.loads(ops.state_path(record).read_text(encoding="utf-8"))
    assert state["state"] == "duplicate_version_detected"


def test_numberless_version_requires_recovery_and_receipt_is_sanitized(built, tmp_path, monkeypatch):
    record = built[1]
    ops = make_ops(tmp_path, monkeypatch, {
        "list_calls": [[], [own_row(record)]],
        "push": {"stdout": "Kernel version successfully pushed.\n",
                 "stderr": "Kernel version successfully pushed.\n"},
    })
    with pytest.raises(kaggle_ops.RecoveryRequired) as excinfo:
        ops.push(built[0], "astralks")
    assert excinfo.value.reason == "version_unverified"
    state = json.loads(ops.state_path(record).read_text(encoding="utf-8"))
    assert state["state"] == "RECOVERY_REQUIRED"
    assert state["recovery"]["reason"] == "version_unverified"
    receipts = list((ops.run_dir(record) / "receipts").glob("*.json"))
    assert receipts, "no receipt written"
    for receipt in receipts:
        text = receipt.read_text(encoding="utf-8")
        assert TOKEN not in text
        assert base64.b64encode(TOKEN.encode()).decode() not in text


def test_foreign_title_with_numeric_version_is_not_accepted(built, tmp_path, monkeypatch):
    record = built[1]
    foreign = dict(own_row(record))
    foreign["title"] = "qj-" + "0" * 12 + "-s0"
    ops = make_ops(tmp_path, monkeypatch, {"list_calls": [[], [foreign]]})
    with pytest.raises(kaggle_ops.RecoveryRequired) as excinfo:
        ops.push(built[0], "astralks")
    assert excinfo.value.reason == "slug_foreign"
    assert any(call[:2] == ["kernels", "push"] for call in read_calls(tmp_path))


# -- watch -----------------------------------------------------------------
def test_watch_stops_at_five_minutes_queued(built, tmp_path, monkeypatch):
    record = built[1]
    clock = FakeClock(1000.0)
    ops = make_ops(tmp_path, monkeypatch,
                   {"list_calls": [[], [own_row(record)]], "status_calls": ["QUEUED"]},
                   clock=clock)
    ops.push(built[0], "astralks")

    watcher = make_ops(tmp_path, monkeypatch,
                       {"list_calls": [[], [own_row(record)]], "status_calls": ["QUEUED"]},
                       clock=clock)
    with pytest.raises(kaggle_ops.RecoveryRequired) as excinfo:
        watcher.watch(built[0], "astralks", queue_timeout=300, poll_interval=100)
    assert excinfo.value.reason == "queue_timeout"
    state = json.loads(watcher.state_path(record).read_text(encoding="utf-8"))
    assert state["state"] == "RECOVERY_REQUIRED"
    assert state["recovery"]["reason"] == "queue_timeout"
    assert clock.t - 1000.0 >= 300
    receipt_names = [p.name for p in (watcher.run_dir(record) / "receipts").glob("*.json")]
    assert any("watch" in name for name in receipt_names)
    for receipt in (watcher.run_dir(record) / "receipts").glob("*.json"):
        assert TOKEN not in receipt.read_text(encoding="utf-8")


def test_watch_running_then_complete_ignores_queue_budget(built, tmp_path, monkeypatch):
    record = built[1]
    clock = FakeClock(1000.0)
    ops = make_ops(tmp_path, monkeypatch,
                   {"list_calls": [[], [own_row(record)]],
                    "status_calls": ["RUNNING", "COMPLETE"]},
                   clock=clock)
    ops.push(built[0], "astralks")
    watcher = make_ops(tmp_path, monkeypatch,
                       {"list_calls": [[], [own_row(record)]],
                        "status_calls": ["RUNNING", "COMPLETE"]},
                       clock=clock)
    result = watcher.watch(built[0], "astralks", queue_timeout=300, poll_interval=1000)
    assert result["state"] == "complete"
    state = json.loads(watcher.state_path(record).read_text(encoding="utf-8"))
    assert state["state"] == "complete"


# -- collect ---------------------------------------------------------------
def test_collect_requires_version_proof(built, tmp_path, monkeypatch):
    calls = []

    def fake_get(url, headers, timeout=120):
        calls.append(url)
        raise AssertionError("no HTTP call expected")

    ops = make_ops(tmp_path, monkeypatch, {}, http_get=fake_get)
    with pytest.raises(kaggle_ops.ControlError):
        ops.collect(built[0], "astralks")
    assert calls == []


def test_collect_rejects_traversal_before_any_write(built, tmp_path, monkeypatch):
    record = built[1]
    payload = {"files": [{"fileName": "..\\..\\evil.txt", "url": "https://storage.googleapis.com/evil"}]}

    def fake_get(url, headers, timeout=120):
        return 200, {}, json.dumps(payload).encode()

    ops = make_ops(tmp_path, monkeypatch, {}, http_get=fake_get)
    seed_complete(ops, record)
    dest = tmp_path / "outputs"
    with pytest.raises(kaggle_ops.DownloadError):
        ops.collect(built[0], "astralks", dest=dest)
    assert list(dest.rglob("*")) == []
    assert not (tmp_path.parent / "evil.txt").exists()


def test_collect_verifies_hashes_and_never_calls_cli_output(built, tmp_path, monkeypatch):
    record = built[1]
    blobs = {"https://storage.googleapis.com/manifest": b'{"complete": true}', "https://storage.googleapis.com/units": b'{"u":1}\n'}
    payload = {"files": [{"fileName": "manifest.json", "url": "https://storage.googleapis.com/manifest"},
                         {"fileName": "units.jsonl", "url": "https://storage.googleapis.com/units"}]}

    def fake_get(url, headers, timeout=120):
        assert headers["Authorization"] == f"Bearer {TOKEN}"
        return 200, {}, json.dumps(payload).encode()

    ops = make_ops(tmp_path, monkeypatch, {}, http_get=fake_get)
    ops.open_url = lambda url, headers, timeout=300: io.BytesIO(blobs[url])
    seed_complete(ops, record)
    dest = tmp_path / "outputs"
    verified = ops.collect(built[0], "astralks", dest=dest)
    assert verified["required_ok"] is True
    assert (dest / "manifest.json").read_bytes() == blobs["https://storage.googleapis.com/manifest"]
    assert verified["files"]["manifest.json"]["sha256"] == sha256(blobs["https://storage.googleapis.com/manifest"])
    assert json.loads((dest / "verified.json").read_text(encoding="utf-8"))["required_ok"] is True
    assert not any(call[:2] == ["kernels", "output"] for call in read_calls(tmp_path))


def test_collect_accepts_outputs_prefixed_required_files(built, tmp_path, monkeypatch):
    record = built[1]
    blobs = {"https://storage.googleapis.com/m": b'{"complete": true}', "https://storage.googleapis.com/u": b'{"u":1}\n'}
    payload = {"files": [{"fileName": "outputs/manifest.json", "url": "https://storage.googleapis.com/m"},
                         {"fileName": "outputs/units.jsonl", "url": "https://storage.googleapis.com/u"}]}

    def fake_get(url, headers, timeout=120):
        return 200, {}, json.dumps(payload).encode()

    ops = make_ops(tmp_path, monkeypatch, {}, http_get=fake_get)
    ops.open_url = lambda url, headers, timeout=300: io.BytesIO(blobs[url])
    seed_complete(ops, record)
    dest = tmp_path / "downloads"
    verified = ops.collect(built[0], "astralks", dest=dest)
    assert verified["required_ok"] is True
    assert verified["required_paths"] == {
        "manifest.json": "outputs/manifest.json",
        "units.jsonl": "outputs/units.jsonl",
    }
    assert (dest / "outputs" / "manifest.json").read_bytes() == blobs["https://storage.googleapis.com/m"]
    stored = json.loads((dest / "verified.json").read_text(encoding="utf-8"))
    assert stored["required_paths"] == verified["required_paths"]


def test_collect_reports_missing_required_after_one_refetch(built, tmp_path, monkeypatch):
    record = built[1]
    payload = {"files": [{"fileName": "outputs/manifest.json", "url": "https://storage.googleapis.com/m"}]}

    def fake_get(url, headers, timeout=120):
        return 200, {}, json.dumps(payload).encode()

    ops = make_ops(tmp_path, monkeypatch, {}, http_get=fake_get)
    ops.open_url = lambda url, headers, timeout=300: io.BytesIO(b"{}")
    seed_complete(ops, record)
    dest = tmp_path / "downloads"
    with pytest.raises(kaggle_ops.DownloadError):
        ops.collect(built[0], "astralks", dest=dest)
    stored = json.loads((dest / "verified.json").read_text(encoding="utf-8"))
    assert stored["required_ok"] is False
    assert stored["required_paths"] == {"manifest.json": "outputs/manifest.json"}


def test_collect_rejects_repeated_page_token(built, tmp_path, monkeypatch):
    record = built[1]

    def fake_get(url, headers, timeout=120):
        return 200, {}, json.dumps({"files": [], "nextPageToken": "same"}).encode()

    ops = make_ops(tmp_path, monkeypatch, {}, http_get=fake_get)
    seed_complete(ops, record)
    with pytest.raises(kaggle_ops.DownloadError):
        ops.collect(built[0], "astralks", dest=tmp_path / "outputs")


def test_collect_size_cap_removes_partial_temp(built, tmp_path, monkeypatch):
    record = built[1]
    payload = {"files": [{"fileName": "big.bin", "url": "https://storage.googleapis.com/big"}]}

    def fake_get(url, headers, timeout=120):
        return 200, {}, json.dumps(payload).encode()

    ops = make_ops(tmp_path, monkeypatch, {}, http_get=fake_get,
                   limits=kaggle_ops.Limits(files=10, per_file=10, per_run=100))
    ops.open_url = lambda url, headers, timeout=300: io.BytesIO(b"x" * 100)
    seed_complete(ops, record)
    dest = tmp_path / "outputs"
    with pytest.raises(kaggle_ops.DownloadError):
        ops.collect(built[0], "astralks", dest=dest)
    assert list(dest.glob(".part-*")) == []
    assert not (dest / "big.bin").exists()


def test_child_env_strips_all_kaggle_token_variables(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_TOKEN_ASTRALKS", TOKEN)
    monkeypatch.setenv("KAGGLE_TOKEN_FILE_ASTRALKS", str(tmp_path / "token-a"))
    monkeypatch.setenv("KAGGLE_TOKEN_OTHER", OTHER_TOKEN)
    monkeypatch.setenv("KAGGLE_TOKEN_FILE_OTHER", str(tmp_path / "token-b"))
    monkeypatch.setenv("HF_TOKEN", "hf_" + "c" * 30)
    ops = make_ops(tmp_path, monkeypatch, {})
    env, home = ops._child_env(TOKEN)
    try:
        assert env["KAGGLE_API_TOKEN"] == TOKEN
        leaked = [key for key in env if key.upper().startswith("KAGGLE_TOKEN")]
        assert leaked == []
        assert "KAGGLE_TOKEN_FILE_ASTRALKS" not in env
        assert "KAGGLE_TOKEN_FILE_OTHER" not in env
        assert env["HF_TOKEN"] == "hf_" + "c" * 30
        assert env["PYTHONIOENCODING"] == "utf-8"
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_download_rejects_hostile_or_insecure_hosts_before_write(built, tmp_path, monkeypatch):
    hostile_urls = ("https://evil.example/x",
                    "https://kaggleusercontent.com.evil.example/x",
                    "https://storage.googleapis.com.evil.example/x",
                    "http://storage.googleapis.com/x",
                    "https://www.kaggle.com:8443/x")
    for index, hostile in enumerate(hostile_urls):
        record = built[1]
        case_dir = tmp_path / f"case{index}"
        case_dir.mkdir()
        opened: list[str] = []

        def fake_get(url, headers, timeout=120, _hostile=hostile):
            return 200, {}, json.dumps({"files": [
                {"fileName": "manifest.json", "url": _hostile},
                {"fileName": "units.jsonl", "url": _hostile},
            ]}).encode()

        ops = make_ops(case_dir, monkeypatch, {}, http_get=fake_get)
        ops.open_url = lambda url, headers, timeout=300: opened.append(url)
        seed_complete(ops, record)
        dest = case_dir / "downloads"
        with pytest.raises(kaggle_ops.DownloadError):
            ops.collect(built[0], "astralks", dest=dest)
        assert opened == []
        assert list(dest.rglob("*")) == []


def test_cross_host_redirect_strips_bearer(tmp_path, monkeypatch):
    calls: list[tuple[str, dict]] = []

    def fake_open(url, headers, timeout=300):
        calls.append((url, dict(headers)))
        if len(calls) == 1:
            return FakeResponse(302, headers={
                "Location": "https://kaggleusercontent.com/blob/payload.json"})
        return FakeResponse(200, body=b"payload")

    ops = make_ops(tmp_path, monkeypatch, {})
    ops.open_url = fake_open
    target = tmp_path / "payload.json"
    written = ops.stream_to("https://www.kaggle.com/api/v1/kernels/output/file",
                            target, {"Authorization": f"Bearer {TOKEN}"}, 1024)
    assert written == 7 and target.read_bytes() == b"payload"
    assert calls[0][1]["Authorization"] == f"Bearer {TOKEN}"
    assert not [key for key in calls[1][1] if key.lower() == "authorization"]
    assert calls[1][0].startswith("https://kaggleusercontent.com/")


def test_redirect_to_hostile_host_is_rejected(tmp_path, monkeypatch):
    calls: list[str] = []

    def fake_open(url, headers, timeout=300):
        calls.append(url)
        return FakeResponse(302, headers={"Location": "https://evil.example/steal"})

    ops = make_ops(tmp_path, monkeypatch, {})
    ops.open_url = fake_open
    target = tmp_path / "payload.json"
    with pytest.raises(kaggle_ops.DownloadError):
        ops.stream_to("https://www.kaggle.com/api/v1/kernels/output/file",
                      target, {"Authorization": f"Bearer {TOKEN}"}, 1024)
    assert len(calls) == 1
    assert not target.exists()


def test_bearer_is_not_sent_to_download_hosts(tmp_path, monkeypatch):
    seen: list[dict] = []

    def fake_open(url, headers, timeout=300):
        seen.append(dict(headers))
        return FakeResponse(200, body=b"blob")

    ops = make_ops(tmp_path, monkeypatch, {})
    ops.open_url = fake_open
    target = tmp_path / "blob.bin"
    ops.stream_to("https://storage.googleapis.com/kaggle-data-set/blob.bin", target,
                  {"Authorization": f"Bearer {TOKEN}"}, 1024)
    assert seen and not [key for key in seen[0] if key.lower() == "authorization"]


def test_preflight_reports_state_and_writes_receipt(built, tmp_path, monkeypatch):
    record = built[1]
    ops = make_ops(tmp_path, monkeypatch, {"list_calls": [[]]})
    info = ops.preflight(built[0], "astralks")
    assert info["payload_hash"] == record["payload_hash"]
    assert info["identity"] == "astralks"
    assert info["other_live"] is False
    assert list((ops.run_dir(record) / "receipts").glob("*preflight*.json"))


# -- Exp 6 entrypoint + collect required contract (appended) ----------------
class TestExp6EntrypointAndCollectRequired:
    def test_custom_entrypoint_notebook_and_script(self, tmp_path):
        default_nb = tmp_path / "default-nb"
        default_record = build_kaggle.build(default_nb, account="astralks", shard=0)
        assert default_record["entrypoint"] == "bbq_jpp.runner"

        custom_nb = tmp_path / "custom-nb"
        custom_record = build_kaggle.build(
            custom_nb, account="astralks", shard=0,
            entrypoint="bbq_jpp.exp6_runner")
        assert custom_record["entrypoint"] == "bbq_jpp.exp6_runner"
        assert custom_record["payload_hash"] != default_record["payload_hash"]
        assert custom_record["slug"] == f"qj-{custom_record['payload_hash'][:12]}-s0"
        stored = json.loads((custom_nb / "build.json").read_text(encoding="utf-8"))
        assert stored["entrypoint"] == "bbq_jpp.exp6_runner"
        assert build_kaggle.verify_build(custom_nb)["payload_hash"] == custom_record["payload_hash"]
        notebook = json.loads((custom_nb / "run.ipynb").read_text(encoding="utf-8"))
        run_source = "".join(notebook["cells"][1]["source"])
        assert '"-m", "bbq_jpp.exp6_runner"' in run_source
        assert '"exp6_runner.py"' in run_source
        files_map, _, config_bytes = build_kaggle.parse_notebook(
            (custom_nb / "run.ipynb").read_bytes())
        assert custom_record["payload_hash"] == build_kaggle.compute_payload_hash(
            (custom_nb / "run.ipynb").read_bytes(), config_bytes, files_map,
            entrypoint="bbq_jpp.exp6_runner")

        default_script = tmp_path / "default-script"
        default_script_record = build_kaggle.build(
            default_script, account="astralks", shard=0, kernel_type="script")
        custom_script = tmp_path / "custom-script"
        custom_script_record = build_kaggle.build(
            custom_script, account="astralks", shard=0, kernel_type="script",
            entrypoint="bbq_jpp.exp6_runner")
        assert custom_script_record["entrypoint"] == "bbq_jpp.exp6_runner"
        assert custom_script_record["payload_hash"] != default_script_record["payload_hash"]
        assert build_kaggle.verify_build(custom_script)["payload_hash"] == \
            custom_script_record["payload_hash"]
        script_source = (custom_script / "run.py").read_text(encoding="utf-8")
        assert '"-m", "bbq_jpp.exp6_runner"' in script_source

    def test_default_build_unchanged_deterministic(self, tmp_path):
        first = tmp_path / "first"
        first_record = build_kaggle.build(first, account="astralks", shard=0)
        second = tmp_path / "second"
        second_record = build_kaggle.build(second, account="astralks", shard=0)
        # Pre-change fixture is computed in-test: building the default twice.
        assert second_record["payload_hash"] == first_record["payload_hash"]
        assert second_record["entrypoint"] == "bbq_jpp.runner"
        assert (second / "run.ipynb").read_bytes() == (first / "run.ipynb").read_bytes()
        assert build_kaggle.verify_build(second)["verified"] is True
        # Legacy three-argument hash (no entrypoint) still matches the default.
        files_map, _, config_bytes = build_kaggle.parse_notebook(
            (first / "run.ipynb").read_bytes())
        assert first_record["payload_hash"] == build_kaggle.compute_payload_hash(
            (first / "run.ipynb").read_bytes(), config_bytes, files_map)

    def test_invalid_entrypoint_rejected(self, tmp_path):
        invalid = ["", "bbq_jpp..runner", ".bbq_jpp.runner", "bbq_jpp.runner ",
                   "bbq_jpp.runner;import os", "1bbq.runner", "bbq_jpp-runner",
                   "bbq_jpp.class"]
        for index, bad in enumerate(invalid):
            out = tmp_path / f"bad-{index}"
            with pytest.raises(build_kaggle.BuildError, match="entrypoint"):
                build_kaggle.build(out, account="astralks", shard=0, entrypoint=bad)
            assert not out.exists()

    def test_verify_rejects_tampered_record_entrypoint(self, tmp_path):
        custom_nb = tmp_path / "custom-nb"
        build_kaggle.build(custom_nb, account="astralks", shard=0,
                           entrypoint="bbq_jpp.exp6_runner")
        tampered = tmp_path / "tampered-nb"
        shutil.copytree(custom_nb, tampered)
        record = json.loads((tampered / "build.json").read_text(encoding="utf-8"))
        record["entrypoint"] = "bbq_jpp.runner"
        (tampered / "build.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(build_kaggle.BuildError, match="entrypoint"):
            build_kaggle.verify_build(tampered)

        custom_script = tmp_path / "custom-script"
        build_kaggle.build(custom_script, account="astralks", shard=0,
                           kernel_type="script", entrypoint="bbq_jpp.exp6_runner")
        tampered_script = tmp_path / "tampered-script"
        shutil.copytree(custom_script, tampered_script)
        record = json.loads((tampered_script / "build.json").read_text(encoding="utf-8"))
        record["entrypoint"] = "bbq_jpp.runner"
        (tampered_script / "build.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(build_kaggle.BuildError, match="entrypoint"):
            build_kaggle.verify_build(tampered_script)

    def test_builder_cli_entrypoint(self, tmp_path, capsys):
        out = tmp_path / "cli-build"
        rc = build_kaggle.main(["build", "--account", "astralks", "--shard", "0",
                                "--out", str(out), "--entrypoint",
                                "bbq_jpp.exp6_runner"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert payload["ok"] is True
        assert payload["entrypoint"] == "bbq_jpp.exp6_runner"
        assert build_kaggle.verify_build(out)["entrypoint"] == "bbq_jpp.exp6_runner"
        notebook = json.loads((out / "run.ipynb").read_text(encoding="utf-8"))
        assert "bbq_jpp.exp6_runner" in "".join(notebook["cells"][1]["source"])

    def test_required_parser_pure(self):
        assert kaggle_ops.DEFAULT_REQUIRED_ARTIFACTS == ("manifest.json", "units.jsonl")
        assert kaggle_ops.parse_required_artifacts() == ("manifest.json", "units.jsonl")
        assert kaggle_ops.parse_required_artifacts(None) == ("manifest.json", "units.jsonl")
        assert kaggle_ops.parse_required_artifacts("a.json,b.jsonl") == ("a.json", "b.jsonl")
        assert kaggle_ops.parse_required_artifacts(
            " manifest.json , results.jsonl , subspaces.pt ") == (
            "manifest.json", "results.jsonl", "subspaces.pt")
        assert kaggle_ops.parse_required_artifacts(
            ["manifest.json", "results.jsonl"]) == ("manifest.json", "results.jsonl")
        assert kaggle_ops.parse_required_artifacts(
            ("manifest.json,results.jsonl",)) == ("manifest.json", "results.jsonl")
        assert kaggle_ops.parse_required_artifacts("outputs/manifest.json") == (
            "outputs/manifest.json",)

    def test_required_parser_rejects_invalid(self):
        for bad in ["", " , ", "a.json,,b.jsonl", "a.json,a.json", "../evil.json",
                    "/abs.json", "C:\\evil.json", "a.json/", "a.json,../x.json"]:
            with pytest.raises(ValueError):
                kaggle_ops.parse_required_artifacts(bad)
        with pytest.raises(ValueError):
            kaggle_ops.parse_required_artifacts([123])
        with pytest.raises(ValueError):
            kaggle_ops.parse_required_artifacts(123)

    def test_ops_cli_required_and_entrypoint_parsing(self):
        parser = kaggle_ops.build_parser()
        args = parser.parse_args(["collect", "--account", "astralks",
                                  "--build-dir", "build/x",
                                  "--required", "manifest.json,results.jsonl"])
        assert args.required == ("manifest.json", "results.jsonl")
        args_default = parser.parse_args(["collect", "--account", "astralks",
                                          "--build-dir", "build/x"])
        assert args_default.required is None
        assert kaggle_ops.parse_required_artifacts(args_default.required) == (
            "manifest.json", "units.jsonl")
        build_args = parser.parse_args(["build", "--account", "astralks",
                                        "--build-dir", "build/x", "--out", "build/y",
                                        "--entrypoint", "bbq_jpp.exp6_runner"])
        assert build_args.entrypoint == "bbq_jpp.exp6_runner"
        build_default = parser.parse_args(["build", "--account", "astralks",
                                           "--build-dir", "build/x", "--out", "build/y"])
        assert build_default.entrypoint == "bbq_jpp.runner"
        with pytest.raises(SystemExit):
            parser.parse_args(["collect", "--account", "astralks",
                               "--build-dir", "build/x", "--required", "../evil.json"])

    def test_collect_custom_required_records_contract(self, built, tmp_path, monkeypatch):
        record = built[1]
        blobs = {"https://storage.googleapis.com/m": b'{"complete": true}',
                 "https://storage.googleapis.com/r": b'{"r":1}\n'}
        payload = {"files": [
            {"fileName": "outputs/manifest.json", "url": "https://storage.googleapis.com/m"},
            {"fileName": "outputs/results.jsonl", "url": "https://storage.googleapis.com/r"}]}

        def fake_get(url, headers, timeout=120):
            return 200, {}, json.dumps(payload).encode()

        ops = make_ops(tmp_path, monkeypatch, {}, http_get=fake_get)
        ops.open_url = lambda url, headers, timeout=300: io.BytesIO(blobs[url])
        seed_complete(ops, record)
        dest = tmp_path / "downloads"
        verified = ops.collect(built[0], "astralks", dest=dest,
                               required="manifest.json,results.jsonl")
        assert verified["required"] == ["manifest.json", "results.jsonl"]
        assert verified["required_ok"] is True
        assert verified["required_paths"] == {
            "manifest.json": "outputs/manifest.json",
            "results.jsonl": "outputs/results.jsonl"}
        stored = json.loads((dest / "verified.json").read_text(encoding="utf-8"))
        assert stored["required"] == ["manifest.json", "results.jsonl"]
        state = json.loads(ops.state_path(record).read_text(encoding="utf-8"))
        assert state["collect_required"] == ["manifest.json", "results.jsonl"]
        receipts = [json.loads(path.read_text(encoding="utf-8"))
                    for path in (ops.run_dir(record) / "receipts").glob("*collect*.json")]
        assert any(receipt.get("required") == ["manifest.json", "results.jsonl"]
                   for receipt in receipts)

    def test_collect_custom_required_missing_records_contract(
            self, built, tmp_path, monkeypatch):
        record = built[1]
        payload = {"files": [
            {"fileName": "manifest.json", "url": "https://storage.googleapis.com/m"}]}

        def fake_get(url, headers, timeout=120):
            return 200, {}, json.dumps(payload).encode()

        ops = make_ops(tmp_path, monkeypatch, {}, http_get=fake_get)
        ops.open_url = lambda url, headers, timeout=300: io.BytesIO(b"{}")
        seed_complete(ops, record)
        dest = tmp_path / "downloads"
        with pytest.raises(kaggle_ops.DownloadError, match="missing_required"):
            ops.collect(built[0], "astralks", dest=dest,
                        required=["manifest.json", "subspaces.pt"])
        stored = json.loads((dest / "verified.json").read_text(encoding="utf-8"))
        assert stored["required"] == ["manifest.json", "subspaces.pt"]
        assert stored["required_ok"] is False
        state = json.loads(ops.state_path(record).read_text(encoding="utf-8"))
        assert state["collect_required"] == ["manifest.json", "subspaces.pt"]


# -- Entrypoint harness-presence fail-closed + Exp-6 collect set (appended) --
# SYNTHESIS-FREEZE §9.15 / r3-r8-kaggle MAJOR-1: build() and both verify paths
# must reject an entrypoint whose dotted module maps to no harvested file
# (src/<dotted path>.py not in the harness map). p10-f5-review MAJOR-1 then
# required more than presence: the harvested file must also carry a
# ``__main__`` guard, so present-but-non-runnable modules such as
# bbq_jpp.config / bbq_jpp.__init__ are now rejected fail-closed.
class TestEntrypointHarnessPresence:
    def test_build_rejects_entrypoint_missing_from_harness(self, tmp_path):
        for index, bad in enumerate(
                ["bbq_jpp.nope_missing", "os", "bbq_jpp.exp6_runner_missing"]):
            out = tmp_path / f"missing-{index}"
            with pytest.raises(build_kaggle.BuildError, match="entrypoint"):
                build_kaggle.build(out, account="astralks", shard=0, entrypoint=bad)
            assert not out.exists()
            script_out = tmp_path / f"missing-script-{index}"
            with pytest.raises(build_kaggle.BuildError, match="entrypoint"):
                build_kaggle.build(script_out, account="astralks", shard=0,
                                   kernel_type="script", entrypoint=bad)
            assert not script_out.exists()

    def test_build_config_entrypoint_rejected_no_main_guard(self, tmp_path):
        # Rationale changed (p10-f5-review MAJOR-1): bbq_jpp.config IS
        # harvested (src/bbq_jpp/config.py exists), so the old presence-only
        # check let it build+verify and then silently no-op under
        # ``python -m bbq_jpp.config`` on Kaggle. Presence now also requires
        # a ``__main__`` guard in the harvested bytes, so this expectation is
        # inverted: config-as-entrypoint is rejected fail-closed, for both
        # kernel types, before anything is written.
        for kernel_type in ("notebook", "script"):
            out = tmp_path / f"config-entrypoint-{kernel_type}"
            with pytest.raises(build_kaggle.BuildError, match="__main__"):
                build_kaggle.build(out, account="astralks", shard=0,
                                   kernel_type=kernel_type,
                                   entrypoint="bbq_jpp.config")
            assert not out.exists()

    def test_exp6_runner_entrypoint_present_and_recorded(self, tmp_path):
        out = tmp_path / "exp6-nb"
        record = build_kaggle.build(out, account="astralks", shard=0,
                                    entrypoint="bbq_jpp.exp6_runner")
        assert record["entrypoint_harness_path"] == "src/bbq_jpp/exp6_runner.py"
        assert "src/bbq_jpp/exp6_runner.py" in record["harness"]
        stored = json.loads((out / "build.json").read_text(encoding="utf-8"))
        assert stored["entrypoint_harness_path"] == "src/bbq_jpp/exp6_runner.py"
        verified = build_kaggle.verify_build(out)
        assert verified["entrypoint"] == "bbq_jpp.exp6_runner"
        assert verified["entrypoint_harness_path"] == "src/bbq_jpp/exp6_runner.py"
        assert build_kaggle.entrypoint_harness_path("bbq_jpp.exp6_runner") == \
            "src/bbq_jpp/exp6_runner.py"

    def test_default_harness_path_and_hash_formula_unchanged(self, tmp_path):
        first = tmp_path / "first"
        first_record = build_kaggle.build(first, account="astralks", shard=0)
        second = tmp_path / "second"
        second_record = build_kaggle.build(second, account="astralks", shard=0)
        assert first_record["entrypoint_harness_path"] == "src/bbq_jpp/runner.py"
        assert second_record["entrypoint_harness_path"] == "src/bbq_jpp/runner.py"
        # Presence check adds no hash input for the default: twice-deterministic
        # and the legacy 3-argument recomputation still matches (existing test).
        assert second_record["payload_hash"] == first_record["payload_hash"]
        assert (second / "run.ipynb").read_bytes() == (first / "run.ipynb").read_bytes()
        files_map, _, config_bytes = build_kaggle.parse_notebook(
            (first / "run.ipynb").read_bytes())
        assert first_record["payload_hash"] == build_kaggle.compute_payload_hash(
            (first / "run.ipynb").read_bytes(), config_bytes, files_map)
        assert build_kaggle.verify_build(first)["entrypoint_harness_path"] == \
            "src/bbq_jpp/runner.py"

    def test_verify_rejects_build_json_entrypoint_tampered_to_missing(self, tmp_path):
        nb = tmp_path / "nb"
        build_kaggle.build(nb, account="astralks", shard=0,
                           entrypoint="bbq_jpp.exp6_runner")
        tampered = tmp_path / "nb-tampered"
        shutil.copytree(nb, tampered)
        record = json.loads((tampered / "build.json").read_text(encoding="utf-8"))
        record["entrypoint"] = "bbq_jpp.nope_missing"
        (tampered / "build.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(build_kaggle.BuildError, match="entrypoint"):
            build_kaggle.verify_build(tampered)

        script = tmp_path / "script"
        build_kaggle.build(script, account="astralks", shard=0, kernel_type="script",
                           entrypoint="bbq_jpp.exp6_runner")
        tampered_script = tmp_path / "script-tampered"
        shutil.copytree(script, tampered_script)
        record = json.loads((tampered_script / "build.json").read_text(encoding="utf-8"))
        record["entrypoint"] = "os"
        (tampered_script / "build.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(build_kaggle.BuildError, match="entrypoint"):
            build_kaggle.verify_build(tampered_script)

    def test_verify_rejects_fully_resigned_script_with_missing_entrypoint(
            self, tmp_path):
        # Strong case: embedded -m target, every digest, slug and title are
        # re-signed to agree with the missing module, so only the harness
        # presence gate can reject this payload.
        out = tmp_path / "resigned"
        build_kaggle.build(out, account="astralks", shard=0, kernel_type="script",
                           entrypoint="bbq_jpp.exp6_runner")
        source_bytes = (out / "run.py").read_bytes()
        resigned_bytes = source_bytes.replace(b'"bbq_jpp.exp6_runner"',
                                              b'"bbq_jpp.nope_missing"')
        assert resigned_bytes != source_bytes
        (out / "run.py").write_bytes(resigned_bytes)
        script_bytes = (out / "run.py").read_bytes()
        record = json.loads((out / "build.json").read_text(encoding="utf-8"))
        record["entrypoint"] = "bbq_jpp.nope_missing"
        record["entrypoint_harness_path"] = "src/bbq_jpp/nope_missing.py"
        config_bytes = (out / "config.json").read_bytes()
        payload_hash = build_kaggle.compute_payload_hash(
            script_bytes, config_bytes, record["harness"],
            entrypoint="bbq_jpp.nope_missing")
        shard = record.get("shard")
        suffix = f"-s{shard}" if shard is not None else ""
        record["payload_hash"] = payload_hash
        record["slug"] = f"qj-{payload_hash[:12]}{suffix}"
        record["kernel_ref"] = f"{record['account']}/{record['slug']}"
        record["title"] = f"qj-{payload_hash[:12]}{suffix}"
        record["files"]["run.py"] = sha256(script_bytes)
        record["script_bytes"] = len(script_bytes)
        metadata = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))
        metadata["title"] = record["title"]
        metadata["id"] = record["kernel_ref"]
        metadata_bytes = (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode()
        (out / "kernel-metadata.json").write_bytes(metadata_bytes)
        record["files"]["kernel-metadata.json"] = sha256(metadata_bytes)
        (out / "build.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(build_kaggle.BuildError, match="harness"):
            build_kaggle.verify_build(out)

    def test_verify_rejects_tampered_entrypoint_harness_path(self, tmp_path):
        out = tmp_path / "path-tampered"
        build_kaggle.build(out, account="astralks", shard=0)
        record = json.loads((out / "build.json").read_text(encoding="utf-8"))
        record["entrypoint_harness_path"] = "src/bbq_jpp/exp6_runner.py"
        (out / "build.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(build_kaggle.BuildError, match="entrypoint_harness_path"):
            build_kaggle.verify_build(out)

    def test_collect_exp6_required_set_validates_when_present(
            self, built, tmp_path, monkeypatch):
        # Exp-6 contract via the existing --required plumbing (no Kaggle
        # contact: fake_get/open_url injected exactly as in the collect tests).
        assert kaggle_ops.parse_required_artifacts(
            "manifest_exp6.json,results.jsonl") == (
            "manifest_exp6.json", "results.jsonl")
        record = built[1]
        blobs = {"https://storage.googleapis.com/me": b'{"complete": true}',
                 "https://storage.googleapis.com/r": b'{"r":1}\n'}
        payload = {"files": [
            {"fileName": "outputs/manifest_exp6.json",
             "url": "https://storage.googleapis.com/me"},
            {"fileName": "outputs/results.jsonl",
             "url": "https://storage.googleapis.com/r"}]}

        def fake_get(url, headers, timeout=120):
            return 200, {}, json.dumps(payload).encode()

        ops = make_ops(tmp_path, monkeypatch, {}, http_get=fake_get)
        ops.open_url = lambda url, headers, timeout=300: io.BytesIO(blobs[url])
        seed_complete(ops, record)
        dest = tmp_path / "downloads"
        verified = ops.collect(built[0], "astralks", dest=dest,
                               required="manifest_exp6.json,results.jsonl")
        assert verified["required"] == ["manifest_exp6.json", "results.jsonl"]
        assert verified["required_ok"] is True
        assert verified["required_paths"] == {
            "manifest_exp6.json": "outputs/manifest_exp6.json",
            "results.jsonl": "outputs/results.jsonl"}
        assert (dest / "outputs" / "manifest_exp6.json").read_bytes() == \
            blobs["https://storage.googleapis.com/me"]
        stored = json.loads((dest / "verified.json").read_text(encoding="utf-8"))
        assert stored["required"] == ["manifest_exp6.json", "results.jsonl"]
        assert stored["required_ok"] is True


# -- Exp6 config branch + entrypoint __main__ guard (appended) ---------------
# p11-f5-review2 C1: the builder rejected config.exp6.json via the pilot
# validator even for --entrypoint bbq_jpp.exp6_runner. The non-default
# branch now validates only the canonical pilot pins leniently. p10 MAJOR-1:
# presence in the harvested harness is not enough -- the entrypoint file
# must carry a __main__ guard. All builds here are local/temp (no Kaggle).


def _normalized_build_config_bytes(config: dict) -> bytes:
    normalized = dict(config)
    normalized["output_dir"] = build_kaggle.KAGGLE_WORKING + "/outputs"
    normalized["cache_dir"] = build_kaggle.KAGGLE_CACHE
    return (json.dumps(normalized, indent=2, sort_keys=True) + "\n").encode("utf-8")


class TestExp6ConfigBranchAndMainGuard:
    @pytest.mark.parametrize("account", ["astralks", "asura212"])
    @pytest.mark.parametrize("kernel_type", ["notebook", "script"])
    def test_exp6_config_builds_both_accounts_both_kernels(
            self, tmp_path, account, kernel_type):
        exp6_path = REPO / "config.exp6.json"
        source = json.loads(exp6_path.read_text(encoding="utf-8"))
        out = tmp_path / f"exp6-{account}-{kernel_type}"
        record = build_kaggle.build(
            out, account=account, shard=0, config_path=exp6_path,
            kernel_type=kernel_type, entrypoint="bbq_jpp.exp6_runner")
        assert record["entrypoint"] == "bbq_jpp.exp6_runner"
        assert record["config_kind"] == "exp6"
        assert record["entrypoint_harness_path"] == "src/bbq_jpp/exp6_runner.py"
        verified = build_kaggle.verify_build(out)
        assert verified["verified"] is True
        assert verified["payload_hash"] == record["payload_hash"]
        assert verified["config_kind"] == "exp6"
        stored = json.loads((out / "build.json").read_text(encoding="utf-8"))
        assert stored["config_kind"] == "exp6"
        assert stored["account"] == account
        sibling = (out / "config.json").read_bytes()
        if kernel_type == "notebook":
            _, _, embedded = build_kaggle.parse_notebook(
                (out / "run.ipynb").read_bytes())
        else:
            _, _, embedded = build_kaggle.parse_script(
                (out / "run.py").read_bytes())
        assert embedded == sibling
        assert record["embedded_config_sha256"] == sha256(sibling)
        # Builder contract (pilot included): embedded bytes are the sorted,
        # indent-2 normalization with Kaggle dirs forced, so the embedded
        # sha equals the sha of that normalization of config.exp6.json --
        # not the raw (unsorted) file bytes. Parsed content is identical
        # because config.exp6.json already carries the canonical dirs.
        normalized = _normalized_build_config_bytes(source)
        assert embedded == normalized
        assert sha256(embedded) == sha256(normalized)
        assert json.loads(embedded) == source

    @pytest.mark.parametrize("config_arg", ["example", "none"])
    def test_pilot_config_with_exp6_entrypoint_builds_runner_defaults(
            self, tmp_path, config_arg):
        # Documented choice: ALLOW. A pilot config (explicit
        # config.example.json, or no --config, meaning DEFAULT_CONFIG) with
        # the exp6 entrypoint builds under the lenient pin check and embeds
        # the normalized pilot example; the exp6 runner overlays its own
        # defaults at runtime. config_kind tracks the validation
        # branch/entrypoint, so it reads "exp6" here even though the
        # embedded bytes are pilot-shaped.
        config_path = REPO / "config.example.json" if config_arg == "example" \
            else None
        out = tmp_path / f"pilotcfg-exp6-{config_arg}"
        record = build_kaggle.build(
            out, account="astralks", shard=0, config_path=config_path,
            entrypoint="bbq_jpp.exp6_runner")
        assert record["entrypoint"] == "bbq_jpp.exp6_runner"
        assert record["config_kind"] == "exp6"
        assert build_kaggle.verify_build(out)["payload_hash"] == \
            record["payload_hash"]
        sibling = (out / "config.json").read_bytes()
        _, _, embedded = build_kaggle.parse_notebook(
            (out / "run.ipynb").read_bytes())
        assert embedded == sibling
        pilot_source = json.loads(
            (REPO / "config.example.json").read_text(encoding="utf-8"))
        assert sibling == _normalized_build_config_bytes(pilot_source)
        assert json.loads(sibling) == pilot_source

    def test_exp6_config_tampered_pin_rejected(self, tmp_path):
        source = json.loads(
            (REPO / "config.exp6.json").read_text(encoding="utf-8"))

        def tamper_lens(config):
            config["lens_sha256"]["J"] = "0" * 64

        def tamper_tokenizer(config):
            config["tokenizer_sha256"] = "0" * 64

        for label, mutate, pattern in (
                ("lens", tamper_lens, "lens_sha256"),
                ("tokenizer", tamper_tokenizer, "tokenizer_sha256")):
            config = json.loads(json.dumps(source))
            mutate(config)
            config_path = tmp_path / f"tampered-{label}.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            out = tmp_path / f"tampered-{label}-build"
            with pytest.raises(build_kaggle.BuildError, match=pattern):
                build_kaggle.build(
                    out, account="astralks", shard=0, config_path=config_path,
                    entrypoint="bbq_jpp.exp6_runner")
            assert not out.exists()

        # Pilot branch unchanged: the exp6 file under the default entrypoint
        # still fails the strict pilot validator (no lenient acceptance).
        pilot_out = tmp_path / "exp6cfg-pilot-build"
        with pytest.raises(build_kaggle.BuildError,
                           match="missing config keys"):
            build_kaggle.build(
                pilot_out, account="astralks", shard=0,
                config_path=REPO / "config.exp6.json")
        assert not pilot_out.exists()

    def test_init_entrypoint_rejected_no_main_guard(self, tmp_path):
        # bbq_jpp.__init__ is harvested (src/bbq_jpp/__init__.py) but carries
        # no __main__ guard, so `python -m bbq_jpp.__init__` would no-op.
        for kernel_type in ("notebook", "script"):
            out = tmp_path / f"init-entrypoint-{kernel_type}"
            with pytest.raises(build_kaggle.BuildError, match="__main__"):
                build_kaggle.build(out, account="astralks", shard=0,
                                   kernel_type=kernel_type,
                                   entrypoint="bbq_jpp.__init__")
            assert not out.exists()

    def test_default_build_config_kind_pilot_hash_unchanged(self, built):
        out, record = built
        assert record["entrypoint"] == "bbq_jpp.runner"
        assert record["config_kind"] == "pilot"
        stored = json.loads((out / "build.json").read_text(encoding="utf-8"))
        assert stored["config_kind"] == "pilot"
        # config_kind is recorded outside the payload hash: the legacy
        # three-argument recomputation (default entrypoint) still matches.
        files_map, _, config_bytes = build_kaggle.parse_notebook(
            (out / "run.ipynb").read_bytes())
        assert record["payload_hash"] == build_kaggle.compute_payload_hash(
            (out / "run.ipynb").read_bytes(), config_bytes, files_map)
        verified = build_kaggle.verify_build(out)
        assert verified["config_kind"] == "pilot"


# -- RV4: AST __main__ guard + verify-time config revalidation (appended) -----
# MAJOR-1: comment/string mentions of __main__ must not pass the entrypoint
# gate. MAJOR-2: verify_build must re-validate the EMBEDDED config, so a
# fully re-signed wrong-pin / unfrozen config still fails; the exp6 build
# branch must fail before render on frozen-count violations. Local only.

def _resign_notebook_config(out: Path, config: dict) -> None:
    """Rewrite embedded+sibling config and every digest/hash/slug/title."""
    config_bytes = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out / "config.json").write_bytes(config_bytes)
    notebook = json.loads((out / "run.ipynb").read_text(encoding="utf-8"))
    run_source = "".join(notebook["cells"][1].get("source") or [])
    new_run, count = build_kaggle.CONFIG_RE.subn(
        lambda _m: 'CONFIG_TEXT = r"""' + config_bytes.decode("utf-8") + '"""',
        run_source, count=1)
    assert count == 1
    notebook["cells"][1]["source"] = new_run.splitlines(keepends=True)
    notebook_bytes = (json.dumps(notebook, indent=1, sort_keys=True) + "\n").encode("utf-8")
    (out / "run.ipynb").write_bytes(notebook_bytes)
    files_map, _, embedded = build_kaggle.parse_notebook(notebook_bytes)
    assert embedded == config_bytes
    record = json.loads((out / "build.json").read_text(encoding="utf-8"))
    entrypoint = record.get("entrypoint", build_kaggle.DEFAULT_ENTRYPOINT)
    payload_hash = build_kaggle.compute_payload_hash(
        notebook_bytes, config_bytes, files_map, entrypoint=entrypoint)
    suffix = f"-s{record['shard']}" if record.get("shard") is not None else ""
    record["payload_hash"] = payload_hash
    record["slug"] = f"qj-{payload_hash[:12]}{suffix}"
    record["kernel_ref"] = f"{record['account']}/{record['slug']}"
    record["title"] = record["slug"]
    record["embedded_config_sha256"] = sha256(config_bytes)
    record["notebook_bytes"] = len(notebook_bytes)
    record["files"]["run.ipynb"] = sha256(notebook_bytes)
    record["files"]["config.json"] = sha256(config_bytes)
    metadata = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))
    metadata["title"] = record["title"]
    metadata["id"] = record["kernel_ref"]
    metadata_bytes = (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out / "kernel-metadata.json").write_bytes(metadata_bytes)
    record["files"]["kernel-metadata.json"] = sha256(metadata_bytes)
    (out / "build.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _resign_script_config(out: Path, config: dict) -> None:
    """Rewrite embedded+sibling config and every digest/hash/slug/title."""
    config_bytes = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out / "config.json").write_bytes(config_bytes)
    source = (out / "run.py").read_text(encoding="utf-8")
    new_source, count = re.subn(
        r'CONFIG_JSON = r""".*?"""',
        lambda _m: 'CONFIG_JSON = r"""' + config_bytes.decode("utf-8") + '"""',
        source, count=1, flags=re.S)
    assert count == 1
    script_bytes = new_source.encode("utf-8")
    (out / "run.py").write_bytes(script_bytes)
    files_map, _, embedded = build_kaggle.parse_script(script_bytes)
    assert embedded == config_bytes
    record = json.loads((out / "build.json").read_text(encoding="utf-8"))
    entrypoint = record.get("entrypoint", build_kaggle.DEFAULT_ENTRYPOINT)
    payload_hash = build_kaggle.compute_payload_hash(
        script_bytes, config_bytes, files_map, entrypoint=entrypoint)
    suffix = f"-s{record['shard']}" if record.get("shard") is not None else ""
    record["payload_hash"] = payload_hash
    record["slug"] = f"qj-{payload_hash[:12]}{suffix}"
    record["kernel_ref"] = f"{record['account']}/{record['slug']}"
    record["title"] = record["slug"]
    record["embedded_config_sha256"] = sha256(config_bytes)
    record["script_bytes"] = len(script_bytes)
    record["files"]["run.py"] = sha256(script_bytes)
    record["files"]["config.json"] = sha256(config_bytes)
    metadata = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))
    metadata["title"] = record["title"]
    metadata["id"] = record["kernel_ref"]
    metadata_bytes = (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out / "kernel-metadata.json").write_bytes(metadata_bytes)
    record["files"]["kernel-metadata.json"] = sha256(metadata_bytes)
    (out / "build.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class TestRv4MainGuardAndConfigRevalidation:
    def test_main_guard_helper_is_ast_top_level_eq_only(self):
        has_guard = build_kaggle._entrypoint_has_main_guard
        assert has_guard(b'if __name__ == "__main__":\n    main()\n') is True
        # Either operand order counts (single Eq only).
        assert has_guard(b"if '__main__' == __name__:\n    main()\n") is True
        # Comment / string / dead-code fakes do not count.
        assert has_guard(b"# __main__ entry goes here\ndef main():\n    pass\n") is False
        assert has_guard(b'MARKER = "__main__"\n') is False
        assert has_guard(b'if False:\n    print("__main__")\n') is False
        # Nested (non-top-level), non-Eq, empty and unparseable do not count.
        assert has_guard(
            b'def f():\n    if __name__ == "__main__":\n        pass\n') is False
        assert has_guard(b'if __name__ != "__main__":\n    pass\n') is False
        assert has_guard(b"") is False
        assert has_guard(b"def broken(:\n") is False

    def test_build_rejects_comment_only_main_fake_runner(self, tmp_path):
        root = tmp_path / "fakeroot"
        package = root / "src" / "bbq_jpp"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
        (package / "fake_runner.py").write_text(
            "# NOTE: __main__ entry goes here\n\ndef main():\n    pass\n",
            encoding="utf-8")
        shutil.copy(REPO / "src" / "bbq_jpp" / "config.py", package / "config.py")
        shutil.copy(REPO / "pyproject.toml", root / "pyproject.toml")
        shutil.copy(REPO / "requirements.txt", root / "requirements.txt")
        shutil.copytree(REPO / "notebooks", root / "notebooks")
        for kernel_type in ("notebook", "script"):
            out = tmp_path / f"fake-{kernel_type}"
            with pytest.raises(build_kaggle.BuildError, match="__main__"):
                build_kaggle.build(
                    out, account="astralks", shard=0, root=root,
                    kernel_type=kernel_type, entrypoint="bbq_jpp.fake_runner")
            assert not out.exists()

    @pytest.mark.parametrize("kernel_type", ["notebook", "script"])
    def test_verify_rejects_resigned_pilot_primary_layer_99(
            self, tmp_path, kernel_type):
        out = tmp_path / f"pilot-{kernel_type}"
        build_kaggle.build(out, account="astralks", shard=0,
                           kernel_type=kernel_type)
        assert build_kaggle.verify_build(out)["verified"] is True
        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        config["primary_layer"] = 99
        if kernel_type == "notebook":
            _resign_notebook_config(out, config)
        else:
            _resign_script_config(out, config)
        with pytest.raises(build_kaggle.BuildError, match="primary_layer"):
            build_kaggle.verify_build(out)

    def test_verify_rejects_resigned_pilot_wrong_lens_pin(self, tmp_path):
        out = tmp_path / "pilot-lens"
        build_kaggle.build(out, account="astralks", shard=0)
        assert build_kaggle.verify_build(out)["verified"] is True
        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        config["lens_sha256"]["J"] = "0" * 64
        _resign_notebook_config(out, config)
        with pytest.raises(build_kaggle.BuildError, match="lens_sha256"):
            build_kaggle.verify_build(out)

    def test_build_rejects_exp6_eval_pairs_1(self, tmp_path):
        source = json.loads(
            (REPO / "config.exp6.json").read_text(encoding="utf-8"))
        source["eval_pairs"] = 1
        config_path = tmp_path / "exp6-eval1.json"
        config_path.write_text(json.dumps(source), encoding="utf-8")
        out = tmp_path / "exp6-eval1-build"
        with pytest.raises(build_kaggle.BuildError, match="eval_pairs"):
            build_kaggle.build(
                out, account="astralks", shard=0, config_path=config_path,
                entrypoint="bbq_jpp.exp6_runner")
        assert not out.exists()

    @pytest.mark.parametrize("kernel_type", ["notebook", "script"])
    def test_verify_rejects_resigned_exp6_wrong_lens_pin(
            self, tmp_path, kernel_type):
        out = tmp_path / f"exp6-lens-{kernel_type}"
        build_kaggle.build(
            out, account="astralks", shard=0,
            config_path=REPO / "config.exp6.json", kernel_type=kernel_type,
            entrypoint="bbq_jpp.exp6_runner")
        # Control: a valid exp6 build still passes verify untouched.
        assert build_kaggle.verify_build(out)["verified"] is True
        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        config["lens_sha256"]["J"] = "0" * 64
        if kernel_type == "notebook":
            _resign_notebook_config(out, config)
        else:
            _resign_script_config(out, config)
        with pytest.raises(build_kaggle.BuildError, match="lens_sha256"):
            build_kaggle.verify_build(out)


# -- A15: builder exp6 freeze parity with the runner (appended) ----------------
# The builder helper must enforce the same exact contract as
# exp6_runner.parse_exp6_config: ks == [1, 2, 4, 8, 16] exactly,
# epochs == 25, restarts == 2, utility_items == 128 (when present), and
# steps_per_fit absent/None. Absent keys are OK (runner defaults).
# Freeze amendments v1.3 §11 (train 512->256) then v1.5 §13:
# train_pairs_cap == 192, epochs == 25, restarts == 2.

def _exp6_source_config() -> dict:
    return json.loads((REPO / "config.exp6.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("key,value", [
    ("ks", [1]),
    ("ks", []),
    ("ks", [1, 2, 4, 8]),
    ("ks", [16, 8, 4, 2, 1]),
    ("ks", [1, 2, 4, 8, 16, 16]),
    ("epochs", 30),
    ("epochs", 50),  # v1.3: old pre-amendment value rejected
    ("train_pairs_cap", 512),  # v1.3: old pre-amendment cap rejected
    ("train_pairs_cap", 128),
    ("restarts", 1),
    ("utility_items", 1),
    ("steps_per_fit", 10),
])
def test_exp6_builder_rejects_unfrozen_values(key, value):
    config = _exp6_source_config()
    config[key] = value
    with pytest.raises(build_kaggle.BuildError, match=key):
        build_kaggle._validate_exp6_config_pins(config)


def test_exp6_builder_absent_frozen_keys_ok():
    source = _exp6_source_config()
    # Valid frozen config (incl. steps_per_fit=null) passes untouched.
    build_kaggle._validate_exp6_config_pins(json.loads(json.dumps(source)))
    # Absent keys fall back to the runner defaults, so absence is OK;
    # this also keeps a pilot-shaped payload buildable under the exp6
    # entrypoint (runner overlays its defaults at runtime).
    for absent_keys in (
            ("ks",), ("epochs",), ("restarts",), ("utility_items",),
            ("steps_per_fit",),
            ("ks", "epochs", "restarts", "utility_items", "steps_per_fit")):
        config = _exp6_source_config()
        for key in absent_keys:
            del config[key]
        build_kaggle._validate_exp6_config_pins(config)
    # steps_per_fit explicitly null is the frozen form.
    config = _exp6_source_config()
    config["steps_per_fit"] = None
    build_kaggle._validate_exp6_config_pins(config)


def test_build_rejects_exp6_epochs_50_old_v13_value(tmp_path):
    source = _exp6_source_config()
    source["epochs"] = 50
    config_path = tmp_path / "exp6-epochs50.json"
    config_path.write_text(json.dumps(source), encoding="utf-8")
    out = tmp_path / "exp6-epochs50-build"
    with pytest.raises(build_kaggle.BuildError, match="epochs"):
        build_kaggle.build(
            out, account="astralks", shard=0, config_path=config_path,
            entrypoint="bbq_jpp.exp6_runner")
    assert not out.exists()


def test_verify_rejects_resigned_exp6_utility_items_1(tmp_path):
    out = tmp_path / "exp6-utility1"
    build_kaggle.build(
        out, account="astralks", shard=0,
        config_path=REPO / "config.exp6.json",
        entrypoint="bbq_jpp.exp6_runner")
    assert build_kaggle.verify_build(out)["verified"] is True
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    config["utility_items"] = 1
    _resign_notebook_config(out, config)
    with pytest.raises(build_kaggle.BuildError, match="utility_items"):
        build_kaggle.verify_build(out)


def test_exp6_v15_budget_values_in_source_config():
    # Freeze amendments v1.3 §11 then v1.5 §13: config.exp6.json carries
    # the v1.5 budget (train cap 192, epochs 25, restarts 2) and the
    # builder freezes accept exactly those values while rejecting the
    # old 512/256 train caps, epochs 50, and restarts 3.
    source = _exp6_source_config()
    assert source["train_pairs_cap"] == 192
    assert source["epochs"] == 25
    assert source["restarts"] == 2
    build_kaggle._validate_exp6_config_pins(source)
    for key, old_value in (
        ("train_pairs_cap", 512), ("train_pairs_cap", 256),
        ("epochs", 50), ("restarts", 3),
    ):
        config = json.loads(json.dumps(source))
        config[key] = old_value
        with pytest.raises(build_kaggle.BuildError, match=key):
            build_kaggle._validate_exp6_config_pins(config)


def test_exp6_builder_v15_rejects_restarts3_and_train256():
    # Freeze v1.5 §13 (appended): builder asserts restarts==2 and
    # train_pairs_cap==192; the v1.3 values (3 / 256) are now rejected.
    source = _exp6_source_config()
    assert source["restarts"] == 2 and source["train_pairs_cap"] == 192
    build_kaggle._validate_exp6_config_pins(json.loads(json.dumps(source)))
    for key, old_value in (("restarts", 3), ("train_pairs_cap", 256)):
        config = json.loads(json.dumps(source))
        config[key] = old_value
        with pytest.raises(build_kaggle.BuildError, match=key):
            build_kaggle._validate_exp6_config_pins(config)
