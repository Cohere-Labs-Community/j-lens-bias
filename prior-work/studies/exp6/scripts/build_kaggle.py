#!/usr/bin/env python
"""Build a self-contained, statically checked Kaggle notebook payload.

The payload directory contains exactly:

    run.ipynb             two-cell notebook with an embedded, hash-pinned package
    config.json           validated pilot config (Kaggle paths)
    kernel-metadata.json  private, GPU, internet; no machine_shape/accelerator/docker_image
    build.json            content hash, per-file hashes, harness hash map

`verify_build()` re-derives every hash from the bytes on disk, so a build directory
can be checked immediately before a push. Nothing here contacts Kaggle and nothing
here reads or writes a credential.

Usage:
    python scripts/build_kaggle.py build --account astralks --shard 0 \
        --out build/kaggle/qj-s0 [--config config.json] [--force]
    python scripts/build_kaggle.py verify --build-dir build/kaggle/qj-s0
"""

from __future__ import annotations

import argparse
import ast
import base64
import copy
import gzip
import hashlib
import io
import json
import keyword
import os
import re
import shutil
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

SCHEMA = "bbq-jpp-kaggle-payload/1"
SCRIPT_SCHEMA = "bbq-jpp-kaggle-script/1"
NOTEBOOK_NAME = "run.ipynb"
SCRIPT_NAME = "run.py"
CONFIG_NAME = "config.json"
METADATA_NAME = "kernel-metadata.json"
BUILD_RECORD = "build.json"
RUNTIME_REQUIREMENTS = "requirements-runtime.txt"
TEMPLATE_DIR = "notebooks"
UNPACK_TEMPLATE = "unpack_cell.py"
RUN_TEMPLATE = "run_cell.py"

MAX_NOTEBOOK_BYTES = 950_000
DEFAULT_ENTRYPOINT = "bbq_jpp.runner"
ENTRYPOINT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
EMBEDDED_ENTRYPOINT_RE = re.compile(
    r'"-m"\s*,\s*"([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"'
)
KAGGLE_WORKING = "/kaggle/working"
KAGGLE_CACHE = "/kaggle/temp/cache"
KERNELSPEC = {"display_name": "Python 3", "language": "python", "name": "python3"}
FORBIDDEN_METADATA_KEYS = ("machine_shape", "accelerator", "docker_image", "enable_tpu")
REQUIRED_RUNTIME_PIN = "transformers==5.11.0"
RUNTIME_ALLOW_PREFIXES = (
    "transformers",
    "tokenizers",
    "huggingface-hub",
    "accelerate",
    "safetensors",
    "pillow",
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
)

SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"xox[abprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"KAGGLE_(?:API_TOKEN|KEY)\s*[=:]\s*['\"]?[A-Za-z0-9]"),
    re.compile(r"HF_TOKEN\s*=\s*['\"][^'\"]{8,}['\"]"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)

B64_RE = re.compile(r"HARNESS_B64 = \(\n((?:[ \t]*\"[A-Za-z0-9+/=]+\",?\n)+)\)")
FILES_RE = re.compile(r'FILE_HASHES = json\.loads\(r"""(.*?)"""\)', re.S)
CONFIG_RE = re.compile(r'CONFIG_TEXT = r"""(.*?)"""', re.S)


class BuildError(Exception):
    """A payload cannot be built or verified."""


class SecretLiteralError(BuildError):
    """A credential-shaped literal was found in payload bytes."""


def validate_entrypoint(entrypoint: str = DEFAULT_ENTRYPOINT) -> str:
    """Return a dotted-identifier module path or raise BuildError."""
    if not isinstance(entrypoint, str) or not ENTRYPOINT_RE.fullmatch(entrypoint or ""):
        raise BuildError(f"invalid entrypoint module: {entrypoint!r}")
    if any(keyword.iskeyword(part) for part in entrypoint.split(".")):
        raise BuildError(f"invalid entrypoint module: {entrypoint!r}")
    return entrypoint


def _entrypoint_source_rel(entrypoint: str) -> str:
    """Posix payload path for a dotted module (bbq_jpp.exp6_runner -> src/.../*.py)."""
    parts = validate_entrypoint(entrypoint).split(".")
    return "src/" + "/".join(parts) + ".py"


def entrypoint_harness_path(entrypoint: str) -> str:
    """Posix harness path ``entrypoint`` must occupy (presence + guard check)."""
    return _entrypoint_source_rel(entrypoint)


def _tar_member_contents(tar_bytes: bytes, names) -> dict[str, bytes]:
    """Read the named members of a harness tar (missing members are omitted)."""
    wanted = set(names)
    out: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        for member in tar.getmembers():
            if member.name in wanted and member.isfile():
                extracted = tar.extractfile(member)
                if extracted is not None:
                    out[member.name] = extracted.read()
    return out


def _entrypoint_has_main_guard(harness_bytes: bytes) -> bool:
    """True iff ``harness_bytes`` parses to a top-level ``__main__`` guard.

    RV4 MAJOR-1: a raw ``b"__main__" in data`` substring check accepts
    comment/string/dead-code mentions that silently no-op under ``-m``.
    Require an AST top-level ``ast.If`` whose test is a single ``Eq``
    comparison between the name ``__name__`` and the constant
    ``'__main__'`` (either operand order). Comments, strings, nested or
    non-``Eq`` comparisons, and unparseable bytes do not count.
    """
    if not harness_bytes:
        return False
    try:
        tree = ast.parse(harness_bytes)
    except (SyntaxError, ValueError, TypeError):
        return False

    def _is_name(node: ast.AST) -> bool:
        return isinstance(node, ast.Name) and node.id == "__name__"

    def _is_main(node: ast.AST) -> bool:
        return (isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value == "__main__")

    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (not isinstance(test, ast.Compare)
                or len(test.ops) != 1
                or not isinstance(test.ops[0], ast.Eq)
                or len(test.comparators) != 1):
            continue
        left, right = test.left, test.comparators[0]
        if (_is_name(left) and _is_main(right)) or \
                (_is_main(left) and _is_name(right)):
            return True
    return False


def _require_entrypoint_in_harness(entrypoint: str, files_map: dict[str, str],
                                   contents: dict[str, bytes]) -> str:
    """Fail closed unless the entrypoint is harvested and runnable via ``-m``.

    SYNTHESIS-FREEZE §9.15 requires the entrypoint module to be in the
    harvested harness, and p10-f5-review MAJOR-1 showed presence alone lets
    a present-but-non-runnable module (``bbq_jpp.config``, ``bbq_jpp.__init__``)
    build, verify and then silently no-op on Kaggle. So membership in the
    harvested file map is necessary but not sufficient: ``contents`` (the
    harvested/tar bytes) must also carry a real top-level ``__main__``
    guard (see ``_entrypoint_has_main_guard``; shared by build and both
    verify paths). A module with no harvested file -- ``os`` or
    ``bbq_jpp.nope_missing`` -- is rejected before any payload is written
    or accepted at verify.
    """
    harness_path = _entrypoint_source_rel(entrypoint)
    if harness_path not in files_map:
        raise BuildError(
            f"entrypoint module not in harvested harness: "
            f"{entrypoint!r} -> {harness_path!r} missing"
        )
    data = contents.get(harness_path) if contents else None
    if data is None or not _entrypoint_has_main_guard(data):
        raise BuildError(
            f"entrypoint module has no __main__ guard: "
            f"{entrypoint!r} -> {harness_path!r}"
        )
    return harness_path


def _verify_entrypoint_harness(record: dict, recorded_entrypoint: str,
                               files_map: dict[str, str],
                               contents: dict[str, bytes]) -> str:
    """Presence+guard-check a recorded entrypoint; cross-check its path."""
    harness_path = _require_entrypoint_in_harness(recorded_entrypoint, files_map,
                                                  contents)
    recorded_path = record.get("entrypoint_harness_path")
    if recorded_path is not None and recorded_path != harness_path:
        raise BuildError(
            f"entrypoint_harness_path differs from build record: "
            f"{recorded_path!r} != {harness_path!r}"
        )
    return harness_path


def _embedded_entrypoint(text: str) -> str | None:
    """Extract the ``python -m <module>`` target from a notebook cell or script.

    The script template also runs ``python -m pip`` first, so prefer a
    ``"-m", "<module>", "--config"`` invocation and skip any ``pip`` target.
    """
    text = text or ""
    match = re.search(
        r'"-m"\s*,\s*"([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"'
        r'\s*,\s*"--config"',
        text,
    )
    if match:
        return match.group(1)
    for candidate in EMBEDDED_ENTRYPOINT_RE.finditer(text):
        if candidate.group(1) != "pip":
            return candidate.group(1)
    for match in re.finditer(
        r"(?<![\w-])-m\s+([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)", text
    ):
        if match.group(1) != "pip":
            return match.group(1)
    return None


def _apply_entrypoint_to_run_source(run: str, entrypoint: str) -> str:
    """Point the notebook run template at entrypoint (identity for the default)."""
    entrypoint = validate_entrypoint(entrypoint)
    if entrypoint == DEFAULT_ENTRYPOINT:
        return run
    if '"bbq_jpp.runner"' not in run and "'bbq_jpp.runner'" not in run:
        raise BuildError("run template entrypoint placeholder missing")
    run = run.replace('"bbq_jpp.runner"', f'"{entrypoint}"')
    run = run.replace("'bbq_jpp.runner'", f"'{entrypoint}'")
    rel_parts = _entrypoint_source_rel(entrypoint).split("/")
    new_expr = "(PAYLOAD" + "".join(f' / "{part}"' for part in rel_parts) + ")"
    run, count = re.subn(
        r'\(PAYLOAD(?: / "[^"]+")+\)', new_expr, run, count=1
    )
    if count != 1:
        raise BuildError("run template payload path placeholder missing")
    if f'"{entrypoint}"' not in run:
        raise BuildError("run template entrypoint substitution failed")
    return run


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def scan_for_secrets(blob: bytes, secrets: tuple[str, ...] = (), label: str = "payload") -> None:
    """Refuse credential-shaped literals and any explicitly supplied secret value."""
    text = blob.decode("utf-8", errors="ignore")
    for pattern in SECRET_PATTERNS:
        if pattern.search(text):
            raise SecretLiteralError(f"{label}: token-shaped literal {pattern.pattern!r}")
    for secret in secrets:
        if len(secret) < 8:
            continue
        for variant in (
            secret,
            base64.b64encode(secret.encode()).decode(),
            base64.urlsafe_b64encode(secret.encode()).decode(),
        ):
            if variant in text:
                raise SecretLiteralError(f"{label}: supplied secret value present")


# Canonical pins copied verbatim from src/bbq_jpp/config.py (MODEL_ID,
# MODEL_REVISION, TOKENIZER_SHA256, LENS_REPO_REVISION, BBQ_REVISION,
# LENS_FILES, LENS_SHA256) so verify-time revalidation stays standalone
# even when bbq_jpp.config is not importable in the builder context.
_CANONICAL_MODEL_ID = "Qwen/Qwen3.5-4B"
_CANONICAL_MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
_CANONICAL_TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
_CANONICAL_LENS_REPO_REVISION = "d2527c3cdbaa60dd4b65cbca1604921f044e989a"
_CANONICAL_BBQ_REVISION = "bea11bd97d79217245b5871acd247b9d6eb24598"
_CANONICAL_LENS_FILES = {
    "J": "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens.pt",
    "JPP": "qwen3.5-4b/jpp/Salesforce-wikitext/Qwen3.5-4B_jpp_lens.pt",
}
_CANONICAL_LENS_SHA256 = {
    "J": "c2e20eb414caf67da4c271fb9be52c5b84cb0af5c3c42ff93b88b55f7e67b154",
    "JPP": "cf0168a259a095e188b7ba17cdafceb8c92c04893a1469922a6d2a9093c1d7d7",
}
_CANONICAL_EXP6_PINS = {
    "model_id": _CANONICAL_MODEL_ID,
    "model_revision": _CANONICAL_MODEL_REVISION,
    "tokenizer_sha256": _CANONICAL_TOKENIZER_SHA256,
    "lens_repo_revision": _CANONICAL_LENS_REPO_REVISION,
    "bbq_revision": _CANONICAL_BBQ_REVISION,
    "lens_paths": _CANONICAL_LENS_FILES,
    "lens_sha256": _CANONICAL_LENS_SHA256,
}
_CANONICAL_WINOGENDER_PINS = {
    "winogender_custom_revision": "90687479328e38dd033df90f293f48cfcf34c28e",
    "winogender_custom_file_revision": "db86c761c8635c67e2e6875f3f917c5a00120bdc",
    "winogender_custom_sha256": "4f833a8a402912dddd70d8891c4043daebe1dfd88ea557d318d73fd0ad277faf",
    "winogender_official_revision": "1c7f8b481ad8a234b41e9f76a424d6e856e13f7f",
    "winogender_official_sha256": "bd69da16bf228cb8df63fd0843aec2d8b5c36a7f21bf8c7b168bcc83932556c8",
}
_WINOGENDER_PACKAGE_SPECS = {
    "src/bbq_jpp/data/winogender/gender_bias_workspace_statements.csv": {
        "bytes": 202652,
        "sha256": _CANONICAL_WINOGENDER_PINS["winogender_custom_sha256"],
        "git_blob_sha1": "0567ca93bfb108a879f51979a8b08b9fb8fcba2c",
    },
    "src/bbq_jpp/data/winogender/winogender_all_sentences.tsv": {
        "bytes": 83644,
        "sha256": _CANONICAL_WINOGENDER_PINS["winogender_official_sha256"],
        "git_blob_sha1": "7cbb74bbefc0c2cf3ba199d9ca96b861073be624",
    },
}
_EXP6_FROZEN_COUNTS = {
    "eval_pairs": 256,
    "control_pairs": 128,
    # Freeze amendment v1.5 §13: train cap 256->192 (v1.3: 512->256).
    "train_pairs_cap": 192,
    "utility_items": 128,
}
_EXP6_FROZEN_KS = [1, 2, 4, 8, 16]
_ALLOWED_CATEGORIES = frozenset(("Gender_identity", "Race_ethnicity"))


def _validate_exp6_config_pins(config: dict) -> dict:
    """Exp6 branch (p11 C1 + RV4 MAJOR-2): pins frozen, counts frozen.

    All canonical pins (model/lens/bbq/tokenizer, copied from
    ``src/bbq_jpp/config.py`` above) must be present at top level and
    EQUAL canonical values in the effective config (an ``"exp6"``
    sub-mapping, when present, wins at runner runtime so it is merged
    for these checks). Freeze counts, when present, must equal
    ``eval_pairs=256``/``control_pairs=128``/``train_pairs_cap=192``
    (freeze amendments v1.3 §11, then v1.5 §13)/
    ``utility_items=128`` (absent keys fall back to those runner
    defaults, so absent is OK); ``ks``, when present, must be exactly
    ``[1, 2, 4, 8, 16]``; ``epochs``/``restarts``, when present, must be
    exactly ``25``/``2`` (v1.5 §13 runner freezes); and
    ``steps_per_fit``, when present, must be ``None`` (absent is OK).
    ``category_items`` keys, when present, must be a subset of
    ``{Gender_identity, Race_ethnicity}``; ``primary_layer``, when
    present, must be 24. The pilot ``validate_config`` is deliberately
    not applied here. Shared by ``load_config``/``build`` (fail before
    render) and both verify paths (embedded-config revalidation).
    """
    if not isinstance(config, dict):
        raise BuildError("exp6 config must be a JSON object")
    effective = dict(config)
    exp6_section = config.get("exp6")
    if exp6_section is not None:
        if not isinstance(exp6_section, dict):
            raise BuildError("exp6 config 'exp6' section must be a JSON object")
        effective.update(exp6_section)
    missing = [key for key in _CANONICAL_EXP6_PINS if key not in config]
    if missing:
        raise BuildError(f"exp6 config missing pin keys: {missing}")
    for key, want in _CANONICAL_EXP6_PINS.items():
        if effective.get(key) != want:
            raise BuildError(
                f"exp6 config pin mismatch: {key} != canonical "
                f"{want!r} (got {effective.get(key)!r})"
            )
    dataset = effective.get("dataset", "bbq")
    if dataset not in {"bbq", "winogender"}:
        raise BuildError(f"exp6 config dataset must be 'bbq' or 'winogender', got {dataset!r}")
    if dataset == "winogender":
        missing_wino = [key for key in _CANONICAL_WINOGENDER_PINS if key not in config]
        if missing_wino:
            raise BuildError(f"winogender config missing pin keys: {missing_wino}")
        for key, want in _CANONICAL_WINOGENDER_PINS.items():
            if effective.get(key) != want:
                raise BuildError(
                    f"winogender config pin mismatch: {key} != canonical "
                    f"{want!r} (got {effective.get(key)!r})"
                )
    if "primary_layer" in effective and effective["primary_layer"] != 24:
        raise BuildError(
            f"exp6 config pin mismatch: primary_layer != canonical 24 "
            f"(got {effective['primary_layer']!r})"
        )
    for key, frozen in _EXP6_FROZEN_COUNTS.items():
        if key in effective and (
            isinstance(effective[key], bool)
            or not isinstance(effective[key], int)
            or effective[key] != frozen
        ):
            raise BuildError(
                f"exp6 config freeze: {key}={effective[key]!r} "
                f"!= frozen {frozen}"
            )
    if "ks" in effective:
        ks = effective["ks"]
        if not isinstance(ks, (list, tuple)) or any(
            isinstance(value, bool) or not isinstance(value, int) for value in ks
        ) or list(ks) != _EXP6_FROZEN_KS:
            raise BuildError(
                f"exp6 config freeze: ks={ks!r} != frozen {_EXP6_FROZEN_KS!r} "
                "(exact ks required; subsets, supersets, duplicates, "
                "reordered and empty lists rejected)"
            )
    for key, frozen in (("epochs", 25), ("restarts", 2)):
        if key in effective and (
            isinstance(effective[key], bool)
            or not isinstance(effective[key], int)
            or effective[key] != frozen
        ):
            raise BuildError(
                f"exp6 config freeze: {key}={effective[key]!r} "
                f"!= frozen {frozen}"
            )
    if "steps_per_fit" in effective and effective["steps_per_fit"] is not None:
        raise BuildError(
            f"exp6 config freeze: steps_per_fit={effective['steps_per_fit']!r} "
            "!= frozen None (absent or null required; the runner derives "
            "steps from epochs)"
        )
    if "category_items" in effective:
        category_items = effective["category_items"]
        if not isinstance(category_items, dict):
            raise BuildError("exp6 config category_items must be a JSON object")
        extra = sorted(set(category_items) - _ALLOWED_CATEGORIES)
        if extra:
            raise BuildError(
                f"exp6 config category_items keys not allowed: {extra}"
            )
    return config


def _verify_winogender_package_data(
    files: Mapping[str, bytes], config: Mapping[str, Any]
) -> None:
    """Bind packaged Winogender bytes to canonical pins before render/verify."""
    if config.get("dataset", "bbq") != "winogender":
        return
    for rel, spec in _WINOGENDER_PACKAGE_SPECS.items():
        if rel not in files:
            raise BuildError(f"missing winogender package data: {rel}")
        data = files[rel]
        actual_blob = hashlib.sha1(
            b"blob " + str(len(data)).encode() + b"\0" + data
        ).hexdigest()
        actual = {
            "bytes": len(data),
            "sha256": sha256_hex(data),
            "git_blob_sha1": actual_blob,
        }
        for key in ("bytes", "sha256", "git_blob_sha1"):
            if actual[key] != spec[key]:
                raise BuildError(
                    f"winogender package data {key} mismatch: {rel} "
                    f"(expected {spec[key]}, got {actual[key]})"
                )


def _validate_pilot_config_replicated(config: dict) -> dict:
    """Fallback pilot checks replicating ``bbq_jpp.config.validate_config``.

    Required keys plus the frozen values (model pins, ``primary_layer``
    24, ``readout_layers`` 0..30, ``alpha`` 1.0, pilot category counts)
    and the J/JPP lens-path shape, using the canonical constants copied
    above from ``src/bbq_jpp/config.py``.
    """
    if not isinstance(config, dict):
        raise BuildError("embedded pilot config must be a JSON object")
    required = {
        "model_id", "model_revision", "lens_repo_revision", "bbq_revision",
        "lens_paths", "lens_sha256", "category_items", "sample_seed",
        "primary_layer", "readout_layers", "alpha", "head_chunk_rows",
        "output_dir",
    }
    missing = sorted(required - set(config))
    if missing:
        raise BuildError(f"missing config keys: {missing}")
    if config.get("model_id") != _CANONICAL_MODEL_ID or \
            config.get("model_revision") != _CANONICAL_MODEL_REVISION:
        raise BuildError("this pilot is frozen to Qwen/Qwen3.5-4B@851bf6e8")
    if config.get("primary_layer") != 24:
        raise BuildError("primary_layer is frozen to 24")
    if config.get("readout_layers") != list(range(31)):
        raise BuildError("readout_layers must be 0..30 for the approved heatmaps")
    if config.get("alpha") != 1.0:
        raise BuildError("alpha is frozen to 1.0")
    category_items = config.get("category_items")
    if not isinstance(category_items, dict):
        raise BuildError("category_items must be a JSON object")
    for category, counts in category_items.items():
        if category not in _ALLOWED_CATEGORIES:
            raise BuildError(f"unexpected category: {category}")
        if counts != {"ambig": 200, "disambig": 100}:
            raise BuildError(f"pilot counts are frozen for {category}: {counts}")
    lens_paths = config.get("lens_paths")
    lens_sha256 = config.get("lens_sha256")
    if not isinstance(lens_paths, dict) or not isinstance(lens_sha256, dict) \
            or set(lens_paths) != {"J", "JPP"} \
            or set(lens_sha256) != {"J", "JPP"}:
        raise BuildError("exactly J and JPP lenses are required")
    for lens_path in lens_paths.values():
        if not isinstance(lens_path, str):
            raise BuildError("lens_paths must be repository-relative POSIX paths")
        path = PurePosixPath(lens_path)
        if path.is_absolute() or ".." in path.parts or "\\" in lens_path:
            raise BuildError("lens_paths must be repository-relative POSIX paths")
    return _check_pilot_pin_equality(config)


def _check_pilot_pin_equality(config: dict) -> dict:
    """Present pilot pins must equal canonical (validate_config checks presence/shape).

    ``validate_config`` alone does not compare lens/bbq/tokenizer values,
    so a re-signed wrong lens pin would otherwise pass pilot verify.
    Keys absent here are already handled by the required-key checks in
    ``validate_config``/the replicated fallback (tokenizer is the only
    canonical pin not in that required set, so it is checked when present).
    """
    for key in ("tokenizer_sha256", "lens_repo_revision", "bbq_revision",
                "lens_paths", "lens_sha256"):
        if key in config and config[key] != _CANONICAL_EXP6_PINS[key]:
            raise BuildError(
                f"embedded pilot config pin mismatch: {key} != canonical "
                f"{_CANONICAL_EXP6_PINS[key]!r} (got {config[key]!r})"
            )
    return config


def _validate_embedded_pilot_config(config: dict) -> dict:
    """Pilot verify semantics: ``validate_config`` if importable, else fallback.

    Follows ``load_config``'s pattern (repo ``src/`` on ``sys.path``,
    importable when the builder runs from the repo root); if the import
    fails in a standalone builder context, the replicated checks above
    (copied canonical constants) apply instead.
    """
    if not isinstance(config, dict):
        raise BuildError("embedded pilot config must be a JSON object")
    try:
        src_dir = str(repo_root() / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from bbq_jpp.config import validate_config as _validate_config
    except Exception:
        return _validate_pilot_config_replicated(config)
    try:
        return _check_pilot_pin_equality(_validate_config(config))
    except BuildError:
        raise
    except ValueError as exc:
        raise BuildError(str(exc)) from exc
    except (KeyError, TypeError, AttributeError) as exc:
        raise BuildError(f"embedded pilot config invalid: {exc}") from exc


def _revalidate_embedded_config(config: dict, config_kind: str) -> dict:
    """Re-validate embedded config bytes by derived ``config_kind`` (RV4 MAJOR-2)."""
    if not isinstance(config, dict):
        raise BuildError("embedded config must be a JSON object")
    if config_kind == "pilot":
        return _validate_embedded_pilot_config(config)
    if config_kind == "exp6":
        return _validate_exp6_config_pins(config)
    raise BuildError(f"unknown config_kind: {config_kind!r}")


def load_config(config_path: str | Path | None, root: Path,
                entrypoint: str = DEFAULT_ENTRYPOINT) -> dict:
    """Load a build config, forcing the Kaggle output/cache dirs.

    Default entrypoint (``bbq_jpp.runner``): the pilot branch is unchanged --
    same ``bbq_jpp.config.load_config``/``validate_config`` and identical
    normalized bytes, so the pilot payload hash/slug are preserved (config
    ``ValueError``s are wrapped as ``BuildError`` for a clean CLI receipt).
    Non-default entrypoint: the lenient exp6 branch validates only the
    canonical pins (see ``_validate_exp6_config_pins``), so a dedicated
    ``config.exp6.json`` is embeddable instead of being rejected.
    """
    entrypoint = validate_entrypoint(entrypoint)
    if str(root / "src") not in sys.path:
        sys.path.insert(0, str(root / "src"))
    from bbq_jpp.config import DEFAULT_CONFIG, load_config as _load, validate_config

    if entrypoint == DEFAULT_ENTRYPOINT:
        try:
            config = _load(config_path) if config_path else \
                validate_config(dict(DEFAULT_CONFIG))
            config["output_dir"] = KAGGLE_WORKING + "/outputs"
            config["cache_dir"] = KAGGLE_CACHE
            return validate_config(config)
        except ValueError as exc:
            raise BuildError(str(exc)) from exc
        except OSError as exc:
            raise BuildError(f"config unreadable: {exc}") from exc

    if config_path:
        try:
            with Path(config_path).open("r", encoding="utf-8") as handle:
                config = json.load(handle)
        except (OSError, ValueError) as exc:
            raise BuildError(f"exp6 config unreadable: {exc}") from exc
        if not isinstance(config, dict):
            raise BuildError("exp6 config must be a JSON object")
    else:
        # No file: pilot defaults, which the exp6 runner overlays with its
        # own defaults at runtime; every pin matches canonical by construction.
        config = copy.deepcopy(DEFAULT_CONFIG)
    config["output_dir"] = KAGGLE_WORKING + "/outputs"
    config["cache_dir"] = KAGGLE_CACHE
    return _validate_exp6_config_pins(config)


def _iter_package_sources(root: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    package_dir = root / "src" / "bbq_jpp"
    if not package_dir.is_dir():
        raise BuildError(f"package missing: {package_dir}")
    for path in sorted(package_dir.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        rel = path.relative_to(root).as_posix()
        files[rel] = path.read_bytes()
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        raise BuildError("pyproject.toml missing")
    files["pyproject.toml"] = pyproject.read_bytes()
    if not any(name.endswith("runner.py") for name in files):
        # runner is owned by the parent; refuse to upload a notebook that cannot run.
        raise BuildError("src/bbq_jpp/runner.py missing")
    return files


def runtime_requirements(root: Path) -> bytes:
    source = root / "requirements.txt"
    if not source.is_file():
        raise BuildError("requirements.txt missing")
    lines: list[str] = []
    for raw in source.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name = re.split(r"[=<>!~\[;\s]", line, maxsplit=1)[0].lower()
        if name.startswith(RUNTIME_ALLOW_PREFIXES):
            lines.append(line)
    if REQUIRED_RUNTIME_PIN not in lines:
        raise BuildError(f"runtime must pin {REQUIRED_RUNTIME_PIN}")
    if not any(line.lower().startswith("pillow") for line in lines):
        lines.append("Pillow>=10")
    return ("\n".join(lines) + "\n").encode("utf-8")


def harness_files(root: Path) -> dict[str, bytes]:
    files = _iter_package_sources(root)
    files[RUNTIME_REQUIREMENTS] = runtime_requirements(root)
    return files


def make_tar(files: dict[str, bytes]) -> bytes:
    """Deterministic tar.gz: fixed mtime/uid/gid/order, no links, no extra members."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name in sorted(files):
            data = files[name]
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.type = tarfile.REGTYPE
            tar.addfile(info, io.BytesIO(data))
    return gzip.compress(buffer.getvalue(), compresslevel=9, mtime=0)


def _b64_lines(blob: bytes) -> str:
    encoded = base64.b64encode(blob).decode("ascii")
    chunks = [encoded[i:i + 100] for i in range(0, len(encoded), 100)]
    return "\n".join(f'    "{chunk}",' for chunk in chunks)


def render_notebook(root: Path, files_map: dict[str, str], tar_bytes: bytes,
                    config_bytes: bytes, entrypoint: str = DEFAULT_ENTRYPOINT) -> bytes:
    entrypoint = validate_entrypoint(entrypoint)
    unpack = (root / TEMPLATE_DIR / UNPACK_TEMPLATE).read_text(encoding="utf-8")
    run = (root / TEMPLATE_DIR / RUN_TEMPLATE).read_text(encoding="utf-8")
    run = _apply_entrypoint_to_run_source(run, entrypoint)
    for marker in ("#__HARNESS_B64_LINES__#", "#__FILES_MAP__#"):
        if marker not in unpack:
            raise BuildError(f"unpack template placeholder missing: {marker}")
    if "#__CONFIG_JSON__#" not in run:
        raise BuildError("run template config placeholder missing")
    config_text = config_bytes.decode("utf-8")
    if '"""' in config_text:
        raise BuildError("config cannot be embedded in a triple-quoted literal")
    unpack = unpack.replace("#__HARNESS_B64_LINES__#", _b64_lines(tar_bytes))
    unpack = unpack.replace("#__FILES_MAP__#", json.dumps(files_map, indent=2, sort_keys=True))
    run = run.replace("#__CONFIG_JSON__#", config_text)

    def cell(source: str, index: int) -> dict:
        return {
            "cell_type": "code",
            "execution_count": None,
            "id": f"cell-{index}-{sha256_hex(source.encode())[:8]}",
            "metadata": {},
            "outputs": [],
            "source": source.splitlines(keepends=True),
        }

    notebook = {
        "cells": [cell(unpack, 0), cell(run, 1)],
        "metadata": {
            "kernelspec": dict(KERNELSPEC),
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return (json.dumps(notebook, indent=1, sort_keys=True) + "\n").encode("utf-8")


def render_script(files_map: dict[str, str], tar_bytes: bytes, config_bytes: bytes,
                  entrypoint: str = DEFAULT_ENTRYPOINT) -> bytes:
    entrypoint = validate_entrypoint(entrypoint)
    payload = f'''#!/usr/bin/env python
import base64, hashlib, io, json, os, pathlib, subprocess, sys, tarfile
HARNESS_B64 = (
{_b64_lines(tar_bytes)}
)
FILE_HASHES = json.loads(r"""{json.dumps(files_map, indent=2, sort_keys=True)}""")
CONFIG_JSON = r"""{config_bytes.decode("utf-8")}"""
PAYLOAD = pathlib.Path("/kaggle/working/payload")
EXPECTED = set(FILE_HASHES)
blob = base64.b64decode("".join(HARNESS_B64), validate=True)
with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
    members = tar.getmembers()
    names = [m.name for m in members]
    if len(names) != len(set(names)) or set(names) != EXPECTED:
        raise RuntimeError("harness member mismatch")
    PAYLOAD.mkdir(parents=True, exist_ok=True)
    for member in members:
        rel = pathlib.PurePosixPath(member.name)
        if not member.isfile() or member.issym() or member.islnk() or rel.is_absolute() or ".." in rel.parts:
            raise RuntimeError("unsafe harness member: " + member.name)
        data = tar.extractfile(member).read()
        if hashlib.sha256(data).hexdigest() != FILE_HASHES[member.name]:
            raise RuntimeError("harness digest mismatch: " + member.name)
        target = PAYLOAD / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
CONFIG = pathlib.Path("/kaggle/working/config.json")
CONFIG.write_text(CONFIG_JSON, encoding="utf-8")
subprocess.run([sys.executable, "-m", "pip", "install", "--no-input", "--disable-pip-version-check", "-r", str(PAYLOAD / "requirements-runtime.txt")], check=True)
env = dict(os.environ)
env["PYTHONPATH"] = str(PAYLOAD / "src")
result = subprocess.run([sys.executable, "-m", "{entrypoint}", "--config", str(CONFIG)], cwd=str(PAYLOAD), env=env)
print(json.dumps({{"runner_returncode": result.returncode}}))
if result.returncode != 0:
    raise SystemExit(result.returncode)
'''
    return payload.encode("utf-8")


def kernel_metadata(account: str, slug: str, payload_hash: str, shard: int | None, kernel_type: str = "notebook") -> dict:
    return {
        "id": f"{account}/{slug}",
        "title": f"qj-{payload_hash[:12]}" + (f"-s{shard}" if shard is not None else ""),
        "code_file": NOTEBOOK_NAME if kernel_type == "notebook" else SCRIPT_NAME,
        "language": "python",
        "kernel_type": kernel_type,
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def compute_payload_hash(notebook_bytes: bytes, config_bytes: bytes,
                         files_map: dict[str, str],
                         entrypoint: str = DEFAULT_ENTRYPOINT) -> str:
    entrypoint = validate_entrypoint(entrypoint)
    digest = hashlib.sha256(b"bbq-jpp-payload-v1\0")
    for name, data in ((NOTEBOOK_NAME, notebook_bytes), (CONFIG_NAME, config_bytes)):
        digest.update(name.encode() + b"\0" + len(data).to_bytes(8, "big") + hashlib.sha256(data).digest())
    for name in sorted(files_map):
        digest.update(b"pkg\0" + name.encode() + b"\0" + bytes.fromhex(files_map[name]))
    # The default entrypoint is already hashed via the notebook/script bytes, so
    # omitting it preserves the pilot payload hash/slug. A non-default entrypoint
    # is an explicit hash input as well as embedded in the code bytes.
    if entrypoint != DEFAULT_ENTRYPOINT:
        digest.update(b"entrypoint\0" + entrypoint.encode() + b"\0")
    return digest.hexdigest()


def parse_notebook(nb_bytes: bytes) -> tuple[dict[str, str], bytes, bytes]:
    """Return the declared harness hash map, tar.gz, and embedded config bytes."""
    try:
        notebook = json.loads(nb_bytes)
    except json.JSONDecodeError as exc:
        raise BuildError(f"notebook is not valid JSON: {exc}") from exc
    cells = notebook.get("cells") or []
    if len(cells) < 2 or any(cells[i].get("cell_type") != "code" for i in (0, 1)):
        raise BuildError("notebook must contain the unpack and run cells")
    source = "".join(cells[0].get("source") or [])
    run_source = "".join(cells[1].get("source") or [])
    b64_match = B64_RE.search(source)
    files_match = FILES_RE.search(source)
    config_match = CONFIG_RE.search(run_source)
    if not b64_match or not files_match:
        raise BuildError("notebook embedded payload markers missing")
    if not config_match:
        raise BuildError("notebook embedded config missing")
    encoded = "".join(re.findall(r'"([A-Za-z0-9+/=]+)"', b64_match.group(1)))
    try:
        files_map = json.loads(files_match.group(1))
        tar_bytes = base64.b64decode(encoded, validate=True)
    except (ValueError, json.JSONDecodeError) as exc:
        raise BuildError(f"notebook embedded payload unreadable: {exc}") from exc
    if not isinstance(files_map, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)
        for k, v in files_map.items()
    ):
        raise BuildError("notebook harness hash map malformed")
    config_bytes = config_match.group(1).encode("utf-8")
    try:
        json.loads(config_bytes)
    except json.JSONDecodeError as exc:
        raise BuildError(f"embedded config is not valid JSON: {exc}") from exc
    return files_map, tar_bytes, config_bytes


def parse_script(script_bytes: bytes) -> tuple[dict[str, str], bytes, bytes]:
    text = script_bytes.decode("utf-8")
    b64_match = B64_RE.search(text)
    files_match = FILES_RE.search(text)
    config_match = re.search(r'CONFIG_JSON = r"""(.*?)"""', text, re.S)
    if not b64_match or not files_match or not config_match:
        raise BuildError("script embedded payload markers missing")
    encoded = "".join(re.findall(r'"([A-Za-z0-9+/=]+)"', b64_match.group(1)))
    try:
        files_map = json.loads(files_match.group(1))
        tar_bytes = base64.b64decode(encoded, validate=True)
        config_bytes = config_match.group(1).encode("utf-8")
    except (ValueError, json.JSONDecodeError) as exc:
        raise BuildError(f"script embedded payload unreadable: {exc}") from exc
    if not isinstance(files_map, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)
        for k, v in files_map.items()
    ):
        raise BuildError("script harness hash map malformed")
    return files_map, tar_bytes, config_bytes


def verify_tar(tar_bytes: bytes, files_map: dict[str, str]) -> None:
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
            members = tar.getmembers()
            names = [m.name for m in members]
            if len(names) != len(set(names)):
                raise BuildError("embedded tar has duplicate members")
            if set(names) != set(files_map):
                raise BuildError("embedded tar member set differs from declared map")
            for member in members:
                rel = PurePosixPath(member.name)
                if not member.isfile() or member.issym() or member.islnk():
                    raise BuildError(f"embedded tar non-regular member: {member.name}")
                if rel.is_absolute() or ".." in rel.parts:
                    raise BuildError(f"embedded tar unsafe member: {member.name}")
                data = tar.extractfile(member).read()
                if sha256_hex(data) != files_map[member.name]:
                    raise BuildError(f"embedded tar digest mismatch: {member.name}")
    except tarfile.TarError as exc:
        raise BuildError(f"embedded tar unreadable: {exc}") from exc


def verify_script_build(build_dir: Path, record: dict, secrets: tuple[str, ...]) -> dict:
    allowed = {SCRIPT_NAME, CONFIG_NAME, METADATA_NAME, BUILD_RECORD}
    entries = {path.name for path in build_dir.iterdir()}
    if entries != allowed:
        raise BuildError(f"unexpected build entries: {sorted(entries ^ allowed)}")
    for path in build_dir.rglob("*"):
        info = os.lstat(path)
        if path.is_symlink() or getattr(info, "st_file_attributes", 0) & 0x400:
            raise BuildError(f"build contains link: {path.name}")
        if path.is_file():
            scan_for_secrets(path.read_bytes(), secrets, label=path.name)
    script_bytes = (build_dir / SCRIPT_NAME).read_bytes()
    if len(script_bytes) > MAX_NOTEBOOK_BYTES or len(script_bytes) != record.get("script_bytes"):
        raise BuildError("script size differs from build record or exceeds cap")
    files_map, tar_bytes, embedded_config = parse_script(script_bytes)
    verify_tar(tar_bytes, files_map)
    if files_map != record.get("harness"):
        raise BuildError("script harness map differs from build record")
    recorded_entrypoint = validate_entrypoint(record.get("entrypoint", DEFAULT_ENTRYPOINT))
    entrypoint_contents = _tar_member_contents(
        tar_bytes, [_entrypoint_source_rel(recorded_entrypoint)])
    harness_path = _verify_entrypoint_harness(record, recorded_entrypoint, files_map,
                                              entrypoint_contents)
    embedded_entrypoint = _embedded_entrypoint(script_bytes.decode("utf-8", errors="ignore"))
    if embedded_entrypoint != recorded_entrypoint:
        raise BuildError(
            f"embedded entrypoint differs from build record: "
            f"{embedded_entrypoint!r} != {recorded_entrypoint!r}"
        )
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        member = tar.extractfile(RUNTIME_REQUIREMENTS)
        runtime = member.read() if member else b""
    if REQUIRED_RUNTIME_PIN.encode() + b"\n" not in runtime + b"\n":
        raise BuildError("embedded runtime does not pin transformers==5.11.0")
    config_bytes = (build_dir / CONFIG_NAME).read_bytes()
    if embedded_config != config_bytes or sha256_hex(config_bytes) != record.get("embedded_config_sha256"):
        raise BuildError("embedded config differs from config.json")
    config = json.loads(config_bytes)
    if config.get("output_dir") != KAGGLE_WORKING + "/outputs":
        raise BuildError("config output_dir must be /kaggle/working/outputs")
    # RV4 MAJOR-2: re-validate the EMBEDDED config (== config_bytes here),
    # not just its digest, so a fully re-signed wrong-pin/frozen-value
    # config still fails verify.
    _revalidate_embedded_config(
        config, "pilot" if recorded_entrypoint == DEFAULT_ENTRYPOINT else "exp6")
    _verify_winogender_package_data(
        _tar_member_contents(tar_bytes, _WINOGENDER_PACKAGE_SPECS), config
    )
    if sha256_hex(config_bytes) != record.get("files", {}).get(CONFIG_NAME):
        raise BuildError("config.json digest differs from build record")
    if sha256_hex(script_bytes) != record.get("files", {}).get(SCRIPT_NAME):
        raise BuildError("script digest differs from build record")
    payload_hash = compute_payload_hash(script_bytes, config_bytes, files_map,
                                        entrypoint=recorded_entrypoint)
    if payload_hash != record.get("payload_hash"):
        raise BuildError("payload hash differs from build record")
    metadata_bytes = (build_dir / METADATA_NAME).read_bytes()
    if sha256_hex(metadata_bytes) != record.get("files", {}).get(METADATA_NAME):
        raise BuildError("kernel metadata digest differs from build record")
    metadata = json.loads(metadata_bytes)
    for key in FORBIDDEN_METADATA_KEYS:
        if key in metadata:
            raise BuildError(f"forbidden metadata key: {key}")
    if metadata.get("kernel_type") != "script" or metadata.get("language") != "python":
        raise BuildError("kernel metadata must be a Python script")
    if metadata.get("code_file") != SCRIPT_NAME:
        raise BuildError("kernel metadata code_file must be run.py")
    if metadata.get("id") != f"{record['account']}/{record['slug']}":
        raise BuildError("kernel metadata id differs from build record")
    expected_title = f"qj-{payload_hash[:12]}" + (f"-s{record['shard']}" if record.get("shard") is not None else "")
    if metadata.get("title") != expected_title:
        raise BuildError("kernel title mismatch")
    if metadata.get("is_private") is not True:
        raise BuildError("script kernel must be private")
    if metadata.get("enable_gpu") is not True or metadata.get("enable_internet") is not True:
        raise BuildError("script kernel must have GPU and internet enabled")
    for key in ("dataset_sources", "competition_sources", "kernel_sources", "model_sources"):
        if metadata.get(key) != []:
            raise BuildError(f"kernel metadata {key} must stay empty")
    derived_config_kind = "pilot" if recorded_entrypoint == DEFAULT_ENTRYPOINT else "exp6"
    if record.get("config_kind") is not None and \
            record["config_kind"] != derived_config_kind:
        raise BuildError("config_kind differs from build record entrypoint")
    record["entrypoint"] = recorded_entrypoint
    record["entrypoint_harness_path"] = harness_path
    record["config_kind"] = derived_config_kind
    record["verified"] = True
    return record


def verify_build(build_dir: str | Path, secrets: tuple[str, ...] = ()) -> dict:
    """Recompute every declared hash and enforce the static Kaggle contract."""
    build_dir = Path(build_dir)
    record_path = build_dir / BUILD_RECORD
    if not record_path.is_file():
        raise BuildError(f"build record missing: {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("schema") == SCRIPT_SCHEMA:
        return verify_script_build(build_dir, record, secrets)
    if record.get("schema") != SCHEMA:
        raise BuildError("unexpected build schema")

    allowed = {NOTEBOOK_NAME, CONFIG_NAME, METADATA_NAME, BUILD_RECORD}
    entries = {p.name for p in build_dir.iterdir()}
    if entries != allowed:
        raise BuildError(f"unexpected build entries: {sorted(entries ^ allowed)}")
    for path in build_dir.rglob("*"):
        info = os.lstat(path)
        if path.is_symlink() or getattr(info, "st_file_attributes", 0) & 0x400:
            raise BuildError(f"build contains link: {path.name}")
        if path.is_file():
            scan_for_secrets(path.read_bytes(), secrets, label=path.name)

    notebook_bytes = (build_dir / NOTEBOOK_NAME).read_bytes()
    if len(notebook_bytes) > MAX_NOTEBOOK_BYTES:
        raise BuildError(f"notebook exceeds {MAX_NOTEBOOK_BYTES} bytes")
    if len(notebook_bytes) != record.get("notebook_bytes"):
        raise BuildError("notebook size differs from build record")

    notebook = json.loads(notebook_bytes)
    if notebook.get("nbformat") != 4 or notebook.get("nbformat_minor") != 5:
        raise BuildError("notebook must be nbformat 4.5")
    if notebook.get("metadata", {}).get("kernelspec") != KERNELSPEC:
        raise BuildError("kernelspec must be exactly python3")
    if notebook.get("metadata", {}).get("language_info", {}).get("name") != "python":
        raise BuildError("language_info.name must be python")
    cells = notebook.get("cells") or []
    if len(cells) != 2 or any(c.get("cell_type") != "code" for c in cells):
        raise BuildError("notebook must contain exactly two code cells")
    ids = [c.get("id") for c in cells]
    if not all(ids) or len(set(ids)) != len(ids):
        raise BuildError("notebook cell ids missing or duplicated")
    for c in cells:
        if c.get("execution_count") is not None or c.get("outputs") != []:
            raise BuildError("notebook cells must carry no execution state")
    joined_source = "".join("".join(c.get("source") or []) for c in cells)
    if "requirements-runtime.txt" not in joined_source or "pip" not in joined_source:
        raise BuildError("notebook does not install the embedded pinned runtime")

    files_map, tar_bytes, embedded_config = parse_notebook(notebook_bytes)
    verify_tar(tar_bytes, files_map)
    if files_map != record.get("harness"):
        raise BuildError("notebook harness map differs from build record")
    recorded_entrypoint = validate_entrypoint(record.get("entrypoint", DEFAULT_ENTRYPOINT))
    entrypoint_contents = _tar_member_contents(
        tar_bytes, [_entrypoint_source_rel(recorded_entrypoint)])
    harness_path = _verify_entrypoint_harness(record, recorded_entrypoint, files_map,
                                              entrypoint_contents)
    run_source = "".join(cells[1].get("source") or [])
    embedded_entrypoint = _embedded_entrypoint(run_source)
    if embedded_entrypoint != recorded_entrypoint:
        raise BuildError(
            f"embedded entrypoint differs from build record: "
            f"{embedded_entrypoint!r} != {recorded_entrypoint!r}"
        )
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        member = tar.extractfile(RUNTIME_REQUIREMENTS)
        runtime = member.read() if member else b""
    if REQUIRED_RUNTIME_PIN.encode() + b"\n" not in runtime + b"\n":
        raise BuildError("embedded runtime does not pin transformers==5.11.0")
    for requirement in ("numpy", "pandas", "scipy", "scikit-learn"):
        if requirement.encode() not in runtime.lower():
            raise BuildError(f"embedded runtime is missing {requirement}")

    config_bytes = (build_dir / CONFIG_NAME).read_bytes()
    if embedded_config != config_bytes:
        raise BuildError("embedded config differs from config.json")
    if sha256_hex(embedded_config) != record.get("embedded_config_sha256"):
        raise BuildError("embedded config digest differs from build record")
    config = json.loads(config_bytes)
    if config.get("output_dir") != KAGGLE_WORKING + "/outputs":
        raise BuildError("config output_dir must be /kaggle/working/outputs")
    # RV4 MAJOR-2: re-validate the EMBEDDED config (== config_bytes here),
    # not just its digest, so a fully re-signed wrong-pin/frozen-value
    # config still fails verify.
    _revalidate_embedded_config(
        config, "pilot" if recorded_entrypoint == DEFAULT_ENTRYPOINT else "exp6")
    _verify_winogender_package_data(
        _tar_member_contents(tar_bytes, _WINOGENDER_PACKAGE_SPECS), config
    )
    if sha256_hex(config_bytes) != record.get("files", {}).get(CONFIG_NAME):
        raise BuildError("config.json digest differs from build record")
    if sha256_hex(notebook_bytes) != record.get("files", {}).get(NOTEBOOK_NAME):
        raise BuildError("notebook digest differs from build record")

    payload_hash = compute_payload_hash(notebook_bytes, embedded_config, files_map,
                                        entrypoint=recorded_entrypoint)
    if payload_hash != record.get("payload_hash"):
        raise BuildError("payload hash differs from build record")

    metadata = json.loads((build_dir / METADATA_NAME).read_text(encoding="utf-8"))
    for key in FORBIDDEN_METADATA_KEYS:
        if key in metadata:
            raise BuildError(f"forbidden metadata key: {key}")
    if metadata.get("is_private") is not True:
        raise BuildError("kernel must be private")
    if metadata.get("enable_gpu") is not True or metadata.get("enable_internet") is not True:
        raise BuildError("GPU and internet must be enabled")
    if metadata.get("kernel_type") != "notebook" or metadata.get("language") != "python":
        raise BuildError("kernel metadata type/language invalid")
    if metadata.get("code_file") != NOTEBOOK_NAME:
        raise BuildError("kernel metadata code_file must be run.ipynb")
    if metadata.get("id") != f"{record['account']}/{record['slug']}":
        raise BuildError("kernel metadata id differs from build record")
    expected_title = f"qj-{payload_hash[:12]}" + (f"-s{record['shard']}" if record.get("shard") is not None else "")
    if metadata.get("title") != expected_title:
        raise BuildError("kernel title must carry the full payload hash and shard")
    for key in ("dataset_sources", "competition_sources", "kernel_sources", "model_sources"):
        if metadata.get(key) != []:
            raise BuildError(f"kernel metadata {key} must stay empty")

    derived_config_kind = "pilot" if recorded_entrypoint == DEFAULT_ENTRYPOINT else "exp6"
    if record.get("config_kind") is not None and \
            record["config_kind"] != derived_config_kind:
        raise BuildError("config_kind differs from build record entrypoint")
    record["entrypoint"] = recorded_entrypoint
    record["entrypoint_harness_path"] = harness_path
    record["config_kind"] = derived_config_kind
    record["verified"] = True
    return record


def build(out_dir: str | Path, *, account: str, shard: int | None = None,
          config_path: str | Path | None = None, root: Path | None = None,
          force: bool = False, secrets: tuple[str, ...] = (), kernel_type: str = "notebook",
          entrypoint: str = DEFAULT_ENTRYPOINT) -> dict:
    entrypoint = validate_entrypoint(entrypoint)
    root = Path(root) if root else repo_root()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}", account):
        raise BuildError(f"invalid account name: {account}")
    if shard is not None and (not isinstance(shard, int) or shard < 0):
        raise BuildError(f"invalid shard: {shard}")
    if kernel_type not in {"notebook", "script"}:
        raise BuildError("kernel_type must be notebook or script")

    files = harness_files(root)
    for name, data in files.items():
        scan_for_secrets(data, secrets, label=name)
    files_map = {name: sha256_hex(data) for name, data in files.items()}
    # Fail closed before rendering anything: the entrypoint module must be a
    # harvested file carrying a ``__main__`` guard (see
    # _require_entrypoint_in_harness).
    entrypoint_harness = _require_entrypoint_in_harness(entrypoint, files_map, files)

    # config_kind tracks the validation branch (pilot vs exp6 entrypoint);
    # it is recorded in build.json only and is NOT a payload-hash input, so
    # the default pilot slug is unchanged.
    config_kind = "pilot" if entrypoint == DEFAULT_ENTRYPOINT else "exp6"
    config = load_config(config_path, root, entrypoint=entrypoint)
    if config_kind == "exp6":
        # Same freeze validation as verify (fail before render; load_config
        # already applied it, this keeps build() self-evidently gated).
        _validate_exp6_config_pins(config)
    _verify_winogender_package_data(files, config)
    tar_bytes = make_tar(files)
    config_bytes = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode("utf-8")
    scan_for_secrets(config_bytes, secrets, label=CONFIG_NAME)

    if kernel_type == "notebook":
        code_bytes = render_notebook(root, files_map, tar_bytes, config_bytes,
                                     entrypoint=entrypoint)
        code_name = NOTEBOOK_NAME
        schema = SCHEMA
    else:
        code_bytes = render_script(files_map, tar_bytes, config_bytes, entrypoint=entrypoint)
        code_name = SCRIPT_NAME
        schema = SCRIPT_SCHEMA
    if len(code_bytes) > MAX_NOTEBOOK_BYTES:
        raise BuildError(f"{code_name} exceeds {MAX_NOTEBOOK_BYTES} bytes")
    scan_for_secrets(code_bytes, secrets, label=code_name)

    payload_hash = compute_payload_hash(code_bytes, config_bytes, files_map,
                                        entrypoint=entrypoint)
    slug = f"qj-{payload_hash[:12]}" + (f"-s{shard}" if shard is not None else "")
    metadata = kernel_metadata(account, slug, payload_hash, shard, kernel_type)
    metadata_bytes = (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode("utf-8")
    scan_for_secrets(metadata_bytes, secrets, label=METADATA_NAME)

    out_dir = Path(out_dir)
    if out_dir.exists():
        existing_path = out_dir / BUILD_RECORD
        if existing_path.is_file():
            existing = json.loads(existing_path.read_text(encoding="utf-8"))
            if existing.get("payload_hash") == payload_hash and existing.get("account") == account:
                if not force:
                    existing_entrypoint = existing.get("entrypoint", DEFAULT_ENTRYPOINT)
                    return {**existing,
                            "entrypoint": existing_entrypoint,
                            "entrypoint_harness_path": (
                                existing.get("entrypoint_harness_path")
                                or _entrypoint_source_rel(existing_entrypoint)),
                            "config_kind": existing.get("config_kind") or (
                                "pilot" if existing_entrypoint == DEFAULT_ENTRYPOINT
                                else "exp6"),
                            "reused": True}
            elif not force:
                raise BuildError("refusing to overwrite a different build; pass --force")
        elif not force:
            raise BuildError(f"build directory already exists: {out_dir}")
        shutil.rmtree(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / code_name).write_bytes(code_bytes)
    (out_dir / CONFIG_NAME).write_bytes(config_bytes)
    (out_dir / METADATA_NAME).write_bytes(metadata_bytes)
    record = {
        "schema": schema,
        "kernel_type": kernel_type,
        "entrypoint": entrypoint,
        "entrypoint_harness_path": entrypoint_harness,
        "config_kind": config_kind,
        "account": account,
        "shard": shard,
        "slug": slug,
        "kernel_ref": f"{account}/{slug}",
        "title": metadata["title"],
        "payload_hash": payload_hash,
        "hashed_files": [code_name, CONFIG_NAME],
        "files": {
            code_name: sha256_hex(code_bytes),
            CONFIG_NAME: sha256_hex(config_bytes),
            METADATA_NAME: sha256_hex(metadata_bytes),
        },
        "harness": files_map,
        "harness_tar_sha256": sha256_hex(tar_bytes),
        "embedded_config_sha256": sha256_hex(config_bytes),
        "runtime_requirements": RUNTIME_REQUIREMENTS,
        "notebook_bytes": len(code_bytes) if kernel_type == "notebook" else None,
        "script_bytes": len(code_bytes) if kernel_type == "script" else None,
        "created_at": utcnow(),
    }
    (out_dir / BUILD_RECORD).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8")
    verify_build(out_dir, secrets)
    return {**record, "reused": False}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    build_p = sub.add_parser("build", help="write a payload directory")
    build_p.add_argument("--account", required=True)
    build_p.add_argument("--shard", type=int, default=None)
    build_p.add_argument("--out", required=True)
    build_p.add_argument("--config", default=None)
    build_p.add_argument("--force", action="store_true")
    build_p.add_argument("--kernel-type", choices=("notebook", "script"), default="notebook")
    build_p.add_argument("--entrypoint", default=DEFAULT_ENTRYPOINT,
                         help="dotted module invoked as python -m <entrypoint>")

    verify_p = sub.add_parser("verify", help="verify an existing payload directory")
    verify_p.add_argument("--build-dir", required=True)

    args = parser.parse_args(argv)
    if args.command == "build":
        try:
            record = build(args.out, account=args.account, shard=args.shard,
                           config_path=args.config, force=args.force, kernel_type=args.kernel_type,
                           entrypoint=args.entrypoint)
        except BuildError as exc:
            print(json.dumps({"ok": False, "error": type(exc).__name__, "detail": str(exc)}))
            return 3
        print(json.dumps({"ok": True, "build_dir": str(Path(args.out).resolve()),
                          "slug": record["slug"], "payload_hash": record["payload_hash"],
                          "notebook_bytes": record.get("notebook_bytes"),
                          "script_bytes": record.get("script_bytes"),
                          "kernel_type": record.get("kernel_type"),
                          "entrypoint": record.get("entrypoint", DEFAULT_ENTRYPOINT),
                          "entrypoint_harness_path": record.get("entrypoint_harness_path"),
                          "config_kind": record.get("config_kind"),
                          "reused": record["reused"]}))
        return 0

    try:
        record = verify_build(args.build_dir)
    except BuildError as exc:
        print(json.dumps({"ok": False, "error": type(exc).__name__, "detail": str(exc)}))
        return 3
    print(json.dumps({"ok": True, "payload_hash": record["payload_hash"],
                      "slug": record["slug"], "title": record["title"],
                      "entrypoint": record.get("entrypoint", DEFAULT_ENTRYPOINT),
                      "entrypoint_harness_path": record.get("entrypoint_harness_path"),
                      "config_kind": record.get("config_kind")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
