"""Deterministic canonical JSON hashing, atomic shard receipts, and CPU environment checks."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize a JSON-compatible object deterministically to UTF-8 bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def object_sha256(obj: Any) -> str:
    """Compute a deterministic SHA-256 hex digest of a JSON-compatible structure."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def file_sha256(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: str | Path, payload: Any, *, write_sha256_sidecar: bool = False) -> str:
    """Atomically write formatted JSON and return its SHA-256 digest."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    digest = hashlib.sha256(rendered).hexdigest()
    pid = os.getpid()
    tmp = target.with_name(f"{target.name}.{pid}.tmp")
    tmp.write_bytes(rendered)
    tmp.replace(target)
    if write_sha256_sidecar:
        sidecar = target.with_suffix(target.suffix + ".sha256")
        sidecar_tmp = sidecar.with_name(f"{sidecar.name}.{pid}.tmp")
        sidecar_tmp.write_text(f"{digest}  {target.name}\n", encoding="utf-8")
        sidecar_tmp.replace(sidecar)
    return digest


def verify_cpu_environment() -> dict[str, Any]:
    """Verify CPU-only environment invariants (Python 3.12, required deps, zero JAX/TPU deps)."""
    required_pkgs = ("numpy", "pandas", "scipy", "yaml")
    forbidden_pkgs = ("jax", "jaxlib", "torch_tpu", "libtpu")

    installed: dict[str, str] = {}
    missing: list[str] = []
    for pkg in required_pkgs:
        try:
            mod = importlib.import_module(pkg)
            installed[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            missing.append(pkg)

    forbidden_present: list[str] = []
    for pkg in forbidden_pkgs:
        try:
            importlib.import_module(pkg)
            forbidden_present.append(pkg)
        except ImportError:
            pass

    py_ok = sys.version_info.major == 3 and sys.version_info.minor == 12
    passed = py_ok and not missing and not forbidden_present
    return {
        "passed": passed,
        "python_version": platform.python_version(),
        "python_312_ok": py_ok,
        "platform": platform.platform(),
        "installed": installed,
        "missing": missing,
        "forbidden_present": forbidden_present,
    }
