#!/usr/bin/env python
"""Local post-run driver for a collected Exp-6 run (SYNTHESIS-FREEZE §5/§9).

Upstream (documented provenance only; this driver never contacts Kaggle or
reads credentials)::

    python scripts/build_kaggle.py build --entrypoint bbq_jpp.exp6_runner \\
        --config config.exp6.json --account asura212 --out <build_dir>
    python ops/kaggle_ops.py preflight --build-dir <build_dir> --account asura212
    python ops/kaggle_ops.py push      --build-dir <build_dir> --account asura212
    python ops/kaggle_ops.py watch     --build-dir <build_dir> --account asura212
    python ops/kaggle_ops.py collect   --build-dir <build_dir> --account asura212 \\
        --required manifest_exp6.json,results.jsonl,summary_run.json,subspaces.pt

This driver, given the collected run directory (files at its root or under
``outputs/``, mirroring ``ops.kaggle_ops.resolve_required``):

1. verifies SHA-256 of ``manifest_exp6.json`` and the results file
   (``results.jsonl``, alias ``units.jsonl``) against the hashes recorded in
   ``summary_run.json`` (``hashes.manifest_exp6_sha256`` /
   ``hashes.results_jsonl_sha256``; ops ``verified.json`` is a fallback
   source only). A mismatch, a missing expected hash, or a missing required
   file fails closed *before* anything is written. Byte-alias files
   (``manifest.json`` / ``units.jsonl``) present alongside the canonical
   files must hash identically, the manifest's internal canonical
   ``manifest_sha256`` (when present, runner ``_update_manifest_execution``)
   is recomputed, and present optional artifacts (``utility.json``,
   ``training_log.json``, ``subspaces.pt``) are checked against their
   ``summary_run.json`` hashes when those are recorded.
2. loads the results records and runs
   ``bbq_jpp.exp6_analysis.analyze_records`` (current surface verified
   2026-12-09: alias of ``summarize_records(records, *, n_boot, seed,
   utility_summary)``; the call passes only signature-supported kwargs so a
   mid-edit surface drift adapts minimally), with ``utility_summary`` loaded
   from ``utility.json`` when present. Writes ``summary.json`` plus the
   per-pair/curve/gates CSVs via ``exp6_analysis.write_csvs`` into
   ``--out-dir`` (e.g. ``reports/exp6``).
3. renders the curve via ``scripts/plot_exp6.py``: primary path imports its
   ``render(summary, out_dir, fmt="both")``; if that import is unavailable,
   the documented fallback is the subprocess CLI
   ``python scripts/plot_exp6.py --summary <summary.json> --out-dir <dir>``.
4. prints a verdict block (verdict/subtype/gates/rung2).

Usage::

    python scripts/collect_analyze_exp6.py --run-dir DIR --out-dir DIR [--n-boot N]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

__all__ = [
    "CollectAnalyzeError",
    "sha256_file",
    "resolve_artifacts",
    "verify_hashes",
    "load_utility_summary",
    "format_verdict_block",
    "collect_and_analyze",
    "analyze_collected_run",
    "main",
]

DEFAULT_N_BOOT = 10_000

_MANIFEST_NAMES = ("manifest_exp6.json", "manifest.json")
_RESULTS_NAMES = ("results.jsonl", "units.jsonl")
_MANIFEST_HASH_KEYS = (
    "manifest_exp6_sha256",
    "manifest_exp6.json_sha256",
    "manifest_file_sha256",
    # Last-resort alias only (the runner's canonical manifest_sha256 lives in
    # the manifest itself / hashes.data_manifest_sha256, never as the sole
    # summary_run file-hash key in a real run; searched last).
    "manifest_sha256",
)
_RESULTS_HASH_KEYS = (
    "results_jsonl_sha256",
    "results.jsonl_sha256",
    "results_sha256",
    "units_jsonl_sha256",
    "units_sha256",
)
# Optional artifacts: (filename, summary_run hash keys) checked when both
# the file and a recorded hash are present.
_OPTIONAL_HASHED = (
    ("utility.json", ("utility_sha256", "utility.json_sha256")),
    ("training_log.json", ("training_log_sha256",)),
    ("subspaces.pt", ("subspaces_pt_sha256", "subspaces.pt_sha256")),
)


class CollectAnalyzeError(ValueError):
    """A collected-run integrity/schema failure (fail closed, nothing written)."""


# ---------------------------------------------------------------------------
# hashing / artifact resolution
# ---------------------------------------------------------------------------

def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_one(run_dir: Path, name: str) -> Path | None:
    for candidate in (run_dir / name, run_dir / "outputs" / name):
        if candidate.is_file():
            return candidate
    return None


def resolve_artifacts(run_dir: str | Path) -> dict[str, Path]:
    """Resolve required/optional artifacts at the run root or under ``outputs/``."""
    root = Path(run_dir)
    if not root.is_dir():
        raise CollectAnalyzeError(f"run dir does not exist or is not a directory: {root}")
    summary = _resolve_one(root, "summary_run.json")
    if summary is None:
        raise CollectAnalyzeError(f"missing required summary_run.json under {root} (or outputs/)")
    manifest = next((p for n in _MANIFEST_NAMES if (p := _resolve_one(root, n)) is not None), None)
    if manifest is None:
        raise CollectAnalyzeError(
            f"missing required manifest_exp6.json (or alias manifest.json) under {root} (or outputs/)"
        )
    results = next((p for n in _RESULTS_NAMES if (p := _resolve_one(root, n)) is not None), None)
    if results is None:
        raise CollectAnalyzeError(
            f"missing required results.jsonl (or alias units.jsonl) under {root} (or outputs/)"
        )
    out: dict[str, Path] = {"summary_run": summary, "manifest": manifest, "results": results}
    # Aliases present as distinct files must hash identically (checked later).
    for alias, canonical in (("manifest.json", manifest), ("units.jsonl", results)):
        found = _resolve_one(root, alias)
        if found is not None and found != canonical:
            out[f"alias_{alias}"] = found
    for name, key in (("utility.json", "utility"), ("verified.json", "verified")):
        found = _resolve_one(root, name)
        if found is not None:
            out[key] = found
    for name, _keys in _OPTIONAL_HASHED:
        found = _resolve_one(root, name)
        if found is not None and name not in ("utility.json",):
            out[name] = found
    return out


def _load_json_object(path: Path, what: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CollectAnalyzeError(f"cannot read {what} {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise CollectAnalyzeError(f"invalid JSON in {what} {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise CollectAnalyzeError(f"{what} {path} must be a JSON object, got {type(data).__name__}")
    return data


def _norm_hash(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CollectAnalyzeError(f"expected sha256 for {what} must be a non-empty string, got {value!r}")
    text = value.strip().lower()
    if len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
        raise CollectAnalyzeError(f"expected sha256 for {what} is not a sha256 hex digest: {value!r}")
    return text


def _expected_hash(
    summary_run: Mapping[str, Any],
    verified: Mapping[str, Any] | None,
    hash_keys: Sequence[str],
    filenames: Sequence[str],
    what: str,
) -> tuple[str, str]:
    """Find an expected hash: summary_run hashes/top-level first, verified.json fallback."""
    sources: list[tuple[str, Mapping[str, Any]]] = []
    hashes = summary_run.get("hashes")
    if isinstance(hashes, Mapping):
        sources.append(("summary_run.json:hashes", hashes))
    sources.append(("summary_run.json", summary_run))
    for source_name, mapping in sources:
        for key in hash_keys:
            if key in mapping and mapping[key] is not None:
                return _norm_hash(mapping[key], what), f"{source_name}.{key}"
        for filename in filenames:
            if filename in mapping and mapping[filename] is not None:
                return _norm_hash(mapping[filename], what), f"{source_name}.{filename}"
    if verified is not None:
        files = verified.get("files")
        if isinstance(files, Mapping):
            for filename in filenames:
                for candidate in (filename, f"outputs/{filename}"):
                    if candidate in files and files[candidate] is not None:
                        return _norm_hash(files[candidate], what), f"verified.json:files.{candidate}"
            for relpath, value in files.items():
                if Path(str(relpath)).name in filenames and value is not None:
                    return _norm_hash(value, what), f"verified.json:files.{relpath}"
    raise CollectAnalyzeError(
        f"missing expected sha256 for {what} in summary_run.json "
        f"(looked for {list(hash_keys)}); failing closed"
    )


def verify_hashes(run_dir: str | Path) -> dict[str, Any]:
    """Recompute file SHA-256s and compare with ``summary_run.json``; fail closed.

    Returns a JSON-serialisable receipt. Raises :class:`CollectAnalyzeError`
    on any missing file/hash or mismatch; callers must not write outputs
    when this raises.
    """
    receipt, _artifacts = _verify_artifacts(run_dir)
    return receipt


def _verify_artifacts(run_dir: str | Path) -> tuple[dict[str, Any], dict[str, Path]]:
    artifacts = resolve_artifacts(run_dir)
    summary_run = _load_json_object(artifacts["summary_run"], "summary_run.json")
    verified: dict[str, Any] | None = None
    if "verified" in artifacts:
        verified = _load_json_object(artifacts["verified"], "verified.json")

    checks: dict[str, Any] = {}
    for logical, path_key, hash_keys, filenames in (
        ("manifest", "manifest", _MANIFEST_HASH_KEYS, ("manifest_exp6.json", "manifest.json")),
        ("results", "results", _RESULTS_HASH_KEYS, ("results.jsonl", "units.jsonl")),
    ):
        path = artifacts[path_key]
        expected, source = _expected_hash(summary_run, verified, hash_keys, filenames, logical)
        actual = sha256_file(path)
        if actual != expected:
            raise CollectAnalyzeError(
                f"sha256 mismatch for {logical} ({path.name}): "
                f"expected {expected} from {source}, recomputed {actual}; failing closed"
            )
        checks[logical] = {
            "path": str(path),
            "sha256": actual,
            "expected_sha256": expected,
            "expected_source": source,
        }

    # Byte aliases (manifest.json / units.jsonl) must match the canonical hash.
    for alias_key, logical in (("alias_manifest.json", "manifest"), ("alias_units.jsonl", "results")):
        if alias_key in artifacts:
            alias_path = artifacts[alias_key]
            actual = sha256_file(alias_path)
            if actual != checks[logical]["sha256"]:
                raise CollectAnalyzeError(
                    f"sha256 mismatch for alias {alias_path.name}: recomputed {actual} "
                    f"!= canonical {logical} {checks[logical]['sha256']}; failing closed"
                )
            checks[f"alias_{alias_path.name}"] = {
                "path": str(alias_path),
                "sha256": actual,
                "expected_sha256": checks[logical]["expected_sha256"],
                "expected_source": checks[logical]["expected_source"],
            }

    # Manifest internal canonical hash (runner _update_manifest_execution):
    # sha256 of canonical JSON excluding the manifest_sha256 key itself.
    canonical_ok: bool | None = None
    manifest_payload = _load_json_object(artifacts["manifest"], "manifest_exp6.json")
    if "manifest_sha256" in manifest_payload:
        recorded = _norm_hash(manifest_payload.get("manifest_sha256"), "manifest manifest_sha256")
        body = {k: v for k, v in manifest_payload.items() if k != "manifest_sha256"}
        recomputed = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        if recomputed != recorded:
            raise CollectAnalyzeError(
                f"manifest canonical sha256 mismatch: recorded {recorded}, recomputed {recomputed}; "
                f"failing closed"
            )
        canonical_ok = True

    # Optional artifacts: verify only when file and recorded hash both exist.
    for filename, hash_keys in _OPTIONAL_HASHED:
        path = artifacts.get("utility" if filename == "utility.json" else filename)
        if path is None:
            continue
        hashes = summary_run.get("hashes")
        expected_raw: Any = None
        source: str | None = None
        for mapping, label in (
            (hashes if isinstance(hashes, Mapping) else {}, "summary_run.json:hashes"),
            (summary_run, "summary_run.json"),
        ):
            for key in hash_keys:
                if isinstance(mapping, Mapping) and mapping.get(key) is not None:
                    expected_raw, source = mapping[key], f"{label}.{key}"
                    break
            if expected_raw is not None:
                break
        if expected_raw is None:
            continue
        expected = _norm_hash(expected_raw, filename)
        actual = sha256_file(path)
        if actual != expected:
            raise CollectAnalyzeError(
                f"sha256 mismatch for {filename} ({path}): expected {expected} from {source}, "
                f"recomputed {actual}; failing closed"
            )
        checks[Path(filename).stem] = {
            "path": str(path),
            "sha256": actual,
            "expected_sha256": expected,
            "expected_source": source,
        }

    receipt: dict[str, Any] = {
        "summary_run_path": str(artifacts["summary_run"]),
        "summary_run_sha256": sha256_file(artifacts["summary_run"]),
        "run_status": summary_run.get("status"),
        "checks": checks,
        "manifest_canonical_sha256_verified": canonical_ok,
    }
    return receipt, artifacts


# ---------------------------------------------------------------------------
# analysis / utility
# ---------------------------------------------------------------------------

def load_utility_summary(utility_path: str | Path | None) -> Any | None:
    """Load ``utility.json`` as the ``utility_summary`` argument (None if absent)."""
    if utility_path is None:
        return None
    path = Path(utility_path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CollectAnalyzeError(f"cannot read utility.json {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise CollectAnalyzeError(f"invalid JSON in utility.json {path}: {exc}") from exc


def _import_exp6_analysis() -> Any:
    try:
        return importlib.import_module("bbq_jpp.exp6_analysis")
    except ImportError as exc:
        raise CollectAnalyzeError(f"cannot import bbq_jpp.exp6_analysis: {exc}") from exc


def _load_records(analysis: Any, results_path: Path) -> list[dict[str, Any]]:
    error_type = getattr(analysis, "Exp6AnalysisError", ValueError)
    try:
        if hasattr(analysis, "load_records"):
            return list(analysis.load_records(results_path))
        records: list[dict[str, Any]] = []
        with results_path.open("r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, start=1):
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise CollectAnalyzeError(f"{results_path}:{lineno}: invalid JSON: {exc}") from exc
        if hasattr(analysis, "validate_records"):
            return list(analysis.validate_records(records))
        return records
    except CollectAnalyzeError:
        raise
    except error_type as exc:  # frozen schema violation -> fail closed
        raise CollectAnalyzeError(f"results schema validation failed for {results_path}: {exc}") from exc


def _run_analysis(analysis: Any, records: Any, *, n_boot: int, utility_summary: Any) -> dict[str, Any]:
    fn = getattr(analysis, "analyze_records", None) or getattr(analysis, "summarize_records", None)
    if fn is None:
        raise CollectAnalyzeError(
            "bbq_jpp.exp6_analysis exposes neither analyze_records nor summarize_records"
        )
    desired: dict[str, Any] = {
        "n_boot": int(n_boot),
        "seed": int(getattr(analysis, "DEFAULT_SEED", 20261209)),
        "utility_summary": utility_summary,
    }
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs = desired
    else:
        kwargs = {k: v for k, v in desired.items() if k in params}
    error_type = getattr(analysis, "Exp6AnalysisError", ValueError)
    try:
        summary = fn(records, **kwargs)
    except error_type as exc:
        raise CollectAnalyzeError(f"exp6 analysis failed: {exc}") from exc
    if not isinstance(summary, Mapping) or "verdict" not in summary:
        raise CollectAnalyzeError("exp6 analysis summary is not a mapping with a 'verdict' key; failing closed")
    return dict(summary)


def _to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [_to_jsonable(v) for v in sorted(value, key=repr)]
    if isinstance(value, Path):
        return str(value)
    item = getattr(value, "item", None)
    if callable(item):
        return _to_jsonable(item())
    return str(value)


# ---------------------------------------------------------------------------
# plot rendering (import primary; subprocess fallback documented above)
# ---------------------------------------------------------------------------

def _load_plot_module() -> Any:
    try:
        return importlib.import_module("plot_exp6")
    except ImportError:
        sibling = REPO / "scripts" / "plot_exp6.py"
        if not sibling.is_file():
            raise
        spec = importlib.util.spec_from_file_location("plot_exp6", sibling)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load plot_exp6 from {sibling}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def _render_plot(summary: Mapping[str, Any], out_dir: Path, summary_path: Path) -> list[str]:
    render = None
    try:
        module = _load_plot_module()
        render = (
            getattr(module, "render", None)
            or getattr(module, "render_figure", None)
            or getattr(module, "plot_summary", None)
        )
    except Exception:
        render = None
    if render is not None:
        try:
            params = inspect.signature(render).parameters
        except (TypeError, ValueError):
            params = {}
        if "fmt" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            written = render(summary, out_dir, fmt="both")
        else:
            written = render(summary, out_dir)
        return [str(p) for p in (written or [])]
    # Subprocess fallback: python scripts/plot_exp6.py --summary ... --out-dir ...
    script = REPO / "scripts" / "plot_exp6.py"
    if not script.is_file():
        raise CollectAnalyzeError(f"plot_exp6 import unavailable and fallback script missing: {script}")
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "--summary", str(summary_path),
             "--out-dir", str(out_dir), "--format", "both"],
            capture_output=True, text=True, timeout=600, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise CollectAnalyzeError(
            f"plot_exp6 subprocess fallback timed out after 600s: {exc}"
        ) from exc
    except OSError as exc:
        raise CollectAnalyzeError(
            f"plot_exp6 subprocess fallback failed to launch: {exc}"
        ) from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-2000:]
        raise CollectAnalyzeError(f"plot_exp6 subprocess fallback failed (rc={proc.returncode}): {tail}")
    return [str(out_dir / "curve.png"), str(out_dir / "curve.pdf")]


# ---------------------------------------------------------------------------
# verdict block
# ---------------------------------------------------------------------------

def _fmt_gate(name: str, entry: Any) -> str:
    if isinstance(entry, Mapping):
        bits = []
        if "pass" in entry:
            bits.append(f"pass={entry.get('pass')!r}")
        if entry.get("value") is not None:
            bits.append(f"value={entry.get('value')!r}")
        threshold = entry.get("threshold", entry.get("threshold_floor"))
        if threshold is not None:
            bits.append(f"threshold={threshold!r}")
        ci = entry.get("ci95")
        if ci is not None:
            bits.append(f"ci95={ci!r}")
        return f"  {name}: " + (" ".join(bits) if bits else repr(entry))
    return f"  {name}: pass={entry!r}"


def format_verdict_block(
    summary: Mapping[str, Any],
    *,
    plots: Any = None,
    csvs: Any = None,
    summary_path: Any = None,
) -> str:
    """Human-readable verdict block: verdict/subtype/gates/rung2 (+ outputs)."""
    lines = [
        f"verdict: {summary.get('verdict', 'unknown')}",
        f"subtype: {summary.get('subtype')}",
    ]
    if summary.get("verdict_detail") is not None:
        lines.append(f"verdict_detail: {summary.get('verdict_detail')}")
    if "strong" in summary:
        lines.append(f"strong: {summary.get('strong')!r}")
    provenance = summary.get("_collect_analyze")
    if isinstance(provenance, Mapping):
        verification = provenance.get("verification")
        if isinstance(verification, Mapping) and verification.get("run_status") is not None:
            lines.append(f"run_status: {verification.get('run_status')!r}")
    lines.append("gates:")
    gates = summary.get("gates")
    if isinstance(gates, Mapping) and gates:
        for name in sorted(gates, key=str):
            lines.append(_fmt_gate(str(name), gates[name]))
    else:
        lines.append("  (not reported)")
    rung2 = summary.get("rung2")
    if isinstance(rung2, Mapping):
        lines.append(
            "rung2: "
            f"licensed={rung2.get('licensed')!r} status={rung2.get('status')!r} "
            f"reason={rung2.get('reason')!r} "
            f"flips_denominator={rung2.get('flips_denominator')!r} "
            f"flip_rate={rung2.get('flip_rate')!r} "
            f"unknown_delta_pp={rung2.get('unknown_delta_pp')!r} "
            f"unknown_margin_change={rung2.get('unknown_margin_change')!r} "
            f"utility_drop_pp={rung2.get('utility_drop_pp')!r}"
        )
    else:
        lines.append(f"rung2: {rung2!r}")
    if summary.get("verdict") == "SUPPORT":
        lines.append(
            "note_9_16: SUPPORT triggers one rerun kernel (DAS seeds +777, same freeze) "
            "before STRONG wording is used publicly; preliminary until rerun concordance"
        )
    if summary_path is not None:
        lines.append(f"summary: {summary_path}")
    if csvs:
        lines.append(f"csvs: {csvs}")
    if plots:
        lines.append(f"plots: {list(plots)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def collect_and_analyze(
    run_dir: str | Path,
    out_dir: str | Path,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    render_plot: bool = True,
) -> dict[str, Any]:
    """Verify, analyze, write summary/CSVs, render plot; return result dict.

    Fail-closed ordering: hash verification and the (pure) analysis/schema
    checks complete before ``out_dir`` is created or any output is written.
    The written ``summary.json`` is the analysis summary plus a
    ``_collect_analyze`` provenance entry (verification receipt + inputs).
    """
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 0:
        raise CollectAnalyzeError(f"n_boot must be a non-negative int, got {n_boot!r}")
    # (1) Hash verification against summary_run.json -- before any writes.
    receipt, artifacts = _verify_artifacts(run_dir)

    # (2) Load + analyze (utility_summary from utility.json when present).
    analysis = _import_exp6_analysis()
    records = _load_records(analysis, artifacts["results"])
    utility_summary = load_utility_summary(artifacts.get("utility")) if "utility" in artifacts else None
    summary = _run_analysis(analysis, records, n_boot=n_boot, utility_summary=utility_summary)
    summary["_collect_analyze"] = {
        "run_dir": str(Path(run_dir)),
        "n_boot": int(n_boot),
        "utility_summary_present": "utility" in artifacts,
        "verification": receipt,
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    summary_path.write_text(
        json.dumps(_to_jsonable(summary), indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    error_type = getattr(analysis, "Exp6AnalysisError", ValueError)
    try:
        csvs = analysis.write_csvs(summary, records, out)
    except error_type as exc:
        raise CollectAnalyzeError(f"write_csvs failed: {exc}") from exc
    csvs = {str(k): str(v) for k, v in dict(csvs).items()} if isinstance(csvs, Mapping) else {}

    # (3) Plot render (import primary, subprocess fallback in _render_plot).
    plots: list[str] = []
    if render_plot:
        plots = _render_plot(summary, out, summary_path)

    # (4) Verdict block (printed by the CLI; returned here for callers/tests).
    block = format_verdict_block(summary, plots=plots, csvs=csvs, summary_path=summary_path)
    return {
        "summary": summary,
        "summary_path": str(summary_path),
        "csvs": csvs,
        "plots": plots,
        "verification": receipt,
        "verdict_block": block,
    }


analyze_collected_run = collect_and_analyze


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect-analyze a collected Exp-6 run (hash-verify, analyze, plot)")
    parser.add_argument("--run-dir", required=True, help="collected run dir (files at root or under outputs/)")
    parser.add_argument("--out-dir", required=True, help="output dir for summary.json, CSVs, curve plot (e.g. reports/exp6)")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT, help="bootstrap draws (default 10000, frozen)")
    parser.add_argument("--no-plot", action="store_true", help="skip plot_exp6 rendering (summary/CSVs still written)")
    args = parser.parse_args(argv)
    try:
        result = collect_and_analyze(
            args.run_dir, args.out_dir, n_boot=args.n_boot, render_plot=not args.no_plot
        )
    except CollectAnalyzeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(result["verdict_block"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
