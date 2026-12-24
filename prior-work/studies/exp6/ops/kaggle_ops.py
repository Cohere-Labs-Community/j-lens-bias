#!/usr/bin/env python
"""Local Kaggle control plane: build, preflight, push, watch, collect.

Design constraints enforced here (see research/04b-orchestrator.md):

* one authenticated, account-scoped wrapper: the token is read from a per-account
  file/env var, placed only in the child environment, and never printed or stored;
* one live job per account: a push is refused while another kernel is QUEUED/RUNNING;
* no duplicate versions: an accepted push is persisted, and a second push for the same
  payload is refused locally without invoking the CLI. There is no delete code path,
  so a second version cannot be created here;
* a 5-minute QUEUED budget measured from push acceptance, ending in
  ``RECOVERY_REQUIRED(queue_timeout)`` with sanitized receipts, never an automatic retry;
* outputs are downloaded through the v1 API only, with every member name and every
  existing ancestor validated before the first mkdir/write, and byte caps enforced
  while streaming. ``kaggle kernels output`` is never invoked.

Commands never push during offline tests; ``--dry-run`` stops after the gates.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable, Sequence

QUEUE_TIMEOUT_S = 300
POLL_INTERVAL_S = 20
POLL_TOTAL_CAP_S = 6 * 3600
MAX_LIST_PAGES = 50
MAX_OUTPUT_PAGES = 50
RECEIPT_LIMIT = 16 * 1024
ACCEPTED_PROOFS = {"local_v1_line", "remote_v1_history"}
DEFAULT_REQUIRED_ARTIFACTS = ("manifest.json", "units.jsonl")
TERMINAL_STATES = {
    "verified", "verified_partial", "terminal_error", "terminal_cancelled_acknowledged",
    "auth_failed", "auth_identity_mismatch", "inventory_incomplete", "preflight_failed",
    "duplicate_version_detected", "version_evidence_missing", "push_rejected",
    "download_rejected", "poll_deadline_exceeded",
}
RECOVERABLE_STATES = {"pushing", "pushed", "queued", "running", "complete"}

DEFAULT_TOKEN_FILE = {
    "asura212": r"C:\Users\AstralK\AppData\Local\Temp\opencode\asura-token.txt",
    "astralks": r"C:\Users\AstralK\.kaggle\access_token",
}
ACCOUNTS = tuple(DEFAULT_TOKEN_FILE)
CRED_STRIP = {
    "KAGGLE_KEY", "KAGGLE_USERNAME", "KAGGLE_API_TOKEN", "KAGGLE_CONFIG_DIR",
    "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "XDG_CONFIG_HOME",
}
KAGGLE_API_HOSTS = {"kaggle.com", "www.kaggle.com"}
DOWNLOAD_HOSTS = {"kaggle.com", "www.kaggle.com", "kaggleusercontent.com",
                  "storage.googleapis.com"}
DOWNLOAD_HOST_SUFFIXES = (".kaggleusercontent.com",)
REDIRECT_CODES = {301, 302, 303, 307, 308}
MAX_DOWNLOAD_REDIRECTS = 5
TITLE_RE = re.compile(r"qj-([0-9a-f]{12})(?:-s(\S+))?")
STATE_RE = re.compile(r"\b(QUEUED|RUNNING|COMPLETE|ERROR|CANCEL_ACKNOWLEDGED|NOT_FOUND)\b")
VERSION_RE = re.compile(r"Kernel version (\d+) successfully pushed")
VERSION_ANY_RE = re.compile(r"Kernel version .*successfully pushed", re.I)
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
REJECTION_RE = re.compile(
    r"(?i)(invalid|forbidden|unauthori[sz]ed|not found|already exists|permission denied|"
    r"bad request|metadata|authentication failed)"
)


def _load_builder():
    path = Path(__file__).resolve().parents[1] / "scripts" / "build_kaggle.py"
    spec = importlib.util.spec_from_file_location("bbq_kaggle_builder", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = _load_builder()


class OpsError(Exception):
    exit_code = 1
    reason = "failed"


class PreflightError(OpsError):
    exit_code = 3
    reason = "preflight_failed"


class AuthError(OpsError):
    exit_code = 4
    reason = "auth_failed"


class BusyError(OpsError):
    exit_code = 2
    reason = "blocked_remote_busy"


class RecoveryRequired(OpsError):
    exit_code = 5
    reason = "recovery_required"

    def __init__(self, reason: str, message: str = "", origin: float | None = None):
        super().__init__(message or reason)
        self.reason = reason
        self.origin = origin


class ControlError(OpsError):
    exit_code = 7
    reason = "control_failure"


class DownloadError(OpsError):
    exit_code = 6
    reason = "download_rejected"


@dataclass(frozen=True)
class Limits:
    files: int = 500
    per_file: int = 2 * 1024 ** 3
    per_run: int = 8 * 1024 ** 3


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _secret_variants(secret: str) -> set[str]:
    if not secret or len(secret) < 8:
        return set()
    return {
        secret,
        base64.b64encode(secret.encode()).decode(),
        base64.urlsafe_b64encode(secret.encode()).decode(),
    }


def sanitize_text(value: object, secrets: Iterable[str] = (), limit: int = RECEIPT_LIMIT) -> str:
    """Strip ANSI, exact/b64 token variants, bearer headers and env assignments."""
    text = ANSI_RE.sub("", str(value))
    for secret in secrets:
        for variant in _secret_variants(secret):
            text = text.replace(variant, "[REDACTED]")
    text = re.sub(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{8,}", "Bearer [REDACTED]", text)
    text = re.sub(r"(?i)\b(?:hf|sk|ghp|gho|ghs|ghu)_[A-Za-z0-9]{16,}", "[REDACTED]", text)
    text = re.sub(r"(?i)(KAGGLE_(?:API_TOKEN|KEY)|HF_TOKEN|HUGGING_FACE_HUB_TOKEN)\s*[=:]\s*\S+",
                  r"\1=[REDACTED]", text)
    if len(text) > limit:
        half = limit // 2
        text = f"{text[:half]}\n...[{len(text) - limit} bytes truncated]...\n{text[-half:]}"
    return text


def assert_sanitized(text: str, secrets: Iterable[str] = ()) -> None:
    for secret in secrets:
        for variant in _secret_variants(secret):
            if variant and variant in text:
                raise ControlError("receipt_sanitization_failed")
    if re.search(r"\b(?:hf|sk|ghp|gho|ghs|ghu)_[A-Za-z0-9]{16,}", text):
        raise ControlError("receipt_sanitization_failed")


def load_token(account: str, env: dict[str, str] | None = None) -> str:
    """Resolve one account's token. Error messages never include the value."""
    env = dict(os.environ if env is None else env)
    scoped = env.get(f"KAGGLE_TOKEN_{account.upper()}")
    if env.get("KAGGLE_API_TOKEN") and not scoped:
        raise AuthError("generic KAGGLE_API_TOKEN would cross accounts")
    token = (scoped or "").strip()
    if not token:
        raw_path = env.get(f"KAGGLE_TOKEN_FILE_{account.upper()}") or DEFAULT_TOKEN_FILE.get(account)
        if not raw_path:
            raise AuthError(f"token_file_missing account={account}")
        path = Path(raw_path)
        if not path.is_file():
            raise AuthError(f"token_file_missing account={account} path={path}")
        raw = path.read_text(encoding="utf-8-sig").strip()
        if raw.startswith("{"):
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise AuthError(f"token_malformed account={account}") from exc
            token = str(data.get("key") or data.get("token") or "").strip()
        else:
            token = raw
    if len(token) < 20 or any(ch.isspace() for ch in token):
        raise AuthError(f"token_malformed account={account}")
    return token


def validate_member_name(name: object) -> str:
    """Reject absolute, UNC, ADS, empty and parent-traversing names."""
    if not isinstance(name, str) or not name.strip():
        raise DownloadError("empty_member_name")
    if "\x00" in name:
        raise DownloadError("nul_member_name")
    if name.startswith(("/", "\\")) or name.startswith("//") or re.match(r"^[A-Za-z]:", name):
        raise DownloadError(f"absolute_member_name:{name}")
    normalized = name.replace("\\", "/")
    if ":" in normalized:
        raise DownloadError(f"ads_member_name:{name}")
    pure = PurePosixPath(normalized)
    if pure.is_absolute() or any(part in ("", ".", "..") for part in pure.parts):
        raise DownloadError(f"unsafe_member_name:{name}")
    return normalized


def url_host(url: str) -> str:
    return (urllib.parse.urlsplit(url or "").hostname or "").rstrip(".").lower()


def validate_download_url(url: str) -> str:
    """Only HTTPS Kaggle/download hosts may be fetched, with no custom port."""
    parsed = urllib.parse.urlsplit(url or "")
    if parsed.scheme.lower() != "https":
        raise DownloadError(f"insecure_download_url:{parsed.scheme or 'none'}")
    host = url_host(url)
    if not host:
        raise DownloadError("download_url_missing_host")
    if parsed.port not in (None, 443):
        raise DownloadError(f"download_url_unexpected_port:{parsed.port}")
    if host not in DOWNLOAD_HOSTS and not host.endswith(DOWNLOAD_HOST_SUFFIXES):
        raise DownloadError(f"download_host_not_allowed:{host}")
    return host


def headers_for_host(headers: dict, host: str) -> dict:
    """Bearer auth is sent only to Kaggle API hosts."""
    if host in KAGGLE_API_HOSTS:
        return dict(headers)
    return {key: value for key, value in headers.items() if key.lower() != "authorization"}


def strip_authorization(headers: dict) -> dict:
    return {key: value for key, value in headers.items() if key.lower() != "authorization"}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def assert_containment(root: Path, target: Path) -> None:
    root = Path(root).resolve()
    try:
        rel = Path(target).resolve().relative_to(root)
    except ValueError as exc:
        raise DownloadError(f"target_outside_root:{target}") from exc
    current = root
    for part in rel.parts[:-1]:
        current = current / part
        if current.exists():
            info = os.lstat(current)
            if current.is_symlink() or getattr(info, "st_file_attributes", 0) & 0x400:
                raise DownloadError(f"ancestor_reparse:{current}")
            if not current.is_dir():
                raise DownloadError(f"ancestor_not_directory:{current}")


def parse_version_evidence(stdout: str) -> tuple | None:
    """Return ('numeric', n) / ('no_number',) / ('ambiguous',) / None (no line)."""
    numbers = VERSION_RE.findall(stdout or "")
    distinct = sorted({int(n) for n in numbers})
    if len(distinct) == 1:
        return ("numeric", distinct[0])
    if len(distinct) > 1:
        return ("ambiguous",)
    if VERSION_ANY_RE.search(stdout or ""):
        return ("no_number",)
    return None


def parse_remote_state(text: str) -> str | None:
    match = STATE_RE.search((text or "").upper())
    return match.group(1) if match else None


def resolve_required(files: dict, required: Sequence[str]) -> dict[str, str]:
    """Map each required artifact to its actual downloaded path.

    Kaggle may return ``manifest.json`` or ``outputs/manifest.json``; both are accepted.
    """
    paths: dict[str, str] = {}
    for name in required:
        for candidate in (name, f"outputs/{name}"):
            if candidate in files:
                paths[name] = candidate
                break
    return paths


def parse_required_artifacts(value: str | Iterable[str] | None = None) -> tuple[str, ...]:
    """Parse a collect required-artifact contract. Pure: no credentials or I/O.

    Accepts ``None`` (the pilot default ``manifest.json,units.jsonl``), a
    comma-separated string (``--required a.json,b.jsonl``), or a sequence of
    names (which may themselves contain commas). Raises ``ValueError`` for
    empty, duplicate, or unsafe names.
    """
    if value is None:
        return DEFAULT_REQUIRED_ARTIFACTS
    if isinstance(value, (bytes, bytearray, dict)):
        raise ValueError(f"invalid required artifacts: {value!r}")
    if isinstance(value, str):
        raw_items: list[object] = value.split(",")
    elif isinstance(value, Iterable):
        raw_items = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError(f"invalid required artifact: {item!r}")
            raw_items.extend(item.split(","))
    else:
        raise ValueError(f"invalid required artifacts: {value!r}")
    names: list[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            raise ValueError(f"invalid required artifact: {item!r}")
        name = item.strip()
        if not name:
            raise ValueError("empty required artifact")
        if "\\" in name or name.endswith("/"):
            raise ValueError(f"invalid required artifact: {name!r}")
        try:
            validated = validate_member_name(name)
        except OpsError as exc:
            raise ValueError(str(exc)) from exc
        if validated in names:
            raise ValueError(f"duplicate required artifact: {validated!r}")
        names.append(validated)
    if not names:
        raise ValueError("empty required artifact set")
    return tuple(names)


def normalize_inventory_row(row: dict) -> dict:
    author = row.get("author") or row.get("owner") or row.get("username") or ""
    slug = row.get("slug") or row.get("kernelSlug") or ""
    ref = row.get("ref") or row.get("kernelRef") or (
        f"{author}/{slug}" if author and slug else "")
    return {
        "ref": str(ref),
        "title": str(row.get("title") or row.get("kernelTitle") or ""),
        "status": str(row.get("status") or row.get("lastRunStatus") or "").upper(),
        "author": str(author),
        "slug": str(slug),
    }


class Ops:
    def __init__(self, run_root: str | Path, *, cli: Sequence[str] | None = None,
                 clock: Callable[[], float] | None = None,
                 sleep: Callable[[float], None] | None = None,
                 http_get: Callable | None = None,
                 limits: Limits | None = None,
                 env: dict[str, str] | None = None):
        self.run_root = Path(run_root)
        self.cli_prefix = list(cli or ["kaggle"])
        self.clock = clock or time.time
        self.sleep = sleep or time.sleep
        self.http_get = http_get or self.default_http_get
        self.limits = limits or Limits()
        self.env = dict(os.environ if env is None else env)
        self.secrets: list[str] = []

    # -- process plumbing -------------------------------------------------
    def _child_env(self, token: str) -> tuple[dict[str, str], Path]:
        cred_root = Path(tempfile.gettempdir()) / "bbq-jq-credhome"
        cred_root.mkdir(parents=True, exist_ok=True)
        home = Path(tempfile.mkdtemp(prefix="credhome-", dir=cred_root))
        (home / ".kaggle").mkdir(mode=0o700, exist_ok=True)
        env = {k: v for k, v in self.env.items()
               if k.upper() not in CRED_STRIP and not k.upper().startswith("KAGGLE_TOKEN")}
        env.update({
            "HOME": str(home),
            "USERPROFILE": str(home),
            "KAGGLE_CONFIG_DIR": str(home / ".kaggle"),
            "KAGGLE_API_TOKEN": token,
            "PYTHONIOENCODING": "utf-8",
        })
        return env, home

    def run_cli(self, args: Sequence[str], account: str, token: str,
                timeout: int = 600) -> tuple[int, str, str]:
        env, home = self._child_env(token)
        argv = [*self.cli_prefix, *args]
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                                  env=env, encoding="utf-8", errors="replace")
            return proc.returncode, proc.stdout or "", proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return 124, out, err
        except OSError as exc:
            raise AuthError(f"cli_unavailable:{type(exc).__name__}") from exc
        finally:
            shutil.rmtree(home, ignore_errors=True)

    def assert_identity(self, account: str) -> tuple[str, dict]:
        token = load_token(account, self.env)
        rc, out, err = self.run_cli(["config", "view"], account, token, timeout=120)
        username = ""
        if rc == 0:
            match = re.search(r"(?im)^\s*(?:-\s*)?username:\s*(\S+)", out)
            if match:
                username = match.group(1).strip()
        if not username or username.lower() != account.lower():
            raise AuthError(f"auth_identity_mismatch expected={account} asserted={username or 'none'}")
        return token, {"expected": account, "asserted": username, "ok": True,
                       "method": "config_view"}

    # -- remote reads -----------------------------------------------------
    @staticmethod
    def parse_inventory_page(out: str) -> tuple[list[dict], str | None]:
        """Parse the CLI's JSON body and its separately printed page token."""
        token_match = re.search(r"(?m)^\s*Next Page Token\s*=\s*(\S+)\s*$", out)
        next_page = token_match.group(1) if token_match else None
        json_start = min((index for index in (out.find("["), out.find("{")) if index >= 0),
                         default=-1)
        if json_start < 0:
            if re.search(r"(?im)^\s*Not found\s*$", out) and not next_page:
                return [], None
            raise AuthError("inventory_unparseable")
        try:
            body = json.loads(out[json_start:])
        except json.JSONDecodeError as exc:
            raise AuthError("inventory_unparseable") from exc
        if isinstance(body, dict):
            raw_rows = body.get("kernels") or body.get("data") or []
            next_page = next_page or body.get("nextPageToken") or body.get("next_page_token")
        else:
            raw_rows = body
        if not isinstance(raw_rows, list) or any(not isinstance(row, dict) for row in raw_rows):
            raise AuthError("inventory_unparseable")
        return raw_rows, next_page

    def remote_inventory(self, account: str, token: str) -> list[dict]:
        rows: list[dict] = []
        page: str | None = None
        seen: set[str] = set()
        for _ in range(MAX_LIST_PAGES):
            args = ["kernels", "list", "--mine", "--format", "json", "--page-size", "100"]
            if page:
                args += ["--page-token", page]
            rc, out, _ = self.run_cli(args, account, token, timeout=180)
            if rc != 0:
                raise AuthError("inventory_listing_failed")
            raw_rows, next_page = self.parse_inventory_page(out)
            for row in raw_rows:
                normalized = normalize_inventory_row(row)
                ref_owner = normalized["ref"].split("/", 1)[0] if normalized["ref"] else ""
                if ref_owner and ref_owner.lower() != account.lower():
                    raise AuthError("auth_identity_mismatch")
                if normalized["ref"]:
                    rows.append(normalized)
            if not next_page:
                break
            if next_page in seen:
                raise AuthError("inventory_incomplete")
            seen.add(next_page)
            page = next_page
        else:
            raise AuthError("inventory_incomplete")

        # The CLI listing has no status column. Query every listed kernel so the
        # one-live-job gate is based on evidence rather than a fabricated field.
        for row in rows:
            if not row["ref"]:
                raise AuthError("inventory_status_failed")
            try:
                row["status"] = self.remote_status(account, row["ref"].split("/", 1)[1], token)
            except OpsError as exc:
                raise AuthError("inventory_status_failed") from exc
        return rows

    def remote_status(self, account: str, slug: str, token: str) -> str:
        rc, out, err = self.run_cli(["kernels", "status", f"{account}/{slug}"], account, token,
                                    timeout=120)
        if rc != 0:
            if re.search(r"(?i)not found|404", out + err):
                return "NOT_FOUND"
            raise AuthError("status_failed")
        state = parse_remote_state(out)
        if state is None:
            raise ControlError("status_unparseable")
        return state

    @staticmethod
    def find_slug(rows: Iterable[dict], slug: str) -> dict | None:
        for row in rows:
            if row.get("slug") == slug or row.get("ref", "").lower().endswith("/" + slug.lower()):
                return row
        return None

    @staticmethod
    def owns(row: dict, payload_hash: str, account: str) -> str:
        match = TITLE_RE.search(row.get("title", ""))
        if not match:
            return "unknown"
        if match.group(1) != payload_hash[:12]:
            return "foreign"
        ref_owner = str(row.get("ref", "")).split("/", 1)[0]
        if ref_owner and ref_owner.lower() != account.lower():
            return "foreign"
        return "own"

    @staticmethod
    def other_live(rows: Iterable[dict], account: str, slug: str) -> bool:
        own_ref = f"{account}/{slug}".lower()
        return any(row.get("status") in {"QUEUED", "RUNNING"}
                   and row.get("ref", "").lower() != own_ref for row in rows)

    # -- local state ------------------------------------------------------
    def run_dir(self, record: dict) -> Path:
        shard = record.get("shard")
        return (self.run_root / record["payload_hash"] / record["account"]
                / f"s{shard if shard is not None else 'none'}")

    def state_path(self, record: dict) -> Path:
        return self.run_dir(record) / "state.json"

    def load_state(self, record: dict) -> dict:
        path = self.state_path(record)
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return {
            "schema": "bbq-jq-state/1",
            "account": record["account"],
            "shard": record.get("shard"),
            "slug": record["slug"],
            "payload_hash": record["payload_hash"],
            "state": "prepared",
            "version": None,
            "version_proof": None,
            "push_intent_at": None,
            "push_accepted_at": None,
            "statuses": [],
            "recovery": None,
            "created_at": utcnow(),
        }

    def save_state(self, record: dict, state: dict) -> None:
        path = self.state_path(record)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        text = json.dumps(state, indent=2, sort_keys=True) + "\n"
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    def write_receipt(self, record: dict, op: str, *, state: str,
                      exit_code: int | None = None, remote_status: str | None = None,
                      version: int | None = None, version_proof: str | None = None,
                      reason: str | None = None, stdout: str = "", stderr: str = "",
                      extra: dict | None = None) -> Path:
        secrets = tuple(self.secrets)
        payload = {
            "schema": "bbq-jq-receipt/1",
            "op": op,
            "account": record["account"],
            "shard": record.get("shard"),
            "slug": record["slug"],
            "kernel_ref": record.get("kernel_ref"),
            "payload_hash": record["payload_hash"],
            "state": state,
            "exit_code": exit_code,
            "remote_status": remote_status,
            "version": version,
            "version_proof": version_proof,
            "reason": reason,
            "stdout_tail": sanitize_text(stdout, secrets),
            "stderr_tail": sanitize_text(stderr, secrets),
            "utc": utcnow(),
        }
        payload.update(extra or {})
        payload["redactions"] = sum(
            str(value).count("[REDACTED]") for value in payload.values())
        path = self.run_dir(record) / "receipts"
        path.mkdir(parents=True, exist_ok=True)
        target = path / f"{int(self.clock() * 1000):013d}-{op}-{uuid.uuid4().hex[:6]}.json"
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        try:
            assert_sanitized(text, secrets)
        except ControlError:
            target.write_text(json.dumps({
                "schema": "bbq-jq-receipt/1", "op": op, "state": "receipt_sanitization_failed",
                "account": record["account"], "utc": utcnow(),
            }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            raise
        target.write_text(text, encoding="utf-8")
        return target

    # -- build / push -----------------------------------------------------
    def verify(self, build_dir: str | Path) -> dict:
        try:
            return builder.verify_build(build_dir, secrets=tuple(self.secrets))
        except builder.BuildError as exc:
            raise PreflightError(f"build_invalid:{exc}") from exc

    def preflight(self, build_dir: str | Path, account: str) -> dict:
        record = self.verify(build_dir)
        if record["account"] != account:
            raise PreflightError(f"build_account_mismatch:{record['account']}")
        token, identity = self.assert_identity(account)
        self.secrets.append(token)
        rows = self.remote_inventory(account, token)
        hit = self.find_slug(rows, record["slug"])
        own = self.owns(hit, record["payload_hash"], account) if hit else None
        busy = self.other_live(rows, account, record["slug"])
        info = {
            "payload_hash": record["payload_hash"],
            "slug": record["slug"],
            "kernel_ref": record["kernel_ref"],
            "identity": identity["asserted"],
            "inventory_rows": len(rows),
            "own_kernel_present": bool(hit),
            "ownership": own,
            "other_live": busy,
            "state": self.load_state(record)["state"],
        }
        self.write_receipt(record, "preflight", state="preflight_ok", remote_status="inventory",
                           extra=info)
        if busy:
            raise BusyError("blocked_remote_busy")
        return info

    def push(self, build_dir: str | Path, account: str, *, dry_run: bool = False) -> dict:
        record = self.verify(build_dir)
        if record["account"] != account:
            raise PreflightError(f"build_account_mismatch:{record['account']}")
        state = self.load_state(record)
        if state.get("version") == 1 and state.get("version_proof") in ACCEPTED_PROOFS:
            self.write_receipt(record, "push", state=state["state"], exit_code=ControlError.exit_code,
                               reason="duplicate_push_refused", version=1,
                               version_proof=state["version_proof"])
            raise ControlError("duplicate_push_refused")
        if state.get("state") == "RECOVERY_REQUIRED":
            raise RecoveryRequired((state.get("recovery") or {}).get("reason", "recovery_required"))

        token, identity = self.assert_identity(account)
        self.secrets.append(token)
        rows = self.remote_inventory(account, token)
        hit = self.find_slug(rows, record["slug"])
        if hit:
            own = self.owns(hit, record["payload_hash"], account)
            if own == "own":
                reason = "version_unverified"
                state["state"] = "RECOVERY_REQUIRED"
                state["recovery"] = {"reason": reason, "latched_at": self.clock(),
                                     "origin": state.get("push_accepted_at")}
                self.save_state(record, state)
                self.write_receipt(record, "push", state="RECOVERY_REQUIRED", reason=reason,
                                   remote_status=hit.get("status"),
                                   exit_code=RecoveryRequired.exit_code)
                raise RecoveryRequired(reason, "owned kernel present without version proof")
            reason = "slug_foreign" if own == "foreign" else "ownership_unverified"
            state["state"] = "RECOVERY_REQUIRED"
            state["recovery"] = {"reason": reason, "latched_at": self.clock(),
                                 "origin": state.get("push_intent_at")}
            self.save_state(record, state)
            self.write_receipt(record, "push", state="RECOVERY_REQUIRED", reason=reason,
                               remote_status=hit.get("status"), exit_code=RecoveryRequired.exit_code)
            raise RecoveryRequired(reason, f"kernel {record['slug']} is not provably ours")
        if self.other_live(rows, account, record["slug"]):
            self.write_receipt(record, "push", state="blocked_remote_busy", exit_code=BusyError.exit_code,
                               remote_status="inventory", reason="blocked_remote_busy")
            raise BusyError("blocked_remote_busy")
        if dry_run:
            return {"dry_run": True, "slug": record["slug"],
                    "payload_hash": record["payload_hash"], "identity": identity["asserted"]}

        state["state"] = "pushing"
        state["push_intent_at"] = self.clock()
        self.save_state(record, state)
        rc, out, err = self.run_cli(["kernels", "push", "-p", str(Path(build_dir).resolve())],
                                    account, token, timeout=600)
        return self.record_push(record, state, account, token, rc, out, err)

    def record_push(self, record: dict, state: dict, account: str, token: str,
                    rc: int, out: str, err: str) -> dict:
        evidence = parse_version_evidence(out)
        rows = self.remote_inventory(account, token)
        hit = self.find_slug(rows, record["slug"])

        if rc != 0:
            if REJECTION_RE.search(err) and not hit:
                state["state"] = "push_rejected"
                self.save_state(record, state)
                self.write_receipt(record, "push", state="push_rejected", exit_code=7,
                                   reason="push_rejected", stdout=out, stderr=err)
                raise ControlError("push_rejected")
            reason = "push_indeterminate"
            state["state"] = "RECOVERY_REQUIRED"
            state["recovery"] = {"reason": reason, "latched_at": self.clock(),
                                 "origin": state.get("push_intent_at")}
            self.save_state(record, state)
            self.write_receipt(record, "push", state="RECOVERY_REQUIRED", exit_code=5,
                               reason=reason, stdout=out, stderr=err)
            raise RecoveryRequired(reason, "push outcome indeterminate")

        if evidence and evidence[0] == "numeric" and evidence[1] == 1:
            if not hit:
                raise RecoveryRequired("version_unverified", "push accepted but kernel not visible")
            own = self.owns(hit, record["payload_hash"], account)
            if own != "own":
                reason = "slug_foreign" if own == "foreign" else "ownership_unverified"
                state["state"] = "RECOVERY_REQUIRED"
                state["recovery"] = {"reason": reason, "latched_at": self.clock(),
                                     "origin": state.get("push_intent_at")}
                self.save_state(record, state)
                self.write_receipt(record, "push", state="RECOVERY_REQUIRED", exit_code=5,
                                   reason=reason, stdout=out, stderr=err)
                raise RecoveryRequired(reason, "version 1 belongs to another payload")
            state.update(state="pushed", version=1, version_proof="local_v1_line",
                         push_accepted_at=self.clock())
            state["recovery"] = None
            state["statuses"].append({"utc": utcnow(), "state": "PUSHED"})
            self.save_state(record, state)
            self.write_receipt(record, "push", state="pushed", exit_code=0, version=1,
                               version_proof="local_v1_line", stdout=out, stderr=err)
            return {"state": "pushed", "version": 1, "version_proof": "local_v1_line",
                    "slug": record["slug"], "payload_hash": record["payload_hash"],
                    "kernel_ref": record["kernel_ref"]}

        if evidence and evidence[0] == "numeric":
            version = evidence[1]
            state["state"] = "duplicate_version_detected"
            self.save_state(record, state)
            self.write_receipt(record, "push", state="duplicate_version_detected", exit_code=7,
                               reason="duplicate_version_detected", version=version,
                               stdout=out, stderr=err)
            raise ControlError(f"duplicate_version_detected version={version}")

        if evidence and evidence[0] == "ambiguous":
            state["state"] = "version_evidence_missing"
            self.save_state(record, state)
            self.write_receipt(record, "push", state="version_evidence_missing", exit_code=7,
                               reason="version_evidence_missing", stdout=out, stderr=err)
            raise ControlError("version_evidence_missing")

        reason = "version_unverified"
        state["state"] = "RECOVERY_REQUIRED"
        state["recovery"] = {"reason": reason, "latched_at": self.clock(),
                             "origin": state.get("push_intent_at")}
        self.save_state(record, state)
        self.write_receipt(record, "push", state="RECOVERY_REQUIRED", exit_code=5,
                           reason=reason, stdout=out, stderr=err)
        raise RecoveryRequired(reason, "push has no numeric version evidence")

    # -- watch / collect ---------------------------------------------------
    def watch(self, build_dir: str | Path, account: str, *,
              queue_timeout: int = QUEUE_TIMEOUT_S,
              poll_interval: int = POLL_INTERVAL_S,
              max_total: int = POLL_TOTAL_CAP_S) -> dict:
        record = self.verify(build_dir)
        state = self.load_state(record)
        if state.get("version_proof") not in ACCEPTED_PROOFS:
            raise ControlError("version_unverified")
        if state.get("state") not in {"pushed", "queued", "running", "complete"}:
            raise ControlError(f"state_not_watchable:{state.get('state')}")
        origin = state.get("push_accepted_at") or state.get("push_intent_at")
        if not origin:
            raise ControlError("unknown_push_origin")
        token, _ = self.assert_identity(account)
        self.secrets.append(token)
        deadline = self.clock() + max_total
        unparseable = 0
        while self.clock() < deadline:
            try:
                remote = self.remote_status(account, record["slug"], token)
            except ControlError:
                unparseable += 1
                if unparseable >= 3:
                    raise
                self.sleep(poll_interval)
                continue
            unparseable = 0
            state["statuses"].append({"utc": utcnow(), "state": remote})
            self.save_state(record, state)

            if remote == "QUEUED":
                if self.clock() - origin >= queue_timeout:
                    try:
                        _, logs, _ = self.run_cli(["kernels", "logs", record["kernel_ref"]],
                                                  account, token, timeout=120)
                    except OpsError:
                        logs = ""
                    state["state"] = "RECOVERY_REQUIRED"
                    state["recovery"] = {"reason": "queue_timeout", "origin": origin,
                                         "latched_at": self.clock(),
                                         "queue_timeout_s": queue_timeout}
                    self.save_state(record, state)
                    self.write_receipt(record, "watch", state="RECOVERY_REQUIRED", exit_code=5,
                                       reason="queue_timeout", remote_status="QUEUED",
                                       stdout=logs,
                                       extra={"observed_queue_s": round(self.clock() - origin, 3)})
                    raise RecoveryRequired("queue_timeout", origin=origin)
            elif remote == "RUNNING":
                state["state"] = "running"
                self.save_state(record, state)
            elif remote == "COMPLETE":
                state["state"] = "complete"
                self.save_state(record, state)
                self.write_receipt(record, "watch", state="complete", exit_code=0,
                                   remote_status="COMPLETE",
                                   version=state.get("version"),
                                   version_proof=state.get("version_proof"))
                return {"state": "complete", "slug": record["slug"],
                        "payload_hash": record["payload_hash"]}
            elif remote in {"ERROR", "CANCEL_ACKNOWLEDGED"}:
                try:
                    _, logs, _ = self.run_cli(["kernels", "logs", record["kernel_ref"]],
                                              account, token, timeout=120)
                except OpsError:
                    logs = ""
                state["state"] = f"terminal_{remote.lower()}"
                self.save_state(record, state)
                self.write_receipt(record, "watch", state=state["state"], exit_code=1,
                                   reason="terminal_error", remote_status=remote, stdout=logs)
                raise ControlError(f"terminal_{remote.lower()}")
            elif remote == "NOT_FOUND":
                state["state"] = "RECOVERY_REQUIRED"
                state["recovery"] = {"reason": "push_indeterminate", "origin": origin,
                                     "latched_at": self.clock()}
                self.save_state(record, state)
                raise RecoveryRequired("push_indeterminate", "kernel disappeared")
            self.sleep(poll_interval)
        self.write_receipt(record, "watch", state="poll_deadline_exceeded", exit_code=5,
                           reason="poll_deadline_exceeded")
        raise RecoveryRequired("poll_deadline_exceeded")

    def collect(self, build_dir: str | Path, account: str,
                dest: str | Path | None = None,
                required: str | Iterable[str] | None = None) -> dict:
        try:
            required = parse_required_artifacts(required)
        except ValueError as exc:
            raise ControlError(f"invalid_required:{exc}") from exc
        record = self.verify(build_dir)
        state = self.load_state(record)
        if state.get("version_proof") not in ACCEPTED_PROOFS:
            raise ControlError("version_unverified")
        if state.get("state") != "complete":
            raise ControlError(f"state_not_complete:{state.get('state')}")
        token, _ = self.assert_identity(account)
        self.secrets.append(token)
        dest = Path(dest) if dest else self.run_dir(record) / "outputs"
        dest.mkdir(parents=True, exist_ok=True)
        state["collect_required"] = list(required)
        self.save_state(record, state)
        try:
            files = self.api_output(account, token, record["slug"], dest, self.limits)
            paths = resolve_required(files, required)
            missing = [name for name in required if name not in paths]
            if missing:
                # One refetch; the server prefix is unknown until a page is listed.
                files.update(self.api_output(account, token, record["slug"], dest, self.limits))
                paths = resolve_required(files, required)
                missing = [name for name in required if name not in paths]
        except AuthError as exc:
            self.write_receipt(record, "collect", state="auth_failed", exit_code=4,
                               reason=exc.reason, stderr=str(exc),
                               extra={"required": list(required)})
            raise
        except OpsError as exc:
            self.write_receipt(record, "collect", state="download_rejected", exit_code=6,
                               reason=exc.reason, stderr=str(exc),
                               extra={"required": list(required)})
            raise
        verified = {"schema": "bbq-jq-verified/1", "account": account,
                    "shard": record.get("shard"), "slug": record["slug"],
                    "payload_hash": record["payload_hash"], "files": files,
                    "required": list(required), "required_paths": paths,
                    "required_ok": not missing, "verified_at": utcnow()}
        (dest / "verified.json").write_text(json.dumps(verified, indent=2, sort_keys=True) + "\n",
                                            encoding="utf-8")
        self.write_receipt(record, "collect", state="verified" if not missing else "verified_partial",
                           exit_code=0 if not missing else 6,
                           reason=None if not missing else "missing_required",
                           extra={"file_count": len(files), "missing": missing,
                                  "required": list(required),
                                  "required_paths": paths})
        if missing:
            raise DownloadError(f"missing_required:{missing}")
        return verified

    # -- API-only download ------------------------------------------------
    @staticmethod
    def default_http_get(url: str, headers: dict, timeout: int = 120):
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, {}, exc.read()

    @staticmethod
    def default_open_url(url: str, headers: dict, timeout: int = 300):
        opener = urllib.request.build_opener(_NoRedirectHandler)
        try:
            return opener.open(urllib.request.Request(url, headers=headers), timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code in REDIRECT_CODES:
                return exc              # redirect disposition is decided by _open_redirects
            if exc.code in (401, 403):
                raise AuthError("download_auth_failed") from exc
            raise DownloadError(f"download_http_{exc.code}") from exc

    open_url = default_open_url

    def _open_redirects(self, url: str, headers: dict, timeout: int = 300):
        """Follow redirects manually: allowlist every hop and never leak the bearer."""
        current = url
        previous_host: str | None = None
        for _ in range(MAX_DOWNLOAD_REDIRECTS + 1):
            host = validate_download_url(current)
            hop_headers = headers_for_host(headers, host)
            if previous_host is not None and host != previous_host:
                hop_headers = strip_authorization(hop_headers)
            response = self.open_url(current, hop_headers, timeout)
            status = getattr(response, "status", None) or getattr(response, "code", None) or 200
            if status in REDIRECT_CODES:
                response_headers = getattr(response, "headers", None) or {}
                location = (response_headers.get("Location")
                            or response_headers.get("location"))
                close = getattr(response, "close", None)
                if close:
                    close()
                if not location:
                    raise DownloadError("redirect_without_location")
                current = urllib.parse.urljoin(current, location)
                validate_download_url(current)      # reject before opening the next hop
                previous_host = host
                continue
            if status in (401, 403):
                close = getattr(response, "close", None)
                if close:
                    close()
                raise AuthError("download_auth_failed")
            if status >= 400:
                close = getattr(response, "close", None)
                if close:
                    close()
                raise DownloadError(f"download_http_{status}")
            return response
        raise DownloadError("too_many_redirects")

    def stream_to(self, url: str, tmp: Path, headers: dict, cap: int) -> int:
        tmp = Path(tmp)
        if cap <= 0:
            raise DownloadError("size_cap_exceeded")
        written = 0
        try:
            response = self._open_redirects(url, headers)
            try:
                with tmp.open("wb") as handle:
                    while True:
                        chunk = response.read(1 << 20)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > cap:
                            raise DownloadError("size_cap_exceeded")
                        handle.write(chunk)
            finally:
                close = getattr(response, "close", None)
                if close:
                    close()
            return written
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def api_output(self, account: str, token: str, slug: str, dest: Path,
                   limits: Limits, only: set[str] | None = None) -> dict:
        headers = {"Authorization": f"Bearer {token}"}
        files: list[tuple[str | None, str | None]] = []
        page: str | None = None
        seen: set[str] = set()
        for _ in range(MAX_OUTPUT_PAGES):
            query = {"user_name": account, "kernel_slug": slug}
            if page:
                query["page_token"] = page
            url = "https://www.kaggle.com/api/v1/kernels/output?" + urllib.parse.urlencode(query)
            if url_host(url) not in KAGGLE_API_HOSTS:
                raise DownloadError(f"api_host_not_allowed:{url_host(url)}")
            status, _, body = self.http_get(url, headers, 120)
            if status in (401, 403):
                raise AuthError("auth_failed")
            if status == 404:
                raise DownloadError("output_missing")
            if status != 200:
                raise DownloadError(f"output_http_{status}")
            try:
                payload = json.loads(body.decode("utf-8") if isinstance(body, (bytes, bytearray)) else body)
            except (ValueError, UnicodeDecodeError) as exc:
                raise DownloadError("output_unparseable") from exc
            if not isinstance(payload, dict):
                raise DownloadError("output_unparseable")
            for item in payload.get("files") or []:
                if not isinstance(item, dict):
                    raise DownloadError("output_member_invalid")
                files.append((item.get("fileName") or item.get("file_name"), item.get("url")))
            next_page = payload.get("nextPageToken") or payload.get("next_page_token")
            if not next_page:
                break
            if next_page in seen:
                raise DownloadError("pagination_repeat")
            seen.add(next_page)
            page = next_page
        else:
            raise DownloadError("pagination_cap")
        if len(files) > limits.files:
            raise DownloadError("file_count_cap")

        root = Path(dest).resolve()
        plan: list[tuple[str, str, Path]] = []
        for name, url in files:
            rel = validate_member_name(name)
            if only is not None and rel not in only:
                continue
            target = root / rel
            assert_containment(root, target)
            if url:
                validate_download_url(url)
            plan.append((rel, url or "", target))

        for _, _, target in plan:
            target.parent.mkdir(parents=True, exist_ok=True)
            assert_containment(root, target)

        staged: list[tuple[str, Path, Path, int]] = []
        total = 0
        results: dict[str, dict] = {}
        try:
            for rel, url, target in plan:
                if not url:
                    raise DownloadError(f"missing_member_url:{rel}")
                cap = min(limits.per_file, limits.per_run - total)
                tmp = root / f".part-{uuid.uuid4().hex}"
                written = self.stream_to(url, tmp, headers, cap)
                total += written
                staged.append((rel, tmp, target, written))
            for rel, tmp, target, written in staged:
                os.replace(tmp, target)
                results[rel] = {"sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                                "size": written}
            staged = []
        finally:
            for _, tmp, _, _ in staged:
                Path(tmp).unlink(missing_ok=True)
        return results


# -- CLI -------------------------------------------------------------------
def dispatch(args: argparse.Namespace) -> dict:
    ops = Ops(args.run_root)
    if args.command == "build":
        record = builder.build(args.out, account=args.account, shard=args.shard,
                               config_path=args.config, force=args.force, kernel_type=args.kernel_type,
                               entrypoint=getattr(args, "entrypoint", builder.DEFAULT_ENTRYPOINT))
        return {"build_dir": str(Path(args.out).resolve()), "slug": record["slug"],
                "payload_hash": record["payload_hash"],
                "entrypoint": record.get("entrypoint", builder.DEFAULT_ENTRYPOINT),
                "entrypoint_harness_path": record.get("entrypoint_harness_path"),
                "notebook_bytes": record["notebook_bytes"], "reused": record["reused"]}
    if args.command == "preflight":
        return ops.preflight(args.build_dir, args.account)
    if args.command == "push":
        return ops.push(args.build_dir, args.account, dry_run=args.dry_run)
    if args.command == "watch":
        return ops.watch(args.build_dir, args.account, queue_timeout=args.queue_timeout,
                         poll_interval=args.poll)
    if args.command == "collect":
        return ops.collect(args.build_dir, args.account, dest=args.dest,
                           required=getattr(args, "required", None))
    raise SystemExit(f"unknown command: {args.command}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, *, need_build: bool = True, need_account: bool = True):
        if need_account:
            p.add_argument("--account", required=True, choices=ACCOUNTS)
        if need_build:
            p.add_argument("--build-dir", required=True)
        p.add_argument("--run-root", default="runs")

    build_p = sub.add_parser("build", help="build a payload directory")
    common(build_p)
    build_p.add_argument("--shard", type=int, default=None)
    build_p.add_argument("--out", required=True)
    build_p.add_argument("--config", default=None)
    build_p.add_argument("--force", action="store_true")
    build_p.add_argument("--kernel-type", choices=("notebook", "script"), default="notebook")
    build_p.add_argument("--entrypoint", default=builder.DEFAULT_ENTRYPOINT,
                         help="dotted module invoked as python -m <entrypoint>")

    common(sub.add_parser("preflight", help="static checks + identity + inventory"))

    push_p = sub.add_parser("push", help="one push after the gates")
    common(push_p)
    push_p.add_argument("--dry-run", action="store_true")

    watch_p = sub.add_parser("watch", help="poll status with the 300 s QUEUED budget")
    common(watch_p)
    watch_p.add_argument("--queue-timeout", type=int, default=QUEUE_TIMEOUT_S)
    watch_p.add_argument("--poll", type=int, default=POLL_INTERVAL_S)

    collect_p = sub.add_parser("collect", help="API-only bounded output download")
    common(collect_p)
    collect_p.add_argument("--dest", default=None)
    collect_p.add_argument("--required", type=parse_required_artifacts, default=None,
                           help="comma-separated required artifacts "
                                "(default manifest.json,units.jsonl)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = dispatch(args)
    except builder.BuildError as exc:
        print(json.dumps({"ok": False, "state": "preflight_failed",
                          "error": type(exc).__name__, "detail": str(exc)}))
        return 3
    except OpsError as exc:
        print(json.dumps({"ok": False, "state": exc.reason,
                          "error": type(exc).__name__, "detail": str(exc)}))
        return exc.exit_code
    print(json.dumps({"ok": True, **result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
