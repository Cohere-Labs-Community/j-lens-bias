# Experiment Tracking & Mirror Observer

[Causal Lenses harness](../research/causal_lenses/README.md) · [Preregistration](../docs/causal-lenses/PREREGISTRATION.md) · [Archived Qwen4 guide](../prior-work/studies/exp_qwen4/README.md)

## Configuration

Run commands from the repository root. `make tracking-setup` installs the independent, locked Python 3.12 environment. Copy [.env.example](../.env.example) to a gitignored `.env` (`chmod 600 .env`) and fill your private credentials locally. Shell variables override matching file entries. The loader accepts uppercase or lowercase W&B names, reads only allowlisted keys, and never evaluates shell code.

`WANDB_PROJECT` and `WANDB_ENTITY` select the destination (default project for causal-lenses observer: `j-lens-causal-lenses`; leave `WANDB_ENTITY` unset to use your authenticated account default). With an API key the default mode is `online`; without a key the default is `offline`. Explicit `WANDB_MODE=online` requires `WANDB_API_KEY`; `WANDB_MODE=disabled` suppresses uploads. Local SDK data and receipts live in ignored `.tracking/`. Never deploy `.env` or `wandb` to accelerator hosts.

## Causal Lenses Mirror Observer

All `causal_lenses` runs log strictly from a local workstation `tracking/.venv` observer into `j-lens-causal-lenses` (overridable via `WANDB_ENTITY`/`WANDB_PROJECT` or `--entity`/`--project`). No `.env` file or `wandb` package is deployed onto TPU/GPU VMs.

The observer reads SHA-256-verified JSON receipts from an audited local mirror directory (configured via `CAUSAL_LENSES_MIRROR`, default `./mirror/causal_lenses`) across all eight canonical run types: `vm_bootstrap`, `gate0_gate1`, `staging`, `pilot_gates2_4`, `lens_fitting`, `discovery_interventions`, `predictors_cpu`, and `post_unblind_audit`.

```bash
# Dry-run inventory of mirror receipts, SHA-256 status, embargo checks, and sync state
scripts/track-causal-lenses status --mirror-dir "${CAUSAL_LENSES_MIRROR:-./mirror/causal_lenses}"

# One-shot idempotent backfill of all verified receipts
scripts/track-causal-lenses backfill --mirror-dir "${CAUSAL_LENSES_MIRROR:-./mirror/causal_lenses}"

# Continuous single-observer daemon for live runs (holds .tracking/causal_lenses_watch.lock)
scripts/track-causal-lenses watch --mirror-dir "${CAUSAL_LENSES_MIRROR:-./mirror/causal_lenses}" --interval 30

# Verify hosted W&B run histories match local receipts
scripts/track-causal-lenses verify --mirror-dir "${CAUSAL_LENSES_MIRROR:-./mirror/causal_lenses}"
```

Equivalent Make targets are `make causal-lenses-status`, `make causal-lenses-backfill`, `make causal-lenses-watch`, and `make causal-lenses-verify` (override via `CAUSAL_LENSES_MIRROR=...`).

- **Checksums & idempotency:** Every receipt must pass its matching `.sha256` sidecar before upload. Deterministic run IDs (`clens-<24hex>`) derive from `sha256(preregistration_lock_sha256 + run_kind + stage + model_id + receipt_id)` and are tracked atomically in ignored `.tracking/causal_lenses_ledger.json`, while `.tracking/causal_lenses_watch.lock` prevents concurrent watchers.
- **Provenance & compute metrics:** Every run logs `meta/preregistration_sha256`, `meta/receipt_sha256`, `meta/split_scope`, `compute/host_hours`, and `compute/chip_hours` (`= 4 * host_hours` on `v6e-4`), tagged `["causal-lenses", stage, run_kind, model_id, split_scope]`.
- **Fail-closed privacy & embargo firewall:** Receipts containing raw prompt text, example strings, credentials, or secret token patterns are rejected before W&B init, and VM network/IP fields are stripped. Sealed pre-unblinding outcomes (`confirmation`, `111`, `e3_full_write`, or algebraic full-write equivalents) are refused unless an external SHA-256-verified `--unblinding-lock` manifest sets `unblinding_approved: true` with matching `preregistration_sha256` and receipt SHA-256.

## Archived Studies & Historical Imports

Preview the curated import of archived study summaries (`prior-work/studies/`) using `tracking/.venv/bin/python tracking/historical.py`. Use `make wandb-history` to upload the 15 aggregate summaries, or `make tracking-test` for offline unit tests (no credentials or uploads).

## Live TPU Terminal Monitor (Optional)

Helper scripts live under [`prior-work/studies/tpu/`](../prior-work/studies/tpu/). Copy [`config.env.example`](../prior-work/studies/tpu/config.env.example) to a gitignored `prior-work/studies/tpu/config.env` or pass `--project`, `--zone`, and `--name`. Use `prior-work/studies/tpu/watch_tpu_top.sh --dry-run` to preview without connecting.
