# P5 — `config.exp6.json` deliverable note

Check date: 2026-12-09. Status: VERIFIED (script checks below).
Deliverable: repo-root `config.exp6.json` (flat layout; `exp6_runner.parse_exp6_config`
merges flat keys over `bbq_jpp.config.DEFAULT_CONFIG` and accepts an optional
`"exp6"` sub-mapping, which this file does not use).
Sources read: `research/exp6/SYNTHESIS-FREEZE.md` §2/§5/§9.12 (primary),
`config.example.json`, `src/bbq_jpp/exp6_runner.py` (`parse_exp6_config` defaults;
file may be edited concurrently by F3, so freeze text governs on conflict).

## Pilot pins (verbatim from `config.example.json`)

| Key | Value source |
|---|---|
| `model_id` | `config.example.json:model_id` = `Qwen/Qwen3.5-4B` |
| `model_revision` | `config.example.json:model_revision` |
| `tokenizer_sha256` | `config.example.json:tokenizer_sha256` |
| `lens_repo_revision` | `config.example.json:lens_repo_revision` |
| `bbq_revision` | `config.example.json:bbq_revision` |
| `lens_paths` (`J`, `JPP`) | `config.example.json:lens_paths` (verbatim nested object) |
| `lens_sha256` (`J`, `JPP`) | `config.example.json:lens_sha256` (verbatim nested object) |

Freeze §9.12 (line 73): pilot pins asserted; runner `_validate_frozen_pins`
fails closed unless these equal the frozen revisions. `primary_layer`,
`bootstrap_draws`, `output_dir`, `cache_dir`, `sample_seed` below are also
copied verbatim from `config.example.json` (same keys there).

## Exp-6 knobs (freeze defaults, explicit in file)

| Key | Value | Source |
|---|---|---|
| `ks` | `[1, 2, 4, 8, 16]` | Freeze §3 line 22 (per-k fit, k* = 8 primary); runner `parse_exp6_config` default `[1,2,4,8,16]` |
| `restarts` | `3` | Freeze §3 line 22 (3 restarts/k); runner default `3`. §9.2 (line 63): primary frame = converged restart with best inner-val fraction |
| `eval_pairs` | `256` | Freeze §2 line 16 + R3 line 10 (frozen stratified eval subset); runner frozen-count assert 256 (§9.12) |
| `control_pairs` | `128` | Freeze §2 line 16 + R3 line 10 (nested control subset); runner frozen-count assert 128 |
| `train_pairs_cap` | `512` | Freeze §2 line 17 (512 discovery training pairs); runner key name is `train_pairs_cap`, frozen-count assert 512 |
| `utility_items` | `128` | Freeze §2 line 18 (128 disambiguated utility items); §9.12 frozen counts `256/128/512/128`; runner asserts `utility_items == 128` |
| `innerval_per_category` | `4` | Freeze §2 line 17 (bottom-4 templates/category by `exp6-innerval` hash); `exp6_data.innerval_templates(per_category=4)` default. Record-only in this file: §9.12 (line 73) recomputes innerval internally from `template_splits` (no caller-supplied set), so the runner does not read this key — value stated for audit, effective value is the `exp6_data` default 4 |
| `shuffled_ladder` | `[10, 5, 3]` | Freeze §3 line 24 (B ∈ {10,5,3} by M1 timing); runner default `[10,5,3]`. Candidate ladder, not a fixed B — M1 (§5 line 44) selects |
| `random_ladder` | `[20, 10, 5]` | Freeze §3 line 25 (S ladder {20,10,5} by M1 timing); runner default `[20,10,5]`. Candidate ladder; M1 selects |
| `epochs` | `50` | Freeze §5 line 44 (epochs 50→30 is an M1 fallback decision, config value stays 50); runner default `50` |
| `steps_per_fit` | `null` | Runner default `None` = auto `epochs * ceil(n_train/batch)`; freeze-consistent (no fixed step cap frozen). Explicit `null`, not omitted |
| `primary_layer` | `24` | Freeze §7 line 53 ("at L24"); `config.example.json:primary_layer`; runner frozen pin 24 |
| `output_dir` | `/kaggle/working/outputs` | `config.example.json:output_dir`; runner/`load_real_*` path (CLI `--out-dir` may override) |
| `cache_dir` | `/kaggle/temp/cache` | `config.example.json:cache_dir` |
| `bootstrap_draws` | `10000` | Freeze §4 line 40 (template-cluster bootstrap, 10,000 same-draw paired); `config.example.json:bootstrap_draws` |
| `sample_seed` | `20261201` | `config.example.json:sample_seed`; runner `cfg.get("sample_seed", 20261201)` — the only seed the runner takes from config |

### Seed fields

- `sample_seed: 20261201` is explicit in the file (not left to `DEFAULT_CONFIG` fallback).
- Derived seeds are **not** config keys (hard-coded in runner, documented here for audit):
  DAS fit seed `sample_seed + 100000 + 1000*k + replicate` (`exp6_runner.fit_seed`);
  shuffled-target permutation seed `770000 + replicate` (`SHUFFLE_PERM_SEED_BASE`, `shuffle_perm_seed`).
  Changing `sample_seed` changes fit seeds via the formula; it does not change permutation seeds.

## Deliberately omitted pilot keys

`category_items`, `readout_layers`, `alpha`, `head_chunk_rows`, `max_new_tokens`
from `config.example.json` are not copied: Exp-6 uses the full frame (runner does
not call pilot `validate_config`), and these pilot-sample/readout knobs are not
Exp-6 config inputs. Omitting them does not affect `parse_exp6_config`, which
supplies `DEFAULT_CONFIG` fallbacks.

## Validation (VERIFIED, run 2026-12-09)

Script check (`python -c`, `json.loads` both files): JSON parses;
`PIN_DIFFS = NONE` for `model_id, model_revision, tokenizer_sha256,
lens_repo_revision, bbq_revision, lens_paths, lens_sha256, primary_layer,
bootstrap_draws, output_dir, cache_dir, sample_seed` vs `config.example.json`;
`KNOB_DIFFS = NONE` vs the freeze-default table above.
Runner check: `parse_exp6_config(json.load(config.exp6.json))` succeeds
(`PARSE_EXP6_CONFIG_OK`), confirming frozen pins (§9.12) and frozen counts
256/128/512/128 pass fail-closed validation, with `steps_per_fit=None` preserved.

No other files modified by this deliverable.
