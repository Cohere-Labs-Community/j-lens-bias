# FINAL AUDIT lens 02 — `exp6_data` manifest assertions + twin recomputation

**Check date:** 2026-12-12. **Mode:** read-only code audit + executed probes (no repo writes except this file).
**Scope:** `src/bbq_jpp/exp6_data.py` (`exp6_manifest`, `pair_twin`, subset functions), `src/bbq_jpp/exp6_runner.py` Phase-0 manifest/twin wiring, `config.exp6.json`, `tests/test_exp6_data.py`.

## Verdict summary

| Axis | Result | Severity |
|---|---|---|
| Twin flags recomputed from canonical parents (not child copies) | **VERIFIED** — both divergence directions | PASS |
| Split-side verification (parents) + child stratum transitivity | **VERIFIED** for pairs | PASS |
| Member/top-field consistency inside `exp6_manifest` | **GAP (VERIFIED by probe)** — attests inconsistent parents | LOW (prod-safe, see §2.2) |
| Utility-item split/condition verification inside manifest | **GAP (VERIFIED by probe)** | LOW (prod-safe, see §2.3) |
| Frozen sizes incl. v1.5 train=192 | **VERIFIED** — all sources agree, 512 rejected | PASS (stale doc text, §3.2) |
| Runner `twin_by_pair_id` canonicalization | Latent only — prod-safe by object identity, no assert | LOW (§4) |

No BLOCKING finding on the production runner path. The two manifest-standalone gaps are defense-in-depth holes, not reachable through `run_exp6` Phase 0 as wired today.

Evidence base: `PYTHONPATH=src python -m pytest tests/test_exp6_data.py -q` → **24 passed**; custom probes A/B/B2/D/E below re-executed 2026-12-12 (probe script in session temp, fixtures reused from `tests/test_exp6_data.py`).

---

## 1. Twin recomputation from canonical parents — VERIFIED

**Definition (unchanged, correct layer):** `pair_twin` = either member's (or top-level) exact question string ∈ calibration question set (`exp6_data.py:318-355`); calib set built from supplied discovery pairs (`:336-346`, manifest `:1090`). Matches frozen exact/either-member/question-only rule (SYNTHESIS-FREEZE.md:68; `p2-twin-definition.md:37`); normalized/question+options variants remain post-run sensitivities (§10 of freeze), not the primary flag — correctly absent from the manifest gate path.

**Canonical-parent wiring (VERIFIED by read):**

- `_twin_entry(records, canonical_by_id)` resolves each record's twin source from the canonical map when supplied (`exp6_data.py:1094-1104`).
- Eval and control entries pass `heldout_by_id`; train passes `discovery_by_id` (`:1174-1181`, twin counts `:1216-1218`). Control uses the **heldout grandparent**, not the eval child copy — stronger than immediate-parent chaining.
- `twin.pairs` dict is built only from discovery+heldout parents (`:1208-1212`); discovery/heldout subset entries use themselves as parents (`:1172-1173`), which is correct by construction (discovery pairs are trivially twin=True since their own questions populate the calib set — expected, not a defect).

**Probe A (both directions, VERIFIED):** parent heldout pair made non-twin (unique questions), eval/control child copies deep-copied with questions set to calibration strings. Runner-style `pair_twin(child)` = `True`, `pair_twin(parent)` = `False`, yet manifest attests `twin.pairs[id]=False`, eval entry `{'twin': False}`, control entry `{'twin': False}`, counts eval `{twin:31, non_twin:1}`, control `{twin:7, non_twin:1}`. The existing suite covers the mirror direction (parent twin → child divergent still `True`, `test_exp6_data.py:905-938`). Child question divergence is thus **corrected, not rejected** — by design; note the manifest's stratum check (§2.1) does not cover question strings, so divergent child copies pass attestation with parent-corrected flags.

## 2. Split-side verification

### 2.1 Parents + transitive children — VERIFIED

- `_assert_split_membership` runs before subset/recompute checks (`exp6_data.py:911-928`): every discovery pair's template must be in `template_splits[cat]["calibration"]`, every heldout pair's in `["test"]`; unknown category/side/spec fails closed (`:880-909`).
- Suite regressions pass: forged discovery-on-test and heldout-on-calibration both raise (`test_exp6_data.py:881-902`).
- Children are covered transitively: subset relations (`:935-944`), discovery∩heldout = ∅ (`:945-948`), then `_assert_same_strata` requiring child `(category, label_type, template)` == parent copy (`:950-965`). **Probe B (VERIFIED):** eval child copy retemplated `101→2` raises `eval_pairs copy … has stratum ('Gender_identity','label','2') != heldout_pairs copy (…,'101')`.
- Ordering is fail-closed: split → subset/stratum → innerval-train exclusion (`:967-975`) → sizes (§3) → hash-rule recomputation of eval/control/train/utility from parents (`:1018-1035`).

### 2.2 GAP (LOW): member/top inconsistency attested by manifest alone

`_pair_category`/`_pair_template` prefer top-level fields and fall back to members (`exp6_data.py:162-187`); `exp6_manifest` never calls `_assert_pair_invariants` (`:358-397`, invoked only from `load_exp6_frame:441`).

**Probe B2 (VERIFIED):** discovery parent with top-level `Gender_identity/2` (calibration) but member category/template tampered to `Race_ethnicity/103` → manifest **attests without raising** (train count 5, twin True). Split, stratum, train-recompute, and token-audit paths all key off the top-level fields, so the tampered members are invisible to the manifest.

*Prod safety (INFERRED):* unreachable via `run_exp6` — Phase-0 parents come directly from `load_exp6_frame`, which asserts `_assert_pair_invariants` per usable pair (`exp6_data.py:441`) and builds pairs from a single neg member (`data.py:258-262`). Severity LOW; fix would be calling `_assert_pair_invariants` (or at least member/top category+template equality) inside `exp6_manifest` before split checks.

### 2.3 GAP (LOW): utility items carry no split/condition attestation

`utility_subset_items ⊆ utility_items_all` is checked (`exp6_data.py:941-944`) and bottom-hash membership recomputed (`:1032-1035`), but item template/condition/category are never verified against `template_splits["test"]` or `disambig`.

**Probe D (VERIFIED):** all utility items retemplated to calibration `"2"` and condition flipped to `"ambig"` → manifest attests (utility count 5). *Prod safety (INFERRED):* `load_exp6_frame` filters utility items to disambig + test templates (`exp6_data.py:459-467`). LOW.

## 3. Frozen sizes — v1.5 train = 192 VERIFIED

### 3.1 Single-value agreement (VERIFIED by probe E + read)

- `exp6_data.FROZEN_TRAIN_N = 192` (`exp6_data.py:79`), bound as default to `train_subsample(n=…)` (`:610`) and `exp6_manifest(expected_train_n=…)` (`:798`); eval/control/utility = 256/128/128 (`:74-80`).
- Runner: `FROZEN_TRAIN_PAIRS_CAP = 192` (`exp6_runner.py:255`, freeze v1.5 §13); `parse_exp6_config` exact-value asserts train/eval/control/utility (`:491-504`, train at `:450,497`).
- `config.exp6.json:19` `"train_pairs_cap": 192`.
- Phase 0 selects `min(cfg, available)` per subset and passes cfg sizes explicitly to the manifest (`exp6_runner.py:2299-2320, 2359-2362`); manifest asserts `actual == min(requested, available)` with train available = discovery − innerval (`exp6_data.py:982-1007`).
- Probe E (VERIFIED): defaults print `256 128 192 128`, runner cap 192, cfg 192, manifest signature default 192; 192-pass / 512-reject covered by `test_exp6_data.py:946-1030` (part of the 24 passing). Frozen defaults on a small synthetic frame correctly raise (`eval_pairs size 32 != min(requested=256, available=160)`).

*Design note:* `expected_*_n`/`expected_sizes` overrides are an intentional escape hatch for small/test frames (`exp6_data.py:796-850`); the manifest alone does not pin 192 — the runner's config freeze closes it for production. Probe E confirmed an explicit override attests by design. Acceptable, but any future non-runner caller gets attestation at whatever sizes it requests.

### 3.2 Stale text (cosmetic, VERIFIED live)

Error/doc strings still say `256/128/256/128` (pre-v1.5 train=256): module docstring `exp6_data.py:30`, `exp6_manifest` docstring `:809`, and the live size-mismatch error `:1006` — reproduced verbatim in Probe E output. No functional effect (all comparisons use the constants), but the error message misstates the frozen train size. LOW/cosmetic.

## 4. Adjacent: runner-record twin flags (LOW, latent)

`exp6_runner.py:2337-2340` computes `twin_by_pair_id` via `pair_twin(p, …)` over the **eval child copies**, and per-record `twin=` fields (consumed by analysis TW gate) come from that dict (`:3212`); there is no assert that it equals the manifest's canonical `twin.pairs`. Probe A shows the two can diverge for divergent copies (`True` runner-style vs `False` manifest).

*Prod safety (VERIFIED):* in the current flow `eval_subset` returns the identical dict objects from `heldout_pairs` (probe identity check `True`; `exp6_data.py:512-516`), so runner and manifest flags coincide. Latent LOW — a one-line assert `twin_by_pair_id == manifest["twin"]["pairs"]`-restricted-to-eval after manifest build would close it permanently.

## Findings register

| # | Finding | Evidence | Severity |
|---|---|---|---|
| F2-1 | Manifest attests parents whose member category/template contradict top-level stratum | Probe B2 RAISE-absent; `exp6_data.py:162-187, 911-928`; invariants only at `:441` | LOW (unreachable via runner) |
| F2-2 | Manifest never verifies utility items are test-side/disambig | Probe D attests; `exp6_data.py:941-944` subset-only | LOW (unreachable via runner) |
| F2-3 | Runner twin flags not asserted equal to manifest canonical flags | `exp6_runner.py:2337-2340,3212`; Probe A divergence; identity mitigation VERIFIED | LOW (latent) |
| F2-4 | Stale `256/128/256/128` strings after v1.5 (train 192) | `exp6_data.py:30,809,1006`; Probe E live error text | Cosmetic |

**Positive verifications:** canonical-parent twin recomputation both directions (§1); split-side + transitive stratum checks (§2.1); frozen sizes 256/128/**192**/128 across data defaults, runner cap, config, and manifest attestation, with 512 fail-closed (§3.1); full data test file green (24 passed).
