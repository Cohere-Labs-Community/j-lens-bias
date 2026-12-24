# Routine Review E — exp6_runner integration (phases 0–8)

Check date: 2026-12-09. Scope (read-only): `src/bbq_jpp/exp6_runner.py`,
`tests/test_exp6_runner.py`, `research/exp6/SYNTHESIS-FREEZE.md` §3/§5;
cross-checked against `exp6_analysis.py` (record contract), `exp6_data.py`,
`das_train.py`, `controls.py`, `frame_interchange.py`, `downstream.py`,
`config.py`/`runner.py` pins, and `w1-13` (shuffled primary scheme incorporated
by reference in freeze §3). Labels: VERIFIED = read/executed in this review,
INFERRED = follows from cited code/text.

Tests (VERIFIED by execution): `python -m pytest tests/test_exp6_runner.py -q`
→ **29 passed** (25.79 s, exit 0; collected list matches the file's 29 tests).

## Verdict

**NOT READY for a frozen run — 1 BLOCKING, 4 MAJOR, 14 MINOR.**
The phase skeleton, record schema, subset flags, seed plumbing (π reuse,
restart seeds), G-EQ/M1 gating, and summary-hash sequencing are largely
contract-faithful (trace table below). The blocking defect is semantic: the
shuffled-label control actually wired in the runner is direction-stratified,
which the incorporated w1-13 primary scheme explicitly designs out (B1).
Config-pin enforcement (M1), the dead-ended M2 convergence flag (M2), the
utility operator actually implemented (M3), and shuffled init-seed asymmetry
(M4) must be fixed or formally re-frozen before any held-out scoring.

## Phase trace (0–8)

| Phase | Contract | Evidence |
|---|---|---|
| 0 frame/manifest | VERIFIED (1 wording nit, m12) | subsets + token-diff audit on all eval pairs + manifest written before any scoring in `run_exp6` (`exp6_runner.py:1060-1117`); exclusions recorded `:1109-1112` |
| 1 M0/G-EQ | VERIFIED structure; pricing nit m14 | first-20 discovery pairs `:1159`, frames k=1,16 `:1183`, tol 1e-3 `:161,1212-1213,1222`; Tier-2 probe `:1233-1265`, Tier-1 probe `:1266-1307`; `downstream.equivalence_check` compares both directions × ks (`downstream.py:820-847`) |
| 2 capture | VERIFIED | discovery finals all pairs, reusing first-20 `:1311-1318`; h24 for train+innerval `:1332-1336` (innerval-h24 deviation documented `:18-22`); eval finals/scored `:1341-1347`; utility finals `:1351-1354` |
| 3 M1 projection | VERIFIED structure; nit m14 | measured capture average `:1357-1359` + tier-specific step rate `:1362-1380`; ladder/epochs/execution-failure logic `:776-828`; manifest updated `:1382-1393` |
| 4 train | VERIFIED wiring; B1/M2/M4 | diff-PCA on all discovery `:1397-1402`; learned 3 restarts/k via `fit_seed` `:1466-1476`; π built once per replicate and reused across k `:1480-1500`; tier paths never mixed in `_fit` `:1449-1464` |
| 5 eval records | VERIFIED wiring; m5/m7 | primary clean/full/learned/diffpca on eval subset flags `:1617-1644`; control block incl. random/shuffled/complement/same-polarity/necessity on control subset `:1646-1731`; `_emit` flushes per record `:1571-1576` |
| 6 utility | M3 | clean / learned-k8 / full rows `:1751-1767`, summarised `:573-601,1769-1778` — but the operator is a polarity-mean ablation, not the named interchange arms |
| 7 overlap | VERIFIED wiring; m11 | frames for ALL held-out pairs `:1789-1795` (freeze §3 line 28); both members' atom tokens checked `:961-971`; exclusions dict `:972-977`; J spectrum `:1793` |
| 8 summary | VERIFIED sequencing; m8/m9 | hashes `:1802-1814`, manifest hash refreshed after final manifest update `:1855-1874` — except `total_elapsed…` is stale and `j24_spectrum.json` is unhashed |

Record schema vs `exp6_analysis` (VERIFIED compatible on the emitted path):
runner `RECORD_FIELDS` = 18 fields incl. `subset` (`exp6_runner.py:145-150`),
asserted in order at `:515`; analysis requires the other 17
(`exp6_analysis.py:139-157`) and treats `subset ∈ {eval,control}` as optional
(`:225-228`). Emitted conditions are a subset of analysis `CONDITIONS`
(`exp6_analysis.py:112-125`); `diffpca_shuffled` is analysis-legal but
runner-unwired (m1). Duplicate key incl. `alpha` (`exp6_analysis.py:256-257`)
makes dose records (alpha 0.5/2.0, `exp6_runner.py:1724-1731`) safe.
`necessity*` orientation is consistent: `source_key` = directional mate whose
clean record exists (`:1713-1722` vs analysis clean lookup
`exp6_analysis.py:337-350`); `same_polarity` `source_key` = donor, whose clean
record exists because the donor pool is built from eval members
(`:1543-1549,1699-1705`) and clean is emitted for every eval base (`:1617-1622`).
Subset flags: every record carries `subset` (builder requires non-empty,
`:438-439`); primaries on control pairs are emitted once as `"eval"`
(`:1617-1644`, docstring `:60-62`) and control arms as `"control"`
(`:1654-1731`), matching analysis' any-control-row pair resolution
(`exp6_analysis.py:326-329,377`). Random dedupe (k=8 slices for seeds < S
emitted once, `:1664-1665`) matches `project_plan` unique-forward accounting
(`:753`) for the default ladder S≥5.

MUST arms (default config): learned (all k × 3 restarts), diff-PCA S1,
shuffled, random Tier-1 k=8 + all-k S=5, complement-full, same-polarity,
necessity vs necessity-random — all wired (`:1466-1500,1617-1723`).
SHOULD arms: `random_in_complement` and dose wired through `project_plan`
greedy order (`:795-802,1564-1565,1690-1696,1724-1731`); remaining SHOULDs
unwired (m1/m2).

---

## BLOCKING

### B1. Shuffled-label control is direction-stratified — the exact shortcut w1-13 designs out
- Freeze §3 line 24 adopts the "13 primary scheme": permute at directed-example
  level within category×condition, pair-exclusion derangement, same π across k.
  w1-13 §5.2/§3b (lines 80, 131, 181) is explicit: permute **not** within
  direction/polarity, cross-direction pooling destroys the direction-mean
  shortcut (`E[t_perm|direction]` must be the pooled mean, donor-direction
  match ≈ 0.5 mandated as a manipulation check, lines 149-155).
- Runner wiring (`exp6_runner.py:1480-1493`) calls
  `das_train.permute_targets`, which deranges `margin_fixed_neg` and
  `margin_fixed_nonneg` as two independent within-category pools
  (`das_train.py:398-407` docstring, `:422-429` code). A neg-directed recipient
  therefore always receives a neg-direction target: the direction-conditional
  mean — exactly what a polarity-component learner can fit from `h_b` — is
  preserved by construction. The C_S gate (freeze §4 line 34) then tests a
  contaminated null.
- Same-π-across-k itself is VERIFIED correct (`:1481-1488` builds each
  replicate's permuted pairs once, `:1489-1493` reuses them for every k;
  indices stored `:1486-1488,1526`), as is pair-exclusion within each pool —
  but neither manipulation check (corr(t_perm,t_true), donor-direction rate)
  is computed anywhere in the runner (grep: no such code), so the 1.0
  donor-direction rate is invisible in `training_log.json`.
- Fix: pool directed targets across directions within category×condition with
  both-directed-members pair exclusion, or formally re-freeze the scheme as
  direction-stratified and re-derive the gate semantics. Originated in
  `das_train.py`; the runner inherits and ships it.

## MAJOR

### M1. Pilot pins are not enforced by the exp6 config path (model/lens/BBQ/layer/ks)
- `parse_exp6_config` starts from `DEFAULT_CONFIG` then blindly updates with
  config values (`exp6_runner.py:261-262`) and deliberately skips
  `validate_config` (`:10-12` — correct for pilot *counts*, wrong for pins).
  `primary_layer` is any int (`:285`); `ks` any positive ints (`:264-267`).
  w1-07 line 215 requires the exp6 loader to "still pin model revision +
  layer 24"; freeze §3 is L24 throughout (lines 22, 53) and pilot
  `validate_config` pins model/revision/layer (`config.py:58-61`).
- VERIFIED by execution: `parse_exp6_config({model_id:'x/y',
  model_revision:'deadbeef', primary_layer:7, ks:[1,4], lens_sha256:{...fabricated}})`
  accepted all values. Downstream mitigations are partial: tokenizer-hash
  constant + geometry check (`runner.py:89-95`) blocks most model swaps, but
  lens integrity is self-referential (expected sha read from the same config,
  `runner.py:130-141`), `bbq_revision` drives source download unchecked
  (`data.py:378`, `exp6_runner.py:1061`), and layer is free.
- Latent MUST-arm loss: with 8 ∉ ks, `learned8_rep0` is `None` (`:1536`) and
  complement/same-polarity/necessity/RIC/dose (gated `:1561-1565,1697`) and the
  learned utility arm (`:1753-1771`) silently vanish while summary status is
  still COMPLETE (`:1816`). Default ks includes 8, so the frozen-label path is
  safe only by config-file discipline, not code.
- Test gap: `test_config_defaults_filled` asserts only truthiness of
  model/revision (`tests/test_exp6_runner.py:111`), never the pinned values.

### M2. M2 convergence flag dead-ends — recorded, hashed, consumed nowhere
- Per-fit `converged` is logged for learned and shuffled fits
  (`exp6_runner.py:1471-1476,1495-1500`) into `training_log.json`
  (`:1519-1529`), whose hash enters the summary (`:1807`).
- But `summary_run.json` status depends only on `execution_failure` (`:1816`),
  no convergence summary is surfaced (`:1815-1853`), the record schema has no
  convergence field (`exp6_analysis.py:139-157`, VERIFIED by grep: no
  `converged` in `exp6_analysis.py` at all). Freeze §5 line 45 requires
  non-converged k-points be "excluded from SUPPORT"; neither runner nor
  analysis enforces or even joins this flag, so a COMPLETE run with
  non-converged fits flows into the analysis median unconditionally.

### M3. Utility operator is a polarity-mean ablation, not the frozen learned-k8/full interchange
- Freeze §2 line 18 names the arms only ("clean vs learned-k8 vs full
  accuracy + unknown rate"). What the runner implements (`:1751-1767`):
  source = (category, polarity) mean final from ambig discovery finals
  (`:1538-1541`, payload honestly states this at `:1776`); `learned_k8_ablation`
  replaces the item's Q8 projection with the mean's through the restart-0
  frame (`:1536,1756-1760`); `full_ablation` replaces the entire L24 residual
  with the mean vector (`full=True` shortcut, `frame_interchange.py:424-427`).
  Neither arm is a polarity-mate interchange, so Phase-6 numbers price
  mean-ablation damage, not damage from the interchange intervention that
  freeze §7 line 54 makes a gate for "controls the answer" wording. Restart-0
  frame (not the median-of-restarts estimand, freeze line 22) compounds it.
- If no k=8 rep-0 frame exists, the arm is recorded as `None` (`:1770-1771`)
  with summary status still COMPLETE — silent MUST-arm loss (see also M1).

### M4. Shuffled fits vary permutation only; learned median varies init+batch order
- Freeze §3 line 24: "init seeds matched to primary restarts". Runner matches
  every shuffled replicate to learned restart 0 per k (`:1491-1493`, docstring
  `:24-25`), while learned replicates 0–2 get distinct seeds (`:1467-1469`).
  The fit seed drives both QR init and batch-order RNG in both tiers
  (`das_train.py:701-703,1328-1330`), so B shuffled replicates share init and
  order and differ only in π, against a median-of-3 learned estimand — the
  under-dispersion w1-13 R-13.3 (line 182) warns about. Asymmetric robustness
  favours the SUPPORT side of C_S/T; at minimum this needs an explicit
  re-freeze note, matching docs claim ("matched to primary restarts", plural).

## MINOR

- **m1. SHOULD arms unwired:** `diffpca_shuffled` (freeze §3 line 27) is
  analysis-legal (`exp6_analysis.py:124`) but absent from runner `CONDITIONS`
  (`exp6_runner.py:152-156`), training, emission, and `project_plan` pricing —
  never enabled even with spare budget. Same for all-590 clean margins
  (freeze lines 10, 27; Phase 2 captures eval pairs only, `:1341-1347`) and
  audits I–K (freeze line 27; wording already withheld by §7 line 55). No
  verdict impact; completeness gap.
- **m2. Random-in-complement is a single seed-0 draw** (`:1564-1565,1690-1696`),
  gated by the SHOULD switch. Freeze demotes C2 to SHOULD, but as wired it
  supports no distribution statement (n=1) — label exploratory if reported.
- **m3. `subset` enum unenforced in the record builder** (`:438-439` accepts
  any non-empty string). VERIFIED by execution: builder accepts
  `subset='train'`; `exp6_analysis.validate_records` then rejects it
  (`exp6_analysis.py:226-227`). `run_exp6` hardcodes eval/control, so latent
  API only — enforce the enum in `record_from_scored`.
- **m4. Shuffle seed namespace deviates from the incorporated scheme:**
  runner base 770000 (`:164,863-865`) vs w1-13 `131000+b` (line 137), torch
  `randperm` vs specified PCG64 (line 133), and `training_log.json` stores raw
  indices (`:1526`) but no permutation hash / RNG version. Deterministic and
  disjoint from other namespaces, but a manifest expecting the frozen draws
  will not reproduce π. Fix together with B1.
- **m5. Extra arms and utility use restart-0 frame only** (`:1536` →
  complement `:1561-1562`, RIC `:1565`, same-polarity `:1707`, necessity
  `:1716`, dose `:1730`, utility `:1757`), while the primary learned estimand
  is the restart median. Disclosed nowhere in `summary_run.json`; analysis
  collapses these replicate-0-only records by mean.
- **m6. Evaluated frames ≠ saved frames:** Phase 5 scores the fp32 in-memory
  frames (`:1630-1644,1674-1682`); `subspaces.pt` stores fp16-converted copies
  (`:1502-1518`). The committed artifact is not bit-identical to what produced
  `results.jsonl`, and fp16 rounding can exceed the 1e-4 orthonormality
  tolerance (`controls.py:491`) if reloaded through validators.
- **m7. Silent frame-missing skips in Phase 5** (`:1630-1632` learned,
  `:1674-1676` shuffled): a missing frame drops records with no exclusion
  count while status stays COMPLETE. Unreachable on today's all-or-raise
  training path, but fail-closed (raise) is the correct contract.
- **m8. Timing fields:** `total_elapsed_sec_measured_phases` is summed before
  phase 8 runs (`:1801,1823`) and never updated after `_phase_done("phase8…")`
  (`:1872-1874`), so it ≠ sum of the final `phase_timings_sec`. Phase-1 timing
  (`:1216`) also excludes the Tier probes (`:1231-1307`), attributing them to
  Phase 2.
- **m9. Hash/config completeness:** `j24_spectrum.json` written (`:1794`) but
  absent from summary hashes (`:1802-1814`); `config_exp6` records
  model/layer/ks (`:1839-1852`) but not lens files/shas, `bbq_revision`,
  tokenizer sha, or `sample_seed`, so the pinned-input audit trail relies on
  the data manifest alone. `training_log.json` records raw cfg
  `steps_per_fit` (possibly `None`) rather than the effective plan steps
  (`:1523` vs `:838`).
- **m10. Durability:** per-record `handle.flush()` (`:1574`) protects against
  process crash but there is no `os.fsync` (grep: none in file); all JSON/pt
  writes are direct non-atomic (`:187-191,1115,1336,1518,1792`); Phase 5 opens
  `results.jsonl` with `"w"` (`:1571`), truncating any prior run in the same
  out-dir. Acceptable for a single Kaggle shot; corrupt-on-crash windows exist.
- **m11. Overlap reporting:** `r_eff` from `orthonormalize_atoms` is discarded
  (`:969`); exclusions (`:972-977`) count unrepresentable pairs but not
  rank-<2 frames (shape in the .pt encodes it, the summary cannot).
  `lens_maps=None` records `skipped_no_lens_maps` (`:1796-1797`) yet summary
  status stays COMPLETE (`:1816`) — injected-path latent, production `main`
  always supplies maps (`:1892`). Gain-aware atoms (freeze line 11 labelled
  sensitivity) are never built — `official_unit_atoms` only (`:968`).
- **m12. Audit/manifest wording:** token-diff failures are recorded in the
  manifest (`:1094-1112`) but the pairs are still scored — mitigated VERIFIED
  upstream because `exp6_data` asserts the same invariants fail-closed at load
  (`exp6_data.py:307-315,365`), making the runner failure list unreachable
  today. Docstring claims the manifest precedes "model load" (`:14-16`) but
  `main` loads the model before `run_exp6` (`:1891-1893`); manifest still
  precedes any scoring (`:1114`). Dead `eval_cand` dict (`:1340,1347`).
- **m13. M1 pricing approximations:** Tier-2 probe measures fwd+bwd to an
  edited-vector leaf only (`:1254-1263`), excluding QR/optimizer overhead the
  `project_plan` docstring claims is included (`:635-637`); G-EQ's ~160
  Tier-1/Tier-2 eval forwards are priced as only the +40 captures (`:747`);
  overlap rate is a hardcoded 0.05 s/pair never measured (`:628`, call site
  `:1362-1380` omits it). All small vs the 5.5 h budget; direction is
  under-pricing, so the execution-failure gate can fire late.
- **m14. Tier-1 path still captures h24 for train+innerval** (`:1332-1335`)
  though Tier-1 training needs only prompt ids + finals (already captured,
  `:1311-1318,1141`); wasted forwards are priced into M1 (`:746`), so this is
  conservative cost, not incorrectness.

## Required before a frozen run (priority order)

1. B1: direction-pooled directed-level permutation (or re-freeze with new gate
   semantics) + manipulation checks in `training_log` (m4 in same change).
2. M1: pin validation in `parse_exp6_config`/`main` (model id+revision, lens
   repo/files/shas, bbq revision, layer 24, ks ⊇ frozen set incl. 8) —
   separate from the deliberately-skipped pilot count validation.
3. M2: surface per-(k,replicate) convergence in `summary_run.json` and wire
   the SUPPORT exclusion (analysis join).
4. M3/M4: define the utility operator in the freeze (interchange vs ablation)
   and record the shuffled init-matching asymmetry as a frozen deviation or
   match replicate seeds to restarts.
5. m6/m7/m8/m9: cheap contract hardening (fp32-or-noted subspaces, fail-closed
   missing frames, stale total, spectrum/config hashes).
