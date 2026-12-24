# FINAL AUDIT lens 23 — runner overlap-frames phase vs `overlap_summary.json`

Check date: 2026-12-12. Scope (read-only, no subagents): `build_overlap_frames`
(mate equality, raw atoms, gain-aware, `r_eff`, exclusions) in
`src/bbq_jpp/exp6_runner.py` against `scripts/overlap_analysis.py`
(`compute_overlap_summary`) and the real artifact
`reports/exp6-run11/overlap_summary.json`, cross-checked against the local run
directory it names (`runs/7fc40255…/asura212/s0/outputs/outputs`:
`overlap_frames.pt`, `summary_run.json`). HEAD `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`.
Labels: **VERIFIED** = code read or artifact/probe executed this audit;
**INFERRED** = consequence of verified code/artifacts; **UNKNOWN** = not established.

## Verdict

**PASS for run-11 — no blocking discrepancy.** Runner exclusions, the saved
frames file, and the analysis denominators reconcile exactly:
590 universe = 434 framed + 156 unrepresentable + 0 mate-mismatch, every
analyzed group has 434 pairs with `r_eff=2`, and all 8,680 cone values use
raw atoms. The residual issues are latent/schema-level (the analysis ignores
the runner's persisted `*_r_eff`; mate-mismatch per-lens keys can never
differ; the 156 lump two sub-causes). The one claim-level caveat is unchanged:
the overlap estimand population is the **434 framed pairs**, not 590 — the 156
exclusions are concentrated in five Race templates (see §5).

## Snapshot / identification — VERIFIED

- `meta.run_dir` in the summary points to the local run dir above; its
  `summary_run.json` has `status=COMPLETE` and
  `hashes.overlap_frames_sha256 = 2e0fb14e7649c3768f1d869f259df2622e35b772f423da6ed5b69a1a3648455`
  (prefix as probed). Recomputed SHA256 of that dir's `overlap_frames.pt`
  (72,190,049 B) matches exactly.
- `denominators.runner_overlap_exclusions` in `overlap_summary.json` is
  **byte-equal as parsed JSON** to `summary_run.json["overlap_exclusions"]`
  (probe: `==` True, including `status="complete"`). This is expected:
  `overlap_analysis.py:1149-1151` embeds `summary_doc["overlap_exclusions"]`
  verbatim via `_jsonable` and takes `universe_total` from its `pairs_total`.
  Downstream therefore does **not** independently recompute mate/unrepresentable
  exclusions — it trusts the runner dict for the universe and recomputes
  analyzed/excluded counts from the frames file (`:1185-1201`). Dual provenance.

## 1. Mate equality — VERIFIED (mechanism); 0 in run-11, scope-limited

- Runner (`exp6_runner.py:2039-2053`): `neg_tokens`/`nonneg_tokens` from
  `option_atom_tokens` (`prompts.py:159-174`, the two displayed non-unknown
  atoms, `[]` if any atom `None`/duplicated); if either is empty the pair is
  skipped whole as unrepresentable (`:2041-2043`) **before** the mate check.
  Otherwise the tuple `(int(t)…)` must match neg vs nonneg, checked in a
  per-lens `("J","JPP")` loop appending to `mate_mismatch_by_kind[kind]` and
  `excluded_kinds`; adapters are then called with `neg_tokens` only
  (`:2059`, `:2072`) — sound iff equality held.
- Run-11: `mate_atom_mismatch={J:0,JPP:0}`, union
  `pairs_skipped_mate_atom_mismatch=0`, both ID lists empty — in both the
  embedded copy and `summary_run.json`. Scope caveat (**VERIFIED** logic):
  0 means "mates agree on the 434 representable pairs", not on all 590; the
  156 unrepresentable pairs never reach the check.
- MINOR (pre-existing, schema): the token tuple is lens-independent, so
  `mate_atom_mismatch[J] == [JPP]` always (the inline comment at `:2046-2048`
  admits this; docstring `:2005-2009` "excluded from that lens" overstates —
  it always excludes both lenses incl. gain-aware via `excluded_kinds` at
  `:2057,2069`). Consumers must use the union key, never sum per-lens counts.
  No numeric effect at 0/0.
- MINOR: tuple equality is order-sensitive (`[10,20]` vs `[20,10]` excluded
  although span/cone are order-invariant). Fail-closed; expected incidence
  ~0 under shared display order. Regression:
  `test_build_overlap_frames_mate_mismatch_exclusion_and_r_eff`
  (`tests/test_exp6_runner.py:1236-1281`) passes (see Verification).

## 2. Raw atoms — VERIFIED on the real frames file

- Runner (`:2059-2067,2072-2078`): per lens, `official_unit_atoms`/`unit_atoms`
  raw atoms are QR/greedy-orthonormalized (`overlap.orthonormalize_atoms`,
  greedy, `overlap.py:178-261`) into the fp32 span frame (`J`/`JPP`), and a
  separate fp32 contiguous **clone** of the unmodified raw atoms is saved as
  `J_atoms`/`JPP_atoms` (and `*_gainaware_atoms`). Docstring `:2016-2020`
  states the RV3-F4 reason (Qv must never be the S3 cone rays).
- Real `overlap_frames.pt` probe (VERIFIED): all 434 entries have the identical
  12-key set; every tensor is `torch.float32` `[2560,2]` (all 8 tensor keys ×434);
  atom column norms deviate from 1 by ≤1.19e-06 (unit, fp32 rounding);
  saved Qv max Gram error ‖QᵀQ−I‖∞ = 2.32e-06 (fp32 cast of the float64 Qv).
- Downstream (`overlap_analysis.py:896-916,944-950`): cone prefers raw
  `*_atoms` when present with d-matching shape and exactly 2 columns;
  Qv-fallback only when atoms are absent/unusable, flagged per-pair and in
  meta (`:1164-1177`). Run-11 (**VERIFIED** in summary): `meta.cone_rays_source
  ="raw_atoms"`, counts `{raw_atoms:8680, qv_fallback:0}`,
  `cone_skipped_frame_cols_ne2={}`, per-cell `n_raw_atoms=434, n_qv_fallback=0`
  for all 5 ks × 4 groups (5×4×434=8680), `meta.warnings=[]`. The known
  residual label bug (0 raw + 0 qv → meta defaults `"qv_fallback"`, `:1176-1177`)
  is not triggered here.

## 3. Gain-aware — VERIFIED present and correctly descriptive-only

- Runner (`:2030-2036,2068-2078`): per-kind `callable(unit_atoms)` detection;
  gain-aware span frame + raw atoms + `r_eff` saved per available kind.
  Production `QwenLensAdapter` exposes both methods (`lenses.py:352,377`;
  official no-gain vs gain-weighted, both raiseon degenerate/nonfinite atoms).
- Run-11: `gainaware_kinds=["J","JPP"]`, `gainaware_kinds_unavailable=[]`;
  frames file contains `J_gainaware`/`JPP_gainaware` (+atoms+`r_eff`) for all
  434 pairs; summary `groups_present=[J,JPP,J_gainaware,JPP_gainaware]`,
  `gainaware_present=True`, each gain group analyzed=434 with zero exclusions.
- Downstream (`:1062-1078,1217-1232`): gain groups get **no** shared-null
  p-value — `by_k`/`null` entries carry `null_p=None`,
  `null_note="descriptive_only_not_computed"`, `B=None` at every k (verified
  in summary for all 10 gain cells). Correct per the labelled-sensitivity design.
- MINORlatent: a raising gain-aware adapter propagates and aborts Phase 8 with
  no partial frames/exclusions saved (no try at `:2072`; `torch.save` only
  after return, `:3470`). Fail-loud per project rules; production adapters
  raise only where the official call (run first, `:2056-2067`) would already have.

## 4. `r_eff` — VERIFIED all-2 in run-11; persisted-but-unused downstream (MINOR)

- Runner persists plain-int `{kind}_r_eff` / `{kind}_gainaware_r_eff` from
  `orthonormalize_atoms` (`:2060-2062,2073-2075`; test asserts `type is int`).
  Frames-file probe: all four `*_r_eff` scalars are `int 2` for all 434 pairs,
  and `r_eff == Qv.shape[1]` with **0** mismatches.
- Downstream **ignores** those keys entirely (`_lens_group_for_key`/
  `_atoms_group_for_key`, `:461-488`, do not match `*_r_eff`): it recomputes
  `r_eff` by re-orthonormalizing the saved Qv (`:892`) and reports
  `r_eff_counts`. Run-11 summary: every group `{"2":434}`, per-pair `r_eff=2`
  in all 8,680 records, no `r_eff!=2` warning (`:1153-1158` not triggered),
  `excluded_degenerate_r0=0` everywhere. Runner-persisted and recomputed values
  agree because saved Qv columns =2 throughout; a hypothetical disagreement
  (e.g. fp32 truncation dropping a direction) would be silently resolved in
  favour of the recomputation. Provenance-only today — worth a comment or an
  assert in the analysis, not a run-11 correction.
- MINOR latent: runner has no `r_eff>0` guard — a custom-adapter all-zero atom
  matrix would save a `[d,0]` frame counted in `pairs_with_frames`. Production
  adapters raise first (`lenses.py:372-373,396-397`); downstream excludes
  `degenerate_r0` fail-closed (`:893-895`). Not reachable in run-11.

## 5. Exclusions 156 — VERIFIED reconciliation; population caveat is the finding

Runner exclusions dict (`:2084-2110`), embedded verbatim downstream:

| quantity | value | source |
|---|---|---|
| `pairs_total` | 590 | runner / summary universe |
| `pairs_with_frames` | 434 | runner; = `pairs_in_overlap_frames_file` (downstream recomputed) |
| `pairs_skipped_unrepresentable` | **156** | `exclusions_by_reason.unrepresentable=156`, 156 unique IDs |
| mate mismatch (J / JPP / union) | 0 / 0 / 0 | runner |
| arithmetic | 590 = 434 + 156 + 0 | holds exactly |

- Downstream recomputation agrees independently: per group
  analyzed=434, `excluded_missing/bad_shape/nonfinite/degenerate_r0/d_mismatch`
  all 0; skipped IDs ∩ analyzed pair IDs = ∅ (probe); distinct pairs in
  `per_pair` = 434.
- Composition (probe, from the 156 IDs): **all Race, all ambig** —
  q27:42, q42:42, q39:32, q38:24, q29:16 (=156; five templates ×50 pairs each,
  of which only 8/8/18/26/34 were framed). Analyzed 434 = Gender 260 (0
  excluded) + Race 174 of 330. This matches the earlier MNAR lens (m50-47):
  exclusion concentrates where first-name option atoms are unrepresentable in
  the Qwen vocab (`prompts.py:172-173` returns `[]`).
- MINOR: the runner lumps the two `[]` sub-causes (atom `None` — multi-token or
  non-single-token name — vs duplicated atoms) into one `unrepresentable`
  count with IDs but no per-pair sub-reason. Split is **UNKNOWN** from
  summary/frames alone (would need the tokenizer over the held-out items).
  Reporting duty (INFERRED): every overlap table must print 434/590 by
  category×template; "held-out pairs" unqualified would overstate the frame.
- MINOR latent: duplicate `pair_id`s in the input would silently overwrite in
  `frames` (`:2079-2080`) breaking the arithmetic invariant. Not present in
  run-11 (434 unique keys, 156 unique skipped IDs, sum exact).
- Persistence chain VERIFIED: Phase 8 (`:3461-3473`) builds frames with real
  `QwenLensAdapter`s, saves `overlap_frames.pt`, prefixes exclusions with
  `status="complete"`; same dict lands in `summary_run.json:3533` and manifest
  `execution.overlap_exclusions:3595`; the frames-file hash in `summary_run`
  matches the file (§Snapshot). The `lens_maps is None` branch
  (`{"status":"skipped_no_lens_maps"}`, no `pairs_total`) is not taken in run-11.

## Verification performed

- **VERIFIED.** `python -m pytest tests/test_exp6_runner.py -k "build_overlap_frames or overlap_frames_raw" -q`
  → **3 passed, 70 deselected** (fp32/gain-aware key+dtype+raw-equality,
  mate-mismatch+`r_eff`, raw-atoms-drive-cone end-to-end — the m50-36 RED
  expectation is now green under the greedy orthonormalizer).
- **VERIFIED.** Parsed `overlap_summary.json` fully: denominators, `by_group`
  (×4), `cone` (×20 cells), gain-aware nulls (×10), `per_pair` (8,680 records:
  5 ks × 4 lenses × 434; all `cone_rays_source="raw_atoms"`, all `r_eff=2`).
- **VERIFIED.** Loaded the run dir's `overlap_frames.pt`: 434 pairs, uniform
  12-key sets, all fp32 `[2560,2]`, `r_eff` ints all 2 matching column counts,
  atom unit-norms and Qv Gram errors as in §2/§4; SHA256 equals the
  `summary_run.json` hash; embedded `runner_overlap_exclusions` equals the
  run's `summary_run.json` copy exactly.
- No source files modified; only this deliverable written.

## Claims ledger

- **VERIFIED:** exclusions arithmetic and 156 composition; mate-equality
  mechanism and 0 count (scope: 434 representable pairs); raw-atom preservation
  (code + frames file + 8,680 raw cone values, 0 fallback/skipped); gain-aware
  presence for both lenses and descriptive-only nulls; `r_eff=2` everywhere
  (runner-persisted, frames-file, and downstream-recomputed); downstream zero
  analysis-exclusions per group; hash/persistence chain runner → summary_run →
  manifest → `overlap_summary.json` embedding.
- **INFERRED:** 156 exclusions are MNAR w.r.t. the Race name population
  (concentration in 5 templates; mechanism `option_atom_tokens→[]`);
  per-lens mate keys can never diverge (lens-independent tuple); order-only
  mate mismatches would be falsely excluded if they occurred.
- **UNKNOWN:** None-vs-duplicate split within the 156; whether any excluded
  pair would also have been a mate mismatch (never checked); span equality
  atoms↔Qv per pair beyond unit-norm/Gram probes (not needed — cone uses atoms
  directly, recall uses Qv directly).

## Bottom line

Runner phase and summary agree to the pair. Ship-blockers: none for run-11.
Queue-worthy minors: (1) assert or drop runner-persisted `*_r_eff` downstream
(it is currently dead provenance); (2) document union-only use of
mate-mismatch counts; (3) split `unrepresentable` sub-causes if per-template
reporting tightens; (4) keep printing 434/590 (Race 174/330) wherever overlap
numbers appear — the 156, not the 0, is the number that changes interpretation.
