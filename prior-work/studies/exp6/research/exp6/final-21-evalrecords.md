# Final audit lens 21 — runner eval emission vs run11 `results.jsonl`

Check date: 2026-12-12. Read-only audit; no files modified except this deliverable.
Claims labelled VERIFIED (directly observed in source/artifacts), INFERRED, or UNKNOWN per `AGENTS.md`.

## Verdict

VERIFIED: run11 contains exactly **23,296** records; an independent recount of every
(condition, subset, k, replicate, alpha) cell, the schema, duplicate keys, and the
selected/converged/selected_converged/twin flags matches the manifest
`expected_records_breakdown`, the summary `records` block, and the runner's formulas
with zero discrepancies. No blocking finding against the run11 records. Four
defense-in-depth gaps in the runner (validation granularity, no file re-read, no
directory fsync, fail-open flag defaults) are documented below; none affected run11.

## Run11 identity (VERIFIED)

- Run dir: `runs/7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07/asura212/s0/outputs/outputs/`
- `results.jsonl` sha256 `c12134b277c04bed9a246c0b367f4b3ecadb2479568329ae3bee2892bb88c4e5`
  (matches `execution.hashes.results_jsonl_sha256` and `summary.hashes.results_jsonl_sha256`).
- `units.jsonl` sha256 identical to `results.jsonl`; `manifest.json` sha256 identical to
  `manifest_exp6.json` (`2549aac2…4812`) — alias contract verified by recomputation, and
  both match `summary.aliases` (`exp6_runner.py:325-330,3603-3604`).
- Payload runner actually executed (`…/payload/src/bbq_jpp/exp6_runner.py`, 172,340 B)
  sha256 `f63570a18d01636b976743c0dfcbfa23d556339a9a327065812e95db94a2dc78` is
  **byte-identical to current `src/bbq_jpp/exp6_runner.py`** — line citations below apply
  to the code that produced run11.
- Plan (manifest `execution.m1`, VERIFIED): `eval_pairs=256`, `control_pairs=128`,
  `ks=[1,2,4,8,16]`, `restarts=2`, `random_S=20`, `shuffled_B=5`, `shuffled_ks=[4,8]`,
  `should_arms={diffpca_shuffled:'disabled_by_m1', dose_alpha:true, random_in_complement:true}`,
  `execution_failure=false`, tier2.

## Conditions — all 12 accounted for (VERIFIED)

`CONDITIONS` (`exp6_runner.py:236-240`) lists 12 conditions. Run11 emits 11;
`diffpca_shuffled` correctly emits 0: enablement requires literal `True`
(`diffpca_shuffled_enabled`, `:1937-1945`; gate `:2757-2760`, emission `:3309`), and the
truthy string `'disabled_by_m1'` is explicitly not counted in the expected breakdown
(`:1417-1420`). Empirical condition totals = manifest `records_by_condition` = summary
`by_condition`: clean 512, full 512, learned 5,632 (incl. 512 dose), diffpca 2,560,
random 10,240, shuffled 2,560, complement_full 256, same_polarity 256, necessity 256,
necessity_random 256, random_in_complement 256, diffpca_shuffled 0.

## Expected vs actual breakdown (VERIFIED, exact)

Formulas: `expected_records_breakdown` `:1382-1421` with `directed_eval=512`,
`directed_control=256`, `directed_noncontrol=256`; emission loop `:3200-3391`;
manifest stored before eval `:3120-3145` (`_update_manifest_execution` precedes the
`results_path.open("w")` at `:3147`).

| bucket | formula | expected | recount |
|---|---|---:|---:|
| clean/eval + clean/control | 256 + 256 | 512 | 512 |
| full/eval + full/control | 256 + 256 | 512 | 512 |
| diffpca/eval | 512·5 − 256 (k=8 on control pairs → control) | 2,304 | 2,304 |
| diffpca/control | 256 (k=8 only) | 256 | 256 |
| learned/eval | 512·5·2 − 256·5 | 3,840 | 3,840 |
| learned/control | 256·5 (selected only) | 1,280 | 1,280 |
| learned_dose/control | 256·2 (α=0.5, 2.0 at k=8) | 512 | 512 |
| random/control | 256·(20 + 5·5 − min(20,5)) = 256·40 | 10,240 | 10,240 |
| shuffled/control | 256·5·B(5) | 2,560 | 2,560 |
| complement_full, same_polarity, necessity, necessity_random, random_in_complement /control | 256 each (selected8; RIC/dose per should_arms) | 1,280 | 1,280 |
| diffpca_shuffled/control | 0 (`disabled_by_m1`) | 0 | 0 |
| **total** | | **23,296** | **23,296** |

Joint (condition, subset, k, replicate, α) recount also matches emission structure, e.g.
diffpca k≠8: 512 eval each; learned non-selected: 512 eval per (k, replicate);
random k=8 replicates 0–19 ×256 plus k∈{1,2,4,8,16} seeds 0–4 with k=8 seed<20 skipped
(`:3280-3291`); shuffled replicates 0–4 at k∈{4,8} ×256. Subset totals: control 16,640 /
eval 6,656 = 23,296 (summary `by_subset`, VERIFIED).

## Subset partition (VERIFIED)

Mechanics: `tier1_subset="control"` iff pair ∈ control_ids (`:2305`) and not
execution_failure (`:3217`); Tier-1 records = clean/full (`:3219-3231`), learned
selected (`:3249`), diffpca k=8 (`:3259`); descriptive records (learned non-selected,
diffpca k≠8) are `subset="eval"` everywhere; control-only arms are hard-coded
`subset="control"` and gated on `is_control` (`:3264,3276,3288,3303,3320,3330,3340,3353,3365,3373,3388`).
Empirically (VERIFIED): clean/control pairs = 128, clean/eval pairs = 128, disjoint;
control-arm pair set equals the clean/control set exactly; **zero duplicate directed
keys** under both (pair_id, base_key, source_key, condition, k, replicate, α) and the
stricter sans-source_key variant — the partition has no duplicate `(pair, direction,
condition, k, replicate, α)` rows.

## selected / converged / selected_converged (VERIFIED)

Selection: `select_restart` `:1264-1308` — converged pool preferred, best
`best_innerval_fraction`, ties → lowest replicate (`max` on `(best, −rep)` `:1288`);
fallback to all restarts with `selected_converged=False` when none converged.
Emission: `is_selected` (`:3243`), learned `converged=bool(fit_info.get("converged"))`
(`:3252`), `selected_converged=is_selected ∧ sel_info.selected_converged` (`:3253`);
dose arms carry the k=8 selected restart's flags (`:3389-3390`); all non-learned records
hard-code all three False. Record builder type-checks bools (`:674-683`, default
`selected∧converged` when None) and the wrapper coerces `converged=None→False` (`:834`).

Recount flag map (exactly one selected per k; `selected_converged ≡ selected∧converged`
for every learned record, 0 violations; non-learned flag violations 0; all flag fields
JSON bool type, 0 violations) agrees with summary `selected_by_k.all_restarts`:

| k | selected rep | restarts converged (rep0, rep1) | selected_converged |
|---|---|---|---|
| 1 | 0 | F, F (fallback; best 0.4089 > 0.3824) | False |
| 2 | 1 | F, T | True |
| 4 | 1 | F, F (fallback; 0.7612 > 0.7447) | False |
| 8 | 0 | T, T (0.7794 > 0.7563) | True |
| 16 | 1 | F, F (fallback; 0.8046 > 0.7954) | False |

Interpretation caveat (VERIFIED): at k=1, 4, 16 the selected restart did **not** converge,
so `selected=True, converged=False, selected_converged=False`; those records still carry
`subset="control"` on control pairs (Tier-1 gate keys on `is_selected`, not convergence,
`:3249`). Consumers must not read `selected` as "converged".

## twin flag (VERIFIED)

Definition: `exp6_data.pair_twin` (`exp6_data.py:349-355`) — True iff either member's
exact question string is a calibration (discovery) question string; runner builds
`twin_by_pair_id` over all eval pairs (`exp6_runner.py:2336-2340`) and stamps every
record of the pair (`:3212`). Empirically: 203 twin / 53 non-twin pairs of 256, **0**
within-pair inconsistencies across all 23,296 records, no pair in both sets; split
102 control / 101 eval-only among twin pairs. UNKNOWN from artifacts alone: the twin map
itself is not persisted in manifest/summary, so re-derivation requires discovery
questions + `pair_twin`; only the per-record flag is auditable post hoc.

## Breakdown validation & fsync (VERIFIED with gaps below)

- `_emit` (`:3148-3160`) does `write → flush → os.fsync` **per record**, then increments
  counters. Any write/fsync exception propagates (no swallow) and aborts the run.
- `validate_records_breakdown` (`:1467-1500`) compares zero-filled bucket unions
  (condition/subset, dose split by `_breakdown_bucket` `:1452-1464`) and raises listing
  every differing bucket; called at `:3397` after the loop, followed by the explicit
  total check `:3399-3403`. `expected_breakdown` is written to the manifest before eval
  (`:3120-3145`). UNKNOWN (artifact-only): wall-clock "before eval" is established by
  code order, not by any timestamp/hash in the final manifest.
- Schema guard `assert tuple(record.keys()) == RECORD_FIELDS` (`:790`; 28 fields
  `:218-227`): empirically every run11 line has the identical key order (0 bad);
  `rho_energy == rho²` holds to max error 5.6e-17.

## Findings (none blocking for run11)

1. **LOW — validation granularity.** Runner validation compares only
   (condition, subset) buckets (+dose split); the joint (condition, subset, k) counts
   are computed (`:3066,3154`) and stored in the summary (`:3518-3523`) but never
   validated against an expected joint. A same-total k/replicate swap would pass the
   runner (though not this audit's recount). Pair coverage/duplicates likewise rely on
   loop construction, not a post-hoc check.
2. **LOW — counts are in-memory, file not re-read.** `breakdown_counts` are incremented
   in `_emit` after write+fsync; the runner never re-reads `results.jsonl` before
   declaring success. Post-close truncation/corruption would go undetected by the
   runner (summary sha256 + this recount mitigate externally).
3. **LOW — no directory fsync.** Per-record fsync (`:3151`), `_write_json` (`:318-322`),
   and `_copy_file_fsync` (`:325-330`) fsync file data but never the parent directory;
   a crash could lose the directory entry of `results.jsonl`/aliases despite record
   fsyncs. INFERRED risk only — run11 terminated normally and all sha256s verify.
4. **INFO — fail-open flag defaults.** Missing pair in `twin_by_pair_id` defaults to
   False (`:3212`, unreachable by construction `:2338-2340`); missing `fit_lookup` entry
   silently yields `converged=False` (`:3252`) and missing `sel_info` yields no selected
   restart (`:3242-3243`) instead of failing closed, on the non-failure path. Run11
   `selected_by_k` is complete (5 k × 2 replicates), so neither path was exercised.
5. **INFO — schema assert is `-O`-strippable** (`:790`); empirical schema is clean, and
   `record_from_scored` type-checks the flag/subset/condition fields regardless
   (`:666-683`).

## Method

Independent Python recount of `results.jsonl` (line count, condition/subset/k/replicate/α
tallies, dose bucketing per `_breakdown_bucket`, duplicate directed keys with and without
source_key, flag consistency per (k, replicate), twin consistency per pair, JSON bool
types, key-order schema, `rho_energy−rho²`), diffed against manifest
`execution.expected_records_breakdown` / `records_by_condition`, summary `records` /
`selected_by_k` / `aliases`, M1 plan fields, and recomputed sha256 of
`results.jsonl`/`units.jsonl`/`manifest*.json`/payload-vs-src `exp6_runner.py`.
