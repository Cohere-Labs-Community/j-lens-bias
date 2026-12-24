# FINAL AUDIT lens 32 — Tier-2 outputs correctness (`exp6_analysis` vs run11 summary)

Check date: 2026-12-12. HEAD: `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`
(2026-12-12 06:55 +05:30). Read-only audit; only this report was written.
No subagents used. Supersedes the pre-run11 fixture-only findings of
`m50-30-tier2.md` where run11 artefacts now decide the question.

## Snapshot

| File | Bytes | SHA-256 |
|---|---:|---|
| `src/bbq_jpp/exp6_analysis.py` | 157969 | `79905102172D806B514FCB202A6C93368BA64E7A095CFAFBD1E9F3B623DFDCA2` |
| `reports/exp6-run11/summary.json` | 351916 | `6E42FD6B4588E4F1E50944DAA218BB1091D78ED1BE9427FDC2E452917C65E1E9` |
| `reports/exp6-run11/per_pair_delta.csv` | 147272 | `9D9B8F7992751517DF40192873AFABC71934FC33F0058BAC8D84756CFAB08BF6` |

Run11 primary verdict in the same summary: `FAILURE / F-CONTROL-MATCH`,
`failed_gates=["C_S"]`, `twin_capped=False` (26 twin-free Tier-1 pairs ≥ 24).

Labels: **VERIFIED** = read/executed here against run11 artefacts;
**INFERRED** = consequence of cited code; **UNKNOWN** = needs artefacts
outside this lens.

## Verdict

**PASS with MINOR disclosure defects; no Tier-2 defect in run11 alters the
Tier-1 verdict or wrongly licenses a rank-4 claim.** The rank-4 claim is
correctly unlicensed at 0/128 k4 complete-case pairs (upstream selected-k4
frame missing, §1 — not an analysis drop). Per-category and per-template
f8 tables reconcile to `per_pair_delta.csv` exactly (§2, §4). Per-direction
was both fixed in code since m50-30 and non-biting in run11 data (§3).
All 27 sensitivity cells independently reproduce (§5). Residual MINORs are
mixed-scope field names on the empty rank-4 set, the pooled-D reuse, cells
carrying no gate bools, and dormant code paths (§1, §5).

## 1. Rank-4 k4 complete-case vs run11 — VERIFIED fail-closed

Code path (current file): `_k4_missing_reasons` requires full + selected
learned-4 + random-4 + shuffled-4 deltas on the Tier-1 (control-view) rows
(`exp6_analysis.py:2936-2946`); `rank4_pairs` is that intersection of the
Tier-1 set (`:2948-2958`); `rank4_k4_complete` requires a non-empty Tier-1
set fully covered (`:2959`); the claim conjoins it with pooled + per-category
gate sets and the intersection (Holm-surrogate) requirement (`:3069-3075`);
`claim = licensed = pass` (`:3144-3146`). Gates/pools are computed on
`rank4_pairs` only (`:2985-2988`).

Run11 values (VERIFIED in `summary.json`, identical under every alias §6):

- Tier-1 pairs 128 (Gender 57 + Race 71); rank-4 complete-case pairs **0**;
  `rank4_k4_complete=False`, `claim=licensed=pass=False`, all gates except a
  reused pooled `D` False (`L4/C_R4/C_S4/C@4/V4/T4=False`).
- Exclusions: `{"missing_learned_4_selected": 128}` — all 128 Tier-1 pairs,
  each listed in `rank4_excluded_pairs`; no other reason occurs.
- Tier-1 contributing-n by arm (`contributing_n_tier1_by_arm_category`):
  full 128 (57/71), learned_4 **0 (0/0)**, random_4 128 (57/71),
  shuffled_4 128 (57/71). Rank-4-set contributing-n is 0 for every arm.
- Corroboration outside the analyser: `per_pair_delta.csv` has
  `delta_learned_4` non-null for **0/128 Tier-1 pairs and 0/256 rows overall**,
  while Tier-1 `delta_random_4`/`delta_shuffled_4` are 128/128
  (pair-weighted means 0.0012024 / 0.2869446, recomputed here). The summary's
  own selection record says `selected_by_k["4"]`: `converged_replicates=[]`,
  `valid_replicate=None`, `missing_reason="selected_not_converged"`; the k=4
  curve rows are `f/delta_pool=None, n_valid=0` (eval and Tier-1 alike).
  So the missingness is real upstream frame absence, correctly propagated
  fail-closed — the analyser did not drop available learned-4 data.
- Holm remains the documented intersection surrogate, `holm_applied=False`
  (`:3134-3141`); unchanged from m50-30 §1d / waiver disposition.

MINOR defects (none licenses anything in run11; claim stays False):

- **(a) Mixed-scope `_tier1` names on the rank-4 set.** `f_4_learned_tier1`,
  `f_4_random_tier1`, `f_4_shuffled_tier1`, `delta_*_pool`, `tail_*_4` and
  `n_replicates_*_4` are computed on `rank4_pairs` (`:2986-2991, :3003-3011`)
  but emitted under `_tier1` names (`:3098-3111`). In run11 they are all
  `None`/`0` even though Tier-1 random-4/shuffled-4 are complete (128/128) —
  a reader can misread "no Tier-1 k4 controls" where the truth is "controls
  complete, learned-4 selected frame missing". The separate
  `contributing_n_tier1_by_arm_category` field rescues the denominators.
  Also `_contributing_n` iterates categories present in the pair set
  (`:2972`), so the empty rank-4 set emits `per_category: {}` rather than
  explicit per-category zeros (the Tier-1 variant does emit Gender 0 /
  Race 0 for learned_4).
- **(b) Pooled D reuse + mismatched per-category CI (carried from m50-30).**
  Pooled rank-4 `D` reuses the Tier-1 `d_pass` (`:3012`, emitted at `:3093`),
  hence `rank4.gates.D=True` / `rank4.D=True` in run11, while per-category
  rank-4 `D` (`:3033-3036`) is False on the empty set and its `ci95_full`
  is pulled from the Tier-1 bootstrap (`:3031`, `:3062`) — run11 shows
  `ci95_full=[0.243,0.541]` / `[0.332,0.997]` beside `delta_full=None`.
  Harmless here (`per_family_pass` is all-False and the claim is False), but
  structurally misleading; consumers must gate on `claim`/`k4_complete`.
- **(c) T4 fragile tail still unwithheld (dormant).** `_tail_stat` returns
  `max` below 10 replicates (`:1324-1332`); `t4_pass` (`:3007-3010`) has no
  fragile-tail withholding unlike primary STRONG. Dormant in run11 (tails
  `None`, `T4=False` via the empty set). Carried open from m50-30 §3.
- **(d) Stale docstring.** Module docstring `:104-112` still describes the
  rank-4 claim as "(D and L4 and C@4 and V4 and T4)" with no k4-coverage
  conjunct; the code comment `:2926-2935` is accurate. Cosmetic.
- Note: `denominators.pairs_with_delta` contains no k4 keys at all (only
  full/learned_8/random_8/shuffled_8/diffpca_8) — k4 denominators exist only
  in the `rank4_*` fields. Minor discoverability issue.

## 2. Per-category f8 — VERIFIED exact

Code: per-category means from the Tier-1 `_pooled` cats (`:2847-2866`);
ratios via `_ratio` (denominator ≤ 0 → `None`, `:928-931`).

Independent recomputation from `per_pair_delta.csv` Tier-1 rows matches the
summary's `per_category_f8` (and its aliases `per_category`, `tier2.*`) to
floating-point identity:

| Category | n | delta_full | delta_learned_8 | f_8 | f_random_8 | f_shuffled_8 | f_diffpca_8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gender_identity | 57 | 0.378084 | 0.508018 | 1.343665 | 0.006081 | 0.605220 | 0.862788 |
| Race_ethnicity | 71 | 0.661697 | 0.694047 | 1.048890 | 0.004926 | 0.524969 | 0.636235 |

Reader trap (VERIFIED, documented in code at `:914`): pooled Tier-1 values
are **equal-category-weighted** means of the per-category means
(`_pooled`, `:910-925`), not pair-weighted. Run11 full: pair-weighted
0.535400 vs gates `delta_full_pool_tier1` 0.519890 = (0.378084+0.661697)/2;
learned_8: 0.611206 vs 0.601033. The pooled f_8 1.156076 is the ratio of
those cat-equal means. Anyone recomputing pooled gates from the CSV
pair-weighted will mismatch by ~3% — the per-category rows are the correct
reconciliation anchor.

## 3. Per-direction f8 — VERIFIED (fixed in code; non-biting in run11)

m50-30 §2's VERIFIED defect (directed collapse averaging incomplete
replicates) is **fixed at HEAD**: `_collapse_directed` now requires
`all(d in bucket for d in DIRECTIONS)` per replicate (`:590-599`, blame
`f0b591e`), matching the pair-delta rule (`:575-581`). In run11 it does not
bite either way: `denominators.exclusions.incomplete_direction_replicates=0`
and `..._debias=0`.

Run11 table: both directions carry `n_pairs_tier1=128` (learned-8 directed
contributors, `:2885-2890`); neg_to_nonneg — delta_full 0.558769,
delta_learned_8 0.621446, f_8 1.112169, f_random_8 0.006802, f_shuffled_8
0.523531; nonneg_to_neg — 0.481011 / 0.580619 / 1.207080 / 0.003656 / 0.589718.
Internal consistency VERIFIED: the two-direction averages reproduce the
gates' cat-equal pooled deltas essentially exactly — full
(0.558769+0.481011)/2 = 0.5198903090355276 vs D 0.5198903090355277; learned
0.6010325851044538 = L `delta_pool_tier1` (exact); random 0.0027794964948435726
= C_R (exact); shuffled 0.2880970779365453 vs C_S 0.28809707793654526.
Directedness itself cannot be recomputed from `per_pair_delta.csv`
(pair deltas only) — **UNKNOWN** from that artefact alone; evidence is the
code path plus the exact internal equalities above. Residual minor:
no per-arm n is emitted (only the learned-8 count, `:2890`) and there is no
diffpca arm (`:2889-2899`) — invisible/harmless in run11 where every arm is
complete, but the table alone cannot prove per-arm coverage.

## 4. Per-template f8 — VERIFIED exact; descriptive only

Code enumerates Tier-1 (category, template) clusters (`:2901-2924`), means
over non-None full/learned_8 (Tier-1 completeness makes both present),
`n_pairs_tier1 = len(cluster_rows)`. Run11: **17 clusters, Σn = 128**,
 Gender 57 + Race 71; recomputation from the CSV matches every row's
`delta_full`, `delta_learned_8`, `f_8`, `n_pairs_tier1` with max abs diff 0.0.

Extremes a reader must not over-read (no pass/CI fields exist, `:2912-2922`):
n=1 clusters Gender|14 (f 0.882, full 1.160), Gender|22 (f **1.852** on
full 0.105 — tiny-denominator ratio), Race|24 (f 0.825); lowest f: Race|42
(n=12, f 0.407), Race|5 (n=3, f 0.590), Race|22 (n=3, f 0.763). The one
eval-only cluster Gender|15 (1 CSV row, 0 Tier-1) is correctly absent —
Tier-1-only enumeration; `denominators.n_clusters_tier1=17` vs eval 18.
Table carries full + learned_8 only (no control arms) — frozen scope,
noted for readers.

## 5. Sensitivity grid — VERIFIED 27/27; frozen cell = primary

Code: grid varies only D/L/C_R/C_S via `_sensitivity_gate_bools`
(`:1952-1981`); V/T and `extra_gates_pass` (G_R/G_S/C_D/TW-blocking, `:3161`)
stay fixed (`_sensitivity_verdict`, `:1984-2017`); failure cells call the
same `_failure_subtype` helper as primary (`:1920-1949`; call `:3195-3209`).

Independent recomputation from the summary's own gate values (full pool
0.519890, CI lo 0.343622, f_L 1.156076, f_R 0.005346, f_S 0.554150,
f_16 `None`; V/T/G_R/G_S/C_D/TW-blocking all True): at every floor
{0, 0.25, 0.5} D passes (0.519890 ≥ 0.5, CI lo > 0); at every `tau_L`
{0.5, 0.65, 0.8} L passes; C_R passes at every `tau_C`; **C_S fails at every
`tau_C` {0.2, 0.3, 0.5}** (0.554150 > 0.5, margin 0.054150 at the loosest
cell — not epsilon-borderline). Hence all 27 cells `support=False`,
`verdict=FAILURE`, and via the shared helper (D passes → not F-UNTESTABLE;
C_S fails → F-CONTROL-MATCH, `:1943-1944`) subtype `F-CONTROL-MATCH`.
Recompute mismatches: **0/27** (support, verdict, and subtype all match).

Frozen cell (`tau_L=0.8, tau_C=0.3, floor=0.25`): FAILURE / F-CONTROL-MATCH /
support False — identical to primary `verdict/subtype`
(`FAILURE / F-CONTROL-MATCH`, `failed_gates=["C_S"]`). No cell is
epsilon-borderline: the tightest margins are D at floor 0.5 (0.519890 vs
0.5) and C_S at tau_C 0.5 (0.554150 vs 0.5), both clear by >0.019.

MINOR disclosure gaps (harmless in run11, structural):

- Cells emit only `tau_L/tau_C/floor/support/verdict/subtype`
  (`:3210-3218`) — no per-gate bools — so the artefact alone cannot show
  *which* gate fails per cell; this audit had to recompute from the gates
  block. In run11 every cell fails on the same gate (C_S), so the uniform
  subtype masks nothing.
- Twin-capped label loss (m50-30 P11) is dormant in run11:
  `twin_capped=False` (26 twin-free ≥ 24), primary verdict plain `FAILURE`
  with no preliminary qualifier to lose. Grid cells carry no twin/preliminary
  marker in code (`:3210-3218`); a future twin-capped run would still lose it.
- There are no SUPPORT cells in run11, so the `subtype=None` support branch
  (`:3195`) is untested by this artefact (covered by fixture tests, §7).

## 6. Alias duplication — VERIFIED consistent

The summary repeats the same objects under many keys (assembled at
`:3148-3158` and `:3337-3350`). JSON-equality checks run here: `rank4 ==
rank4_claim == tier2.rank4 == tier_2.rank4`; top-level `tier2_rank4 ==
rank4.tier2_rank4`; `per_category_f8`, `per_direction_f8`, `per_template_f8`
(top) equal their `tier2.*` (and `tier_2.*`) copies. No divergence in run11.
Redundancy is a reader hazard only (which copy is canonical is unstated);
all copies carrying the §1 mixed-scope names inherit defect 1(a).

## 7. Tests

Executed here (`PYTHONPATH=src`, Python 3.14):
`pytest tests/test_exp6_analysis.py -q -k "rank4 or tier2 or sensitivity or
direction or template or category"` → **15 passed, 62 deselected**.
A full-file re-run was twice interrupted by harness server restarts in this
session, so the current full-suite count is **UNKNOWN** (not claimed);
m50-30's "65/65" was on the older 139101-byte snapshot, not this 157969-byte
file, and is superseded as evidence for HEAD.

## 8. Claim summary

- **VERIFIED:** rank-4 fail-closed at 0/128 (learned-4 selected frame absent
  upstream: 0/256 CSV rows, `selected_not_converged`); claim/licensed/pass
  False under all aliases; per-category f8 (57/71) and per-template f8
  (17 clusters, Σ128) recompute exactly from `per_pair_delta.csv`;
  pooled Tier-1 values are cat-equal means (0.519890 full, not 0.535400
  pair-weighted); per-direction averages reproduce pooled gates exactly and
  `incomplete_direction_replicates=0`; sensitivity grid 27/27 recomputed,
  frozen cell = primary FAILURE/F-CONTROL-MATCH; alias copies identical.
- **VERIFIED MINOR defects (none changes run11 Tier-1 verdict or licenses
  rank-4):** 1(a) `_tier1`-named rank-4 fields computed on the empty rank-4
  set (random/shuffled-4 f/tails None despite 128/128 Tier-1 completeness);
  1(b) pooled D reuses Tier-1 `d_pass=True` beside per-category D=False and
  Tier-1 CIs beside `delta_full=None`; 1(c) T4 fragile-max withholding absent
  (dormant); 1(d) stale docstring `:104-112`; sensitivity cells emit no gate
  bools and no twin marker (dormant); per-direction/per-template tables lack
  per-arm n / control / diffpca arms.
- **Fixed since m50-30:** per-direction incomplete-replicate pollution
  (`_collapse_directed`, `:598`, blame `f0b591e`) — code-fixed and
  data-non-biting (0 incomplete replicates) in run11.
- **UNKNOWN:** directed-level recomputation from run11 artefacts alone
  (no directed records in the committed CSV; verified only via code +
  internal equalities); full test-suite count at HEAD (targeted 15/15
  passed here); whether any k4 DAS restart *should* have converged is a
  training-lens question — Tier-2 analysis behaviour given the missing
  frame is correct either way.

