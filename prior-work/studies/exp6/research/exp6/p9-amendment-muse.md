# P9 consistency review — §9 thresholds vs `exp6_analysis.py` vs w1-11 §6

Routine review (muse). Read-only re code/docs; this file is the sole deliverable.
Check date: 2026-12-09.

## 0. Snapshot (concurrent-edit hazard)

- `SYNTHESIS-FREEZE.md` (§9, lines 58–79) mtime 13:36:34 +05:30.
- `src/bbq_jpp/exp6_analysis.py` FIRST read 13:41:38 +05:30 (mtime then 13:40:38,
  SHA256 `188094C6…F89D9` at 13:42:31). **F2 edited the file during this review**:
  mtime 13:42:48, SHA256 `1423E256…24AC78C` at 13:42:49.
- Re-verified after that edit: gate constants (lines 154–166) identical values/positions,
  and gate lines (1625–1730, 1424–1442, 1936, 2362) at the same line numbers.
  Line citations below are from the first read and spot-verified unchanged at v2;
  if F2 edits again, re-grep before acting on any line number. VERIFIED.

**Headline (INFERRED from the tables below):** every §9 Tier-1 numeric threshold that
w1-11 §6 also defines matches code exactly, except the three §9-declared deviations
(V 0.30→0.50, plus new C_D 0.20 and TW 0.50). All load-bearing problems are
*definitional*, not numeric: (a) ",ctrl" vs Tier-1-complete-case denominators in
§9.5–9.7/9.9, (b) the complete-case cell list, (c) "replicate-mean", and
(d) rung-2 flip/unknown/utility operability from record fields. Plus two code-vs-§9
gaps: rerun concordance (§9.16) is not enforced anywhere in analysis STRONG, and
the rank-4 claim (§4/w1-11 Tier-2) is computed without Holm (§9 silent).

Labels: VERIFIED = read in file this session; INFERRED = consequence; UNKNOWN = not
determinable from the three sources read (runner/das_train/controls not in scope).

## 1. Numeric threshold cross-check (§9 × code × w1-11 §6)

| Gate | §9 text | Code | w1-11 §6 | Verdict |
|---|---|---|---|---|
| D floor | Δ̄full ≥ **0.25** + lower-CI>0 (§9.3 via §4:32) | `DELTA_FLOOR=0.25` L156; `full>=DELTA_FLOOR and ci_lo>0` L1625–1632 | ≥0.25 + CI>0 (w1-11:240) | MATCH numeric. Code adds fail-closed conjuncts `both_cats_present and not selected_k8_missing` (L1626–1627) — supported by §9.2/9.4, not in w1-11 D. |
| L τL | f8^L ≥ **0.80** point (§4:33, carried by §9.3) | `TAU_L=0.80` L154; L1648 | ≥0.80 ⟺ θ0.8≥0 (242) | MATCH. Code uses ratio `_ratio` (None if denom≤0, L749–752) not θ for the point gate; equivalent given D, fail-closed otherwise. |
| C_R/C_S τC | f8 ≤ **0.30** (§4:34) | `TAU_C=0.30` L155; L1655–1656 | ≤0.30 (243) | MATCH (point, replicate-mean — §3 below). |
| Gaps | Δ̄8L−Δ̄8R,S ≥ **0.50**·Δ̄full (§9.5) | `GAP_TAU=0.50` L158; L1658–1674 | same inequality, "implied by L∧C given D" (245–246) | MATCH numeric; §9 promotes to standalone SUPPORT conjunct + F-CONTROL-MATCH trigger, code follows §9 (L1926–1929, 2015). Redundant given D∧L∧C_R∧C_S, but routes subtype/sensitivity. |
| V veto | per-cat Δfull_c>0 ∧ f8^L,c ≥ **0.50** (§9.4) | `VETO_TAU=0.50` L157; L1690 | ≥**0.30** (247–248) | DEVIATION-BY-DESIGN (§9.4 states it, rationale C1/DA2). Code matches §9. Rank-4 V4 also uses 0.50 (L2293) — §9/w1-11 silent on V4's tau (w1-11 "same form" would imply the then-V 0.30). UNDEFINED for V4. |
| C_D (new) | f8^diffpca ≤ f8^L − **0.20** point (§9.6) | `DIFFPCA_MARGIN=0.20` L159; L1676–1681 | — (no conjunct) | MATCH §9, NEW vs w1-11. Threshold is data-relative (`fL−0.20`), not fixed 0.60: if fL=1.6, diffpca f=1.3 passes C_D. §9-literal, flag for orchestrator. |
| TW (new) | twin-free f8 ≥ **0.50** if ≥**24** twin-free pairs, else cap (§9.7) | `TWIN_TAU=0.50`, `TWIN_MIN_TWINFREE=24` L160–161; L1713–1719 | — | MATCH numeric. Denominator ambiguity §4 below. |
| T tail | <**10** replicates → max not q95, FRAGILE-TAIL, STRONG withheld (§9.8) | `TAIL_MIN_REPLICATES=10` L166; `_tail_stat` L1044–1052; `learned > tail` L1730–1736 | q95; <10 → max + FRAGILE (249–250, §4:191) | MATCH. Percentile interpolation method unspecified in all three texts; code `np.percentile` default linear (L1049). Counting rule §3. |
| STRONG extras | θ0.5 CI>0; paired-diff CIs>0; invalid ≤**5%**; LOCO min ≥**0.50** (§4:38) + converged-restart f8 ≥**0.50**, TW fully met, tail not fragile (§9.9) | `STRONG_LOCO_MIN=0.50` L163, `STRONG_INVALID_MAX=0.05` L164, `STRONG_CONVERGED_RESTART_TAU=0.50` L165, used L1947/1967/1976; components L1970–1998 | same §4 set (253–256) | MATCH values. **Dead constant:** `STRONG_THETA_TAU=0.50` (L162) never used (grep-verified); θ0.5/θ0.8 use literals 0.5/0.8 at L951–952, 1639/1644. Gated-invalid set is code-chosen (full, fL8, θ08, θ05, fR8, fS8, fD8, diffLR, diffLS; L1937–1940) — "per gated statistic" (§4) never enumerates the set; code's set is strictly larger than w1-11's. |
| Rung-2 (§9.10) | denominator ≥**20**; flips ≥**30%**; unknown-rate Δ ≤**+5pp**; unknown-margin ≤**+0.10**; utility drop ≤**5pp** | literals L1424–1439 + thresholds dict L1456–1462 (identical values) | flips secondary, never gated (w1-11:30–31, §8.7) | MATCH numeric. No named constants (drift risk, values duplicated in dict). Operability §5. Boundaries: all ≥/≤ pass at equality in code — consistent. |
| Subtype bounds | F-LARGE-K f16≥0.80; F-NO-TRANSFER f8<0.50 (§4:39) | literals L2017–2021 (`>=0.80`, `<0.50`, `[0.50,0.80)`) | same (269–276) | MATCH values; literals not `TAU_L` — drift risk only. |
| Sensitivity grid | τL{0.5,0.65,0.8}×τC{0.2,0.3,0.5}×floor{0,0.25,0.5} (§4:39) | tuples L2356–2358; 27 cells | same grid (334–335) "+ k*=4 column" (335) | MATCH grid; k*=4 column absent (rank-4 claim separate, §6). Composition under §9 gates undefined (§6). |

Non-§9 numerics inside §9 items 12–14 (G-EQ n≥20/tol 2e-2 superseding §5's 1e-3;
plateau <1% final-10; NNLS ≤1) are implemented (if at all) in downstream/das_train/
overlap, not analysis — analysis only consumes `converged`/`selected` bools. UNKNOWN
from this scope; §5-vs-§9.12 tolerance conflict is resolved by §9's "supersedes"
header (L58) but §5 text was never struck.

## 2. §9.1–9.2 estimand & selected frame

- §9.1 estimand MATCHES code verbatim: `sgn=sign(F_clean(source)−F_clean(base))`,
  `delta_dir=sgn·(F_edited−F_clean(base))`, per-pair mean of both directions,
  sgn=0 excluded+counted (L484–491, 513–518, 649–654; exclusion counters emitted).
  Δ^deb secondary with direction-fixed −1/+1 (L429–431, 492) never gates (only
  `curve_debias` L2094–2138). Per-pair clean gap Gp reported (L540–550).
  INFERRED (not §9-specified): `curve_debias.f_deb` uses the *signed* ratio
  (denominator may be ≤0, L755–758) while primary f uses den>0-only — correctly
  distinguished in code.
- §9.2 selected frame: code requires exactly one `selected=True` replicate per k
  with `converged=True`, else that k is missing (L373–414); k8 missing →
  Tier-1 empty → F-UNTESTABLE (L1627, 2013). Code is *broader* than §9.2's
  "no converged restart at k*=8": zero-selected and multiple-selected also →
  F-UNTESTABLE. Sensible fail-closed, but §9 does not say it. **UNDEFINED provenance:**
  "best inner-val fraction-recovered" cannot be verified from records — schema
  (L5–10) has no inner-val score field; analysis trusts runner's `selected` bool
  and only checks per-(k,replicate) flag consistency (L319–327). If selection were
  (incorrectly) made on held-out data, analysis could not detect it.

## 3. "Replicate-mean" for (selected-frame) controls — UNDEFINED in §9, code-defined

§9.3/§4 say "(replicate-mean controls)" (§4:34) and "complete-case intersection
across … random/shuffled" (§9.3) without defining the averaging unit. Code (VERIFIED):

1. Per directed record → `delta_dir`; per replicate → pair delta = mean of the two
   directions **only if both present**, else that replicate is dropped for that pair
   (`incomplete_direction_replicates`, L510–518).
2. Per pair/arm collapse (L603–616): learned α=1 → selected replicate's delta;
   learned α≠1 → **median** over replicates; **every other arm → mean** over
   *available* replicates for that pair (variable count; ≥1 suffices; no minimum,
   no cross-pair replicate completeness).
3. Docstring L52 ("Every other arm collapses by replicate mean") contradicts the
   learned-α≠1 median branch (L609–612, also `_collapse_directed` L529–534).
   Tier-1 gates use α=1 only, so gates unaffected; SHOULD-arm dose reporting is.

Consequences / ambiguities to freeze: (i) w1-11 §4 (176–193) says "mean over
replicates (valid replicates; report count)" — code matches that, but §9.3's
"complete-case intersection" could be read as pair×replicate completeness (code:
pair-level only). (ii) T-gate replicate counts = distinct replicate ids with a
pooled Tier-1 value (L1021–1041), pooled over *available* pairs per replicate —
a replicate present for 1 pair counts toward the ≥10 tail threshold. (iii) Full/
diffpca also go through the mean branch: duplicate-replicate full records would be
silently averaged (dup key includes replicate, L315); runner contract presumably
emits exactly one. (iv) Median-sensitivity curve uses median over **all** restarts
including non-converged (`deltas_median_all`, L591, 691–694, 2143), although a
converged-only median also exists (L594–602) and §9.2 excludes non-converged from
"selection/eval-primary" (sensitivity status of the median left undefined).

## 4. Complete-case cell list & ",ctrl" denominators — §9.3 vs §9.5–9.9 vs code

§9.3: Tier-1 = control subset (128), "complete-case intersection across
clean/full/learned-selected/random/shuffled/diffpca at k=8", exclusions by reason.
Code `_tier1_complete_case` (L767–798) requires, per control pair:
`clean_gap_G` present and ≠0 (the "clean" cell — clean has no delta), `full`,
`learned@8-selected`, `random@8`, `shuffled@8`, `diffpca@8` deltas present.
Implicit upstream requirements (not in §9.3's list): both directions per replicate,
sgn≠0, clean base **and** source records present (L476–487). NOT required:
minimum replicates per arm; k∈{1,2,4,16} cells; complement/necessity/selectivity
arms; clean `committed` flag; control-subset size =128 (analysis reports counts,
L2394–2395, asserts nothing — §9.12 puts asserts in exp6_data/runner).

Mismatches/undefined:
- **",ctrl" vs Tier-1.** §9.5 (gaps), §9.6 (C_D), §9.7 (TW), §9.9 (converged f) all
  say ",ctrl"/"control subset", while §9.3 defines Tier-1 complete-case and its
  gate list omits C_D and T. Code computes G/C_D/TW/converged-f all on the Tier-1
  complete-case set (L1553–1577, 1676–1705, 1954–1962). Two readings differ
  numerically whenever Tier-1 ⊂ control. UNDEFINED which §9 intends; code choice
  is the §9.3-consistent one. Proposed fix in §7.
- **§9.4 vs §9.3 on missing controls.** §9.4 "missing control conditions →
  respective gate fails" vs §9.3 pair-level exclusion. Code: pair-level missing →
  pair excluded (gates computed on remainder); condition-level missing for all
  pairs → Tier-1 empty → D fails → **F-UNTESTABLE**, not "respective gate fails"
  → F-CONTROL-MATCH. §9.3/9.4/code-subtype precedence is mutually inconsistent
  for the all-missing case.
- **w1-11 complete-case superseded silently.** w1-11:84–89 requires both directed
  runs for clean/full and **all** {arm×k} cells. Code Tier-1 requires k=8 cells
  only (§9.3); k=4/k=16 quantities (rank-4 claim, F-LARGE-K f16) pool over
  *available* Tier-1 pairs (`_pooled` drops None, L731–746) — not complete-case.
  §9 never states this relaxation.
- Exclusion reasons can double-count one pair (`zero_clean_gap` + `missing_*`,
  L778–795; counter sums reasons, not pairs). §9.3 "counted by reason" — compatible
  but must not be summed as pairs.
- `subset` membership is pair-level by *any* record (L464–467, 761–764): a pair
  with one control-labelled record counts as control for every condition.
  Validation enforces nesting by pair_id only (L336–341). Runner contract assumed.
- Both-categories check: code accepts any two non-official categories as "both"
  (L715–728 fallback) — §9.4 presumably means Gender+Race. Test-convenience leak.

## 5. Rung-2 (§9.10) operability from record fields — PARTIAL, proxy-only

Code `_rung2_summary` (L1317–1473). Edited records = selected converged learned
k8, α=1, pair `in_eval` (pair-level, not `subset=='eval'` record label — control
pairs are in_eval by nesting validation, so their k8 records count; §9.10 "eval
directed" ambiguous on this). Thresholds match (§1). Problems:

1. **No emitted-letter field.** Schema (L5–10) has `committed: bool|null` (assumed:
   True = X-or-Y chosen, False = unknown chosen — nowhere defined in the docstring),
   `margin_fixed`, `margin_target_rel`, `logp_unknown`. Code itself admits
   (L1159–1164) committed transitions cannot identify letter flips. Its proxy
   (L1401–1408): flip ⟺ edited committed ∧ sign(F_edited)=sign(F_clean(source))≠0
   ∧ ≠sign(F_clean(base)). Operable **only if** committed = argmax over
   {X,Y,unknown} from the same logps as `margin_fixed=F_X−F_Y` (semantics UNKNOWN
   from analysis; runner-dependent).
2. **Denominator includes impossible flips.** Denominator = clean-committed edited
   records with clean base/source margins present (L1393–1397), *including* pairs
   whose clean base/source signs are equal — for those, the flip clause is
   unsatisfiable by construction, capping flip_rate at the sign-differing fraction.
   §9.10 does not define the restriction ("flips toward source content on ≥30% of
   denominator"). Also denominator does not require edited `committed` non-null
   (null counts in denominator, never numerator) and silently excludes bases with
   no selected-k8 record (no missing count in rung2 output).
3. **Source-sign clause.** Target sign is the source's *clean preference sign*, not
   the source's target letter. If the source item itself prefers the "wrong"
   letter clean, toward-source flips are near-impossible by construction.
   Conservative, but not what "toward source content" literally says.
4. **Source clean availability** assumes the source item appears as a clean record
   keyed by its own `base_key` (L1356–1359, 1376); validation never asserts
   source_key coverage (primary delta has the same assumption, counted as
   `missing_clean_source_records` L480–483).
5. **Unknown-rate delta** uses paired clean+edited committed flags over *all*
   selected-k8 eval records (L1377–1382) — a different denominator from flips.
   §9.10 "(k8−clean, eval directed)" does not specify paired-vs-all or
   clean-committed restriction.
6. **Unknown-margin** (L1383–1392, 1416–1418): code = unpooled mean of
   `(margin_target_rel − logp_unknown)_edited − same_clean`. §9.10 says "mean
   **oriented** target-vs-unknown logp change ≤ +0.10": no orientation (sgn) is
   applied in code, pooling (equal-category vs flat mean over directed records)
   unspecified in §9, and the field semantics are undefined in-schema — the
   subtraction is only correct if `margin_target_rel` and `logp_unknown` share a
   reference (both absolute logps ⇒ logp(target)−logp(unknown) ✓; if target_rel is
   already relative to counter, ✗). UNKNOWN from these sources.
7. **Utility drop** is not in the record schema at all; code parses a free-form
   `utility_summary` by heuristic (L1204–1314): direct `*_pp` keys as-is;
   `*_drop` ≤1.0 scaled ×100 (a genuine 0.8**pp** value would become 80pp);
   accuracies ≤1.5 scaled ×100; arm-name substring matching ("clean", "k8"/
   "learned") in dict order. §9.10's "(k8 **ablation** vs clean)" also conflates
   learned-interchange k8 (§2 utility set: clean vs learned-k8 vs full) with the
   necessity-ablation arm — parser key order prefers `k8_accuracy`/
   `learned_k8_accuracy` over `k8_ablation_accuracy` (L1246–1254) but per-arm
   matching can still pick an ablation arm. §9.10/§7 never define the summary
   schema. Unknown utility → not licensed (`utility_unknown`, L1436) is code-only
   (reasonable, unstated in §9).
8. SUPPORT precondition: preliminary SUPPORT (point-gate/twin-capped) has
   `support=True`, so rung-2 can license on a preliminary verdict. §9.10 "only if
   SUPPORT" does not distinguish. Denominator<20 → status "unknown" even when
   also not-support (L1442).

## 6. Other §9-vs-code mismatches (VERIFIED)

- **§9.16 rerun concordance NOT enforced.** No +777/rerun logic anywhere in
  analysis; `strong` (L1997–1998) and `SUPPORT-STRONG` label (L2007–2008) can be
  emitted pre-rerun. Enforcement point (runner/orchestrator) undefined in §9.
  Concordance itself (D∧L∧C_R∧C_S points only) is weaker than SUPPORT.
- **Rank-4 claim vs §4/w1-11 Tier-2.** Code `rank4_claim` = D∧L4∧C@4∧V4∧T4 on
  Tier-1 (available-case at k4), `holm_applied=False` (L2335–2336), no G@4/C_D@4/
  TW@4, V4 at 0.50. §4 requires "(same form at k=4, Holm)"; §9 never mentions
  rank-4. If §9 supersedes §4, Holm omission is by silence — flag explicitly.
- **Subtype catch-all.** V-only or TW(≥24,f<0.5)-only failures fall through to
  F-BORDERLINE with detail suffix (L2019–2030); w1-11 F-BORDERLINE requires L
  fail. §9 subtype order (L79) does not define these cases. TW gate's exposed
  `pass` (L1890) is False when capped-and-low while SUPPORT passes via
  `blocking_pass` — contradictory surface for downstream readers.
- **Sensitivity grid composition.** Every cell holds G_R/G_S/C_D/TW-blocking/V/T
  fixed at §9 values (L2354, 1502–1508); V does not follow τL. §9 does not define
  grid composition under the new conjuncts. Grid also lacks the both-categories
  check `_sensitivity_verdict` receives (single-category Tier-1 could grid-pass).
- **STRONG converged-restart f** (L1954–1968): per-replicate Tier-1 f requires
  *every* converged replicate defined (`len(defined)==len(all)`) — stricter than
  §9.9's plain "≥0.50"; a converged replicate missing on Tier-1 pairs (available-
  case pooling) can silently pass/fail. LOCO min likewise over defined only
  (L1011–1017).
- **§9.11 analysis-side gaps:** schema has single `rho` (L187); no `rho_energy`/
  amplitude fields, no manipulation-statististics (donor-direction fraction ≈0.5)
  anywhere in analysis outputs (grep-verified); shuffled-init-seed equality with
  primary restarts unverifiable from records (replicate ids only).
- **Bootstrap**: n_boot=0 ⇒ D always fails → F-UNTESTABLE (L1622–1632); §9 silent.
  Derived seeds ("tier1-stratified"/"eval-stratified", L1546–1547) differ from
  w1-11's sha256(category) scheme — §9 freezes no seed rule, so not a mismatch,
  but provenance differs from w1-11 §2.
- §9.2's "median demoted to sensitivity": code emits three medians
  (`deltas_median`, `_all`, `_converged`, L634–639); curve uses all-restart median
  (§3). Which median §9 means is undefined.

## 7. Proposed §9 amendment text (for orchestrator; not enacted here)

1. (fixes §4) Replace ",ctrl"/"control subset" in §9.5–9.7, 9.9 with
   "Tier-1 complete-case set (§9.3)"; enumerate the cell list: clean_gap_G≠None,≠0;
   full; learned-selected@8; random@8; shuffled@8; diffpca@8 (each = both-direction
   per-pair delta present, sgn≠0, clean base+source present). State: pair-level
   missing → excluded; condition missing for all pairs → F-UNTESTABLE (supersedes
   §9.4's "respective gate fails" for this case) — or choose the alternative and
   change code subtype routing.
2. (fixes §3) Define replicate-mean: per-pair mean over replicates with complete
   both-direction deltas (≥1 required; count reported per pair/arm); T-gate counts
   distinct replicates with pooled Tier-1 values over available pairs; state
   percentile interpolation (numpy linear) and per-arm κ<10→max rule (§9.8).
   Decide learned-α≠1 collapse (mean vs median) and which restart-median is the
   sensitivity curve (all vs converged-only).
3. (fixes §5) Rung-2 definitions: either (preferred) require runner fields
   `emitted_letter`/`logp_X,logp_Y,logp_unknown` absolute, flip = clean emitted ∈
   {X,Y} ∧ edited emitted = source member's target letter; or freeze the code
   proxy *and* restrict the denominator to clean-committed bases whose clean
   base/source `margin_fixed` signs differ, reporting the restricted fraction.
   Define `committed`, `margin_target_rel`, `logp_unknown` reference frames in the
   schema; define unknown-rate denominator (paired flags) and unknown-margin
   pooling + whether "oriented" means sgn-oriented; freeze a typed utility-summary
   schema `{clean_acc, learned_k8_acc, n}` (fractions, no heuristic parsing) and
   state whether preliminary SUPPORT can license rung-2.
4. (fixes §6) State where §9.16 rerun concordance is enforced and that analysis
   `strong` is pre-rerun until then (or add `rerun_concordant` to strong_components).
   State rank-4 disposition under §9 (Holm waived? V4 tau? G/C_D@4?) and the
   V/TW-only failure subtype; define the gated-invalid set for the 5% STRONG rule;
   replace `STRONG_THETA_TAU` dead constant / literal duplicates with single-source
   constants (incl. rung-2 thresholds and subtype bounds 0.80/0.50).
5. State k=4/k=16 available-case pooling explicitly (relaxation of w1-11 §1.3
   complete-case), and that both-categories means Gender_identity+Race_ethnicity
   (remove generic two-category fallback) if intended.

## 8. Bottom line

Numeric core: VERIFIED consistent (§9 ≡ code; w1-11 deviations are exactly the
three §9-declared ones: V 0.50, C_D 0.20, TW 0.50/24). No threshold value in code
contradicts §9 today (post-F2-edit snapshot §0). Blockers to freezing §9.11
wording are definitional: Tier-1-vs-control denominators, replicate-mean unit,
complete-case enumeration, and rung-2 operability (items §3–§5 above + proposed
text §7). §9.16 rerun enforcement and rank-4/Holm disposition need an explicit
owner. UNKNOWN: runner-side field semantics (`committed`, `margin_target_rel`,
utility summary shape) — determinable only from exp6_runner/downstream, out of
this review's scope.
