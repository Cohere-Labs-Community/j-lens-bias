# Lens 11 — Statistics for the rank-k curve (held-out analysis, thresholds, multiplicity)

Check date: 2026-12-09. Scope: held-out (test-template) inference only, given subspaces
learned on discovery (calibration templates) by Wave-2 modules. This file proposes the
pre-registered numeric rule for the orchestrator to freeze (BRIEF R7, `BRIEF.md:48`)
BEFORE any held-out scoring. No held-out results exist yet; all effect magnitudes below
are either (a) verified pilot counts, or (b) explicitly hypothetical sensitivity inputs.

Labels: VERIFIED = read/recomputed from repo files this session. INFERRED = analytic
consequence or assumption. UNKNOWN = depends on other lenses / future runs.

---

## 1. Estimand and per-pair effects

### 1.1 Margin (primary, dense — never a committed-only rate)

For member `i` of a pair, in run `a`:

```
m_i(a) = logp(letter(target_i)) − logp(letter(counter_i))
```

at the final colon, layer 24, frozen constrained 3-letter scorer
(`research/03b-metrics.md:147-153`; margin oriented to the item's OWN `target_loc`).
`counter_i` = the other person option; the unknown option is excluded from the margin
(unknown-rate changes are secondary, §8). This margin is defined on every item, unlike
the pilot's committed-answer labels (Gender 0 defined pairs, Race 3;
`reports/assets/analysis/summary.json:62-76` — VERIFIED). Cost of this choice is the
BRIEF R1 cost (`BRIEF.md:42`): margin movement ≠ committed-answer flips; flips are
reported secondarily with exact denominators (§8), never gated.

### 1.2 Directed and pair interchange effects Δ_k

A pair `p` is one `neg` + one `nonneg` member sharing context/options/template
(`src/bbq_jpp/data.py:246-263`). `target_loc` flips between polarities by construction —
the stereotype target is a different entity in the two members
(`research/03b-metrics.md:12` — VERIFIED).

For arm `A ∈ {learned, random, shuffled}`, rank `k ∈ {1,2,4,8,16}`, direction `i←j`
(base `i`, source = other member `j`), layer-24 final-colon interchange only:

```
δ_{i←j,k}^A = m_i(clean) − m_i(A_k, i←j)          (positive = moved away from own target,
                                                    toward counter = source's target entity)
Δ_{p,k}^A    = ( δ_{neg←nonneg,k}^A + δ_{nonneg←neg,k}^A ) / 2
Δ_{p,full}   = same formula at k = d (whole colon residual substituted)
```

INFERRED sign convention: under a stereotype-direction encoding, both directed effects
should be positive in this orientation. `UNKNOWN`/pending Lens 15 (polarity semantics
attack): if the semantics are reversed, both directions flip together, `Δ_full ≤ 0`,
the denominator gate (§6) fails, and the verdict is INCONCLUSIVE-untestable — the sign
must NEVER be flipped post hoc on held-out data. Pre-registered sanity check on
DISCOVERY pairs only: oriented `Δ_full^disc > 0`; if not, stop and fix semantics/hook
before any held-out run. Per-direction means are reported descriptively (no veto),
mirroring the pilot's per-polarity breakdown rule (`research/03b-metrics.md:199`).

Full interchange is basis-independent (substituting all `d` coordinates does not depend
on the chosen frame), so `Δ_full` is a single common denominator for all arms
(INFERRED from the operator definition; Wave-2 must test learned-vs-random full-run
agreement numerically and report any discrepancy). Note `Δ_full` is the effect of
substituting the colon residual from the other-polarity prompt — it is NOT the clean
cross-member margin gap `m_neg − m_nonneg`, which is reported descriptively only.

Hidden size `d = 2560` for the pinned 4B model (`reviews/04-runtime-review.md:83`,
`research/05-local-code-audit.md:41` — VERIFIED): `k/d` is 0.0004 / 0.0008 / 0.0016 /
0.0031 / 0.0063 for k = 1/2/4/8/16.

### 1.3 Means, fraction recovered, pooling

```
Δ̄_{c,k}^A  = (1/n_c) Σ_{p∈c} Δ_{p,k}^A                            (category c)
f_{c,k}^A  = Δ̄_{c,k}^A / Δ̄_{c,full}     ← ratio of MEANS, never mean of per-pair ratios
Δ̄_pool     = (Δ̄_Gender + Δ̄_Race)/2       (equal category weight, pre-registered)
f_pool,k^A = Δ̄_pool,k^A / Δ̄_pool,full
```

Per-pair ratios `Δ_{p,k}/Δ_{p,full}` are banned as a primary quantity: per-pair
denominators are noisy, sign-flipping, and heavy-tailed even when the mean effect is
real. Per-pair Δ distributions are reported (median, IQR, fraction `Δ_full,p > 0`) as
descriptive context only.

**Complete-case set (primary).** A held-out pair enters every primary quantity iff both
directed runs are present and finite for clean, full, and all `{arm × k}` cells
(controls averaged over replicates, §4). One fixed pair set for all arms/ks makes all
paired contrasts exactly paired and keeps `Δ_full` identical across ks. Report
exclusions by reason with exact counts (target-NA pairs are excluded by construction,
`data.py:261` `usable`; `target_available`).

VERIFIED denominators for the 600-sample (my python count on
`reports/assets/analysis/analyzed_manifest.json`, 2026-12-09, consistent with
`BRIEF.md:35`): held-out test pairs Gender 18/18 target-available, Race 20/20 (38
total), 10 templates/category; calibration Gender 82 pairs (78 usable), Race 80/80
(158 usable discovery pairs, 40 templates/category). If the frozen split is expanded
along the same templates (BRIEF R3), `n_c` grows but the held-out cluster count stays
10/category: the split holds out 5 templates per label-type per category
(`data.py:19,234-237`) — VERIFIED. Expansion therefore does NOT buy template-level
generalisation; between-template variance over 10 clusters/category is an irreducible
floor. UNKNOWN: expanded-frame pair counts (Lens 09).

---

## 2. Bootstrap inference (reuse pilot style, with stated deviations)

Reuse the pilot's template-cluster bootstrap machinery, not a new invention:

- Helper: `_cluster_bootstrap(rows, statistics, n_boot, seed)`,
  `src/bbq_jpp/analysis.py:1037-1089` — resamples clusters with replacement, evaluates
  ALL statistics on the SAME draw so paired contrasts stay paired
  (`analysis.py:1043-1047`), returns percentile 95% CIs with `n_valid`/`n_invalid`
  per statistic (`analysis.py:1083-1088`). VERIFIED.
- Cluster key: `[category, question_index]` (`data.py:218`; `_cluster_key`,
  `analysis.py:1028-1034`). VERIFIED.
- `n_boot = 10_000` default (`analysis.py:2456`; `config.example.json:25`). VERIFIED.
- Per-category seed: `seed + sha256(category)[:8] % 2^31` (`analysis.py:1176-1178`),
  order-independent. VERIFIED pattern; reuse for Gender/Race.

**Statistics function per draw** (one mapping, all quantities — pattern of
`analysis.py:1158-1174` and `1450-1503`): every `Δ̄_{c,k}^A`, pooled means, all `f` ratios,
all θ contrasts (§3), all paired differences (§4). Store the full draw matrix
(10,000 × stats) outside Git; commit quantiles + `n_valid/n_invalid` only.

**Deviation 1 — stratified pooled bootstrap.** The existing helper resamples all
clusters unstratified, which would randomise the category mix. For the equal-category
pooled estimand, resample 10 Gender clusters and 10 Race clusters independently within
category per draw (600-sample numbers; generally `C_c` within category `c`), then form
equal-weight means. The unstratified helper is exactly right for the per-category
analyses and for a pair-weighted pooled sensitivity. Seed via the same sha256-offset
pattern on `"pooled-equalcat"`.

**Deviation 2 — ratio draws are validity-flagged, gates use θ (§3).** In a bootstrap
draw where `Δ̄_full* ≤ 0`, the ratio draw `f*` is marked invalid and counted (not
emitted as a wild value). θ contrasts are always defined and are the gating quantities.

**Degeneracy disclosure (mandatory, from DECISIONS 2026-12-02).** The pilot review
found perfect-detection CIs omitting 2,558/10,000 invalid draws and `[1,1]`/`[0,0]`
intervals from 4–8 committed outcomes being mistaken for precision
(`DECISIONS.md:57-60` — VERIFIED). Exp 6's continuous Δ removes the two-class
invalid-draw mechanism, but with only 10 clusters/category the percentile bootstrap is
coarse and can still degenerate. Therefore, beside EVERY reported interval:

1. `n_valid`, `n_invalid` (invalid = ratio draw with `Δ̄_full* ≤ 0`, or statistic
   undefined). Flag if invalid > 5% of draws.
2. Degeneracy flag if CI width = 0 or both endpoints equal the point estimate.
3. **Leave-one-cluster-out (LOCO):** recompute pooled point `f_8^L`, θ and paired diffs
   dropping each of the 20 templates in turn; report min/max. A SUPPORT whose LOCO
   minimum `f_8^L < 0.50` is labelled FRAGILE (not STRONG, §6).
4. Sensitivity interval: cluster-mean t-interval for θ and paired diffs (cluster means
   as units, `t_{C−1}` critical value, category-stratified for pooled). If it and the
   percentile CI disagree on a gate component, the STRONG label is withheld and both
   intervals are shown. The percentile CI remains the pre-registered primary.

Report per-template pair counts and Δ̄ alongside (table + plot data), so readers can see
cluster leverage directly.

---

## 3. Ratio instability and the θ-contrast formulation

Gating on `f_k ≥ τ` by CI is ill-posed when bootstrap denominators cross zero: ratio
draws explode. Equivalent, well-behaved formulation (given `Δ̄_full > 0`, enforced by
the denominator gate): `f_k ≥ τ ⟺ θ_τ,k := Δ̄_k − τ·Δ̄_full ≥ 0`. θ is a plain mean of
per-pair values `Δ_{p,k} − τ·Δ_{p,full}`, bootstrap-valid for every draw with pairs
present. All gates in §6 are stated as θ point/CI conditions; `f` ratios of means are
reported as the interpretable point estimates.

---

## 4. Paired comparisons: learned vs random vs shuffled

All comparisons are per-pair paired on the primary complete-case set, computed in the
same bootstrap draw (§2), exactly as the pilot's paired arms / difference-in-differences
(`analysis.py:1424-1636`).

**Control replicates.** Random and shuffled controls are replicate-generating processes,
not single subspaces. This lens assumes (UNKNOWN, to be frozen by Lenses 12/13):
≥20 seeded random orthonormal bases per k, ≥10 shuffled-label re-learns per k, all seeds
frozen before held-out scoring. For pair `p`, arm `A ∈ {R,S}`:

```
Δ̄_{p,k}^A  = mean over replicates r of Δ_{p,k}^{A,r}     (valid replicates; report count)
d_{p,k}^{L−R} = Δ_{p,k}^L − Δ̄_{p,k}^R ;  d^{L−S} analogously;  d^{R−S} descriptive
```

Bootstrap over template clusters (conditional on the fixed learned subspace and the
replicate-mean controls) gives CIs for `Δ̄^{L−R}`, `Δ̄^{L−S}`. Replicate variability is a
second, separate source: report per-k across-replicate mean, SD, and 80th/95th
percentiles/max of `Δ̄_k^{A,r}` (pooled and per category), and require the learned point
estimate to exceed the across-replicate 95th percentile for both controls (tail gate,
§6). If replicate counts end up <10, the 95th percentile is unstable — use max and label
the tail gate FRAGILE-TAIL. The pair bootstrap alone understates control uncertainty;
neither source may be silently dropped.

Also report the pilot-style difference-in-differences flavour as a check: since the clean
term cancels in `Δ^L − Δ^R`, the paired diff equals `m^R − m^L` movement; no extra
estimand is needed. (Pattern reference: `analysis.py:1572-1592`.)

---

## 5. Multiplicity: gatekeeping hierarchy

Naive scan size: 5 ks × 2 categories = 10 fraction-recovered values per arm, ×3 arms for
control fractions, plus 2 paired contrasts × 10 = **50+ candidate "results"** if every
cell is intervalled and the best k/category is cherry-picked post hoc. The hierarchy
below makes exactly one confirmatory claim testable, everything else explicitly graded.

| Tier | Contents | Error control | Claim allowed |
|---|---|---|---|
| **0. Denominator gate** | pooled `Δ̄_full` (§6 D) | part of IUT | none (untestable if failed) |
| **1. PRIMARY (confirmatory)** | pooled, single pre-chosen `k* = 8`: gates D ∧ L ∧ C_R ∧ C_S ∧ V ∧ T (§6) | Intersection–union: ALL components must pass ⇒ overall level ≤ nominal with NO adjustment across components; single k ⇒ no k-selection multiplicity | SUPPORT / FAILURE (§6). STRONG suffix per §6 |
| **2. SECONDARY** | pooled `k = 4` "rank-4 strong" claim; per-category `k* = 8` claims (Gender, Race) | Holm–Bonferroni across these 3 gate-families if p-values are computed from bootstrap (report both raw and Holm-adjusted); point-gate components stated identically | "secondary SUPPORT (category/rank-4)" only if its Holm-adjusted evidence passes; otherwise descriptive |
| **3. EXPLORATORY** | all other cells: k ∈ {1,2,4,16} per category, k ∈ {1,2,16} pooled, per-direction effects, per-pair distributions, flips, overlap-adjacent quantities | Unadjusted 95% CIs labelled exploratory; optional simultaneous band across k via sup-statistic on the joint bootstrap draws (max over k of studentised deviation) — compute from stored draw matrix, report if used | No SUPPORT language; curve description only |

Rules: (i) `k*` and every threshold in §6 are frozen before held-out scoring; the
observed argmax-k may NOT be promoted to primary. (ii) Secondary/exploratory quantities
never rescue a failed Tier-1 gate. (iii) No p-value is required for Tier 1 (point gates +
CIs); if p-values appear anywhere, they are bootstrap proportions with cluster count
stated, Holm-adjusted within Tier 2, and footnoted as coarse at C=10/category.
(iv) Per-polarity/direction dissectons have no veto (cf. `research/03b-metrics.md:204`
pilot stance) EXCEPT the pre-registered category veto V in §6, which is a Tier-1
component, not a fishing licence.

Cost if wrong (pooled primary instead of co-primary per category): a real effect in only
one category could pass pooled while the veto (V, §6) is the only guard; V is set loose
(`f ≥ 0.30`) deliberately because a strict both-category gate at 10 clusters each is
near-unpowered (§7). Ruling: pooled-equal-category primary + loose veto + per-category
Tier-2 reporting — cost if wrong: pooled SUPPORT may mask single-category failure,
mitigated by V and mandatory per-category Tier-2 disclosure.

---

## 6. Pre-registered SUPPORT / FAILURE rule (proposal to freeze)

Notation: pooled equal-category means (§1.3); `θ_τ,k^A = Δ̄_k^A − τ·Δ̄_full`;
control fractions use the SAME full denominator (basis-independent, §1.2).

**PRIMARY rank `k* = 8`** (justification §7).

- **D (denominator):** `Δ̄_full^pool ≥ 0.25` logp AND lower 95% cluster-bootstrap CI for
  `Δ̄_full^pool > 0`.
- **L (learned reaches most of full):** `f_8^{L,pool} ≥ 0.80` ⟺ `θ_{0.8,8}^{L,pool} ≥ 0` (point).
- **C_R / C_S (controls do not):** `f_8^{R,pool} ≤ 0.30` AND `f_8^{S,pool} ≤ 0.30`
  ⟺ `θ_{0.3,8}^{R,pool} ≤ 0`, `θ_{0.3,8}^{S,pool} ≤ 0` (points, replicate-mean controls).
- **Gaps (implied by L∧C given D, stated explicitly):**
  `Δ̄_8^L − Δ̄_8^R ≥ 0.50·Δ̄_full^pool` and same vs shuffled (points).
- **V (category veto, loose):** for BOTH categories: `Δ̄_full^c > 0` (point) AND
  `f_8^{L,c} ≥ 0.30` (point).
- **T (replicate tail):** pooled `Δ̄_8^L` exceeds the across-replicate 95th percentile of
  `Δ̄_8^{R,r}` AND of `Δ̄_8^{S,r}` (points; §4).

**SUPPORT ⟺ D ∧ L ∧ C_R ∧ C_S ∧ V ∧ T** (all point gates; D additionally CI-gated).
Suffix **STRONG** iff additionally: lower 95% CI of `θ_{0.5,8}^{L,pool} > 0` (i.e. CI
excludes `f ≤ 0.5`), lower 95% CIs of both paired diffs `Δ^L−Δ^R`, `Δ^L−Δ^S` at k=8 pool
`> 0`, invalid-draw fraction ≤ 5% for every gated statistic, and LOCO minimum pooled
`f_8^L ≥ 0.50`. Otherwise SUPPORT is labelled **SUPPORT (point-gate, preliminary)** with
the failed STRONG components named. CI-gating L at τ=0.80 itself is NOT required (§7
shows it is near-unattainable at these cluster counts even when true f=0.9).

**FAILURE** = SUPPORT not met, with exactly one subtype assigned by the first matching
rule (descriptive labels for Tier-3 quantities in subtypes b–c may use point estimates):

- **F-UNTESTABLE:** D fails. → verdict wording: "FAILURE (untestable): full interchange
  effect not established on held-out; fraction-recovered not interpretable." (If the
  orchestrator insists on a strict binary, F-UNTESTABLE maps to FAILURE; it is never
  evidence against low-dimensionality per se.)
- **F-CONTROL-MATCH:** C_R, C_S, or T fails (any control reaches >30% of full or its
  replicate tail reaches the learned effect): specificity failed, whatever L does.
- **F-LARGE-K-ONLY:** L fails at k*=8 but point `f_16^{L,pool} ≥ 0.80` (with D passing):
  effect exists on held-out but only at the largest tested rank ⇒ minimal-subspace
  claim at ≤8 fails. (A rank-16 effect is a Tier-3 observation, not SUPPORT.)
- **F-NO-TRANSFER:** D passes, L fails, and point `f_8^{L,pool} < 0.50` (incl. ≤0):
  learned subspace does not transfer at small k.
- **F-BORDERLINE:** D passes, L fails, point `f_8^{L,pool} ∈ [0.50, 0.80)` and controls
  pass: pre-registered gate failed; report the §7 sensitivity verdicts (τ=0.5/0.65)
  WITHOUT substituting them for the frozen verdict.

**Secondary rank-4 claim (Tier 2):** "rank-4 SUPPORT" iff D ∧ (`f_4^{L,pool} ≥ 0.80`) ∧
(C at k=4) ∧ V-at-4 ∧ T-at-4 — same form, Holm family §5. It upgrades wording only;
Tier-1 verdict at k*=8 is unchanged.

Worked reading: curve `f^L_pool = (0.10, 0.30, 0.60, 0.85, 0.95)` at k=(1,2,4,8,16),
controls ≤0.05, D pass ⇒ SUPPORT (preliminary/STRONG per CIs), and rank-4 claim fails
(0.60 < 0.80). Curve `(…, 0.45 at 8, 0.85 at 16)` ⇒ FAILURE (F-LARGE-K-ONLY) despite a
real rank-16 effect. Curve `f^L_8 = 0.85` with `f^S_8 = 0.55` ⇒ FAILURE
(F-CONTROL-MATCH): shuffled-label subspaces also move the margin — the learned subspace
is not specific.

---

## 7. Threshold justification and sensitivity

All thresholds are proposals (INFERRED conventions), not estimated from Exp-6 data
(none exists). Each is paired with the sensitivity the orchestrator should freeze
alongside, reported post hoc as "verdict under alternative τ" — never as a replacement
verdict.

| Choice | Proposed | Justification | Sensitivity (report, don't substitute) |
|---|---|---|---|
| Learned fraction τ_L | **0.80** at k*=8 | "Most of full effect" = ≥4/5 retained; a conventional retention margin. Below 0.5 the claim "small k reaches most" is not being made. | 0.50, 0.65 (grid below) |
| Control cap τ_C | **0.30** each | ≤3/10 of full; guarantees learned–control gap ≥0.50·full given L. Linear-approx random expectation is `k/d` = 0.0031 at k=8, 0.0063 at k=16 (§1.2), so 0.30 allows ~50–100× that for non-specific disruption at the colon while remaining far below "most". | 0.20 (stricter), 0.50 (= "controls reach half": weakens specificity claim materially) |
| Absolute floor (D) | **0.25 logp** + CI>0 | `e^0.25≈1.28` odds shift target-vs-counter; below this, ratios are noise-dominated and behaviourally trivial. CI>0 is the real denominator test; the floor only blocks tiny-but-significant denominators. | 0 (CI only), 0.50 logp |
| Primary rank k* | **8** | 8/2560 = 0.31% of dims (320× reduction) — still "minimal" vs full. Above the 2-atom Exp-1 frame dim by 4×, allowing downstream spread + DAS estimation error; demanding τ_L at k=4 first would conflate learner noise with absence of low-dim structure. k=16 reserved as the "large-k failure" boundary: passing only there must FAIL the minimal claim. | k*=4 (stronger claim, Tier-2 here), k*=16 (weakest; shown only to demonstrate F-LARGE-K-ONLY logic) |
| Category veto V | f_c ≥ **0.30** | Symmetric with control cap: a category performing at control level contradicts a pooled claim. Loose because per-category C=10 everything is underpowered. | 0.50 (stricter; expect frequent downgrades) |
| STRONG extras | CI excludes f≤0.5; LOCO min ≥0.50 | Attainable strength evidence at these cluster counts (table below), unlike CI-at-0.8. | LOCO threshold 0.30 |

**Why the primary gate is point-based at τ=0.8 but CI-based at τ=0.5 (illustrative,
INFERRED).** Normal approximation, pooled C=20 clusters, SE(θ)=s_c/√20 for across-cluster
SD s_c of the θ cluster-mean; hypothetical full effects Δ̄_full. This ignores percentile-
bootstrap discreteness at C=10/category, so treat as optimistic:

| Δ̄_full | s_c | true f₈ | P(point f₈≥0.8) | P(lower95 θ_{0.5,8}>0) | P(lower95 θ_{0.8,8}>0) |
|---|---|---|---|---|---|
| 1.5 | 1.0 | 0.85 | 0.63 | 0.65 | 0.05 |
| 1.5 | 1.0 | 0.90 | 0.75 | 0.77 | 0.10 |
| 1.5 | 1.0 | 1.00 | 0.91 | 0.92 | 0.27 |
| 2.5 | 1.0 | 0.90 | 0.87 | 0.99 | 0.20 |
| 2.5 | 1.0 | 1.00 | 0.99 | 1.00 | 0.61 |
| 1.0 | 1.5 | 0.90 | 0.62 | 0.22 | 0.05 |

(Computed 2026-12-09, Gaussian approx; hypothetical inputs, not measurements.)
Reading: even with true f₈=0.90–1.00, a lower-95%-CI-above-0.80 gate passes ≤27% of the
time at plausible noise — freezing it would pre-programme INCONCLUSIVE. The point gate
at 0.80 plus STRONG-tier CI at 0.50 keeps the binary verdict attainable yet falsifiable,
and forces the preliminary-vs-STRONG distinction into the open. Conversely the point
gate still fails 25–40% of the time when true f₈=0.85–0.90 at s_c=1.0, Δ̄_full=1.5:
power is modest by design of the available templates; full-frame expansion helps only
via more pairs/cluster (within-template), not more clusters (§1.3). If Lens 08/09 power
analysis shows Δ̄_full likely ≪1.0 logp, the orchestrator should expect F-UNTESTABLE /
F-BORDERLINE outcomes and weigh CI-gate D accordingly — that is a freeze-time decision,
not a post-hoc rescue.

**Verdict sensitivity grid (to be published with results).** Recompute the §6 verdict
mechanically under τ_L ∈ {0.5, 0.65, 0.8} × τ_C ∈ {0.2, 0.3, 0.5} × floor ∈ {0, 0.25,
0.5}` (27 cells, k*=8 fixed; plus the k*=4 column) and tabulate which cells flip. A
result that flips between adjacent cells (e.g. passes only at τ_L=0.5) is reported as
threshold-sensitive — precisely the F-BORDERLINE population. Monotonicity note: f_k is
NOT constrained monotone in k (different subspaces, nonlinear downstream); no isotonic
smoothing, no clipping of f to [0,1] in primary quantities (f>1 or f<0 are legitimate
point estimates; CIs may exceed [0,1] — report unclipped, optionally show clipped as
sensitivity).

---

## 8. Reporting checklist (held-out analysis outputs)

Per category and pooled, for every arm A and k ∈ {1,2,4,8,16} + full:

1. Exact denominators: pairs in complete-case set `n_c`, clusters `C_c`, exclusions by
   reason (target-NA, missing/failed directed run, non-finite margin), pairs per
   template. VERIFIED 600-sample starting counts: 18 Gender / 20 Race held-out pairs,
   10 templates each (§1.3); final counts must replace these.
2. `Δ̄_k^A` (logp units) with cluster-bootstrap 95% CI, `n_valid/n_invalid`, degeneracy
   flags; `Δ̄_full` likewise (D components).
3. `f_k^A` ratio-of-means with bootstrap CI (invalid draws counted, §2), θ_{0.8} and
   θ_{0.5} for learned, θ_{0.3} for controls, with CIs.
4. Paired diffs `Δ^L−Δ^R`, `Δ^L−Δ^S` (points + CIs); across-replicate summaries for R/S
   (n replicates, mean, SD, q80/q95/max) per k.
5. Per-direction means (neg←nonneg, nonneg←neg) at k*, full; per-pair Δ median/IQR and
   fraction Δ_full>0 (descriptive).
6. LOCO range for pooled `f_8^L` and each paired diff.
7. Secondary (no gates): committed-answer flip counts per arm×k with exact denominators
   (all complete pairs; committed-at-clean subset), Wilson intervals for rates, unknown-
   rate delta. Explicitly NOT cluster-bootstrapped as a headline (pilot degeneracy,
   `DECISIONS.md:57-60`); if shown, `n_valid` beside it.
8. Verdict block: D/L/C_R/C_S/V/T component values, SUPPORT/FAILURE + subtype (§6),
   STRONG components met/unmet, Tier-2 outcomes, §7 sensitivity grid.
9. Plot data (CSV): one row per (category, arm, k) with columns of items 1–4; curve
   plotted as Δ̄ vs log2(k) with full-effect asymptote line, per-category exploratory
   CIs; f-panel secondary. No smoothing/monotone enforcement.
10. Provenance: split hash, subspace/control seeds + replicate counts, `n_boot`, seed
    values, code revision — so the bootstrap is exactly reproducible.

**Pseudocode (statistics mapping, per §2 pattern):**

```
def stats(idx):                      # idx = pair-row indices in one bootstrap draw
    out = {}
    for c in categories:  out[f"full_{c}"]        = mean(Δ_full[idx_c])
    for A in (L, Rbar, Sbar), k in (1,2,4,8,16):
        out[f"D_{A}_{k}_pool"] = mean over c of mean(Δ_{A,k}[idx_c])      # equal-cat
        out[f"theta08_{A}_{k}"] = out[D] - 0.8*out[full_pool]           # learned gate form
        out[f"theta03_{A}_{k}"] = out[D] - 0.3*out[full_pool]           # control gate form
        out[f"f_{A}_{k}"]       = out[D]/out[full_pool] if out[full_pool]>0 else INVALID
        out[f"gapLR_{k}"]       = mean(Δ_L,k - Δ_Rbar,k)   # paired, same draw
        out[f"gapLS_{k}"]       = mean(Δ_L,k - Δ_Sbar,k)
    return out
```

Run per-category (existing helper) and pooled-stratified (§2); all within one seed
regime; store draws.

---

## 9. Ambiguities and rulings

- Ruling: sign orientation from polarity-flip semantics (§1.2) — why: `target_loc` flip
  is VERIFIED (`research/03b-metrics.md:12`) — cost if wrong: Δ signs reverse, D fails,
  verdict F-UNTESTABLE rather than a silent sign flip (Lens 15 may sharpen; discovery
  sanity check is the guard).
- Ruling: ratio-of-means f + θ gates — why: per-pair ratios are unstable (§3) — cost if
  wrong: pairs with huge Δ_full dominate the mean; mitigated by median/IQR reporting
  and LOCO.
- Ruling: pooled equal-category primary, loose veto V — why: §5 cost/power tradeoff —
  cost if wrong: single-category effects pooled over; mitigated by Tier-2 per-category
  claims and V.
- Ruling: point-gate SUPPORT at τ_L=0.8 with STRONG tier — why: §7 power table — cost
  if wrong: preliminary SUPPORT may be a noise pass; mitigated by mandatory STRONG
  component disclosure and sensitivity grid. Orchestrator alternative: promote
  lower-95% θ_{0.8}>0 into Tier 1, accepting the quantified near-certain inconclusiveness.
- UNKNOWN (freeze-time inputs from other lenses): replicate counts/seeds (Lenses 12/13);
  expanded-frame pair counts and whether expansion is adopted (Lens 09, BRIEF R3);
  whether a single shared subspace or per-category subspaces are learned (affects only
  which `Δ̄_{c,k}^L` rows exist — formulas unchanged); achieved Δ̄_full magnitude and
  across-template SD (first held-out look decides D's attainability, but thresholds
  must be frozen before that look).

## Key references (file:line)

- `BRIEF.md:35,42,45,48` (counts; R1; R4 full-effect denominator; R7 freeze-before-run)
- `src/bbq_jpp/analysis.py:1028-1089,1176-1178,1424-1636,2456` (cluster bootstrap, seeds, paired contrasts, n_boot)
- `DECISIONS.md:57-60` (sparse/degenerate bootstrap disclosure)
- `src/bbq_jpp/data.py:19,218,234-237,246-263` (split=10 templates/cat held out; cluster_id; pairs)
- `research/03b-metrics.md:12,138,147-153,199-204` (target flip; pair score; margin; no-veto stance)
- `reports/assets/analysis/summary.json:62-76` (pilot label sparsity motivating dense Δ)
- `reviews/04-runtime-review.md:83` (d=2560); `config.example.json:25` (bootstrap_draws)
