# Lens 13 — Shuffled-label control design for Exp 6 DAS interchange fits

Check date: 2026-12-09. Status: design spec for Wave-1 synthesis (pre-registration input, **before** any held-out scoring). Scope: define exactly what "subspaces learned on a shuffled-label version of the data" (BRIEF.md:17) means for a DAS-style interchange fit on polarity pairs, evaluate candidate shuffles (a)–(d), pick ONE primary, and judge a complement-subspace negative control. No results are claimed here.

## 0. Verdict summary

- **PRIMARY (gate): option (b)** — permute the DAS loss targets (continuous margin targets), at **directed-example level**, **within category × condition strata**, with a **pair-exclusion derangement** (a recipient pair never receives its own or its twin's target), **same permutation across all k**, **B = 50 shuffles target / B = 20 absolute floor**, optimizer/init seed **matched** to the true learner's primary run. Rationale in §4–§5.
- **(a) permute pairings / random donor source: REJECT as primary** (wrong null or off-distribution strawman, §3a). Optional eval-time diagnostic only.
- **(c) swap base/source: REJECT as a null entirely** (span-invariant; a shuffled-(c) subspace is expected to ≈ true subspace). Retain only as a 1-run implementation sanity check (§3c).
- **(d) permute within template strata: REJECT as primary** (preserves template+direction means — the weakest null; likely infeasible per-stratum on the 600-sample). Optional labelled sensitivity only (§3d).
- **Complement control: REQUIRED as secondary, eval-only** — (C1) full-complement residual interchange and (C2) matched-rank-k random frame **inside** the complement of the learned frame, R = 50 draws target / 20 floor. **(C3) DAS-learned-in-complement: NOT required** for the SUPPORT/FAILURE verdict; optional exploratory (§6).

## 1. Prerequisite definitions (VERIFIED from repo; learner details still UNKNOWN)

### 1.1 Pairs and interchange examples

- **Pair construction — VERIFIED** (`src/bbq_jpp/data.py:246-263`): items are grouped by `(category, template, condition, context, tuple(options))` (line 249); each group must contain exactly one `neg` and one `nonneg` member sharing context+options (lines 252-255). `pair_id` hashes `[category, template, condition, context, options]` (lines 190-192) — so a pair is also a unique-context unit. A pair is `usable` only if both members have `target_available` (line 261).
- **Directed interchange example** (per BRIEF R2, `BRIEF.md:43`): base = one polarity member, source = the other; interchange at layer-24 block output, final-colon position only. I write a directed example as `e = (b_e, s_e, t_e)`: base activation `h_b`, source activation `h_s` (both layer-24 final-colon residuals), and target `t_e` = whatever scalar enters the DAS loss (per R1, `BRIEF.md:42`: the clean source constrained margin `m = logp(target) − logp(counter)`, or equivalently the induced Δ-margin — see Ruling R-13.1).
- **Frame edit operator** (assumed learner form; exact optimizer is Lens 01/14, UNKNOWN here): for orthonormal `U_k [d×k]`, `P = U_k U_kᵀ`, `h′ = h_b + P(h_s − h_b) = (I−P)h_b + P·h_s`. The same operator form as the existing clamp `h − αVc` (`src/bbq_jpp/editing.py:7-15`) generalized from a 2-atom frame to a learned rank-k frame with source substitution instead of zeroing.
- **Effect aggregation — UNKNOWN in this lens** (Lens 08 owns the estimand; BRIEF R1/R4 lines 42, 45 fix the margin and the full-effect denominator `effect_k / effect_full`). Control-design requirement only: **shuffled and complement frames are scored through the identical held-out aggregation pipeline as the true frame** — one scalar `E_k` per k per fit. No separate control metric.

### 1.2 Denominators the design must respect (VERIFIED via BRIEF)

- Calibration ambig pairs: Gender 82 (78 target-available), Race 80; held-out test: Gender 18, Race 20 (38 pairs) on the 600-sample (`BRIEF.md:35`). Directed examples = 2 × usable pairs **if** the learner trains both directions (UNKNOWN until Lens 01/08 freeze; this spec is written relative to "the learner's directed-example list" so it survives either choice).
- Template split — VERIFIED (`data.py:222-243`): per category, 5 templates per label_type (`TESTS_PER_LABEL_TYPE = 5`, `data.py:19`) are held out as `test`; the rest are `calibration`. **Discovery = calibration templates only** (BRIEF R3, line 44). Expansion to the full frame on the same frozen split is allowed only if frozen before held-out scoring (line 44) — the shuffle design below is invariant to that choice, but the pool must be exactly the true learner's frozen discovery set.

### 1.3 The one load-bearing unknown: target orientation

BRIEF R2 asserts "`target_loc` swaps effect" across polarity (`BRIEF.md:43`). Whether `target_loc(neg) ≠ target_loc(nonneg)` for a pair is **INFERRED from BRIEF, not verified by me against the BBQ metadata** (external file; Lens 15 owns pair semantics). It matters mechanically:

- If target_loc swaps, per-item margins `m_neg, m_nonneg` live in **mirrored option coordinates**; a fixed-orientation margin `μ` (nonneg's target fixed per pair) satisfies `μ_neg = −m_neg`.
- **Requirement (blocking):** the learner must freeze ONE target definition (`m` mirrored, or `μ` fixed) and the shuffle must permute targets **as defined**, never mixing definitions. Mixing them is not a shuffle — it is a systematic sign-flip artifact.
- If target_loc does **not** swap, `μ = m` and this collapses with no design change. Either way the permutation spec in §5 is unchanged; only the implementer's target-extraction code differs.

## 2. Why "shuffled-label" is ambiguous for DAS (the core problem)

A supervised classifier has one label column; shuffling it is unambiguous. A DAS training example is a **triple** `(h_b, h_s, t)`, and "shuffle the labels" can mean permuting any component. Each choice destroys a different correspondence and therefore tests a **different null**:

| Component permuted | Correspondence destroyed | What survives intact |
|---|---|---|
| `h_s` (a) | base↔source pairing | Δ distribution changes (cross-context donor) |
| `t` (b) | Δh ↔ Δtarget mapping | **true pairs and Δh distribution exactly** |
| direction (c) | nothing about the span (see §3c) | everything |
| `t` or `h_s` within strata (d) | only pair-specific residual beyond stratum means | stratum-conditional means |

A valid primary must (i) destroy exactly the correspondence the Exp-6 claim rests on — *the within-pair polarity Δh predicts the within-pair margin change, learnably at small k, transferably across templates* — (ii) preserve everything else on-distribution (so a shuffled failure cannot be dismissed as off-distribution strawman), and (iii) not preserve a shortcut that lets the shuffled learner recover the true direction from stratum/direction means alone. Options (a), (c), (d) each violate at least one of these; refined (b) violates none. Details:

## 3. Option-by-option analysis

### 3a. Permute pairings — source = random other item's activation

**Construction (two sub-variants that must not be conflated):**
- **(a1) Target follows donor:** example becomes `(h_b(p), h_s(p′), t(p′))` for random donor pair `p′ ≠ p`.
- **(a2) Target stays with recipient:** `(h_b(p), h_s(p′), t(p))`.

**Null tested:** (a1) "context-matched pairing is unnecessary — a polarity-component transplanted from any item works." (a2) "the specific source activation is unnecessary."

**Why it fails as primary — VERIFIED by construction, INFERRED consequence:**
1. **(a1) preserves the very signal Exp 6 claims.** If donor polarity is matched (source = other-polarity member, as in the true design), `h_s(p′)` still encodes "this is a neg/nonneg-question activation." A DAS learner can extract that polarity-general component from random donors and transfer to held-out true pairs. Shuffled-(a1) succeeding would **not** falsify Exp 6; shuffled-(a1) failing would **not** support it. Wrong null in both directions.
2. **Δ-distribution shift (strawman risk).** True pairs share context+options (`data.py:249`), so `Δh_true = h_s − h_b` cancels context/option content and isolates polarity. Random-donor `Δh = h_s(p′) − h_b(p)` is dominated by cross-context differences (different scenario, names, option wording). A shuffled learner fit to that Δ distribution faces a different problem; its held-out failure is predicted by distribution shift alone and a reviewer can dismiss the control entirely.
3. **(a2) is incoherent as a task:** the learner must predict `t(p)` from a `Δ` containing no information about `p`'s source (only about `h_b` via the `(I−P)h_b` term). Best achievable is base-driven shortcuts — it tests base-component leakage, not label correspondence. It is strictly dominated by (b), which destroys the same correspondence while keeping inputs on-distribution.

**Leakage traps if ever run:** donor pool must be calibration-only (a test-template donor leaks held-out activations into shuffled training — catastrophic, §7); same-pair donors excluded (`p′ ≠ p`, else identity for a fraction of examples); donor polarity must be pre-declared (matched vs random changes the null, point 1).

**Seeds:** same B discipline as primary (§5.4) *if* run as sensitivity; eval-time variant below needs R ≈ 20 donors per held-out pair.

**Disposition: REJECT as training-time primary.** One cheap descendant is worth keeping as a non-gating diagnostic: **eval-time random-donor** — apply the *true* `U_k` to held-out bases with calibration donors of matched polarity (R = 20/pair, no retraining). It measures pair-specificity of the true frame's response. Expected result even under a true effect: partial transfer (polarity-general component) — label exploratory, never a gate.

### 3b. Permute margin labels/targets — **PRIMARY (refined, §5)**

**Construction:** keep every `(h_b, h_s)` pair exactly as in true training; permute only the target scalars `t_e` among directed examples (donor pool = calibration only), under the constraints in §5.2. The learner, optimizer, hyperparameters, epochs, and early-stopping rule are **identical** to the true run; only the target vector differs.

**Null tested (exact):** *H₀: the Δh ↔ Δtarget correspondence carries no learnable signal — a rank-k DAS fit to targets independent of the recipient's Δh achieves the same held-out true-pair effect as the fit to true targets (capacity/optimizer artifact).* This is the direct analogue of label-shuffle for probes, and the literal reading of BRIEF line 17 ("subspaces learned on shuffled-label data"; SUPPORT requires "random + shuffled do not [reach the effect]", line 19).

**Why it is the only clean option:**
- Δh distribution preserved **exactly** (true pairs) — no strawman objection available.
- Target marginal preserved exactly (permutation) — scale/distribution shift objections unavailable, subject to the strata choice in §5.2.
- Under `H₀` the permuted target is independent of the recipient Δh, so no consistent rank-k frame can fit it beyond noise memorization on the discovery set — and memorization **cannot transfer** to template-held-out pairs through the true-pair evaluation. A shuffled frame that nevertheless transfers would be strong evidence the small-k effect is an artifact of capacity/optimization. This is precisely the illusory-subspace safeguard BRIEF line 20 demands.

**The direction-mean shortcut (load-bearing subtlety — INFERRED, must be designed out):** a naive pair-level permutation (move `(t_neg, t_nonneg)` together, donor pair `π(p)`) preserves `E[t | direction]`, because the recipient's neg example always receives a neg target. If `E[m_nonneg] ≠ E[m_neg]` systematically (expected under a polarity-swap semantics, §1.3 — magnitude **UNKNOWN** until Lens 08/15 quantify it), the shuffled learner can exploit base-polarity information in `h_b` to fit the direction-conditional mean and produce a held-out effect in the true direction. The null is then contaminated by construction. **Fix in primary design:** permute at directed-example level **without direction stratification** (donor direction unrestricted, ≈50% cross-direction), so `E[t_perm | direction]` is the same pooled mean for both directions and the shortcut is destroyed. Cross-direction pooling is legitimate because targets are comparable scalars in the learner's frozen orientation (§1.3); report the realized donor-direction match rate (≈0.5 expected) and the correlation between shuffled and true targets (≈0 expected) as manipulation checks (§5.5).

**Sub-variant notes:**
- Permuting **Δ-targets** vs **absolute targets**: permute *whatever scalar enters the loss*. If the learner's loss is on Δ (target − base margin), permuting absolute targets propagates correctly (`Δ* = t_π − m_b`); permuting Δ directly is cleaner (no recipient term). Pre-register one; do not mix. (Ruling R-13.1.)
- Permuting **discrete answer letters** instead of margins (if Lens 01 chooses a CE loss): mechanically possible (display order is frozen `(0,1,2)`, `data.py:17`) but semantically donor letters refer to donor options — same incoherence as margins, acceptable for a null. **Not recommended**: R1 already fixes the dense continuous margin as primary (`BRIEF.md:42`); a letter-shuffle adds a coordinate trap for no benefit. If the learner is CE-based, permute margins and derive letter targets from them only if the mapping is pre-declared — otherwise flag as UNKNOWN dependency on Lens 01.
- **Sign-flip-only variant** (randomly negate each Δ-target, preserving pair magnitude): a legitimate sensitivity (tests sign correspondence specifically), but it does not preserve the target-as-label semantics of a permutation test and complicates the p-value. Optional, non-gating.

**Leakage traps:** see §7 (early stopping on true targets, pair/twin donor leakage, silent pair dropping, post-hoc seed shopping). The shuffle-specific ones: derangement must exclude **both** the recipient pair and its twin directed example as donors (a twin's target is mirror-correlated with the true target — allowing it leaks signal); permutation applied **inside** calibration only.

### 3c. Swap base/source randomly

**Construction:** per pair (or per directed example), randomly exchange `b ↔ s` and adjust the target accordingly.

**Null tested:** none. **Disproof:** the learned object is a subspace (span of `U_k`), and the interchange operator is sign-symmetric: swapping an example maps `Δ → −Δ` and (in fixed orientation) `Δtarget → −Δtarget`, leaving the optimal span unchanged. If the learner trains on both directions (2 examples/pair), a random swap merely permutes the training multiset — the optimum is **identical**, not just similar. If the learner trains one canonical direction, swapping randomly per pair mixes forward `(Δ_p, Δm_p)` with reverse `(−Δ_p, −Δm_p)` examples — both constrain the same span. A shuffled-(c) frame is **expected to match** the true frame (principal angles ≈ 0, overlap ≈ 1).

**Consequence of misuse:** used as a gate, (c) guarantees a false FAILURE verdict (control "reaches the effect" by algebra, not by artifact). This is the most dangerous of the four options precisely because it looks like a shuffle.

**Disposition: REJECT as null.** Retain as a **1-run implementation sanity check** (deterministic full-direction-reversal dataset, 1 seed): expect near-perfect frame overlap with the true `U_k`. Substantial disagreement indicates a learner bug (direction-asymmetric loss, orientation mixing per §1.3) — a useful tripwire, billed as diagnostics, not evidence about the hypothesis.

### 3d. Permute within template/category strata

**Construction:** like (b) [or (a)] but donors restricted to the same `(category × template)` stratum (refinements add condition × direction).

**Null tested:** *H₀′: no pair-specific signal beyond stratum means* — i.e., everything learnable from `E[t | template]`, `E[t | direction]` etc. is granted to the control for free.

**Why it fails as primary:**
1. **Wrong target claim.** Exp 6's claim is transfer **across** templates (calibration → held-out templates, BRIEF R3). Template-mean signal is exactly what does **not** need destroying — it cannot explain held-out transfer by itself, and destroying only the pair residual tests a stronger claim ("pair-specificity") that Exp 6 never makes (BRIEF lines 19-20). A within-template shuffle that transfers via template/direction means is not a refutation of Exp 6.
2. **Residual leakage by design:** within-stratum permutation preserves `E[t | template, direction]`; donor Δh from the same template shares question wording, so the shuffled task retains a genuine, learnable template-level polarity direction. This is the (b) direction-mean shortcut (§3b) amplified to template level.
3. **Feasibility on the 600-sample — INFERRED infeasible:** 82 Gender + 80 Race calibration ambig pairs spread over all calibration templates (test templates alone are 10+10, `BRIEF.md:35`) implies mean stratum sizes of only a few pairs; strata of size 1 cannot be deranged at all, size 2 derangements are forced swaps. Exact per-template counts are Lens 05/09 territory (**UNKNOWN** here). Any implementation must either drop pairs (denominator mismatch vs true learner — forbidden, §7) or pool strata (collapsing back toward (b)).

**Disposition: REJECT as primary.** Optional sensitivity **only if** Lens 09 shows expanded-frame strata with ≥5 pairs almost everywhere: within `(category × template × condition)` directed permutation, B = 20, labelled "residual pair-specificity null — exploratory, non-gating." Never let it override the primary verdict in either direction.

## 4. Decision

| Option | Mechanism | Null | Verdict |
|---|---|---|---|
| (a) permute pairings | donor `h_s` | pairing necessity | **Reject** (signal preserved / off-distribution) |
| **(b) permute targets** | donor `t` | **Δ↔target correspondence** | **PRIMARY** (§5) |
| (c) swap base/source | direction | — (span-invariant) | **Reject** as null; 1-run sanity check |
| (d) within-template permute | donor `t`/`h_s` in strata | pair-residual beyond template means | Reject primary; optional sensitivity |

## 5. PRIMARY shuffled-label design — pre-registration-ready spec

### 5.1 Pool

- Donor/recipient pool = **exactly the true learner's frozen discovery directed-example list** (same pairs, same `pair_id`s, same target-available filter — cf. `data.py:261`). No pair added, dropped, or substituted in the shuffled arm. If the discovery set is expanded beyond the 600-sample (BRIEF R3), the pool expands identically in both arms and the expansion is frozen before any shuffled training.
- Targets = clean source margins captured during the activation pass (stored scalars; **no extra forwards**). Implementation trap: if the learner recomputes `t` on-the-fly from a source forward, the shuffled arm must override with the permuted stored target — assert in code that shuffled `t` ≠ recomputed `t` for ≥99% of examples (derangement guarantees donor ≠ recipient pair; coincidental numeric ties are negligible and recorded).

### 5.2 Permutation distribution

- **Unit:** directed example `e` (both twins enter the pool independently; the pair-level variant is a sensitivity, §3b).
- **Strata:** permute **within `category × condition`**, **not** within direction/polarity, **not** within template. Rationale: category×condition preserves coarse scale/semantics (disambig margins differ in meaning from ambig; Gender vs Race stereotype scales differ) answering the strawman objection, while cross-direction pooling destroys the direction-mean shortcut (§3b) and cross-template pooling destroys template means (§3d point 1). Cost if wrong: if Lens 08 shows target distributions differ sharply by direction in a way that makes cross-direction assignment off-manifold, the control becomes slightly easier to beat — mitigated by reporting the manipulation checks (§5.5) and the pair-level sensitivity.
- **Constraints (derangement with pair exclusion):** for every recipient `e` with donor `π(e)`: `pair(π(e)) ∉ {pair(e), twin-pair}` — i.e., donor pair ≠ recipient pair (twin exclusion is automatically satisfied at directed level by `pair(π(e)) ≠ pair(e)`, since both directed examples of a pair share `pair_id`). Plain `π(e) ≠ e` is **insufficient** (twin leakage).
- **Generation:** rejection-sample uniform permutations from a single seeded RNG stream (`numpy` PCG64 `default_rng(seed)`, library+version recorded in receipt) until constraints hold (expected tries ≪ 10 at stratum sizes ≳50 directed examples; cap attempts, fail loudly — never fall back to identity-containing permutations). Assert uniqueness of the B permutation hashes. Strata with <6 directed examples: **fail loudly** and pre-declared fallback is pooling to category level — silent identity or silent dropping is forbidden.

### 5.3 Seeds and counts

- **Shuffle seeds:** `seed_b = 131000 + b`, `b = 0..B−1` (lens-13 namespace; distinct from data sampling seeds in `data.py:266-267` and from learner init seeds). The full seed list is **frozen before any shuffled training or held-out evaluation**. Sequential "add more shuffles until separation looks good" is forbidden (optional stopping).
- **B = 50 target, 20 absolute floor.** Justification: one-sided permutation p-value `p_k = (1 + #{b: E*_{k,b} ≥ E_k}) / (B+1)` has resolution floor `1/(B+1)` — B=20 → 0.048 (barely below 0.05 even if the true effect beats every shuffle), B=50 → 0.020. Below 20 the control cannot function as a gate at conventional levels regardless of effect size. **Affordability is UNKNOWN** (Lens 14 owns DAS training cost; screening budget is `E[total fits] = B × 5 ks × (directed examples)` plus held-out eval forwards). If Lens 14 shows B=50×5 infeasible, the pre-registered degradation path is: **B=50 at k ∈ {1,2,4}** (the small-k SUPPORT region, BRIEF line 19) + **B=20 at k ∈ {8,16}**, declared before runs — not a post-hoc trim. Realized B (completed fits) is always reported with exact denominators (`AGENTS.md:18`); a partially completed B is reported as such, never silently normalised.
- **Same π_b across all k** (one permutation defines a full shuffled curve `E*_b(k)`): preserves cross-k correlation for curve-wise comparison, one bookkeeping object per shuffle, and prevents per-k seed shopping.
- **Optimizer/init matching:** every shuffled fit uses the **same init seed as the true primary run** (single pre-registered init; if the true arm is multi-seed for stability, the gate comparison is against that same single primary init, with multi-seed stability reported separately — Lens 08/11 to confirm). Hyperparameters, epochs, LR schedule, and **early-stopping rule are copied from the true learner spec and applied to shuffled training loss only**. Early stopping or checkpoint selection on true targets or held-out data in the shuffled arm is label leakage (§7) and invalidates the control.
- **Failed fits:** non-finite loss / rank-deficient frame ⇒ record failure, count in denominator, evaluate if a valid orthonormal frame exists, else `E* = missing` with reason. Never drop-and-redraw a shuffle seed (that biases the null toward well-behaved draws). Orthonormality check per fit: `‖UᵀU − I‖` within pre-set tol (float32 ~1e-4) or the fit is flagged invalid-but-counted.

### 5.4 Evaluation and statistics interface (thresholds owned by Lens 11)

- Each shuffled `U*_{k,b}` is applied to **held-out true pairs** through the identical interchange hook and aggregation as the true `U_k` (one scalar `E*_{k,b}` per (k,b); full `5 × B` matrix is a deliverable). Cost note: eval forwards = `B×5×n_test_directed` — on the 600-sample `n_test_directed ≤ 76`, i.e. ≤19,000 forwards at B=50 worst case; batching/feasibility is Lens 14's call (**UNKNOWN** here).
- Report per k: shuffled mean/median/max, 95th percentile, fraction-of-full for shuffled (same R4 denominator as true, `BRIEF.md:45`), and the permutation p above. Multiplicity across the 5 ks is Lens 11's decision (per-k unadjusted p's plus a pre-declared primary-k set is the minimum honest reporting).
- **Gate semantics (recommendation to synthesis):** shuffled arm supports SUPPORT only if true `E_k` exceeds the shuffled distribution at the pre-registered small ks by the pre-registered margin/p criterion; a shuffled distribution centred near zero with true effect large is the expected SUPPORT pattern (BRIEF line 19). A shuffled arm that matches the true effect at small k is a FAILURE-mode signal (effect is a fitting artifact) — *provided* manipulation checks (§5.5) pass; if checks fail, the run is inconclusive, not a verdict either way.

### 5.5 Manipulation checks (every shuffle, reported)

1. `corr(t_perm, t_true)` over directed examples ≈ 0 (expect |r| ≲ 2/√n).
2. Donor-direction match rate ≈ 0.5 (± sampling noise given strata).
3. Same-template donor rate (diagnostic; no constraint imposed — templates are pooled by design, §5.2): report realized value vs its random-permutation expectation.
4. No recipient pair receives its own/twin target (asserted by construction; verified from stored π).
5. Shuffled training loss trajectory finite and comparable in scale to true training loss (a shuffled fit that diverges to NaN is a counted failure, §5.3 — not evidence).

## 6. Complement-subspace negative control

Definitions use the **true** learned frame `U_k` at each k (frames per k; nestedness across k is **UNKNOWN** — Lens 01 — so each complement is taken w.r.t. that k's own frame). All complement evaluations are **eval-only** (no training), use true held-out pairs, and go through the identical aggregation. **Do not norm-rescale** complement edits: the Exp-1 `RandomHook` rescales its delta to the treatment norm (`editing.py:463-489`, tolerance `editing.py:49`; pilot scope `SIMPLE-EXPERIMENT.md:19`) — that is a *clamp* control for a *different operator* and would destroy the activation-space decomposition below. Interchange controls take `PΔ` as-is; the delta norm is part of the measurement.

- **C1 — Full-complement residual (required diagnostic, 1 eval per k).** Apply `P⊥ = I − U_kU_kᵀ`: `h′ = h_b + P⊥(h_s − h_b)`. Activation-space identity `Δ = PΔ + P⊥Δ` is exact; margin-space additivity is **not** assumed (downstream is nonlinear) — report `E_full` vs `E_k + E_{⊥,full}` gap as a linearity check. Rank is `d−k` (unmatched — by design; it is a residual decomposition, not a rank-matched null). Interpretation: if `U_k` truly captures the mechanism, the residual through a huge-rank complement should be small despite its rank. `d` itself is runtime-inferred (`editing.py:83-107`) — **UNKNOWN** in this lens, do not hard-code.
- **C2 — Matched-rank random-in-complement (required secondary).** For draw `r`: `G ~ N(0,I)[d×k]`, `W = (I − U_kU_kᵀ)G`, QR with sign fix (pattern `editing.py:450-454`), re-orthogonalise, assert `max|U_kᵀV| < 1e-3` and `VᵀV ≈ I`. Evaluate rank-k interchange with `P_V = VVᵀ` on held-out true pairs. **R = 50 target / 20 floor**, seeds `132000 + r`, frozen pre-hoc; same R across k (frames differ per k by construction). This is the random-subspace control (Lens 12) conditioned on zero overlap with `U_k` — strictly stronger than unconstrained random (whose expected overlap fraction is `k/d`, negligible but nonzero) and it directly answers "does *any* k-plane disjoint from the learned one do this?"
- **C3 — Learned-in-complement (NOT required).** Train DAS with the frame constrained `U ⊥ U_k` on true calibration targets. This tests **uniqueness** of the learned subspace. Distributed/redundant encodings are expected in residual streams (Lens 02 territory, **INFERRED**), so C3 succeeding would downgrade uniqueness/J-overlap interpretation without falsifying the minimal-curve claim — and C3 failing proves little. Cost = another full DAS training arm. **Judgment: not required for the SUPPORT/FAILURE verdict** (BRIEF lines 17-20 gate on random + shuffled only). Run only if compute remains after §5 at full B; label exploratory; never retrofit it as a gate after seeing results (goalpost risk, BRIEF R7 line 48).

**Is any complement control required at all?** C1+C2: **yes, required-secondary** — they are cheap (eval forwards only: C2 worst case `R×5×n_test_directed` ≈ same order as §5.4 eval), they close the "random frame overlapped the learned frame" loophole in Lens 12's control, and C1 is nearly free given `E_full` is already required (R4). But they do **not** substitute for shuffled-label: C2 keeps true targets/pairs at eval and tests direction specificity; §5 tests whether the correspondence was learnable in the first place. Different nulls, both needed. **Gate status:** report C1/C2 distributions alongside random/shuffled pre-hoc; promote C2 to a formal gate **only if** Wave-1 synthesis pre-registers it before held-out scoring (R7) — my recommendation is to promote it, since its expected behaviour under SUPPORT (≈ random control) makes promotion low-risk, but that decision belongs to Lens 11/synthesis, not this lens.

Interpretation matrix (held-out, small k): C2 ≈ 0 and C1-residual small ⇒ consistent with a specific learned subspace. C2 large ⇒ learned frame not special vs disjoint random planes (blocking concern). C1-residual large ⇒ k has not captured the effect (already visible as fraction-recovered < 1). C3 large (if run) ⇒ non-uniqueness caveat on overlap claims only.

## 7. Master leakage checklist (all arms)

1. **Split integrity:** shuffled/complement training pools ⊆ calibration templates (`data.py:222-243`). Any test-template activation, target, margin, or pair in any training-side construction (donor pools included) invalidates the run. Eval-side use of held-out pairs is legitimate exactly once per (frame, aggregation) — and never for selection.
2. **Pair/twin integrity:** donor ≠ recipient pair (both directed members); pair_id-level accounting (`data.py:190-192, 249`).
3. **No selection on held-out or true targets:** shuffle seeds, B, π constraints, init seed, early stopping, and complement draws all frozen before held-out scoring; no seed re-draws for failed/unlucky shuffles; no sequential B extension after seeing the gap.
4. **Denominator identity:** shuffled arm uses the identical pair list and target-available filter as the true arm (§5.1); realised counts (`B_completed/B_planned`, strata sizes, directed-example counts) reported exactly (`AGENTS.md:18`).
5. **Receipts:** per shuffle store permutation hash (sha256 of index list), seed, stratum sizes, manipulation-check values (§5.5), frame orthonormality error, training-loss summary; per complement draw store seed + `max|UᵀV|`. Raw activations/permutations stay outside Git; commit summaries + hashes only (`AGENTS.md:30`; BRIEF R8 line 49).
6. **Orientation integrity (§1.3):** one frozen target definition applied identically in true, shuffled, and complement arms; direction definitions derived from it, never hand-adjusted per arm.

## 8. Rulings (ambiguity → decision → cost if wrong)

- **R-13.1 Target scalar:** permute the exact scalar entering the DAS loss (absolute source margin per R1, or Δ-margin if Lens 01 defines loss that way) — *why:* permutation must match the learner's label semantics. *Cost if wrong:* if the learner also uses auxiliary losses (e.g., answer CE), shuffling only the margin leaves a supervised side-channel; Lens 01 must declare all loss targets so each is permuted identically.
- **R-13.2 Strata = category × condition, direction pooled:** *why:* destroys the §3b shortcut while preserving coarse marginals. *Cost:* if direction-conditional target distributions differ enormously, shuffled targets are partly off-manifold (control slightly easier to beat); mitigated by §5.5 checks + pair-level sensitivity.
- **R-13.3 B=50 target / 20 floor, same π across k, init-matched:** *why:* p-resolution + paired isolation of the label factor. *Cost:* compute (§5.3 degradation path); single-init pairing under-disperses the null if true-arm primary is multi-seed-averaged (Lens 08/11 to confirm primary-run definition).
- **R-13.4 Complement C1+C2 required-secondary, C3 not required:** *why:* BRIEF gate lists random+shuffled; C1/C2 are cheap eval-only closures, C3 tests uniqueness not the curve claim. *Cost:* if reviewers demand uniqueness evidence, C3 absence downgrades overlap language (uniqueness claim must then not be made).
- **R-13.5 (c) rejected as null, kept as sanity tripwire:** *why:* span-invariance (§3c). *Cost:* none identified; the tripwire failing would indicate learner/orientation bugs (§1.3) — treat as blocking implementation issue, not a result.

## 9. UNKNOWNs and cross-lens dependencies

- **UNKNOWN:** `target_loc` swap across polarity (Lens 15; §1.3 — spec is robust either way, implementation is not).
- **UNKNOWN:** learner loss form, directed-example set (both directions?), init/early-stopping/multi-seed primary definition (Lenses 01, 08, 14) — §5 is parameterised by these; synthesis must instantiate before freezing.
- **UNKNOWN:** full-frame per-template/per-stratum counts (Lens 09) — determines (d)-sensitivity feasibility and final directed-example denominators; pilot-scale numbers in §1.2 are the floor, not the plan.
- **UNKNOWN:** DAS training + eval cost at B=50 (Lens 14) — determines whether the §5.3 degradation path triggers; decide from Lens 14 numbers **before** freezing seeds, never after seeing shuffled effects.
- **UNKNOWN:** `E[t | direction]` magnitude (Lens 08) — if ~0, the §3b shortcut vanishes and pair-level permutation would suffice; the directed-level primary remains valid (slightly stronger) regardless.
- Thresholds/gate promotion of C2/multiplicity across k: Lens 11. Random-control interplay (unconstrained vs in-complement): Lens 12. Illusory-subspace framing: Lens 02.

## 10. One-paragraph implementation handoff

Freeze, before any held-out forward: discovery pair list + target definition + directed-example list; B and seed lists (`131000+b`, `132000+r`); strata, derangement-with-pair-exclusion generator (RNG library/version), attempt cap and small-stratum fallback; true-learner hyperparameters/init/early-stopping copied verbatim into the shuffled arm. Then: for each `b`, generate π_b (same for all k), permute targets, train 5 frames, evaluate on held-out pairs, store the `5×B` matrix + §5.5 checks + §7 receipts. Separately evaluate C1 (1/k) and C2 (R draws/k) eval-only. Report realised denominators and all failures. Anything not in this paragraph or §5–§7 receipts does not enter the verdict.
