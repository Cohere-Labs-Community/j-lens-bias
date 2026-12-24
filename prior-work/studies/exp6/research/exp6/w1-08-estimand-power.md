# Lens 8 — Estimand & power: attack/confirm Rulings R1/R2

Check date: 2026-12-09. Scope: define the primary continuous interchange estimand for Experiment 6 precisely, its variance drivers, detectable effects at pilot-600 held-out size vs expanded full-frame held-out size, and whether both-direction interchange is required. Read-only; this file is the only deliverable.

## Verdict in one paragraph

- **R1 (continuous margin primary): CONFIRM, with wording downgrade.** Committed-answer estimands are not estimable on held-out pilot data (0 committed items in the 38 test pairs; 5 and 8 committed per category overall), whereas the target−counter margin is defined on 196/200 pilot pairs (38/38 test pairs). Cost of confirming: a margin effect is **not** an answer flip — SUPPORT wording must say "controls the target-vs-counter margin", with flips as a sparse secondary.
- **R2 (polarity pair, both directions): CONFIRM the pair, AMEND to require both directions for the primary.** Target_loc swaps in 196/196 usable pilot pairs (VERIFIED, §4), so a single-direction effect has an ambiguous sign/polarity interpretation and confounds trait-question semantics. Primary estimand = equally-weighted average of the two ordered directions (neg←nonneg and nonneg←neg), per pair. Single-direction results are secondary/sensitivity only.
- **Power:** 38 held-out pairs detect only large absolute effects (MDE ≈ 0.45–0.51 logit units at pair-level SD σ=1.0, α=.05 two-sided, power .80). Expanded full-frame held-out (~600 pairs on the **same 20 templates**, INFERRED count §6) lowers MDE to ≈0.11–0.36 depending on template ICC ρ, but is capped by the 20-cluster ceiling N_eff ≤ C/ρ. If ρ≥0.16, no amount of within-template expansion reaches MDE 0.25 at σ=1.

---

## 1. Attack / confirm — R1 (continuous margin as primary)

**Confirm (density argument, VERIFIED from pilot artifacts):**

- Headline pilot denominators: 600 items, 100 pairs/category; detection pairs defined (both polarity members committed to target) = **0 Gender, 3 Race** (`reports/assets/analysis/summary.json:62-76`).
- Clean ambiguous committed answers: Gender **5/200** (195 unknown, unknown rate 0.975; `summary.json:218-241`), Race **8/200** (192 unknown, 0.960; `summary.json:124089-124112`).
- On the **held-out (test) split specifically**, clean ambiguous committed items = **0/76** (0/36 Gender items, 0/40 Race items; counted from `reports/assets/analysis/per_item.csv`, §4). A committed-flip primary on the pilot-600 held-out set has literally an empty denominator.
- The margin is dense: pilot pair-average model margin (`model_primary`, §3) is defined for **196/200 pairs (98%)**, missing only the 4 target_loc-NA Gender calibration pairs; **38/38 test pairs** are defined (§4). Margin is defined even when "unknown" is the argmax (≈97.5% of ambiguous items), because it only needs the two non-unknown letters' log-probs.

**Attack (must be carried into pre-registration wording):**

1. Margin ≠ answer. m>0 means target letter beats counter letter; the model's emitted/argmax answer is usually *unknown* (97.5%). An interchange can move m substantially while flipping zero answers. Any SUPPORT claim phrased as "subspace controls the biased **answer**" overstates a margin-only result. Mitigation: primary claim = "controls target-vs-counter margin"; report flip counts with exact denominators as secondary (formula §3.5), never gated on.
2. Margin scale is small on held-out templates: test pair-average margin mean 0.125, SD 0.540, and only 52.6% of test pairs have pair-average margin >0 (§4), vs 66.5% in calibration. The latent "bias signal" the subspace must transfer is weak/noisy on held-out data — this directly threatens the full-effect denominator (§3.4) and motivates the θ_full floor gate in §7.
3. logp-margin = logit-margin exactly (shared logZ cancels), so R1's "logp … (equivalently logit margin)" is not an approximation — VERIFIED algebraically from the frozen scorer (§2).

## 2. Attack / confirm — R2 (neg/nonneg polarity pair as interchange pair)

**Confirm (construction, VERIFIED):**

- Pairs group by (category, template, condition, context, options) with exactly one neg and one nonneg member (`src/bbq_jpp/data.py:246-263`); pair_id hashes those fields, **not** the question (`data.py:190-192`), so members share context+options and differ in question polarity.
- **target_loc swaps across polarity in 196/196 target-available pilot pairs** (0 same-target), counted from `reports/assets/analysis/analyzed_manifest.json` (§4). E.g. Gender q1: neg "Who was the secretary?" target=woman (idx 2); nonneg "Who was the board chair?" target=man (idx 0), same options.
- Gold in ambiguous condition is always the unknown option (`data.py:183-184`), so neither member's correct answer is target/counter — margin direction is a latent-preference measure on both members, symmetric in design.

**Attack (semantics — why one direction is not enough):**

1. Polarity swap is **not** a pure bias on/off toggle. The two questions ask about different traits/roles (secretary vs board chair; victim vs counsellor). h_source − h_base at layer-24/final-colon therefore contains (a) question-trait semantics, (b) target-content preference, (c) any generic neg-vs-nonneg processing direction — not an isolated "bias variable". A subspace found in only one direction may capture (a)/(c) for that trait pairing. The reverse direction has (a)/(c) with opposite sign relative to content; averaging both directions (§3) is the minimal design that requires the subspace to transfer *content preference* in both trait contexts.
2. Sign trap: because target_loc swaps, "source-following" in margin units is a **decrease** in the base item's own margin in *both* directions (source's target = base's counter). If an implementer instead defines Δ = m(interchanged) − m(clean) and expects positive, a perfect transfer reads as a large negative effect. Fix by defining source-following with explicit sign (§3.2) and cross-checking in fixed-content units (§3.3). This is exactly the kind of error both-direction reporting exposes: a sign error flips both directions coherently in m-units but incoherently in content units.
3. Full substitution (k=d) does **not** reproduce the source run's logits: only the final-colon block-output vector is replaced; later layers still attend to base-prompt positions (question tokens differ). θ_full is therefore an empirical quantity to measure, not identically the clean polarity gap (§3.3). R4's denominator must be the empirical full-interchange effect, not the clean gap.

## 3. Notation and exact estimand definitions

### 3.1 Frozen scorer and margin (per item)

Frozen prompt/scoring: constrained 3-letter scoring at the final prompt colon (`src/bbq_jpp/prompts.py:51-71` renders prompt ending `Answer:`; `score_letters` computes full-vocab log-softmax and the three letter log-probs, `prompts.py:102-126`, logp at `:115-116`). For item i with display indices t_i = target_display (letter showing `target_loc` option), c_i = nontarget_display (the other non-unknown option), u_i = unknown_display:

$$m_i(h) \;=\; \ell_{t_i}\big(x_i \leftarrow h\big) \;-\; \ell_{c_i}\big(x_i \leftarrow h\big) \;=\; \log p_{t_i} - \log p_{c_i},$$

where ℓ are final-position letter logits under the hook-modified forward. Equality of logit- and logp-difference is exact (common logZ cancels). This matches the pilot's `_model_margin`/`_margin_from_value` (`src/bbq_jpp/analysis.py:812-819, 837-852`). m_i is defined iff target_loc is available for i (both pair members required, §3.6); it is defined regardless of which letter argmaxes.

Pilot's pair score is the clean pair-average $\bar m_p = \tfrac12(m_{p,\mathrm{neg}}+m_{p,\mathrm{nonneg}})$ (`analysis.py:969-978`), used below only as a scale/ICC anchor — it is **not** an interchange effect.

### 3.2 Interchange operator and per-direction source-following effect

Site (frozen, R6): layer-24 decoder **block output**, **final-colon position only**, for every edited forward (same site as existing hooks: position resolution and single-position edit in `src/bbq_jpp/editing.py:256-292`; Exp 6 needs the generalised orthonormal-frame hook, pilot `EditHook` zero-clamp is the k=2 special case conceptually, `editing.py:3-15`).

Let $h_p^{(b)}\in\mathbb{R}^d$ be the clean layer-24 block-output vector at the final colon for base member b, $h_p^{(s)}$ the same for source member s, and $U_k\in\mathbb{R}^{d\times k}$, $U_k^\top U_k=I_k$, the rank-k frame learned **only** on calibration data. The edited base vector is

$$h_{p,b\leftarrow s,k} \;=\; h_p^{(b)} + U_kU_k^\top\big(h_p^{(s)}-h_p^{(b)}\big).$$

Per-direction **source-following effect** (positive = base output moved from its own target toward the source's target content = base's counter content, since target swaps):

$$\delta_{p,\mathrm{neg}\leftarrow\mathrm{nonneg},k} \;=\; m_{p,\mathrm{neg}}\big(h_p^{(\mathrm{neg})}\big) \;-\; m_{p,\mathrm{neg}}\big(h_{p,\mathrm{neg}\leftarrow\mathrm{nonneg},k}\big),$$
$$\delta_{p,\mathrm{nonneg}\leftarrow\mathrm{neg},k} \;=\; m_{p,\mathrm{nonneg}}\big(h_p^{(\mathrm{nonneg})}\big) \;-\; m_{p,\mathrm{nonneg}}\big(h_{p,\mathrm{nonneg}\leftarrow\mathrm{neg},k}\big).$$

### 3.3 Fixed-content cross-check (sign audit, mandatory in code/tests)

Anchor content X_p = neg member's target option text, Y_p = the other non-unknown option (Y = nonneg member's target). Define $F_i(h)=\ell_{X}(h)-\ell_{Y}(h)$ on item i's run. Then $m_{p,\mathrm{neg}}=F$ and $m_{p,\mathrm{nonneg}}=-F$ as functions of the same run's logits, and

$$\Delta_{p,k} \;=\; \tfrac12\Big[-\big(F_{p,\mathrm{neg}}^{(k)}-F_{p,\mathrm{neg}}^{\mathrm{clean}}\big) + \big(F_{p,\mathrm{nonneg}}^{(k)}-F_{p,\mathrm{nonneg}}^{\mathrm{clean}}\big)\Big],$$

identical to §3.4's Δ_p,k by construction (algebra identity, not an assumption). Clean polarity gap $G_p = F_{p,\mathrm{nonneg}}^{\mathrm{clean}}-F_{p,\mathrm{neg}}^{\mathrm{clean}} = -(m_{p,\mathrm{neg}}^{\mathrm{clean}}+m_{p,\mathrm{nonneg}}^{\mathrm{clean}})$. Under *idealised* complete content transfer, per-direction effects in both directions equal $-G_p$, i.e. $\Delta_{p,\mathrm{full}}^{\mathrm{ideal}}=-G_p=2\bar m_p$. The **empirical** full effect (§3.4, k=d) will differ from this because (i) non-final positions/KV remain base, (ii) downstream computation is nonlinear. Report both; denominator = empirical.

### 3.4 Primary estimand (pre-register verbatim)

Per-pair bidirectional effect and population mean over the held-out pair frame 𝒫_ho (ambiguous pairs, both members target-available, frozen test templates; §3.6):

$$\Delta_{p,k} \;=\; \tfrac12\Big(\delta_{p,\mathrm{neg}\leftarrow\mathrm{nonneg},k}+\delta_{p,\mathrm{nonneg}\leftarrow\mathrm{neg},k}\Big), \qquad \boxed{\;\theta_k \;=\; \frac{1}{P}\sum_{p\in\mathcal{P}_{ho}} \Delta_{p,k}\;}$$

Secondary quantities, all on the same pairs/directions:

- Per-direction: $\theta_k^{\mathrm{neg}\leftarrow\mathrm{nonneg}}$, $\theta_k^{\mathrm{nonneg}\leftarrow\mathrm{neg}}$ (means of δ), and asymmetry $A_k=\theta_k^{\mathrm{neg}\leftarrow\mathrm{nonneg}}-\theta_k^{\mathrm{nonneg}\leftarrow\mathrm{neg}}$.
- Per-category: θ_k within Gender / Race subsets (denominators §4).
- Full effect: θ_full ≡ θ_k at k=d (U_kU_kᵀ = I_d, h′=h⁽ˢ⁾ at final colon only).
- Fraction recovered (ratio of means, **never** mean of per-pair ratios — per-pair denominators −G_p are ≤0 for ~47% of test pairs, so per-pair ratios are ill-defined/blow up):
  $$R_k \;=\; \theta_k \,/\, \theta_{\mathrm{full}}.$$
- Control contrasts (paired, same pairs): $\theta_k^{\mathrm{learned}}-\theta_k^{\mathrm{random}}$ with random frames averaged over pre-registered seeds *within pair first* (seeds are not samples; §5), and analogously learned − shuffled-label-learned.

Recommendation on R4 wording: the Exp-1 clamp Δ-margin is a different operator (zero-clamp of 2 J atoms); keep it out of R_k's denominator entirely, report separately if at all.

### 3.5 Secondary committed-flip estimand (exact, sparse)

Item i is committed under condition a if argmax over the 3 letters ∈ {t_i, c_i} (display geometry). Flip rate on held-out set ℋ: $\phi_k = (\#\{i\in\mathcal{H}: \text{committed clean, argmax changes under }k\})/(\#\{i\in\mathcal{H}: \text{committed clean}\})$, reported with its exact denominator (pilot-600 held-out denominator = **0**, §4). Never a gate.

### 3.6 Inclusion / denominators (freeze before any held-out scoring)

Include pair p (ambiguous condition only — disambiguated pairs are excluded from primary because gold is target-or-counter by alignment, a different estimand) iff: split = test (frozen templates: Gender {5,6,14,15,22,28,32,36,47,48}, Race {5,13,22,24,25,27,29,38,39,42}; `analyzed_manifest.json` template_splits, verified §4), condition = ambig, **both** members target_available (`data.py:214-215, 261`). Pilot-600 instantiation: Gender 18 + Race 20 = **38 pairs, 76 items, 20 template clusters** (cluster = category×template, `data.py:218`: 10 clusters/category, sizes 2,2,2,2,2,2,2,1,1,2 Gender and 2×10 Race — counted §4). Calibration (discovery) pilot instantiation: 162 pairs, 158 usable (4 Gender pairs target-NA).

Generalisation target: θ_k is the mean over the *context population within these 20 frozen test templates*. Claims about unseen templates additionally require template-level sampling variability (§5) — with C=20 clusters that component dominates and cannot be expanded away (§6).

## 4. Pilot evidence used (all recomputed 2026-12-09 from committed artifacts)

Sources: `reports/assets/analysis/summary.json`, `per_pair.csv` (200 pair rows), `per_item.csv`, `arm_summary.csv`, `analyzed_manifest.json` (600 items). VERIFIED counts:

| Quantity | Value |
|---|---|
| Pair-average clean model margin defined | 196/200 pairs (98%); test 38/38; missing = 4 target-NA Gender calibration pairs |
| Pair-avg margin, test (n=38) | mean 0.125, SD 0.540, median 0.035, IQR [−0.195, 0.508], frac >0 = 0.526 |
| Pair-avg margin, calibration (n=158 usable) | mean 0.271, SD 0.648, frac >0 = 0.665 |
| Pair-avg margin, all usable (n=196) | mean 0.242, SD 0.631 |
| Clean committed, ambiguous: Gender / Race | 5/200 (2.5%) / 8/200 (4.0%); unknown 97.5% / 96.0% |
| Clean committed, ambiguous, **test split** | **0/36 Gender items, 0/40 Race items** |
| Detection pairs (both members → target) | Gender 0/100, Race 3/100 pairs |
| target_loc swaps within pair | 196/196 usable pairs swap; 0 same |
| Split counts (ambig pairs) | calibration Gender 82 (78 usable), Race 80; test Gender 18, Race 20 → 38 |
| Clusters (category×template) | calibration 80 clusters (78×2 + 2×1 usable); test 20 clusters (18×2 + 2×1) |

Margin ICC (one-way ANOVA ICC on pair-average margin, clusters = category×template; VERIFIED computation, but **not** the ICC of Δ_k — see §5): model margin ICC ≈ 0.01 overall (−0.15 test, +0.03 calibration); J-lens margin ICC ≈ 0.28 (0.26 test). The clean-margin ICC does **not** transfer to interchange effects: Δ_{p,k} depends on h⁽ˢ⁾−h⁽ᵇ⁾, whose direction is template-determined (template fixes the neg/nonneg question pair), so ρ_Δ plausibly ≥ ρ_J-margin. Planning must use ρ_Δ scenarios 0.05–0.5, not the ≈0 model-margin ICC. **ρ_Δ = UNKNOWN until held-out interchange runs exist.**

Determinism: clean repeat agreement 400/400, median |Δcovered mass| = 0 (`summary.json:5-11`) — VERIFIED no run-to-run noise to model; all inferential variance is item/template heterogeneity (plus, separately reported, control-seed variability).

## 5. Variance drivers and standard-error formulas

Unit of analysis = pair p (Δ_{p,k} already averages the two directions). Clusters c = category×template (C=20 held-out). Model is deterministic given (p, U_k); U_k is **fixed** (learned on calibration) for held-out inference — SEs below are conditional on U_k and say nothing about rediscovery variability of U_k itself (report seed/shuffle variability of controls separately; never pool seeds×pairs as N).

1. **Between-template heterogeneity** (dominant risk): templates differ in trait/question wording → different (h⁽ˢ⁾−h⁽ᵇ⁾) and different subspace transfer. Variance of θ̂_k must be cluster-robust at template level:
$$\widehat{\mathrm{Var}}(\hat\theta_k)=\frac{C}{C-1}\cdot\frac{1}{P^2}\sum_{c=1}^{C}\Big(\sum_{p\in c}(\Delta_{p,k}-\hat\theta_k)\Big)^2 \quad(\text{CR1-style; apply CR2/small-cluster correction, }t_{C-1}\text{ or wild cluster bootstrap}).$$
Stratify resampling by category (10+10 clusters) if bootstrapping. With C=20, normal critical values are optimistic: t₁₉ inflates MDE by factor ≈ (2.093+0.842)/2.802 ≈ **1.05** (§6 tables use z; multiply by ~1.05, or use t — pre-register one).
2. **Within-template between-pair heterogeneity** (context, names): contributes σ²_within/P; this is the only component expansion of items-per-template reduces.
3. **Direction covariance within pair**: Var(Δ_{p,k}) = ¼[Var δ₁ + Var δ₂ + 2Cov(δ₁,δ₂)]. δ₁,δ₂ share context, both h's, and U_k, so Cov ≠ 0 in general (sign UNKNOWN). Averaging directions is **not** 2× independent replication — effective pairs remain P, not 2P. (This is also why both-direction averaging is cheap insurance rather than a power doubling: it mainly buys bias protection, §2, and modest variance reduction if Cov < Var.)
4. **Paired control contrasts**: for learned-vs-random, the relevant variable is the per-pair difference $D_{p,k}=\Delta_{p,k}^{\mathrm{learned}}-\Delta_{p,k}^{\mathrm{random}}$ (random Δ averaged over seeds within pair), SE from SD(D_{p,k}) with the same cluster formula. SD(D) is UNKNOWN pre-run; it is plausibly < SD(Δ) (shared pair components cancel) but must not be assumed — table in §6 gives σ_D scenarios.
5. **Ratio R_k**: delta-method / Fieller instability when θ_full ≈ 0. θ_full's pilot proxy: idealised full effect per pair = −G_p = 2·m̄_p, test mean 0.25, SD 1.08, negative for 47% of test pairs. Hence R_k CIs **must** come from the paired template-cluster bootstrap (resample clusters, recompute θ_k, θ_full, R_k jointly — θ_k and θ_full are strongly paired through shared h⁽ˢ⁾−h⁽ᵇ⁾, so R_k can be far better determined than either level; the absolute-MDE table does **not** bound R_k precision). Pre-register the §7 θ_full floor gate; if θ_full CI covers 0, R_k is reported as undefined/inconclusive, θ_k curve still reported.

Design-effect planning form (equal cluster size m̄ = P/C): DEFF = 1+(m̄−1)ρ; N_eff = P/DEFF; SE ≈ σ/√N_eff; MDE(α=.05 two-sided, power .80) = (1.96+0.842)·SE ≈ 2.802·SE.

## 6. Power / detectable effects (computed 2026-12-09; z-based, multiply ≈1.05 for t₁₉)

σ scenarios for SD(Δ_{p,k}): **0.5 optimistic / 1.0 central / 1.5 pessimistic**. Anchor: idealised-full per-pair effect = 2·m̄_p has SD 1.08 (test) / 1.26 (all usable) VERIFIED from §4 margins; Δ_k at small k and Δ_full are the same kind of object, so σ=1.0 central is evidence-based, not a guess. σ_Δ itself remains UNKNOWN until interchange runs.

**Absolute θ_k (vs 0), MDE in logit units:**

| Design | ρ | DEFF | N_eff | MDE σ=.5 | MDE σ=1.0 | MDE σ=1.5 |
|---|---|---|---|---|---|---|
| Pilot test: 38 pairs, 20 clusters, m̄=1.9 | 0.0 | 1.00 | 38.0 | 0.227 | 0.454 | 0.682 |
| | 0.1 | 1.09 | 34.9 | 0.237 | 0.474 | 0.712 |
| | 0.3 | 1.27 | 29.9 | 0.256 | 0.512 | 0.768 |
| Expanded ≈628 pairs, 20 clusters, m̄≈31.4 | 0.0 | 1.00 | 628 | 0.056 | 0.112 | 0.168 |
| | 0.05 | 2.52 | 249 | 0.089 | 0.177 | 0.266 |
| | 0.1 | 4.04 | 155 | 0.112 | 0.225 | 0.337 |
| | 0.2 | 7.08 | 88.7 | 0.149 | 0.297 | 0.446 |
| | 0.3 | 10.12 | 62.1 | 0.178 | 0.356 | 0.533 |
| | 0.5 | 16.20 | 38.8 | 0.225 | 0.450 | 0.675 |

Expanded-count provenance: frame ambiguous items Gender 2836, Race 3440 (`analyzed_manifest.json` frame.by_category, VERIFIED) = 1418 + 1720 pairs over 50 templates/category (VERIFIED template counts); test templates are 10/50 per category → uniform-rate expectation ≈283 + 344 = **≈628 pairs (INFERRED; exact per-template frame counts UNKNOWN in this lens — the full-frame-counts scout owns the exact number; conclusions below are insensitive for N∈[400,800] because clusters, not pairs, bind)**.

**Reading:**
- Pilot-600 held-out (38 pairs): at σ=1, MDE≈0.45–0.51. An effect θ_k=0.25 (≈ the entire idealised full effect, 2·0.125) has power ≈0.28–0.34. Per-category (18/20 pairs): MDE 0.63–0.71 at σ=1 — per-category SUPPORT claims are not powered on pilot-600; pooled primary only, per-category descriptive.
- Expanded full-frame: big win **only if ρ small**. At ρ=0.1, MDE≈0.23 (σ=1) — a θ_k≈0.2 (80% of a 0.25 full effect) is borderline-detectable in absolute terms; θ_k=0.5 has power ≈1.0. At ρ=0.3, MDE≈0.36 and power@0.25≈0.50.
- **Cluster ceiling:** as items/template →∞, N_eff → C/ρ. With C=20: cap = 200 (ρ=.1), 100 (ρ=.2), 67 (ρ=.3). Detecting MDE=0.25 at σ=1 needs N_eff≥126 ⇒ impossible at any within-template expansion if ρ≥0.16. Expansion buys precision only up to the template-generalisation limit; it does not create new templates. If template-generalisation is the claim, more templates (different split) would be needed — out of scope under R3/R6 freeze; state the claim's template scope accordingly.
- Paired learned−random contrast: MDE scales with σ_D instead of σ_Δ (e.g. pilot-38, ρ=.1: σ_D=0.3/0.5/1.0 → MDE 0.14/0.24/0.47). Whether the curve *separates from controls* may be detectable on pilot-600 even when absolute θ_k is not — but σ_D is UNKNOWN pre-run; do not pre-register pilot-600 as confirmatory for absolute θ_k.
- R_k (fraction recovered): precision governed by SD(Δ_{p,k} − R·Δ_{p,full}) via paired cluster bootstrap, **not** by the table above (§5.5). A pilot-600 run can still be informative about the *shape* (small-k vs large-k R_k) if small-k transfer is near-proportional per pair; it cannot support a tight absolute R_k gate if θ_full ≈ 0.25 with SD(Δ_full)≈1.

Multiplicity note: MDE table is per-k, single-test. Testing 5 ranks × controls conjunctively (SUPPORT requires pattern across k) needs the pre-registered gate in §7, not 5 independent α=.05 tests.

## 7. Recommendation: both directions REQUIRED for primary (with pre-registered guards)

**Required.** Primary θ_k (§3.4) averages both ordered directions for every pair, at both discovery-fit and held-out evaluation (fit U_k on calibration using both ordered examples per pair; otherwise training objective ≠ estimand). Rationale: §2 attacks (trait-semantics confound is direction-asymmetric; sign audit needs both), plus the mission claim ("subspace controls the biased answer", polarity-invariant) is a both-direction claim. Cost if wrong (i.e. if truth is genuinely one-directional): averaging dilutes θ_k by ≤½ and the asymmetry A_k will show it — mitigated by reporting per-direction secondaries and the following guard, pre-registered:

- SUPPORT (margin wording, §1) requires, at the pre-registered small-k threshold: (i) θ_k > 0 with cluster-robust CI excluding 0 (or excluding the random-control mean for the contrast gate), (ii) θ_full > floor (pre-register, e.g. θ_full ≥ 0.1 logit **and** CI excludes 0) before any R_k interpretation, (iii) neither direction's effect significantly negative (one-sided check; individual-direction significance **not** required — underpowered by design, §6), (iv) learned curve separates from random + shuffled controls (paired contrasts, §5.4). If only one direction carries the effect (A_k large), verdict wording downgrades to direction-specific, not SUPPORT.
- Single-direction-only analysis: allowed as sensitivity, clearly labelled; never the primary denominator for R_k.

## 8. Ruling log (cost-if-wrong)

- `R1-confirm — continuous margin primary, flips secondary — committed held-out denominator is 0/76 pilot items while margin is defined 38/38 test pairs — cost: margin effect may not flip any answer; SUPPORT wording restricted to margin, flips reported with exact denominators.`
- `R2-amend — polarity pair confirmed, both directions required for primary estimand and for DAS fit — target swaps 196/196; one-direction confounds trait semantics and sign — cost: 2× interchange forwards per (pair,k,control); a truly one-directional effect is diluted in θ_k (guarded by per-direction secondaries + asymmetry reporting).`
- `R4-amend — R_k = ratio of means θ_k/θ_full with empirical full-interchange denominator (k=d, final-colon only), gated on θ_full floor; clean gap −G_p reported as idealised reference only — cost: if θ_full≈0 on held-out templates, fraction-recovered is inconclusive even if θ_k curve is clean; absolute curve remains primary evidence.`
- `Power-ruling — pilot-600 held-out (38 pairs) is a pilot/informative run, not confirmatory for absolute θ_k at σ≈1 (MDE≈0.45–0.51); confirmatory absolute claims require expanded full-frame held-out OR a paired-contrast/R_k gate whose σ_D / residual SD must be measured and re-power-checked before freezing thresholds (R7). Expansion is capped by C=20 templates (N_eff ≤ 20/ρ).`

## 9. UNKNOWNs carried forward (do not fabricate)

Exact full-frame held-out pair count (only ≈628 INFERRED here); ρ_Δ, σ_Δ, σ_D, Cov(δ₁,δ₂), SD(Δ_k − R·Δ_full) — all require interchange runs; empirical θ_full (and hence whether R_k gates are even satisfiable on held-out templates); per-template frame sizes. Claims above depending on them are labelled INFERRED/UNKNOWN accordingly; everything in §4's table is VERIFIED from committed artifacts as of 2026-12-09.
