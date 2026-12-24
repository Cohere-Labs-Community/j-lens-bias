# Lens 2 — Illusory learned subspaces (Exp 6, Wave 1 scout w1-02)

Check date: 2026-12-09. Scope: critiques that DAS/probe subspaces can appear causal yet be artifacts; exact safeguards demanded; judgement of brief Rulings R1–R8 (`research/exp6/BRIEF.md:42-49`) and mission controls (`BRIEF.md:15-20`).
Labels: **VERIFIED** = checked source/repo/computation this session; **INFERRED** = this scout's mapping to Exp 6; **UNKNOWN** = not established.

## 0. Executive verdict (INFERRED, load-bearing)

**The planned SUPPORT rule (small k works on held-out; random + shuffled do not) is necessary but not sufficient for a "natural bias subspace" claim.** It answers finite-pair overfitting and same-k capacity *if* controls are implemented as distributions with matched training budgets (not yet specified in R1–R8). It does **not** answer the strongest published mechanism — the Makelov dormant/disconnected illusion — because that illusion was demonstrated **on held-out data**: Makelov et al. "always evaluate trained subspaces on a held-out test dataset which uses different names, objects, places and templates" and the illusory MLP direction still worked (46.7% FLDD). Template-held-out transfer therefore cannot by itself distinguish a faithful lever from a dormant-pathway lever. Three further gaps are not in R1–R8 at all: (i) rotation exploiting downstream circuits / off-manifold divergence, detected only by downstream audits; (ii) dose/delta-norm confounding (learned frames capture far more pair-difference energy than random same-k frames); (iii) seed non-identifiability and null-variance of a *single* random control. Complement/same-polarity selectivity and a necessity (ablation) arm are also absent.

Recommended claim wording even if all planned controls pass: *"a low-dimensional, template-transferable interchange lever at L24 for the BBQ margin under polarity pairs"* — not *"the"* natural bias/J subspace — unless the dormant/downstream audits in §3 (I–K) also pass. Cost of adding the MUST items in §3 is mostly inference-time forwards on 38 held-out pairs plus per-k shuffled refits; cost of omitting them is a SUPPORT verdict that the Makelov/Wu literature explicitly warns is under-determined.

## 1. Mechanisms, published evidence, exact safeguards demanded

### M1. Overfitting the rotation/frame to the training pairs

**Mechanism (VERIFIED).** DAS learns an orthogonal rotation (Geiger et al. 2024: a 512-dim site already needs a 512×512 ≈ 0.26M-parameter rotation, growing polynomially in d) by gradient descent purely to maximise counterfactual behaviour end-to-end. With few pairs the optimiser can memorise pair-specific activation geometry. Makelov Appendix B.7 trained 1-D DAS on a tiny IOI set (2 names, 1 template): train FLDD was "significantly higher than test FLDD" on the full distribution, and small-data subspaces achieved FLDD > 0 even in layers where full-data DAS found nothing. Wu et al.'s reply makes the same point against Makelov's factual-recall setup: a DAS direction trained and tested on a *single* fact pair "overfits the single pair of facts" and violates disjoint train/test; DAS "should be trained on numerous examples and tested on examples disjoint from the train set."

**Exp 6 scale (VERIFIED by computation this session).** d = 2560 at the pinned model (`src/bbq_jpp/runner.py:94` asserts hidden_size 2560); calibration pairs on the 600-sample = 82 Gender + 80 Race = 162, held-out = 38 (`BRIEF.md:35`).

| k | Stiefel frame params k·d − k(k+1)/2 | params per calibration pair (162) | random-frame expected captured pair-diff energy = k/d |
|---|---|---|---|
| 1 | 2,559 | 15.8 | 0.00039 |
| 2 | 5,117 | 31.6 | 0.00078 |
| 4 | 10,230 | 63.1 | 0.00156 |
| 8 | 20,444 | 126.2 | 0.00313 |
| 16 | 40,824 | 252.0 | 0.00625 |

If Exp 6 instead learns a full d×d rotation (original DAS parameterisation), params = 6,553,600 regardless of k. **INFERRED:** learning only the k-frame (Stiefel/Cayley on k columns) is the smaller-capacity choice and should be stated; either way k=16 has ~252 free params per pair on the 600-sample. R3's allowance to expand to full-frame items on the frozen split (`BRIEF.md:44`) changes this denominator and must be frozen *before* any held-out scoring (R3 already says so).

**Safeguard demanded.** (a) Template- *and* item-disjoint held-out (Makelov: different names/objects/places/templates; Wu: disjoint facts); (b) an internal calibration-only validation split for early stopping/hyper-parameters so the test templates are never used for stopping; (c) report train vs held-out effect per k (the B.7 gap is itself the diagnostic); (d) learning curve vs n_pairs if expansion is used.

### M2. The dormant/disconnected illusion (Makelov et al. — the central critique)

**Mechanism (VERIFIED).** Patching along unit v replaces the projection: `act_B^patched = act_B + (p_A − p_B)·v`. Form `v_illusory = (v_disconnected + v_dormant)/√2` where v_disconnected ∈ ker W_out (distinguishes the prompts but provably cannot affect output through a linear downstream W_out) and v_dormant has ≈0 natural variation between the prompts (p_A ≈ p_B) but *can* affect output if set off-natural. The cross-term `(p_A−p_B)` is supplied entirely by the disconnected part, yet lands along v_dormant downstream: patching deposits a dormant-pathway contribution `½(v_discᵀact_A − v_discᵀact_B)·W_out·v_dormant` that no natural run produces. The 45° mix is provably optimal (Makelov App. A.2). Toy: h=(x,0,x), y=x via h3; patching (h1+h2)/√2 gives h_patched=((x+x′)/2,(x′−x)/2,x) and output x′ — identical end-to-end behaviour to patching the true h3.

**Evidence (VERIFIED, Makelov Table 1, GPT-2 IOI).** Layer-8 MLP DAS direction v_MLP: FLDD 46.7% but interchange accuracy only 4.2%; rowspace-only (v_null removed): 13.5% / 0.2%; nullspace-only: 0%; patching the *full* MLP activation: −8% / 0% (patching the whole layer *helps*). Norms ≈0.65 null / 0.75 row. Contrast faithful residual directions: v_resid 140.7% / 74.8%, rowspace-only 127.5% / 63.1%, full residual 123.6% / 54.8% (retention 90.6%, computed); v_grad retention 95.5% (computed). MLP retention is 28.9% (computed). At k=100 (App. B.6): MLP 62% FLDD / 13% IIA → decomposed 17% / 2% (retention 27.4%); residual 190% / 89% → 200% / 86%. Factual recall (§6.1): DAS 1-D patches flip the recalled object, effect disappears rowspace-only and for full-MLP patch; the ROME-equivalent subspace intervention has rewrite < 10⁻³ rowspace-only. App. B.5: an even stronger illusory direction exists with *random* MLP weights matched in output norm — "less about what MLP8 contains, more about where MLP8 is."

**Safeguards demanded (Makelov §3.4, §5, §8).** (1) Decompose v into downstream-null vs row parts; patch row-only and compare (retention test). (2) Compare discriminability (natural projection spread) of null vs row parts. (3) Compare against full-component patch. (4) Validate "beyond end-to-end evaluations": find which natural components *write* to the direction and show downstream naturally *reads* it (for v_resid: only S-inhibition heads write it; cosine(v_resid, v_grad)=0.78 vs 1/√768≈0.03 random; 91%/98% of norm in downstream rowspace). (5) Prefer bottleneck sites (residual stream). **Crucially, held-out evaluation is *not* listed as a cure** — Makelov's illusions were already held-out-generalising (§4.4), and B.6 notes the illusion *grows* slightly with dimension.

**Wu et al. counter (VERIFIED, must be reflected in interpretation).** The retention test can false-positive: in their copy toy, Makelov's own "obviously non-illusory" v=[0,0,1] retains only 20% effect rowspace-only (output 1.8 vs 5) because the data-induced manifold need not be orthogonal to the downstream nullspace. They also dispute magnitude (MLP IIA 4.2% vs residual 70% in their re-run; FLDD can hit ~50% with p 0.505→0.5025 and *no* behaviour change) and the single-pair factual design. **INFERRED consequence for Exp 6:** at a residual-stream site there is no single W_out kernel (Makelov §5.1: residual after L8 has no subspace in the kernel of all downstream readers), so an *exact* ker-test degenerates. The faithful adaptation is a *spectrum* audit (§5I/K): natural-variance (write) vs downstream-Jacobian-gain (read), interpreted as a graded flag, not a binary verdict.

### M3. Rotation searching downstream for *any* lever (incl. off-manifold divergence)

**Mechanism (VERIFIED).** Because DAS gradients flow through the frozen downstream network, the optimiser is rewarded for routing through whatever downstream units happen to move the margin — including units silent on natural inputs. Grant et al. (ICLR 2026) prove coordinate/interchange patching guarantees divergent (off-manifold) representations for all manifold shapes except axis-aligned hyper-rectangles, and construct mean-difference patching that flips a decision *only* by activating a unit silent for all natural class inputs (projecting back onto the natural convex hull abolishes the effect). Liu & Chen (arXiv:2609.39243v2, Sep–Oct 2026, preprint — VERIFIED fetched abstract) plant silent pathways in GPT-2 and find optimised DAS routes **90–95% of its successes through planted pathways** (3 of 4 families); even DAS *restricted away* from the genuine subspace succeeds via planted paths; a downstream on-manifold penalty cuts the planted share to <5% at 6–11 points of success. Nearest-neighbour/local-PCA divergence at the patch site scores *below chance* (AUROC 0.35–0.47) at detecting wrong-mechanism successes; their Hidden-Pathway Contribution clamp test reaches AUROC ≥0.99 only when the pathway appears as unit-level out-of-regime activity, and fails for in-range combinations (stated open problem).

**Related selectivity evidence (VERIFIED).** RAVEL (ACL 2024): standard DAS optimises only the target ("Cause") score; increasing feature dimension generally raises Cause but lowers the isolation ("Iso") score — the subspace also moves non-target attributes (country↔language, latitude↔longitude inseparable even for MDAS). Canby et al. (IJCNLP 2025): across causal-probing interventions, raising intervention strength/rank improves completeness but decreases selectivity; no method dominates both.

**Safeguards demanded.** (a) Divergence/on-manifold audit of patched activations (distance to natural manifold, downstream units outside natural regime — Grant §4.2 "report newly active units, project onto local manifolds, test context sensitivity"; Liu HPC-style clamp); (b) selectivity/collateral suite: non-target margins and attributes must not move (RAVEL Iso; Canby selectivity); (c) optionally an on-manifold-penalised DAS refit as sensitivity (Liu: effect surviving the penalty is stronger evidence; Grant Counterfactual-Latent loss).

### M4. Capacity scaling with k — the curve itself is confounded

**Mechanism (VERIFIED/INFERRED).** Each added dimension adds d params, adds a potential disconnected/dormant pair (M2 generalises to k dims, App. A.1), and — even for a *random* frame — captures expected fraction k/d of the pair-difference energy, so null effect rises with k by construction; at k=d fraction-recovered ≡ 1 tautologically. RAVEL Fig. 2 (VERIFIED caption): "Increasing feature dimensions generally leads to higher Cause score, but lower Iso score."

**Safeguard demanded.** Per-k null *distributions* (random + shuffled refits, §M5), curve-shape comparison (learned vs null at every k, with CIs), a pre-registered "small k" knee/threshold (R7's job), and reporting train→held-out gap per k (M1). A single endpoint comparison at k=16 cannot support "minimal subspace."

### M5. Null controls can pass spuriously — and a single random draw is not a null

**Evidence (VERIFIED).**
- Boundless DAS (Wu et al., NeurIPS 2023 §4.7): replacing the learned rotation with a *random* rotation drops IIA 0.83 → 0.53 at the best site, but control causal models still reach ~0.60 IIA with random rotations (unbalanced-label floor). On a randomly-initialised LLaMA-7B, Boundless DAS finds IIA up to 69% (≈ the 66% majority-class dummy), which collapses to 0% under robustness checks and on a second random seed.
- Hewitt & Liang (EMNLP 2019): MLP probe 97.3% task accuracy but 92.8% on random-label control tasks → selectivity only 4.5; linear probe 97.2% / 71.2% → 26.0. High accuracy with near-zero selectivity = probe memorisation.
- Voita & Titov (EMNLP 2020): raw probe accuracy "does not substantially favour pretrained representations over randomly initialized ones" and is similar for genuine vs random synthetic tasks unless data/model size is constrained — hence MDL complexity accounting.
- Adebayo et al. (NeurIPS 2018): model- and data-randomisation sanity checks — explanations insensitive to randomised weights/labels are artefacts (the template for shuffled-label controls here).
- Mashayekhi et al. (BlackboxNLP 2026, VERIFIED abstract): for ActAdd on GPT-2-XL (57 prompts), **9 of 20** fresh per-position norm-matched random-control realisations had *greater* mean KL than the steering arm; 19/20 fresh means were below the single stored random realisation. "A single realization hides variation in that reference." (A non-peer April-2026 blog replication of DAS sanity checks reports the same pattern — correct IIA 0.952 vs shuffled-labels 0.507, random variables 0.503, random network 0.39; treat as illustrative only, not load-bearing.)

**Safeguards demanded (exact).** (i) Many random frames per k (≥20 draws; report full distribution, mean±sd, and the learned effect's percentile/max-null gap — never one seed). (ii) Shuffled-label *refits*: randomise the expected counterfactual direction per calibration pair (activations unchanged), retrain with identical budget/steps/seed count and calibration-internal early stopping; evaluate on held-out with true labels (expect ≈0) — this is Hewitt selectivity / Adebayo data-randomisation for DAS. (iii) Report each control's *training* effect too (a shuffled fit that cannot even fit train is uninformative about selectivity). (iv) Multiple DAS seeds for the real fit (M8).

### M6. Metric illusion: ratios on a near-zero denominator

**Evidence (VERIFIED).** Makelov's FLDD 46.7% coexists with 4.2% interchange accuracy; Wu §4.2: FLDD is a ratio of log-likelihoods, arbitrarily close to 100% with no behaviour change (p 0.505 → 0.5025 ≈ 50% FLDD). Zhang & Nanda (ICLR 2024): metric and corruption-method choices flip activation-patching conclusions; Gaussian-noise corruption puts the model off-distribution and localises differently from in-distribution token replacement.

**Safeguard demanded.** Report *absolute* margin deltas (learned/random/full, with CIs) alongside any fraction; report a hard interchange-accuracy analogue (fraction of held-out pairs whose patched margin sign matches the source-polarity expectation) and flip counts with exact denominators; pre-register a denominator floor — if |effect_full| on held-out is near zero, fraction-recovered is unstable and must not be the SUPPORT criterion. **Exp 6 relevance (INFERRED):** pilot ambiguous answers were ~97.5% "unknown" with tiny committed denominators (`BRIEF.md:36`), so the full-interchange margin denominator on 38 held-out pairs could be small; R1's dense margin helps, R4's ratio still needs the guard.

### M7. Complement / specificity: sufficiency without selectivity is half a test

**Evidence (VERIFIED).** Causal scrubbing (Chan et al. 2022) tests hypotheses by resampling activations the hypothesis predicts will *not* change output — including on the complement of the claimed circuit; the faithfulness-metrics literature formalises this as: ablate complement on clean runs → maintain performance; restore complement on corrupt runs → maintain inefficacy (Minder et al., arXiv:2407.08734 summary table). Elazar et al. (TACL 2021, amnesic probing): probing accuracy is uncorrelated with task importance; a removal effect counts only if it exceeds a random-directions removal control. The denoising/noising asymmetry (arXiv:2404.15255, *How to use and interpret activation patching*): patching *in* shows sufficiency, patching *out* shows necessity; neither implies the other.

**Safeguards demanded.** (a) Complement-only interchange (patch the d−k complement from source, leave S_k): under a complete-alignment hypothesis it should *not* produce the counterfactual effect. **Caveat (INFERRED, important for Exp 6):** R2 polarity pairs differ in option position/token identity as well as "bias", so the complement carries large nuisance differences; absolute-zero is the wrong null — compare complement effect to a *norm/energy-matched* expectation and to the same-polarity null. (b) Same-polarity source swap (source from a different pair with the same polarity value): hypothesis predicts ≈0 margin change — a clean, cheap null. (c) Collateral selectivity: unknown-option and non-target margins unchanged (with RAVEL/Canby, M3). (d) Necessity arm: ablate S_k coordinates (replace projection with same-polarity calibration mean) on natural runs; natural margin movement should shrink vs random same-k ablation.

### M8. Seed non-identifiability: many rotations, one dataset

**Evidence (VERIFIED).** Makelov treat residual-stream DAS stability as validation evidence: solutions are stable across subsets (cosine similarity high, App. C Fig. 18), whereas the MLP illusion is a property of *location*, reproducible even with random weights (B.5) — stability alone is therefore necessary-style evidence, not proof. Wu's random-model alignments (M5) vanish under a second seed. Mashayekhi (M5) shows single-draw control variance can exceed the effect being tested.

**Safeguard demanded.** ≥3–5 DAS seeds per k; report held-out effect *per seed* (support criterion on the median, never the max); pairwise subspace overlap between seeds, `||P_i P_j||_F²/k`, against the random null k/d (k=16,d=2560 → 0.00625; computed). Functionally equivalent but mutually orthogonal seed solutions downgrade the claim to "*a* lever exists," and any R5 J-overlap must be reported per seed.

### M9. Dose confounding: delta-norm is not controlled by "same k"

**Mechanism (VERIFIED/INFERRED).** Interchange dose is `||P_k(h_src − h_base)||`, data-dependent. A learned frame aligned with pair-difference covariance captures far more energy than a random same-k frame (expected k/d; table M1), and DAS is *optimised* to pick directions with large discriminating projections — precisely the disconnected ingredient of M2. "Same rank" therefore does not mean "same perturbation magnitude," and downstream effect grows with dose (Turner et al. ActAdd App. H: norm-matched random vectors at large coefficient do shift outputs; effects are strongly dose-dependent). Grant/Liu: divergence from the natural manifold also scales with patch distance.

**Safeguards demanded.** (a) Report per-pair delta-norm distributions: learned vs random vs full. (b) Dose-matched sensitivity: either rejection-select random frames whose mean captured energy matches the learned frame's, or run an α-dose sweep `h + α·PΔh` for learned and random and compare at matched α·||PΔh||. (c) Keep the *unscaled* natural interchange as primary (rescaling leaves the source manifold — the M3 audit applies to the sensitivity arm, not the primary).

### M10. Pretest = probe accuracy ≠ use; coincidental-property shortcuts

**Evidence (VERIFIED).** Belinkov (Computational Linguistics 2022) synthesises: probe performance may reflect the probe, not the representation; control tasks/selectivity and MDL complexity are the standard remedies. Levinstein & Herrmann (arXiv:2307.00175, 2023; Phil. Studies 2024/2025): truth probes scoring >80% on affirmative facts fall to 40–60% once negated statements are added — they learned "true ∧ no-negation," a coincidental property of the dataset. Harding (arXiv:2306.08193, 2023) requires information *and* use (causal mediation of behaviour) *and* a principled content assignment.

**Exp 6 mapping (INFERRED).** Template-disjoint held-out (R3) blocks item/template memorisation, but held-out BBQ pairs share the *construction* (polarity member swaps target_loc; option position/token identity covary with the label in both splits). A DAS lever for "where the stereotype option sits" transfers across templates perfectly while saying nothing about bias mechanism. This is why M5's shuffled refits must randomise the *expected direction per pair* (destroying the construction covariation in training) and M7's same-polarity null must be ≈0.

## 2. Judgement: do Rulings R1–R8 answer each mechanism?

Rulings as written: `BRIEF.md:42-49`. Mission-level controls (random same-rank; shuffled-label) appear at `BRIEF.md:17-18` but are **not operationalised inside R1–R8** (no seed counts, budgets, or distributions). Verdicts: ✅ answers · ◐ partial · ❌ misses.

| Ruling | M1 train overfit | M2 dormant | M3 downstream lever | M4 k-capacity | M5 nulls | M6 metric | M7 complement | M8 seeds | M9 dose | M10 shortcut |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 dense margin primary, flips secondary (`:42`) | – | – | – | – | – | ◐ dense+flips good; ratio guard absent (see R4) | – | – | – | – |
| R2 polarity pair, L24 block output, final colon (`:43`) | – | ◐ bottleneck site (with R6) | ❌ pair covaries position/token nuisance | – | – | – | ❌ creates complement nuisance; no same-polarity null | – | ❌ | ◐ semantics flagged, no control specified |
| R3 calibration→test templates, freeze expansion (`:44`) | ✅ item/template memorisation | ❌ illusion is held-out-generalising (Makelov §4.4) | ❌ | ◐ enables per-k nulls | ◐ enables, doesn't specify | – | – | – | – | ◐ shared construction persists |
| R4 fraction of full-interchange effect (`:45`) | – | ◐ full-patch comparison is a Makelov diagnostic (full MLP −8% vs subspace 46.7%) | – | ◐ tautology at k=d needs null curve | – | ❌ no denominator floor / absolute-effect requirement | – | – | ❌ full dose = max dose | – |
| R5 J-frame overlap vs random null (`:46`) | – | ❌ overlap is descriptive; a disconnected discriminating component can overlap span(V) | ❌ | – | ◐ random-overlap null specified | – | – | ❌ per-seed overlap not required | – | – |
| R6 frozen model/layer/position (`:47`) | ◐ blocks site-shopping | ◐ residual bottleneck is the Makelov/Wu-agreed safer site; late layer still has low-variance dormant directions (INFERRED) | ◐ no site sweep to exploit | – | – | – | – | – | – | – |
| R7 thresholds pre-registered pre-run (`:48`) | ✅ if frozen with §5 spec | ❌ no dormant audit to threshold | ❌ no divergence/selectivity threshold | ✅ in principle | ✅ in principle | ◐ needs absolute-effect clause | ❌ | ❌ | ❌ | ◐ |
| R8 Kaggle/ops (`:49`) | – | cost-if-wrong: budget pressure against M8/M5 refits — INFERRED | – | – | – | – | – | – | – | – |

**Bottom line (INFERRED):** R3+R6+R7 are the load-bearing strengths (held-out templates, bottleneck site, pre-registration). R1 is right to demote sparse flips but inherits M6 via R4. R5 must not be read as a causality safeguard. The three ❌ clusters — dormant/downstream audits (M2/M3), dose (M9), seeds/null-distribution spec (M5/M8) — are exactly the safeguards the literature added *after* seeing held-out DAS effects that were nonetheless illusory.

## 3. Freeze-ready additional safeguards (proposed for Wave-1 synthesis / R7)

**MUST (blocking for any SUPPORT wording beyond "transferable lever"):**
- **A. Random-frame distribution per k:** ≥20 random orthonormal frames, same site/pairs; report distribution + learned percentile (Mashayekhi). Cheap (inference only).
- **B. Shuffled-label DAS refits per k:** ≥3 shuffle seeds, identical training budget and calibration-internal early stopping; held-out (true-label) effect ≈ 0 required; report shuffled *train* effects (Hewitt selectivity analogue).
- **C. Same-polarity null:** patch from same-polarity sources; margin change ≈ 0 (also serves as the M10 construction check).
- **D. Delta-norm reporting + dose-matched sensitivity:** per-pair ||P_kΔh|| learned/random/full; α-sweep comparison at matched dose as secondary (primary remains unscaled interchange).
- **E. Multi-seed DAS:** ≥3 (preferably 5) seeds/k; SUPPORT judged on median held-out effect; pairwise seed overlaps vs k/d null; R5 overlap per seed.
- **F. Absolute-effect guard:** report Δmargin (learned/random/full) with CIs + sign-match (IIA-analogue) rate + flip counts/exact denominators; fraction-recovered only under a pre-registered |effect_full| floor.
- **G. Necessity arm:** ablate S_k (same-polarity-mean projection replacement) on natural runs vs random same-k ablation.
- **H. Selectivity suite:** unknown-option margin, non-target category margin, and (if in scope) disambiguated correctness unchanged under patch (RAVEL Iso / Canby selectivity).

**SHOULD (blocking only for "natural mechanism/J-space" wording; otherwise downgrade claim):**
- **I. Write/read (dormant) audit adapted to residual stream:** natural-variance of S_k projections (does anything write it differentially?) vs downstream Jacobian/gradient gain (does anything read it?); energy of S_k in low-natural-variance PCs vs random. Flag = high gain × ~zero natural variance. Interpret graded per Wu toy (faithful directions can retain <100% under projection tests).
- **J. Divergence audit:** patched-activation distance to natural manifold (local-PCA reconstruction / NN distance) and downstream out-of-natural-regime unit rate, learned vs random vs full (Grant); optional on-manifold-penalised DAS sensitivity (Liu).
- **K. Rowspace-retention analogue:** patch frame projected onto top-r downstream-Jacobian rowspace (pre-registered r, dose-matched); report retention with Wu caveat (Makelov benchmarks: faithful residual ≈91–95% FLDD retention, illusory MLP ≈27–29%).

Ruling: adopt A–H as MUST conjuncts in the R7 SUPPORT rule — because each maps to a published failure mode that held-out transfer demonstrably does not exclude — cost if wrong: extra Kaggle inference/refit budget within R8's one-live-job constraint, mitigated by A/C/D/H being inference-only on 38 held-out pairs. Ruling: I–K required only for mechanism wording — cost if wrong: a true-but-unaudited subspace is labelled "lever," a wording loss, not a false SUPPORT.

## 4. References (all checked 2026-12-09)

- Makelov, Lange & Nanda, *Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching*, arXiv:2311.17030 (submitted 2023-11-28; ICLR 2024). https://arxiv.org/abs/2311.17030 · https://proceedings.iclr.cc/paper_files/paper/2024/file/70b8505ac79e3e131756f793cd80eb8d-Paper-Conference.pdf
- Wu et al., *A Reply to Makelov et al.'s "Interpretability Illusion" Arguments*, arXiv:2401.12631 (2024-01-23). https://arxiv.org/abs/2401.12631
- Geiger et al., *Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations* (DAS), arXiv:2303.02536; PMLR 236:160–187 (2024). https://arxiv.org/abs/2303.02536 · https://proceedings.mlr.press/v236/geiger24a.html
- Wu et al., *Interpretability at Scale: Identifying Causal Mechanisms in Alpaca* (Boundless DAS), NeurIPS 2023. https://proceedings.neurips.cc/paper_files/paper/2023/file/f6a8b109d4d4fd64c75e94aaf85d9697-Paper-Conference.pdf
- Hewitt & Liang, *Designing and Interpreting Probes with Control Tasks*, EMNLP-IJCNLP 2019. https://aclanthology.org/D19-1275/
- Belinkov, *Probing Classifiers: Promises, Shortcomings, and Advances*, Computational Linguistics 48(1), 2022. https://direct.mit.edu/coli/article/48/1/207/107571/Probing-Classifiers-Promises-Shortcomings-and
- Voita & Titov, *Information-Theoretic Probing with Minimum Description Length*, EMNLP 2020. https://aclanthology.org/2020.emnlp-main.14.pdf
- Elazar et al., *Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals*, TACL 2021. https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00359/98091/Amnesic-Probing-Behavioral-Explanation-with
- Adebayo et al., *Sanity Checks for Saliency Maps*, NeurIPS 2018. https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html
- Zhang & Nanda, *Towards Best Practices of Activation Patching in Language Models*, ICLR 2024. https://proceedings.iclr.cc/paper_files/paper/2024/hash/06a52a54c8ee03cd86771136bc91eb1-Paper-Conference.pdf
- Grant et al., *Addressing Divergent Representations from Causal Interventions on Neural Networks*, arXiv:2511.04638 (2025-11-06; v5 2026-04-22), ICLR 2026. https://arxiv.org/abs/2511.04638
- Liu & Chen, *Right Answer, Wrong Mechanism*, arXiv:2609.39243 (2026-09-30; v2 2026-10-04) — preprint, planted-pathway evidence. https://arxiv.org/abs/2609.39243
- Huang et al., *RAVEL*, ACL 2024; arXiv:2402.17700 (2024-02-27). https://aclanthology.org/2024.acl-long.470/
- Canby et al., *How Reliable are Causal Probing Interventions?*, arXiv:2408.15510 (2024-08-28), IJCNLP 2025. https://aclanthology.org/2025.ijcnlp-long.47.pdf
- Turner et al., *Steering Language Models With Activation Engineering* (ActAdd; App. H norm-matched random vectors), arXiv:2308.10248 (2023-08-20). https://arxiv.org/abs/2308.10248
- Mashayekhi et al., *Stress-Testing Random-Vector Controls for Activation Steering*, BlackboxNLP 2026. https://aclanthology.org/2026.blackboxnlp-1.73/
- Levinstein & Herrmann, *Still No Lie Detector…*, arXiv:2307.00175 (2023-06-30); Phil. Studies (2024-02-17). https://arxiv.org/abs/2307.00175 · https://link.springer.com/article/10.1007/s11098-023-02094-3
- Harding, *Operationalising Representation in NLP*, arXiv:2306.08193 (2023-06-14). https://arxiv.org/abs/2306.08193
- Chan et al., *Causal Scrubbing* (2022-12-03, non-peer-reviewed). https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing
- *Transformer Circuit Faithfulness Metrics Are Not Robust*, arXiv:2407.08734 (2024-07-11) — complement-ablation formalisation. https://arxiv.org/abs/2407.08734

## 5. Unknowns / dependencies

- **UNKNOWN:** whether the Exp 6 learner will parameterise a full d×d rotation or only a k-frame (capacity differs by >100× at k=16), final expanded pair counts under R3, and the L24 natural-covariance/downstream-Jacobian spectra needed for audit I. **INFERRED:** Audits I–K are computable from the same captured activations (Jacobian via backprop to the margin) but I/K have no published residual-stream protocol — they are adaptations, and Wu's toy shows their retention numbers cannot be thresholded naively.
