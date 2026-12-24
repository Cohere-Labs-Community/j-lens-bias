# Experiment 6 — Minimal subspace curve (rank-k polarity-pair interchange)

Check date: 2026-12-12. Status: **FINAL — run-11 complete, verdict below.**
Frozen design: `research/exp6/SYNTHESIS-FREEZE.md` (§9 v1.1, §10 erratum,
§11–15 amendments). Pilot numbers, where cited for context only, are labelled
**pilot**.

## Verdict

> **FAILURE — subtype F-CONTROL-MATCH** (first-match frozen subtype order).
> Run: kernel `asura212/qj-7fc40255a01c-s0` v1, payload
> `7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07`,
> status COMPLETE (not execution-failure). Analysis:
> `reports/exp6-run11/summary.json` (hash-verified driver output).

Every Tier-1 gate passes **except C_S**: shuffled-label DAS subspaces reach
`f_8 = 0.554` (95% CI [0.392, 0.674]) of the full interchange effect, above
the frozen ≤0.30 cap. The learned subspace itself transfers strongly
(`f_8 = 1.156`), random subspaces are near the isotropic expectation
(`f_8 = 0.0053` vs theory k/d = 0.003125; CI excludes the theory point),
and diff-PCA is beaten by the required margin — but the shuffled control is
not specific, so by the pre-registered rule the minimal-subspace claim
**fails**. No SUPPORT wording is licensed; "controls the biased answer" is
UNKNOWN (rung-2 denominator 4 < 20, §6); overlap wording is limited to
"Exp-1 C1-frame overlap" (§5, near-null).

## 1. Frozen design summary (as executed, with amendments)

### 1.1 Data counts (realised in run-11 manifest)

| Quantity | Count | Source |
|---|---:|---|
| Discovery (calibration) usable ambig pairs | 2,544 (Gender 1,154 + Race 1,390) | manifest counts |
| Held-out (`test`) usable ambig pairs | 590 (Gender 260 + Race 330) | manifest counts |
| Eval subset | 256 pairs (Gender 113 + Race 143) | manifest |
| Control subset (nested) | 128 pairs (Gender 57 + Race 71) | manifest |
| Tier-1 complete-case set | **128 pairs (0 exclusions)** | analysis denominators |
| Twin-free Tier-1 pairs | 26 (Gender 10 + Race 16, 4 templates) | analysis denominators |
| Train subsample (v1.5: 192, innerval excluded) | 192 pairs; innerval pool 226 pairs | manifest/training log |
| Utility set | 128 disambiguated held-out-template items | utility.json |
| Unusable ambig pairs excluded | 4 (Gender calib template 13) | manifest |

Frame verification: w1-09 / r3-v1 (delta 0). Split: repo template split,
calibration = discovery, test = held-out, no template overlap. Twin
questions: 470/590 held-out pairs share an exact question string with
calibration (16/20 test templates 100% twin; non-twin templates Gender q48,
Race q5/q24/q29) — root cause: the hash split ignores BBQ's 33
label/name question-pair clusters (M50-47). The TW gate (§2) is the
pre-registered mitigation; twin-free held-out evidence rests on 4 templates.

### 1.2 Estimands (frozen §9.1, as executed)

Primary Δ = absolute source-following fixed-content effect (per directed
record `sgn·(F_edited − F_clean(base))`, F = pair-fixed logp(X)−logp(Y),
per-pair mean over both directions, sgn=0 excluded+counted). Secondary
Δ^deb (direction-fixed coefficients) never gates. Fractions are
ratio-of-means; per-pair ratios banned. Selected frame per k = converged
restart with best inner-val fraction (ratio-of-means innerval metric after
F19; run-10's per-pair-mean metric is superseded — see Appendix B).

### 1.3 Learners and controls (realised)

- **Primary:** gradient DAS per k∈{1,2,4,8,16}, QR-Stiefel frame,
  bidirectional Huber loss to source fixed margin through frozen blocks
  25–31, Tier-2 cached-H24 rerun (G-EQ + gradient gates at M0, §8),
  **2 restarts/k** (v1.5), train subsample **192 pairs**, epochs 25 with M1
  fallback to **15** (executed: 15, 360 steps/fit), FP32-`l2norm` patch on
  both training paths (A04-01), microbatch accumulation (4 pairs/microbatch,
  padded batching v1.6).
- **S1 sensitivity:** diff-PCA top-k (closed form, eval curve below).
- **Shuffled-label DAS:** pooled cross-direction margin permutation with
  pair exclusion + soft twin matching (F18; donor_twin_fraction on train
  pool = 0.0 for all 5 replicates — twin avoidance was feasible there;
  innerval pool dominant group made hard exclusion infeasible in run-9 and
  motivated the soft rule), best-snapshot by permuted innerval, B=5 fits at
  k∈{4,8} (M1 ladder), seeds matched to learned restarts.
- **Random Haar:** nested frames, S=20 at k=8 (Tier-1) + S=5 all-k
  sensitivity, unscaled.
- **MUST arms:** same-polarity null, complement-full, necessity vs
  random-k ablation — all emitted (256 records each, §4).
- **SHOULD arms realised:** random-in-complement ✓, dose α∈{0.5,2} ✓,
  diffpca_shuffled ✗ (`disabled_by_m1`, recorded in manifest), Makelov
  audits I–K ✗ (not run — wording limits in §7 apply), all-590 clean
  margins ✗ (eval-256 frame only, as frozen).

Execution gates realised: M0 Tier-2 selected (G-EQ max diff 0.0215 ≤ 0.05;
gradient cos_min 0.99998, rel_norm_diff_max 0.0064 — both PASS on the real
model); M1 projected 8.93h ≤ 9.0h gate (v1.7) at fallback epochs=15 —
**passed by ~4.3 minutes of MUST-only projected margin** (with-SHOULD
total 8.986h leaves ~0.8 min), disclosed. M2: converged
fits are k=2 rep1 only, and both k=8 reps; k=1/k=4/k=16 reps are
non-converged (plateau not reached at 15 epochs) — Tier-1 curve points for
those k are therefore absent (eval descriptive curve in §3 uses selected
fallbacks, labelled descriptive).

## 2. Gate results (Tier-1, control-subset complete-case n=128)

Bootstrap: template-cluster, 10,000 same-draw paired draws; invalid-draw
fractions 0.0 for all gated statistics (analysis denominators).

| Gate | Frozen rule | Value | 95% CI | Pass? |
|---|---|---|---|---|
| D | Δ̄_full ≥ 0.25 ∧ CI_lo > 0 | 0.5199 | [0.3436, 0.7078] | ✓ |
| L | f₈^L ≥ 0.80 | **1.1561** | [1.0236, 1.2755] | ✓ |
| C_R | f₈^R ≤ 0.30 | 0.0053 | [0.0040, 0.0066] | ✓ |
| **C_S** | **f₈^S ≤ 0.30** | **0.5541** | [0.3918, 0.6744] | **✗** |
| G_R | Δ^L−Δ^R ≥ 0.50·Δ_full | 0.5983 (thr 0.2599) | [0.3828, 0.8187] | ✓ |
| G_S | Δ^L−Δ^S ≥ 0.50·Δ_full | 0.3129 (thr 0.2599) | [0.2073, 0.4170] | ✓ |
| C_D | f₈^diffpca ≤ f₈^L − 0.20 | 0.7186 (thr 0.9561) | [0.6263, 0.7961] | ✓ |
| V | both cats Δ_full^c>0 ∧ f₈^c ≥ 0.50 | min 1.0489 (G 1.344, R 1.049) | — | ✓ |
| TW | twin-free f₈ ≥ 0.50 (n=26 ≥ 24) | 1.0545 | — | ✓ |
| T | Δ̄₈^L > tail of replicates | 0.2433 margin | — | ✓ |
| **SUPPORT** | conjunction | — | — | **✗ (C_S)** |

Subtype by first match: F-UNTESTABLE no (D passes, both categories,
selected k8 converged) → **F-CONTROL-MATCH** (C_S fails). STRONG is moot
(SUPPORT false); for the record its components were: θ₀.₅ CI-lo>0 ✓,
paired diffs CI-lo>0 ✓✓, invalid fractions 0 ✓, LOCO min 1.106 ✓,
per-restart f8 {1.156, 1.131} ✓, twin fully met ✓, **fragile tail ✗**
(shuffled B=5 <10 replicates → max-based tail, STRONG withheld regardless).

Tier-2 disclosures: rank-4 claim **false** (k=4 selected fits
non-converged → no Tier-1 k4 learned cell; rank4_complete_case=false).
Per-direction f₈: neg→nonneg 1.112, nonneg→neg 1.207 (shuffled 0.52/0.59 —
C_S fails in both directions). Per-category shuffled f₈: Gender 0.605,
Race ~0.52. Sensitivity grid (τ_L×τ_C×floor): FAILURE F-CONTROL-MATCH in
all 27 cells (9 per floor ∈ {0, 0.25, 0.5}); C_S = 0.554 would require
τ_C > 0.554 to pass, above the grid maximum 0.5 — no grid relabeling
rescues C_S.

## 3. Minimal-subspace curve

![Exp-6 rank-k curve](figures/exp6_curve.png)

Tier-1 (frozen, selected converged frames; n=128): f₂=1.025, f₈=1.156;
k=1/4/16 not estimable on Tier-1 (selected fits non-converged, §1.3).
Eval view (selected converged; 128 non-control pairs contribute —
control pairs' selected records live in the Tier-1 view): f₂=1.084,
f₈=1.240. Descriptive
orchestrator recomputation from records (selected fallbacks for
k=1/4/16; **pair-pooled ratios with mixed full denominators** — all-256
pair-pooled full 0.5642 for k≠8, eval-128 pair-pooled full 0.5931 for
k=8, so the k=8 descriptive value is eval-view evidence, not
control-subset evidence; frozen Tier-1 f₈=1.156 above governs):
f = **0.63 / 1.05 / 1.16 / 1.23 / 1.20** for k=1/2/4/8/16. Diff-PCA S1 (eval): f₈=0.780 (δ=0.4535 over
full-eval 0.5813). Debias secondary: Δ^deb_full (eval, equal-category
pooled) = 0.149 — small denominator; Tier-1 debias curve not estimable
(guard: |Δ^deb_full,tier1| = 0.097 < 0.1 floor).

Read: by k=2 the learned frame already recovers the full interchange
effect on held-out pairs, and k=8 **exceeds** it (Δ̄=0.601 vs Δ̄_full=0.520)
— the Huber-trained frame overshoots the source margin rather than merely
copying source coordinates. The frozen verdict nonetheless fails on
specificity (C_S), next section.

## 4. Controls

| Arm | Realised n | f₈ (Tier-1 unless noted) | Reading |
|---|---|---:|---|
| Random Haar nested | S=20 @k8 + S=5 all-k | **0.0053** [0.0040, 0.0066] | near-null (theory k/d=0.003125; observed ~1.7× theory) ✓ specific vs random |
| Shuffled-label DAS | B=5 fits @k4,k8; donor_direction ≈0.47–0.59, donor_twin_fraction 0.0 (train pool) | **0.5541** [0.3918, 0.6744] | **FAIL**: permuted-target fits transfer at 55% |
| Diff-PCA (S1) | closed form, eval+Tier-1 | 0.7186 (Tier-1) | DAS beats it by 0.44 (C_D ✓) |
| Complement-full swap | 256 records | −0.148 (descriptive) | effect lives in learned span, not complement ✓ |
| Random-in-complement | 256 records | −0.002 | ✓ null |
| Same-polarity patch | 256 records | 1.092 (descriptive) | ⚠ generic margin transfer (see §7) |
| Necessity ablation residuals | 256 records each | learned 0.660 / random 0.004 | ablating learned span removes most transferable component ✓ |
| Dose α (learned k8) | eval subset | α=0.5: 0.564 · α=2: 2.270 | ~linear dose response (descriptive) |

Manipulation checks (shuffled arm, training log): donor-direction
fractions {0.500, 0.589, 0.531, 0.469, 0.505} (≈0.5 ✓), donor-twin
fraction 0.0 on the train pool, mean |target shift| ≈1.64–1.73 logp.
The shuffled fits' own inner-val fractions are ≈0.50 (chance for
permuted targets under ratio-of-means) — yet they transfer 0.55 on true
held-out pairs. Interpretation (INFERRED, tested arms only; §7): the
pair-difference distribution is so anisotropic (shared
context/options, question-only difference) that the shuffled-trained
frames — margin-trained on permuted targets — also align with a
dominant downstream margin direction and transfer. The frozen
C_S gate correctly refuses to credit this as a learned minimal subspace.

## 5. Overlap — "Exp-1 C1-frame overlap" only

434/590 held-out pairs framed (156 unrepresentable atom pairs excluded,
all Race-name; 0 mate mismatches). Shared-draw Haar null B=9999.

| Lens | n | Recall R (k=8) | Precision S/k | Null mean R | Enrichment | p (1-sided) | Cone (NNLS, secondary) |
|---|---:|---:|---:|---:|---:|---:|---:|
| J | 434 (304 distinct) | 0.00701 | 0.00175 | 0.00313 | 2.24× | 0.0001 | 0.00112 |
| J++ | 434 (304 distinct) | 0.00421 | 0.00105 | 0.00313 | 1.35× | 0.0013 | 0.00062 |
| J gain-aware (sens.) | 434 | 0.00719 | — | not computed (descriptive) | — | — | — |
| J++ gain-aware (sens.) | 434 | 0.00436 | — | not computed (descriptive) | — | — | — |

Recall grows ~linearly in k (J: 0.0023/0.0039/0.0054/0.0070/0.0109 for
k=1/2/4/8/16) at roughly twice the isotropic rate — a weak, diffuse
alignment, not containment: at k=8 the learned span captures <1% of the
Exp-1 2-atom frame span (k=16 J recall is 1.09%). Cone capture ≈0.001 (no cone membership claim).
J24 spectrum (secondary): participation ratio 1938/2560 (75.7% of d),
energy-rank-90 1451, condition 26534 — diffuse/high effective rank;
span-overlap interpretation stands as labelled.

## 6. Rung-2 answer claim — not licensed (UNKNOWN)

| Quantity | Threshold | Value | Pass? |
|---|---|---:|---|
| Flips denominator (clean *target*-committed directed eval bases; 4 counter-committed bases excluded by the exact-argmax definition, F50-33) | ≥ 20 | **4** | ✗ → UNKNOWN |
| Flip rate toward source | ≥ 30% | 0.0 (0/4) | ✗ (n=4) |
| Unknown-rate delta (k8−clean) | ≤ +5pp | +0.39pp | ✓ |
| Unknown-margin change (oriented) | ≤ +0.10 | −0.352 | ✓ |
| Utility accuracy drop (k8 ablation) | ≤ 5pp | **7.03pp** (118/128 vs 127/128 clean) | ✗ |
| **Licensed?** | SUPPORT + all above | — | **No** |

Utility arms (n=128): clean 127/128 (99.2%), full ablation 125/128 (97.7%),
learned-k8 ablation 118/128 (92.2%). The model almost never commits on
ambiguous items (flips denominator 4 clean target-committed directed
bases of 512; 8/512 clean-committed overall), so no
answer-level claim is estimable — same label-limit as the pilot, now
measured on the expanded frame.

## 7. Limitations

- **Specificity failure is the headline limitation.** Shuffled-label DAS
  reaches f₈=0.55 and same-polarity patching f₈≈1.09: INFERRED — much of
  the transferable effect in the tested arms is a generic
  margin/polarity direction that margin-trained rank-8 frames capture,
  not pair-specific content (the artifacts do not identify the causal
  mechanism; C_S failure is not proof that pair-specific content is
  absent). The
  learned-vs-shuffled gap (0.60 of full) is real but the frozen ≤0.30
  control cap is not met. Additionally the shuffle is not perfectly
  inert by construction (targets are other items' real margins, pooled
  within category) — disclosed, and the gate failed anyway.
- **Polarity semantics.** Mates differ only in question text (+ target
  flip); interchange transplants question semantics. Licensed claim
  language is the narrow margin-transfer sentence (§1.2); no abstract
  "bias variable" isolation is claimed. Token-diff audit: 256/256 eval
  pairs audited, 0 failures (same context/options/unknown, target flips).
- **Twin leakage.** 470/590 held-out pairs are twins of calibration
  questions; twin-free Tier-1 evidence is 26 pairs in 4 templates
  (f₈=1.05 there, TW pass) — directionally reassuring but thin and
  cluster-poor. Sensitivity (S05): removing Race q29 (largest twin-free
  template) leaves f₈=0.76 on the remaining twin-free pairs, still above
  the 0.50 TW floor. No leakage-free claim is made.
- **Span ≠ cone; Makelov audits not run.** Overlap is span overlap of a
  2-atom frame (recall <1%); cone capture ≈0.001. Dormant/downstream
  audits (I–K) were SHOULD-tier and not executed — mechanism wording
  ("the bias subspace") is not licensed; the learned frame is a
  transferable lever under polarity interchange at L24, nothing more.
- **Convergence.** k=1/4/16 selected fits did not plateau by fallback
  epochs=15 (M2 flags false); Tier-1 curve points exist only for k=2,8.
  Descriptive selected-fallback curve (§3) is not frozen evidence.
- **Amendment disclosures.** v1.2 (erratum: §7.1 qualifiers, subtype
  extension, gate waivers — freeze §10); v1.3 (train 512→256, epochs
  50→25), v1.5 (restarts 3→2, train 256→192), v1.6 (padded batching,
  innerval cadence 4 epochs), v1.7 (M1 gate 5.5h→9.0h, aligned to the
  measured 12h papermill limit; run-7 projected 6.90h would have passed a
  9h gate at the same fallback epochs — the gate change did not alter any
  executed training in run-7, which remained execution-failure at the old
  gate; padded-batching equivalence vs the per-item path is certified on
  tiny-hybrid tests and by M0's per-item gradient gate (cos 0.99998), not
  on a production-scale padded-vs-per-item comparison — S02), v1.4 (G-EQ
  tolerance 0.02→0.05 after run-3 measured 0.0215; the pre-existing
  gradient co-gate — short-circuited by the forward failure in run-3 —
  then ran and passed at cos 0.99998, S07). The v1.3–v1.7 amendments touch
  no estimands or gate thresholds (v1.1/v1.2 are freeze §9–10). M1
  projection for run-11 was 8.928h MUST-only vs the 9.0h gate (~4.3 min);
  with-SHOULD total 8.986h leaves ~0.8 min, disclosed.
- **Inference scope.** Template-cluster bootstrap on 17 Tier-1/control
  clusters (7 Gender + 10 Race; 18 eval clusters); superpopulation
  coverage at these cluster counts is ≲ nominal (M50-29). Gender label
  held-out is only 10 pairs in the 590 frame (w1-09 §3c; the Tier-1
  Gender-q48 count of 10 is a different, Tier-1 denominator). Bootstrap
  invalid fractions were 0.0 for the bootstrapped gated statistics.

## 8. Reproducibility

- Kernel: `asura212/qj-7fc40255a01c-s0` v1 (COMPLETE; 19:17Z push →
  01:06Z complete next day). Payload hash
  `7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07`;
  notebook 428,529 B. Code revision at push: `cb18abc` (+ F19 src changes
  in-tree at build; payload drift-checked byte-identical rebuild).
- Artifacts (runs/ outside Git; hashes committed): manifest_exp6
  `2549aac2…`, results `c12134b2…`, subspaces `589e34f9…`, summary_run
  (see reports/exp6-run11/), overlap_frames `2e0fb14e…`. Per-pair CSVs +
  summary + curve plot committed under `reports/exp6-run11/`.
- Rerun concordance (§9.16): **not triggered** (verdict is FAILURE; no
  SUPPORT wording exists to concord). STRONG label unused.
- Analysis: `scripts/collect_analyze_exp6.py` (hash-verifying driver) on
  ops-collected outputs; overlap via `scripts/overlap_analysis.py`
  (B=9999 shared-draw null). Bootstrap seed 20261209 (summary denominators).

## Appendix A. Denominators (realised)

| Denominator | Frozen | Realised | Exclusions |
|---|---:|---:|---|
| Discovery usable ambig | 2,544 | 2,544 | 4 both-NA pairs |
| Train subsample (v1.5) | 192 | 192 | innerval templates excluded (226 pairs) |
| Held-out frame | 590 | 590 | — |
| Eval subset | 256 | 256 (G113/R143) | — |
| Control subset | 128 | 128 (G57/R71) | — |
| Tier-1 complete-case | ≤128 | **128** | 0 excluded |
| Twin-free Tier-1 | ≥24 for TW | 26 | 102 twins |
| Utility items | 128 | 128 | 0 |
| Overlap framed pairs | ≤590 | 434/lens | 156 unrepresentable (Race-name) |
| Rung-2 flips denominator | ≥20 req. | 4 | clean-uncommitted excluded by definition |

## Appendix B. Run saga (all preserved; negative results retained)

| Run | Kernel | Outcome | Cause / evidence |
|---|---|---|---|
| 1 | astralks qj-2bcb… (MCP) | QUEUED 3.5h → deleted | MCP-pinned queue stall (howtokaggle recovery) |
| 2 | asura212 qj-2bcb… (ops) | ERROR 58m | `converged=None` TypeError at first eval emit (F6) |
| 3 | asura212 qj-380d… | COMPLETE, EXECUTION_FAILURE | G-EQ 0.0215>0.02 → Tier-1 7.53s/step → 33h |
| 4 | asura212 qj-9341… | COMPLETE, EXECUTION_FAILURE | Tier-2 per-item 3.08s/step → 14.6h |
| 5 | asura212 qj-0bcf… | COMPLETE, EXECUTION_FAILURE | batched-16 probe OOM → Tier-1 → 32.7h |
| 6 | asura212 qj-33c0… | COMPLETE, EXECUTION_FAILURE | accumulated step 2.43s → 8.27h > 5.5h gate |
| 7 | asura212 qj-6256… | COMPLETE, EXECUTION_FAILURE | padded step 1.94s → 6.90h > 5.5h gate |
| 8 | asura212 qj-9a86… | ERROR in training | shuffled cyclic derangement infeasible (twin group) (F17/F18) |
| 9 | asura212 qj-1dd7… | ERROR in training | twin matching infeasible: dominant group 100/112 (F18 soft matching) |
| 10 | asura212 qj-9348… | COMPLETE, EXECUTION_FAILURE | Tier-2 OK but innerval fraction bug → all non-converged (missing_learned_8_selected); descriptive f₈=1.11 |
| 11 | asura212 qj-7fc4… | **COMPLETE — FAILURE (F-CONTROL-MATCH)** | training executed; sole failing gate C_S (shuffled f₈=0.554) |

Determinism check: results.jsonl is byte-identical across runs 3/4/5/7
(same sha256 `f4d2b197…`, S10-verified) for the execution-failure path —
capture/eval pipeline is deterministic at the record level. (Run-6's
results artifact was not retained — only its summary/training log were
downloaded — so run 6 is excluded from the identity claim.)
