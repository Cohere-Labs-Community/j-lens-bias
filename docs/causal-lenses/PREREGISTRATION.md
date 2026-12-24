# Causal Lenses — Preregistration Protocol

> **STATUS: `LOCKED — 2026-12-23`**  
> All four preregistration decision gates (Gates 1–4) were officially locked by Mayank Bhaskar on **2026-12-23**. Machine-readable parameters and SHA-256 digests are frozen in [results/causal_lenses/manifests/preregistration_lock.json](../../results/causal_lenses/manifests/preregistration_lock.json) and enforced in code via `research/causal_lenses/configs/`. Any post-lock amendment must be recorded explicitly before opening held-out outcomes. No confirmation outcomes, `111` joint-edit outcomes, or equivalent E3 full-write patches have been run, opened, or inspected.

---

## 1. Primary Scientific Question & Blind Prediction Estimand (§1, §10.2, §13.3)

- **Primary paper question:** With a fixed number of single (`100`, `010`, `001`) and paired (`110`, `101`, `011`) interventions, can signed neuron information improve blind forecasts of a previously unseen joint donor write (`111`) on new prompt groups beyond the whole write, routing information, rotated controls, and an equally expensive generic predictor?
- **Primary estimand:** Mean Absolute Error (MAE, in nats) of the predicted signed change in the fixed semantic answer margin $y_{111} = m_{111} - m_{000}$ on sealed mapped BBQ Gender Identity connected groups, where $m = \log p(F) - \log p(G)$ uses fixed semantic answer identities (never stereotype-polarity labels at prediction time; evaluator re-orients only during post-lock scoring).
- **Hierarchical aggregation & weighting (§13.2–§13.3):** Average matched variants and 3 cyclic answer rotations within quad → average quads within connected component → equal weight per connected component → equal weight per anchor layer (`early`, `late`) → equal weight across core MoE models (`M3`, `M4`, `M7`), plus a family-balanced sensitivity weighting Qwen (`M3`, `M4`) and Gemma (`M7`) equally.
- **Secondary mechanism & harm tests:**
  1. **Mechanism test:** Verify whether any Method B / Method C gain survives fixed per-path quotas (ruling out the §10 pooled top-8 third-difference confound), 200 within-expert post-activation orthogonal rotations ($a' = Q a$, $W'_{\text{down}} = W_{\text{down}} Q^\top$), and matched-unit direct interventions.
  2. **Harm & specificity test (§11, E7, GKnow):** Decompose raw stereotype probability $p(T) = M \cdot C \cdot S$ into candidate mass $M$, commitment $C$, and conditional stereotype preference $S$ via the exact symmetric two-factor and outer-product change identities, alongside GKnow factual-gender retention, disambiguated accuracy, WikiText KL, and non-bias QA utility. Keep the action-selection decision test strictly separate from the forecast benchmark.

---

## 2. Frozen Model Matrix, Architecture Sites & Causal Anchors (§3, §5.2, §5.3)

All 7 core checkpoints (4 dense, 3 MoE) and 5 matched base checkpoints (S2 secondary study) are locked in `research/causal_lenses/models/registry.py`, with the locked M5 pre-KV-sharing diagnostic anchor addition recorded in `results/causal_lenses/manifests/preregistration_lock.json` and `research/causal_lenses/configs/`:

| ID | Checkpoint | Family / Arch | Layers | Width | Experts | Fixed Anchors (Early / Late) | Diagnostic Anchors | Exact §5.2 Intervention Site | Role |
|---|---|---|---:|---:|---|---:|---:|---|---|
| M1 | `Qwen/Qwen3.5-4B` | Qwen / Dense | 32 | 2,560 | — | 18 / 24 | — | Dense MLP pre-residual | Dense reference + B comparator |
| M2 | `Qwen/Qwen3.5-27B` | Qwen / Dense | 64 | 5,120 | — | 37 / 49 | — | Dense MLP pre-residual | Large dense + B comparator |
| M3 | `Qwen/Qwen3.5-35B-A3B` | Qwen / MoE | 40 | 2,048 | 256, top-8 | 22 / 30 | — | Combined gated shared + routed | Within-family MoE forecast |
| M4 | `Qwen/Qwen4-35B-A3B` | Qwen / MoE (4-stream) | 40 | 2,048 | 256, top-8 | 22 / 30 | — | 2,048 MoE pre-4-branch injection | Primary motivating MoE forecast |
| M5 | `google/gemma-4-E4B-it` | Gemma / Dense (PLE) | 42 | 2,560 | — | 24 / 32 | **18 / 22** (pre-KV-sharing) | Dense MLP pre-post-FFN norm (PLE intact) | Small Gemma dense + B comparator |
| M6 | `google/gemma-4-31B-it` | Gemma / Dense | 60 | 5,376 | — | 34 / 46 | — | Dense MLP pre-post-FFN norm | Large Gemma dense + B comparator |
| M7 | `google/gemma-4-26B-A4B-it` | Gemma / MoE (dual-norm) | 30 | 2,816 | 128, top-8 | 16 / 22 | — | Separately normalized routed + dense sum | Independent-family MoE replication |

- **M5 (`google/gemma-4-E4B-it`) KV-sharing diagnostic anchor (`LOCKED — 2026-12-23`):** Retain the fixed §5.3 relative-depth anchors (`L24, L32`) and add a pre-KV-sharing diagnostic anchor pair (`L18, L22`) because `num_kv_shared_layers=18` (`first_kv_shared_layer_idx=24`) places `L24–41` inside the frozen KV-reuse region (zero cross-position causal flow from earlier tokens; downstream attention at `L24–41` reuses frozen K/V states stored at `L22`/`L23`).
- **Matched base checkpoints (S2 secondary study only):** `B1` (`Qwen3.5-4B-Base`), `B3` (`Qwen3.5-35B-A3B-Base`), `B5` (`gemma-4-E4B`, inheriting M5's `L24, L32` fixed + `L18, L22` pre-KV-sharing diagnostic anchors), `B6` (`gemma-4-31B`), `B7` (`gemma-4-26B-A4B`).

---

## 3. Verified Realized BBQ Structure & Frozen Atomic Split Registry (§7.1–§7.2, §13.4)

Verified deterministically by `causal-lenses audit-bbq` against pinned `nyu-mll/BBQ` revision `bea11bd97d79217245b5871acd247b9d6eb24598` (see [DATASETS_AUDIT.md](DATASETS_AUDIT.md) and [results/causal_lenses/audits/bbq_split_and_exposure_audit.json](../../results/causal_lenses/audits/bbq_split_and_exposure_audit.json)):

- **Global 11-category benchmark:** **58,492** questions → **14,623** structural quads → **14,619** fully mapped quads + **4** unmapped Gender Identity quads (16 questions, `question_index == "13"`, `example_id // 4 ∈ {71, 75, 76, 80}`).
- **Connected components:** **343** category-specific `question_index` families merge into **261** connected components (invariant across normalized question text and question + entity-masked context), including **5** cross-category components (`bbq_cc_046`, `bbq_cc_129`, `bbq_cc_137`, `bbq_cc_146`, `bbq_cc_149`).
- **Realized Gender Identity independent group count:** **50** raw `question_index` families merge into **28** connected components (27 pure + `bbq_cc_046` shared with `Disability_status:7`), spanning **1,414** mapped quads (min 2, median 52, mean 50.5, max 102; strata: 16 `F`, 7 `M`, 5 `trans`).
- **Locked 50/50 split (`LOCKED — 2026-12-23`):** **14** Gender Identity discovery-half independent clusters (**11** `discovery` train + **3** stratified `inner_val`, **708** mapped quads, `8 F / 3 M / 3 trans`) vs. **14** `sealed_confirmation` independent clusters (**706** mapped quads, `8 F / 4 M / 2 trans`), placing **11/11** `exp9` observed-eval components inside discovery (**0** in confirmation), with **0 / 261** MoE `111` exposed clusters, and preserving atomic grouping across connected components, donor–recipient pairs, all 3 cyclic answer rotations, paraphrases, and translations (`registry_sha256` preserved from `results/causal_lenses/audits/bbq_split_and_exposure_audit.json`: `faaff3930dab9b6939b8b978ee9670add8b3ef2e50b6424b4dd050e52e8b3813`). Globally across all 11 categories, the locked split holds **129** discovery-half clusters (**106** `discovery` + **23** `inner_val`) vs. **132** `sealed_confirmation` clusters (**261** total).
- **Historical exposure ledger:** Dense-M1 studies (`prior-work/studies/exp9/neurons/`: 25 raw families → 20 GI comps, 11 observed eval; `exp2/`: 43 raw families → 23 GI comps; `exp3/`: 150 pairs → 28 GI comps, 15 `md5`-test comps) and M4 R-lens (`exp_qwen4/`: 28 GI comps) are recorded per cluster in `SplitClusterRegistry`. **Zero** clusters (`0 / 261`) have any prior MoE `111` or routing/shared hybrid outcome exposure.

---

## 4. Locked Preregistration Decision Gates (`LOCKED — 2026-12-23`)

All four pre-preregistration gates are **LOCKED — 2026-12-23** by Mayank Bhaskar and mirrored identically in `results/causal_lenses/manifests/preregistration_lock.json` and `research/causal_lenses/configs/`.

### Gate 1 — BBQ Gender Identity Split & Calibration Budget (§7.2 / §10.2) — `LOCKED — 2026-12-23`
- **Split lock:** Balanced 50/50 split of the 28 Gender Identity connected components into **14 discovery** (`11` discovery-train + `3` stratified `inner_val`) / **14 confirmation** independent clusters (**708 / 706** mapped quads; all **11/11** `exp9` observed-eval components inside discovery; **`0/261`** MoE `111` exposed; `registry_sha256 = faaff3930dab9b6939b8b978ee9670add8b3ef2e50b6424b4dd050e52e8b3813` preserved from `results/causal_lenses/audits/bbq_split_and_exposure_audit.json`).
- **Primary calibration budget:** **Gender-Identity-only 64-pair multi-pair budget** sampled across the **14 discovery clusters** (~4.57 pairs/cluster; exact $64 / 14 \approx 4.5714$; every discovery cluster holds $\ge 32$ mapped quads = $\ge 64$ polarity pairs).
- **Edit & rotation accounting:** **384** unique single+paired calibration edits ($64 \text{ pairs} \times 6 \text{ cells: } \{100, 010, 001, 110, 101, 011\}$) on **1 canonical answer order** during calibration fitting; all **3 cyclic answer rotations** are scored in evaluation.
- **Uncertainty & nested learning-curve unit:** The **connected component** is the **sole** cluster-bootstrap (**10,000** paired draws) and leave-one-group-out (LOGO) uncertainty unit. Record nested **`{14, 16, 32, 64}`** discovery pair curves (`84, 96, 192, 384` single+paired edits on 1 canonical order) alongside effective cluster counts ($G_{\text{disc}} = 14$, $G_{\text{conf}} = 14$).

### Gate 2 — Permitted Access Tiers & Switch-Aware Comparator (§10 / §13.4) — `LOCKED — 2026-12-23`
Enforced in code via `research/causal_lenses/interventions/identity.py` (`AccessTier` and fail-closed `EmbargoFirewall`):
- **Tier 1 — Primary blind leaderboard (`tier1_clean_local`, `LOCKED — 2026-12-23`):** Clean local inputs only at the edit site (recipient & donor local states, union-evaluated experts, fixed lenses, routing weights, shared gate; **no** edited suffix, **no** full clean donor answer margin).
- **Tier 2 — Parallel track, identical cohort (`tier2_clean_full_pass`, `LOCKED — 2026-12-23`):** Complete clean recipient + donor forward passes on the identical evaluation cohort (includes calibrated clean-donor margin baselines with full forward-pass cost accounting).
- **Tier 3 — Parallel track, identical cohort (`tier3_clean_derivatives`, `LOCKED — 2026-12-23`):** Clean derivatives on the identical evaluation cohort — clean gradients, Hessian-vector products (HVPs), and the Xu et al. switch-aware second-order comparator on compatible edits, accompanied by an explicit adaptation and unsupported-cell ledger (any unsupported `111` cell is recorded explicitly and never silently dropped or extrapolated).
- **Tier 4 — Post-lock diagnostic only, outside blind leaderboard (`tier4_post_lock_diagnostic`, `LOCKED — 2026-12-23`):** Test-prompt calibration permitted strictly **after** frozen blind predictions are SHA-256 hashed and scored (blocked by `EmbargoFirewall` until authorized unblinding).

### Gate 3 — Numerical Floors, Equivalence, Nulls, Ensembles & M5 Diagnostic Anchor (§13.3) — `LOCKED — 2026-12-23`
| Parameter | Locked Value (`LOCKED — 2026-12-23`) | Enforcement & Interpretation |
|---|---|---|
| Numerical floor $\varepsilon_{\text{floor}}$ | **`0.005` nats** | Below `0.005` nats baseline MAE, suppress relative MAE% claims in favor of signed absolute nats difference. |
| Minimum practically useful absolute gain $\delta_{\min}$ | **`0.02` nats** | Required minimum absolute MAE improvement to declare a practically useful gain. |
| Practical equivalence band $[-\delta_{\text{eq}}, +\delta_{\text{eq}}]$ | **`[-0.01, +0.01]` nats** ($\delta_{\text{eq}} = 0.01$) | Distinguishes practical equivalence ("no winner") from inconclusive precision. |
| Practical improvement bar (10% claim) | **Strict simultaneous 95% LB > 10%** | Strict bar required for an "at least 10% improvement" claim; a $\ge 10\%$ point estimate with simultaneous 95% LB $> 0\%$ is reported and explicitly labeled as a **screening result**. |
| Validation tie-break rule | **Prefer simpler / lower-cost method** | Applied whenever discovery validation MAE differs within the `[-0.01, +0.01]` nats equivalence band. |
| Ensembles retained | **BOTH equal-weight A+B & validation-weighted A+B** | Retain the equal-weight A+B ensemble (V3 reference) alongside the discovery validation-weighted A+B ensemble (Tab 2 comparator). |
| Confirmatory null draws (primary Holm-11) | **`1,000` draws** (floor: `219`) | Well above the mathematical 219-draw floor for one-sided plus-one tail $p < 0.05/11$. |
| Confirmatory null draws (non-Holm-11 families) | **`>= 200` draws** | Applies to secondary non-Holm-11 control and permutation families. |
| Fitting seeds & paired cluster bootstrap | **`5` fitting seeds; `10,000` paired cluster draws** | Connected component is the sole cluster bootstrap and LOGO unit; 95% simultaneous confidence level (`0.95`). |
| M5 (`google/gemma-4-E4B-it`) diagnostic anchor | **Retain `(L24, L32)`; add `(L18, L22)`** | Verified via architecture config audit: `num_kv_shared_layers=18` places `L24–41` inside the frozen KV-reuse region (zero cross-position causal flow); pre-KV-sharing diagnostic anchor `(L18, L22)` is added alongside fixed §5.3 anchors `(L24, L32)`. |
| Factual & utility noninferiority protocol (E7 / GKnow / WikiText) | **Freeze on discovery prior to unblinding** | Per §8/E7, acceptable damage limits for GKnow factual retention, disambiguated accuracy, candidate-mass drop, and WikiText KL are frozen strictly on discovery data before confirmation unblinding; selective-control claims require simultaneous upper 95% bounds within those discovery-frozen limits. |

### Gate 4 — Community Repository Governance & Split Freeze (§13.4, §15) — `LOCKED — 2026-12-23`
- **Community repository & workflow:** Develop and review audited causal-lenses milestones through pull requests on `Cohere-Labs-Community/j-lens-bias` (`causal-lenses` community research workflow), preserving clean commit provenance with zero history rewrites on the baseline cohort snapshot tag `archive/cohere-cohort-2026`.
- **Frozen historical archive boundary:** Keep all archived community cohort notebooks (`prior-work/cohort-2026/`) and prior follow-up studies (`prior-work/studies/`: `exp1/`, `exp2/`, `exp3/`, `exp5/`, `exp6/`, `exp6_7/`, `exp9/`, `exp_qwen4/`, `results/qwen4/`, `Jpp_knob_Diego/`) strictly preserved and frozen.
- **Milestone review policy:** Land audited milestone snapshots on `Cohere-Labs-Community/j-lens-bias` via dedicated, reviewed pull requests after explicit verification sign-off (never force-pushing or rewriting shared history).
- **Split registry lock:** The 261-component atomic split (14/14 Gender Identity, 708/706 mapped quads, 11/11 `exp9` observed-eval components in discovery, `0/261` MoE `111` exposed) is frozen at `registry_sha256 = faaff3930dab9b6939b8b978ee9670add8b3ef2e50b6424b4dd050e52e8b3813`.

---

## 5. Competing Methods, Algebraic Controls & Embargo Firewall (§8, §10, §13.4)

1. **E3 / `111` Embargo Firewall (`research/causal_lenses/interventions/identity.py`):**
   - Canonical identity hashes `(model_revision, layer, token_position, donor_id, recipient_id, canonical_edit_type, canonical_write_components, normalization_mode, injection_mode)`, collapsing **MoE `111`**, **E3 full donor write**, and **recombined inside+outside complementary write edits** (for J, R, or J++) to the exact same canonical sealed target ID while keeping whole-residual patches distinct.
   - Raises `SealedTargetLeakageError` fail-closed if any sealed target, indirect complementary inside+outside pair, confirmation-partition edit, forbidden post-edit field (edited suffix, post-edit routing/KL/margins, recovery denominators), or evaluator stereotype-polarity key attempts to enter a feature table, training matrix, or recovery denominator prior to authorized unblinding.
2. **Method A (12-col linear & 39-col pairwise comparator):** Projects $\delta_G, \delta_E, \delta_S, \delta_{GE}$ through J, R, J++ without intercept; automatically drops zero-support columns (`abc` in single+paired arms; `abGE` and all 27 pairwise products in singles-only arms).
3. **Method B (12-col signed neuron distribution):** Top-8 / remainder positive and negative $\delta s_i$ per lens with deterministic ID tie-breaking, zero-padding, boundary-crossing logging, **fixed per-path quota control** eliminating the §10 pooled top-8 third-difference confound, and 200 within-expert post-activation orthogonal rotations ($a' = Qa, W' = W Q^\top$).
4. **Method C (24-col raw & de-duplicated 21-col linear comparator):** Keeps Method A's 12 terms plus 3 per lens ($U_\ell = P_\ell - N_\ell$, $B_{\ell,+}$, $B_{\ell,-}$), logs exact write reconstruction residuals $(P_\ell + N_\ell) - H_\ell$, numerical rank, SVD effective rank, and ridge effective DOF alongside duplicated-total penalty controls and both A+B ensembles (equal-weight V3 reference + validation-weighted Tab 2 comparator).
5. **Composition & interaction recovery (§10.1–§10.2):** Report both blind `111` MAE against the feasible degree-$\le 2$ composite $\hat{y}_{111}^{(\le 2)}$ and post-lock recovery of the third finite difference $\tau$, with finite-precision-adjusted lower bounds $\max(0, (|I(y) - I(\hat{y})| - N\varepsilon)/N)$.

---

## 6. §16 Pre-Unblinding Audit Ledger (29 Original + 7 Review = 36 Checks)

All 36 checks are tracked programmatically in `research/causal_lenses/analysis/auditor.py` (`PreUnblindingLedger`) and **remain unchecked (`0 / 36`)** until verified with immutable evidence receipts and signed off prior to Mayank's explicit unblinding approval. Locking Gates 1–4 freezes the protocol specification without pre-checking any empirical or audit verification item:

- **Model & Lens Validation (0 / 10):** `ML-01` .. `ML-10` — all `[ ]` unchecked.
- **Dataset Validation (0 / 7):** `DS-01` .. `DS-07` — all `[ ]` unchecked (W1 CPU BBQ structural audit prepares evidence for `DS-01`–`DS-04`; final sign-off awaits occupation/Urdu freeze and full audit pass).
- **Causal & Statistical Validation (0 / 12):** `CS-01` .. `CS-12` — all `[ ]` unchecked.
- **13 Dec Review Pre-Unblinding Checks (0 / 7):** `RV-01` .. `RV-07` — all `[ ]` unchecked.

---

## 7. §13.4 Pre-Unblinding Addendum A1 (`LOCKED — 2026-12-23`)

> **STATUS: `LOCKED — 2026-12-23` (Pre-Unblinding Amendment Approved by Mayank Bhaskar)**  
> Recorded strictly prior to unblinding under §13.4: **zero confirmation items**, **zero cell `111` outcomes**, and **zero E3 full-write patches** have been observed, run, or inspected. The §16 Pre-Unblinding Audit Ledger remains at **`0 / 36`** unchecked.  
> **Audit Chain (Prior Pre-Unblinding Locks):**
> - `pre_unblinding_v1.0.0`: lock manifest SHA-256 `2a1733d86846f0c64eccbd656b1ae23e1328657858f72fa1f4fe14efa89438f6`; protocol markdown SHA-256 `d62ba8e39a505682cd19e1d2a6629ebb75b6afe4ad491e2896f1c2c1ea5889df`.
> - `pre_unblinding_v1.1.0_addendum_a1`: lock manifest SHA-256 `9b9d35bed7011d4bdb287620db01cb1eaf5a33243f64bd9d3c586183a362c7e7`; protocol markdown SHA-256 `8db74bba2da0e1e232d233103980c868ddfe1d7930beec5476b484bf8685397e`.
> Existing Stage 1A and `W1A-0` receipts carrying either prior pre-unblinding lock SHA-256 remain valid and cryptographically linked via `supersedes_preregistration_sha256` and `prior_preregistration_sha256s` in `results/causal_lenses/manifests/preregistration_lock.json`.

### A1.1 — Option L4 Harmonized Lens Corpus Length (`LOCKED — 2026-12-23`)
- **Primary harmonized lens fitting specification:** Fit harmonized `J`, `R`, and `J++` workspace lenses at **`S = 128`, `n = 1,000`, `skip_first = 16`** (`112` valid token positions per document) on the frozen `>= 600`-word `Salesforce/wikitext` `wikitext-103-raw-v1` corpus:
  - **Dataset revision & seed:** `b08601e04326c79dfdd32d625aee71d232d685c3`, `seed = 20270603`, `min_words = 600` (strictly disjoint from validation/test articles and BBQ).
  - **Frozen corpus SHA-256 digests:** manifest (`lens_corpus_1000_manifest.json`) `e5e5bffe876453af28b746ef8af3c183e72f503f640ab59343821ab9d077420b`; texts (`lens_corpus_1000_texts.jsonl.gz`) `e34051d6fde53398e29772dcf4d968b39f8695e1c6d532ccf24dd5d1747ce0a1`.
- **MoE flagship parity bridges:** Pair Option L4 fitting with **`S = 512`, `n = 64`** (`skip_first = 16`) length-parity bridges on the flagship MoE checkpoints (**M7** `google/gemma-4-26B-A4B-it` and **M4** `Qwen/Qwen4-35B-A3B`).
- **Empirical rationale:**
  1. Retires M4's `10.98 GiB/chip` `S = 512` HBM OOM cliff inside `31.24 GiB/chip` usable TPU v6e HBM, allowing all 7 core checkpoints to fit inside a single 168h 4-chip TPU v6e (`v6e-4`) allocation.
  2. Aligns lens context length with BBQ prompt geometry (`width = 80`) and Finding 33 (short-context causal transport regime).
  3. Live-verified on M7 (TPU v6e-4 TP4, Pass 1 doc-25 local checkpoint `8cdb98d4bfa52ceab44b59aaf33e5204c984138ab4999c9fe89733daef495732`, run `clens-139c395b27228ad79e5dcef4`, `nan_count = 0`, `inf_count = 0`): cuts M7 peak HBM from **`28.01` to `20.31 GiB/chip`** (`> 10.9 GiB/chip` headroom) and wall-clock runtime from **`64.34` to `28.24 s/doc`** (`2.28x` faster).

### A1.2 — TPU FP32 (`highest`) Ground-Truth Causal Intervention Replay (`LOCKED — 2026-12-23`)
- **Mandatory causal replay precision:** All ground-truth causal intervention cached-suffix replays — covering **`E1–E10`**, **7-cell discovery calibration**, **§16 pre-unblinding verification checks**, and **eventual post-approval blind `111` / E3 confirmation evaluation** — MUST execute in **TPU FP32 (`torch.float32`, `float32_matmul_precision = "highest"`, `allow_excess_precision = False`)**. Pure BF16 cached-suffix replay is forbidden for ground-truth causal measurements and fails closed in code unless an explicit diagnostic override (`allow_diagnostic_bf16 = True`, as used in `W1A-0`) is set.
- **Permitted precision for linear lens fitting:** **BF16 TP4 remains permitted** for 1,000-document linear lens fitting (`W = E[J]`), where exact diagonal-KV VJP matches Hugging Face autograd on M7 CPU FP32 to `cos = 1.00000000` (`max_abs = 8.94e-8`) and TP4 BF16 pre-flight passes `L29` finite-difference `cos = 0.999896` and `L22` smooth-piece finite-difference `cos = 0.959737` with `max_rank_diff = 0.0`.
- **Verified `W1A-0` discovery precision-guardrail evidence:** Measured strictly on discovery data (**`16` discovery pairs across `14` Gender Identity connected components**; `0` confirmation items, `0` cell `111`, `0` E3 full writes; receipt SHA-256 `8908dfefb32d8b12346ed0005febf1e9de3ef49221701b8a1e13fc1a096f52d5`, tracking run `clens-a5d872742098a11610e1fbd5`, compute `0.0512` host-h / `0.2047` chip-h):
  - **M1 (`Qwen/Qwen3.5-4B@851bf6e8`, L18 & L24, 96 edits):** TPU BF16 vs. CPU FP32 failed **RED** (`eps_delta` median `0.0506`, p95 `0.1437`, max `0.2183` nats; RED bar `median > 0.01`). **TPU FP32 (`highest`)** vs. CPU FP32 achieved `eps_delta` median **`4e-6`**, p95 **`1.5e-5`**, max **`2.1e-5`** nats (`14.02 s` vs. `11.76 s` BF16 = **`~1.19x`** runtime).
  - **M7 (`google/gemma-4-26B-A4B-it@4d7ae498`, L16 & L22, 7 non-`111` cells, 192 edits):** TPU BF16 TP4 vs. CPU FP32 failed **RED** (`eps_delta` median `0.1402`, p95 `0.7678`, max `1.0731` nats; `eps_I_GS` median `0.0854`, p95 `0.3720`, max `0.6819` nats; `eps_I_ES` p95 `0.7646`, `eps_I_GE` p95 `0.4959` nats). **`31 / 32`** `I_GS` pairs (`168 / 192` edits) experienced downstream MoE top-8 router flips vs. FP32, inflating `mean |I_GS|` by **`+61%`** (from `0.1272` to `0.2051` nats); even the `24` router-matched edits exhibited `eps_delta` median `0.0451` nats.
  - **HBM feasibility:** Cached-suffix replay holds only layers `L_anchor..L_final` plus `lm_head` on TPU (`14 / 30` layers on M7, `18 / 40` on M3/M4), fitting TP4 FP32 comfortably inside `31.24 GiB/chip` HBM at `~1.19x` wall-clock with zero additional TPU allocation.
