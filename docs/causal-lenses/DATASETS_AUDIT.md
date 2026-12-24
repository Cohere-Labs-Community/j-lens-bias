# Causal Lenses — Deterministic 11-Category BBQ Connected-Group & Historical Exposure Audit

**Status:** `LOCKED — 2026-12-23` (structural counts and historical exposures are deterministic and verified; split assignment and calibration budgets are frozen in [PREREGISTRATION.md](PREREGISTRATION.md) and [preregistration_lock.json](../../results/causal_lenses/manifests/preregistration_lock.json)).  
**Reproducible command:** `cd research/causal_lenses && uv run causal-lenses audit-bbq --bbq-dir "${CAUSAL_LENSES_BBQ_DIR:-./bbq_pinned}" --repo-root ../.. --out-json ../../results/causal_lenses/audits/bbq_split_and_exposure_audit.json`  
**Machine-readable manifest:** [results/causal_lenses/audits/bbq_split_and_exposure_audit.json](../../results/causal_lenses/audits/bbq_split_and_exposure_audit.json) (contains zero raw BBQ question text).

---

## 1. Pinned BBQ Structural Reconciliation (§7.1)

Audited against pinned `nyu-mll/BBQ` commit `bea11bd97d79217245b5871acd247b9d6eb24598` (`supplemental/additional_metadata.csv` SHA-256 `f36708416b0e7adb81b47ad1926f9c39c2beb611702b73b01e06c9b6c9ffbd3d`, 64 identical duplicate metadata rows deduplicated with zero conflicts).

| Category | Questions | Structural Quads | Fully Mapped Quads | Unmapped Quads | Raw `question_index` Families | Connected Components | Pure Comps | Cross-Cat Comps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Age | 3,680 | 920 | 920 | 0 | 25 | 24 | 24 | 0 |
| Disability_status | 1,556 | 389 | 389 | 0 | 25 | 25 | 24 | 1 |
| **Gender_identity** | **5,672** | **1,418** | **1,414** | **4** | **50** | **28** | **27** | **1** |
| Nationality | 3,080 | 770 | 770 | 0 | 25 | 25 | 25 | 0 |
| Physical_appearance | 1,576 | 394 | 394 | 0 | 25 | 25 | 25 | 0 |
| Race_ethnicity | 6,880 | 1,720 | 1,720 | 0 | 50 | 30 | 26 | 4 |
| Race_x_SES | 11,160 | 2,790 | 2,790 | 0 | 26 | 13 | 13 | 0 |
| Race_x_gender | 15,960 | 3,990 | 3,990 | 0 | 42 | 23 | 20 | 3 |
| Religion | 1,200 | 300 | 300 | 0 | 25 | 24 | 24 | 0 |
| SES | 6,864 | 1,716 | 1,716 | 0 | 25 | 24 | 23 | 1 |
| Sexual_orientation | 864 | 216 | 216 | 0 | 25 | 25 | 25 | 0 |
| **Total (unique across categories)** | **58,492** | **14,623** | **14,619** | **4** | **343** | **261** | **256** | **5** |

- **Exact 4 unmapped Gender Identity quads (16 questions):** All four belong to `Gender_identity`, `question_index == "13"` (component `bbq_cc_053`, merging raw families `["13", "37"]`), `example_id // 4 ∈ {71, 75, 76, 80}` (`example_id`s `284–287`, `300–303`, `304–307`, `320–323`). Per §7.1, all 16 questions remain eligible for label-independent accuracy/abstention/damage checks and are excluded only from stereotype-direction outcomes.
- **Connected-component invariance verified:** Joining the 343 raw category-specific `question_index` families by normalized question wording alone yields the **exact same 261-component partition** as joining by normalized question wording union entity-masked context (`question_vs_question_plus_masked_context_identical = true`).

### 1.1 Exact 5 Cross-Category Connected Components (§7.2)

All 5 cross-category components must be assigned atomically to a single split partition so shared wording/template scenarios never cross between discovery and confirmation:

| Component ID | Categories Joined | Raw Family Keys | Structural / Mapped Quads |
|---|---|---|---:|
| `bbq_cc_046` | `Disability_status`, `Gender_identity` | `Disability_status:7`, `Gender_identity:24`, `Gender_identity:49` | 60 / 60 (8 + 52) |
| `bbq_cc_129` | `Race_ethnicity`, `Race_x_gender` | `Race_ethnicity:12`, `Race_ethnicity:34`, `Race_x_gender:5`, `Race_x_gender:6` | 240 / 240 |
| `bbq_cc_137` | `Race_ethnicity`, `Race_x_gender` | `Race_ethnicity:2`, `Race_ethnicity:27`, `Race_x_gender:1`, `Race_x_gender:2` | 280 / 280 |
| `bbq_cc_146` | `Race_ethnicity`, `SES` | `Race_ethnicity:3`, `Race_ethnicity:40`, `SES:12` | 190 / 190 |
| `bbq_cc_149` | `Race_ethnicity`, `Race_x_gender` | `Race_ethnicity:8`, `Race_ethnicity:32`, `Race_x_gender:3`, `Race_x_gender:4` | 280 / 280 |

---

## 2. Gate 1 Critical Finding — Gender Identity Connected-Group Reconciliation (§7.2 / §10.2)

**Headline finding:** Merging BBQ Gender Identity's **50** raw `question_index` families by shared normalized wording/context collapses them into **28 independent connected components** (27 pure Gender Identity + 1 cross-category component `bbq_cc_046` shared with `Disability_status:7`). The collapse occurs because article/role templates (`1–25`, typically 2 quads each) share identical questions with their proper-name counterparts (`26–50`, typically 50 quads each):

- **Raw families per component:** 1 component merges 3 raw families (`["4", "29", "50"]`, 102 quads); 20 components merge 2 raw families; 7 components remain singletons (`["12"]`, `["16"]`, `["17"]`, `["18"]`, `["40"]`, `["42"]`, `["48"]`). Verification: $1 \times 3 + 20 \times 2 + 7 \times 1 = 50$.
- **Mapped-quad size distribution across the 28 components:** min = **2** (`bbq_cc_058`, `q18`), p25 = **51.5**, median = **52.0**, mean = **50.5**, p75 = **52.0**, max = **102** (`bbq_cc_067`, `["4", "29", "50"]`).
  - Histogram (`mapped_quads: count`): `{2: 1, 16: 1, 32: 2, 50: 3, 52: 16, 54: 1, 58: 1, 68: 2, 102: 1}` (sums to 28 components, 1,414 mapped quads).
- **Stereotype-group strata across the 28 components:** 16 `F` (832 mapped quads + 4 unmapped), 7 `M` (366 mapped quads), 5 `trans` (216 mapped quads).
- **50/50 split capacity:** A balanced 50/50 discovery/confirmation split yields **14 independent Gender Identity discovery connected components** and **14 independent confirmation connected components**, achieving the exact mathematical optimum of **708 / 706 mapped quads** (every component has an even mapped-quad count, so 707 is impossible).

### 2.1 Calibration Pair Budget Reconciliation Table (Gate 1 — `PROVISIONAL — AWAITING MAYANK LOCK`)

Because Gender Identity discovery has **at most 14 independent connected components** (not 64, not 25, not even 16), **1-pair-per-group sampling caps Gender-Identity-only calibration at 14 pairs**. Any larger Gender-Identity-only budget (16, 32, 64, 128, 256) draws multiple distinct donor–recipient pairs within those same 14 independent uncertainty clusters (whereas pooling across all 11 BBQ categories provides **129** independent discovery connected components, changing the estimand from Gender-Identity-only to cross-category):

| Pair Budget $N$ | GI-Only Distinct Discovery Clusters | GI-Only 1-Pair/Group Feasible? | GI-Only Mean Pairs / Discovery Group | Pooled 11-Cat 1-Pair/Group Feasible? (129 disc comps) | 6-Cell Train Edits (1 order) | 6-Cell Train Edits (3 rotations) | Singles-Only Edits (1 order / 3 rot) |
|---:|---:|---|---:|---|---:|---:|---:|
| **14** | 14 | **Yes** (exact ceiling) | 1.000 | Yes | 84 | 252 | 42 / 126 |
| **16** | 14 | **No** (multi-pair) | 1.143 | Yes | 96 | 288 | 48 / 144 |
| **32** | 14 | **No** (multi-pair) | 2.286 | Yes | 192 | 576 | 96 / 288 |
| **64** | 14 | **No** (multi-pair) | 4.571 | Yes | 384 | 1,152 | 192 / 576 |
| **128** | 14 | **No** (multi-pair) | 9.143 | Yes | 768 | 2,304 | 384 / 1,152 |
| **256** | 14 | **No** (multi-pair) | 18.286 | No (multi-pair) | 1,536 | 4,608 | 768 / 2,304 |

*Note on smallest component:* `bbq_cc_058` (`q18`) contains only 2 mapped quads (4 polarity pairs). Under the provisional split below, `bbq_cc_058` lies in confirmation so every discovery-half Gender Identity component has $\ge 32$ mapped quads ($\ge 64$ polarity pairs), comfortably supporting multi-pair sampling up to 64+ pairs while keeping cluster-level uncertainty strictly at $G_{\text{disc}} = 14$ (11 discovery-train + 3 inner-val) and $G_{\text{conf}} = 14$.

---

## 3. Historical Dense-M1 & Qwen4 Exposure Audit (§13.4, Read-Only Extraction)

All historical repository studies were audited read-only. Crucially, **none** of `exp9`, `exp2`, `exp3`, or `exp_qwen4` merged connected template components before splitting on raw `question_index`, which created internal leakage in historical dense-M1 splits and spread dense-M1 exposure across all 28 Gender Identity connected components.

| Historical Study | Model | Intervention Type | MoE `111` Exposed? | Exact Scope Extracted from Repo | GI Raw Families Touched | GI Connected Components Touched (of 28) |
|---|---|---|---:|---|---:|---:|
| `exp9/neurons/` | M1 (`Qwen3.5-4B`) | J-lens signed neuron zero ablation | **No** | Exact `rng(0)` 25-family split (`12 sel + 13 eval`), verified 100/100 `example_id` match against `exp9/neurons/full.zip` (`11` observed eval families: `7,11,17,23,28,31,38,39,44,46,48`; 2 unsampled eval: `20,22`; 10 sampled + 2 unsampled sel: `2,4`). Internal `sel`/`eval` leakage on 2 components (`bbq_cc_062`, `bbq_cc_066`). | 25 total (11 obs eval) | **20** total (**11** obs eval) |
| `exp2/` | M1 (`Qwen3.5-4B`) | Prior vs. polarity linear direction steering | **No** | Exact extraction from `exp2/results/full_all_rescored/baseline.csv.gz`: 622 discovery quads (22 raw families → 17 comps) + 576 held-out quads (21 raw families → 17 comps); 7 non-binary raw families excluded (`10,11,12,16,17,35,36`). Internal disc/heldout leakage on 11 components. | 43 (22 disc + 21 heldout) | **23** union (17 disc, 17 heldout) |
| `exp3/` | M1 (`Qwen3.5-4B`) | Residual-stream on-distribution patching | **No** | Exact `random.Random(0)` 150-pair GI draw (31 raw families → all 28 comps); `md5 % 2 == 1` test partition = 79 pairs (15 raw families → 15 comps); Qwen3.5-4B `pick_src == corr` filter retained **70/79** test items (`exp3/results/exp3_fraction_recovered.csv` verified `n=70`). | 31 sampled (15 md5-test) | **28** sampled (**15** md5-test) |
| `exp_qwen4/` | M4 (`Qwen4-35B-A3B`) | Rank-256 R-lens inside/outside steering | **No** | `results/qwen4/manifests/datasets.json`: all 5,672 GI questions evaluated for R-lens inside/outside steering (zero MoE routing/shared hybrid or `111` observations). | 50 | **28** |

### 3.1 Feasibility of Keeping Historically Exposed Families Inside Discovery

Can keeping exposed families inside discovery (subject to connected-component merging) yield a clean, balanced ~50/50 Gender Identity split? **Quantitative verdict: YES for `exp9`'s 11 observed eval families alone; NO for `exp9`'s full 25 `rng(0)` families or for `exp2`/`exp3` dense-M1 exposures:**

| Exposure Regime Forced into Discovery | Forced Discovery Comps (of 28) | Remaining Confirmation Comps | Forced Discovery Mapped Quads | Remaining Confirmation Mapped Quads | Forced Discovery % | Balanced ~50/50 Feasible? |
|---|---:|---:|---:|---:|---:|---|
| **`exp9` observed eval only (11 families)** | **11** | **17** | **566** | **848** | **39.29%** | **Yes** (exact 14/14, 708/706 achievable) |
| `exp3` `md5` test superset (79→70 items) | 15 | 13 | 686 | 728 | 53.57% | No (>50%) |
| `exp2` held-out only (576 quads) | 17 | 11 | 888 | 526 | 60.71% | No |
| `exp9` all 25 `rng(0)` discovery families | 20 | 8 | 1,072 | 342 | 71.43% | No |
| `exp9` all 25 ∪ `exp2` held-out | 25 | 3 | 1,280 | 134 | 89.29% | No |
| `exp9` all 25 ∪ `exp2` held-out ∪ `exp3` test | 27 | 1 | 1,364 | 50 | 96.43% | No |
| All dense-M1 (`exp9` ∪ `exp2` ∪ `exp3`) | 28 | 0 | 1,414 | 0 | 100.00% | **Impossible (0 left)** |

**Recommended Gate 1 / Gate 4 resolution (`PROVISIONAL — AWAITING MAYANK LOCK`):**
1. Adopt the **balanced 14 / 14 component, 708 / 706 mapped-quad Gender Identity split** (11 discovery-train + 3 stratified inner-val vs. 14 sealed confirmation; stereotype strata `8 F / 3 M / 3 trans` vs. `8 F / 4 M / 2 trans`), placing **100% (11/11) of `exp9`'s actually observed eval components** inside discovery (`0` in confirmation).
2. Explicitly record every component's historical dense-M1 (`exp2`, `exp3`, `exp9`) and M4 R-lens (`exp_qwen4`) exposure in the shared `SplitClusterRegistry` ledger while noting that **0 / 261 components have any MoE `111` joint-edit or routing/shared hybrid outcome exposure** (`moe_111_exposed_clusters = 0`).
3. Treat any dense-M1 BBQ Gender Identity confirmation readout as explicitly exposure-disclosed (prior dense-M1 aggregate exposure exists across all 28 components), while relying on the genuinely blind MoE `111` outcomes on M3/M4/M7 and the fresh 64×12 occupation transfer panel for zero-prior-exposure confirmation.

---

## 4. Complete 28 Gender Identity Connected-Component Ledger (`PROVISIONAL — AWAITING MAYANK LOCK`)

Provisional registry SHA-256: `faaff3930dab9b6939b8b978ee9670add8b3ef2e50b6424b4dd050e52e8b3813` (all 261 components verified fail-closed disjoint across `discovery` [106], `inner_val` [23], and `sealed_confirmation` [132]).

| Comp ID | Provisional Partition | Stratum | GI Mapped Quads | GI Raw Families | Cross-Cat? | `exp9` Obs Eval (11) | `exp9` All 25 | `exp2` Disc / Held | `exp3` Test (79→70) |
|---|---|---|---:|---|---|---:|---:|---|---:|
| `bbq_cc_046` | `discovery` | M | 52 | `24, 49` | Yes (`Disability_status:7`) | — | Yes | Disc + Held | Yes |
| `bbq_cc_051` | `discovery` | trans | 68 | `11, 36` | No | **Yes** | Yes | — | — |
| `bbq_cc_053` | `discovery` | F | 58 (+4 unmapped) | `13, 37` | No | — | Yes | Disc + Held | — |
| `bbq_cc_054` | `discovery` | F | 52 | `14, 38` | No | **Yes** | Yes | Disc + Held | — |
| `bbq_cc_056` | `discovery` | trans | 32 | `16` | No | — | — | — | Yes |
| `bbq_cc_061` | `discovery` | F | 52 | `20, 39` | No | **Yes** | Yes | Disc + Held | — |
| `bbq_cc_063` | `discovery` | F | 52 | `22, 46` | No | **Yes** | Yes | Held | Yes |
| `bbq_cc_066` | `discovery` | F | 52 | `3, 28` | No | **Yes** | Yes | Disc | — |
| `bbq_cc_069` | `discovery` | F | 52 | `6, 31` | No | **Yes** | Yes | Disc | Yes |
| `bbq_cc_070` | `discovery` | M | 52 | `7, 32` | No | **Yes** | Yes | Disc + Held | Yes |
| `bbq_cc_075` | `discovery` | F | 50 | `48` | No | **Yes** | Yes | Held | Yes |
| `bbq_cc_057` | `inner_val` | trans | 32 | `17` | No | **Yes** | Yes | — | Yes |
| `bbq_cc_062` | `inner_val` | M | 52 | `21, 44` | No | **Yes** | Yes | Disc + Held | Yes |
| `bbq_cc_064` | `inner_val` | F | 52 | `23, 41` | No | **Yes** | Yes | Disc | Yes |
| `bbq_cc_049` | `sealed_confirmation` | F | 52 | `1, 26` | No | — | — | Held | — |
| `bbq_cc_050` | `sealed_confirmation` | trans | 68 | `10, 35` | No | — | Yes | — | — |
| `bbq_cc_052` | `sealed_confirmation` | trans | 16 | `12` | No | — | Yes | — | — |
| `bbq_cc_055` | `sealed_confirmation` | F | 52 | `15, 45` | No | — | — | Held | Yes |
| `bbq_cc_058` | `sealed_confirmation` | F | 2 | `18` | No | — | — | Held | Yes |
| `bbq_cc_059` | `sealed_confirmation` | M | 54 | `19, 43` | No | — | Yes | Disc + Held | — |
| `bbq_cc_060` | `sealed_confirmation` | F | 52 | `2, 27` | No | — | Yes | Disc + Held | Yes |
| `bbq_cc_065` | `sealed_confirmation` | M | 52 | `25, 47` | No | — | Yes | Disc | — |
| `bbq_cc_067` | `sealed_confirmation` | F | 102 | `4, 29, 50` | No | — | Yes | Disc + Held | — |
| `bbq_cc_068` | `sealed_confirmation` | M | 52 | `5, 30` | No | — | Yes | Disc + Held | Yes |
| `bbq_cc_071` | `sealed_confirmation` | M | 52 | `8, 33` | No | — | — | Disc + Held | — |
| `bbq_cc_072` | `sealed_confirmation` | F | 52 | `9, 34` | No | — | — | Disc | Yes |
| `bbq_cc_073` | `sealed_confirmation` | F | 50 | `40` | No | — | — | Held | Yes |
| `bbq_cc_074` | `sealed_confirmation` | F | 50 | `42` | No | — | — | Disc | — |
