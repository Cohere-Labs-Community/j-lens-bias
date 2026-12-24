# R3-C2 — Critical review: estimand, verdict, and statistics

Check date: 2026-12-09. Reviewer: independent statistics/estimand lens (read-only; no subagents). Repository HEAD: `7caa069da26d17dde109444a8823dc4e66fb9faf`.

Files reviewed:

- `research/exp6/SYNTHESIS-FREEZE.md` (§§1–4, 7–8)
- `research/exp6/w1-11-statistics.md`
- `research/exp6/w1-08-estimand-power.md`
- `src/bbq_jpp/exp6_analysis.py` — SHA256 `935de4ee30cbddf2b9ac707bdbac73da9badd96d8a03dd1c79d189f87fa9e1bb`
- `tests/test_exp6_analysis.py` — SHA256 `fd772312b1223239a541a8b82405c17fa6af57944beff4dee9002d2a0d67b56d`
- Supporting producer check only: `src/bbq_jpp/exp6_runner.py:450-451,495-513` confirms that `margin_fixed` really is the unmodified pair-fixed letter margin, not an already oriented effect.

## Verdict

**BLOCKING — do not use this implementation for held-out scoring or any SUPPORT/STRONG claim.** The directed-effect transformation changes the frozen estimand rather than merely choosing its sign convention. A synthetic fixture with true fixed-coordinate `Δ_full = 0` is reported as `Δ_full = 3`, yielding **SUPPORT + STRONG** where the frozen rule requires **F-UNTESTABLE**. There is also a fail-open subset/category path that permits SUPPORT without control labels or without both categories. The existing 29 tests pass, but their record builder embeds the same sign transformation, so they cannot detect the primary estimand error.

Evidence labels below: **VERIFIED** = reproduced from code/tests or executed locally; **INFERRED** = consequence of the cited rule/code; **UNKNOWN** = cannot be established without held-out artifacts.

## Findings

### BLOCKING B1 — Per-directed clean-gap sign multiplication changes the frozen estimand

**Locations:** `src/bbq_jpp/exp6_analysis.py:345-350`; self-confirming test oracle `tests/test_exp6_analysis.py:53-59,153-185`.

The frozen fixed-coordinate effect is `δ = F_edited − F_clean` in both directions, with `F = logp(neg target X) − logp(counter Y)`; pair `Δ = (δ_neg←nonneg + δ_nonneg←neg)/2` (`SYNTHESIS-FREEZE.md:8`; `w1-08-estimand-power.md:67-73`). The implementation instead computes

```
sgn = sign(F_clean(source) − F_clean(base))
delta_dir = sgn * (F_edited − F_clean(base))
```

This is not the frozen identity. Under perfect source transfer, the frozen directed effects are `g = F_clean(source) − F_clean(base)` and `−g`; their pair mean is **zero**, regardless of the clean polarity gap. The implementation returns `|g|` and `|g|`, hence pair `|g|`. It therefore converts clean polarity asymmetry into apparent interchange efficacy and destroys the required negative/inconclusive outcomes. The producer emits raw `F` (`exp6_runner.py:450-451,507`), so there is no upstream pre-orientation that could rescue this formula.

**VERIFIED counterexample using the existing orientation fixture** (`tests/test_exp6_analysis.py:157-171`): clean `F_neg = 1`, `F_nonneg = −1`; edited `F_neg = −1.5`, `F_nonneg = 0.5`.

- Frozen `δ_neg = −1.5 − 1 = −2.5`; frozen `δ_nonneg = 0.5 − (−1) = 1.5`; frozen pair `Δ = −0.5`.
- Code reports pair `Δ = +2.0` (the test explicitly asserts this incorrect value).

**VERIFIED verdict-level counterexample:** the same `make_dataset` shape with `clean_neg=1`, `clean_nonneg=−2`, full edited margins equal to source clean margins (`F_neg=−2`, `F_nonneg=1`) has true frozen `Δ_full = (−3 + 3)/2 = 0`. The code reports `D.value = 3.0`, `verdict = SUPPORT`, `strong = True`. Correct frozen outcome: D fails and subtype is F-UNTESTABLE. The test helper manufactures these source-transfer margins through its own `sgn` multiplication (`tests/test_exp6_analysis.py:90-93`), masking the defect.

**Required correction:** compute raw fixed-coordinate changes in both directions and average them without a clean-gap sign factor. Anchor tests to explicit `F` values and the algebra in `w1-08:69-73`, including a perfect-transfer pair whose frozen full effect is zero and a negative full effect. Re-audit all fixtures currently generated through `_edited_margin`.

### BLOCKING B2 — Missing subset labels and missing categories fail open instead of failing closed

**Locations:** `src/bbq_jpp/exp6_analysis.py:37-43,225-228,326-329,377,474-479,979-995,1127,1282-1285`.

The freeze defines a 256-pair eval frame, a nested 128-pair control frame, and V over **both** Gender and Race (`SYNTHESIS-FREEZE.md:10,16,31,36`). The implementation treats every pair as eval, permits absent subset labels, silently substitutes all eval pairs when no control labels exist, and applies V only to whichever category strings happen to be present.

**VERIFIED probes:**

1. `make_dataset()` with every `subset` changed to `"eval"`: `n_pairs_control = 8`, `control_subset_fallback = True`, `verdict = SUPPORT`, `strong = True`. No control subset exists, yet all control gates pass on the fallback data.
2. `make_dataset()` filtered to Gender only: `verdict = SUPPORT`, `strong = True`; V's per-category map contains only Gender. Race is never checked.

**Required correction:** require explicit eval membership and a nonempty explicitly labelled nested control subset; never silently change the control estimand. Validate the frozen category frame (Gender and Race) and expected pair/cluster counts against the manifest, or at minimum fail closed when either category is absent. If an execution-loss diagnostic is needed, keep it separate from the frozen verdict path.

### MAJOR M1 — Frozen paired-gap requirements are computed but excluded from SUPPORT

**Locations:** `src/bbq_jpp/exp6_analysis.py:1024-1033,1072-1105,1127`; requirement `SYNTHESIS-FREEZE.md:35`.

The freeze explicitly requires both subset-paired gaps to be at least `0.50 * Δ_full(control)`. The code reports `gap_pass` but SUPPORT uses only `D ∧ L ∧ C_R ∧ C_S ∧ V ∧ T`. The source note's justification that gaps are “implied by L∧C” (`w1-11-statistics.md:245-246`) holds only when L and controls use the same full denominator and pair set. The frozen subset deviation breaks that implication because L uses eval while C/gaps use control.

**VERIFIED probe:** per category, two control pairs with `full=2, learned8=0.6` and two eval pairs with `full=2, learned8=2.6`; controls are zero. Eval `f8L = (0.6+2.6)/2 / 2 = 0.80`, so L passes. Control gap is `0.6`, threshold is `1.0`, and `gap_pass=False`; nevertheless `verdict=SUPPORT` (STRONG is false for other reasons). Thus a result that violates the explicit frozen gap line can receive SUPPORT.

**Required correction:** either include both `gap_pass` values in SUPPORT or obtain an explicit freeze amendment removing them. Do not rely on the old same-denominator implication after the subset deviation.

### MAJOR M2 — No common complete-case pair set; each cell averages whatever is available

**Locations:** `src/bbq_jpp/exp6_analysis.py:450-465,892-918,923-948`; requirement `w1-11-statistics.md:84-89`.

The frozen primary uses one fixed complete-case pair set for clean/full/all arm×k cells, so every contrast is exactly paired and full is common. `_pooled` instead drops missing values separately for every column. D can use one pair set, L another, controls others, and paired diffs yet others. Per-cell exclusion counts are disclosed, but the estimand changes across gates and may select different pairs by outcome availability.

**Required correction:** construct and persist the primary complete-case intersection before computing any gate; report exclusions from that intersection by reason. Any available-case curve must be clearly secondary and cannot feed SUPPORT/STRONG.

### MAJOR M3 — Restart-median point is encoded, but its uncertainty is absent from STRONG inference

**Locations:** `src/bbq_jpp/exp6_analysis.py:363-396,950-1020,1129-1166`; requirement/context `SYNTHESIS-FREEZE.md:22,38`; `w1-11-statistics.md:125,176-193`.

The per-pair median over learned restarts is correctly applied before pair averaging, as amended in the freeze. However, the bootstrap conditions on that median as if it were a fixed frame effect; no restart rediscovery variability enters any CI or STRONG component. The w1-11 single-frame assumption (`w1-11:125`) does not automatically extend to a median-of-restarts estimator. With only three restarts, this is a distinct variance source, not ordinary template heterogeneity.

**Required correction:** retain the frozen median estimand, but explicitly label all inference as conditional on the realized restart medians and add a pre-specified restart/subsampling sensitivity (or withhold STRONG pending such evidence). Do not present STRONG as accounting for training/restart uncertainty.

### MAJOR M4 — Tail gate T accepts a single replicate as a meaningful q95 and can support STRONG

**Locations:** `src/bbq_jpp/exp6_analysis.py:961-974,1113-1123,1147-1166`; requirement `w1-11-statistics.md:186-193`.

The strict `learned > q95` comparison and percentile interpolation match the adopted tail definition. But there is no minimum replicate-count check or FRAGILE-TAIL handling. w1-11 explicitly says that with fewer than 10 replicates the q95 is unstable, use max, and label the tail gate FRAGILE-TAIL. The existing SUPPORT/STRONG fixture uses one random and one shuffled replicate (`tests/test_exp6_analysis.py:113-116,269-284`) and is declared STRONG; the q95 then equals the sole replicate mean.

**Required correction:** disclose/enforce the frozen replicate ladder, apply the w1-11 <10 fragility rule (or obtain a freeze amendment), and prevent a one-replicate tail comparison from being treated as strong specificity evidence.

### MAJOR M5 — Mandatory Tier-2 rank-4/Holm/disclosure output is absent

**Locations:** `src/bbq_jpp/exp6_analysis.py:1189-1273,1319-1331`; requirements `SYNTHESIS-FREEZE.md:40`; `w1-11-statistics.md:201-219,278-280`.

There is no rank-4 Tier-2 claim, no Holm family/output, no twin-question-excluded sensitivity, and the sensitivity grid has no required k=4 column. Per-template LOCO rows exist, but that is not the frozen Tier-2 package. Since no p-values are computed, Holm adjustment is currently vacuous; the missing rank-4 secondary claim and required sensitivity outputs are nevertheless substantive freeze omissions.

**Required correction:** implement the frozen Tier-2 family or explicitly defer/amend it before results are interpreted. Do not let exploratory k=4 curve values silently stand in for the missing secondary claim.

### MINOR m1 — Sensitivity cells do not recompute the full failure-subtype verdict

**Location:** `src/bbq_jpp/exp6_analysis.py:1248-1272`.

The 27-cell grid correctly varies τ_L × τ_C × floor while holding V/T fixed, and never substitutes for the frozen verdict. But non-passing cells receive only generic `"FAILURE"`, not the mechanically reassigned first-match subtype. w1-11 asks for verdicts under alternative thresholds, including the F-BORDERLINE population (`w1-11:333-338`). Add subtype and failed components per cell; include the separate k=4 column required by the freeze.

### MINOR m2 — Degeneracy disclosure is incomplete

**Location:** `src/bbq_jpp/exp6_analysis.py:584-600`.

`degenerate` is set only when CI width is exactly zero. w1-11 also requires flagging when both endpoints equal the point estimate (`w1-11:145`), and STRONG currently does not surface degeneracy as a failed strength condition. Add the point-equality check and expose it beside STRONG components.

### MINOR m3 — STRONG invalid-draw accounting omits the reported θ_0.8 gate statistic

**Location:** `src/bbq_jpp/exp6_analysis.py:1003-1009,1035-1069,1135-1143`.

The gated-statistic list includes full, L's ratio, θ_0.5, control ratios, and paired differences, but not `theta08_L8_pool`, even though L is gate-equivalent to θ_0.8 and that statistic's valid/invalid counts are reported. In ordinary finite complete-case data θ_0.8 will be defined on all draws, so this is presently a bookkeeping/completeness issue rather than a demonstrated verdict flip. Include it for consistency with “every gated statistic.”

## Hand recomputation from a test fixture

**Fixture:** `test_control_fraction_uses_control_subset_full_denominator`, `tests/test_exp6_analysis.py:331-355`. There are four control and four eval pairs, two of each per category. Every control pair has `Δ_full=1`, `Δ_random8=0.4`; every eval pair has `Δ_full=3`, `Δ_learned8=2.7`.

Recompute C_R without using implementation output:

1. Gender control means: full `1`, random `0.4`. Race control means: full `1`, random `0.4`.
2. Equal-category pooled control full: `(1 + 1)/2 = 1`.
3. Equal-category pooled control random: `(0.4 + 0.4)/2 = 0.4`.
4. `f_R8(control) = 0.4 / 1 = 0.40`.
5. Frozen C_R requires `f_R8 ≤ 0.30`; therefore **C_R fails**.

The implementation returns `C_R.value = 0.4000000000000001`, `C_R.pass = False`, `delta_full_pool = 1.0`, matching the hand calculation. As a second check, eval D is `((1+3)/2 + (1+3)/2)/2 = 2`; eval L is `((0.9+2.7)/2 + (0.9+2.7)/2)/2 = 1.8`, so `f8L = 0.9`. These match the test. This verifies the **subset denominator and ratio-of-means arithmetic**, not the directed sign transform: the fixture builder itself generates all effects through the disputed `sgn` rule (`tests/test_exp6_analysis.py:53-59,90-93`).

## Components that do match the freeze (VERIFIED by inspection/probes)

- D uses eval equal-category pooled full, floor `0.25`, and strict lower percentile-CI bound `>0` (`exp6_analysis.py:892,950-958`).
- L uses ratio-of-means at k=8 with threshold `0.80`; no per-pair ratios are used (`:899,1015`). Nonpositive point denominators return `None`, not infinity (`:468-471`).
- C_R/C_S use replicate-mean controls and control-subset full denominators (`:902-906,1017-1022`), matching the recorded subset deviation.
- V checks positive category full and category `f8L ≥ 0.30` for categories present (`:976-999`); its failure to require both frozen categories is B2.
- T uses the control subset, pooled per-replicate arm means, strict `>` against both q95 values (`:960-974`), and np's linear percentile interpolation (the test's `[0,0,0,0,10] → 8` is arithmetically consistent).
- Bootstrap resamples `(category, template)` clusters with replacement within category and forms equal-category means on shared draws (`:505-601`), matching the stratified intent for C=20. It counts nonpositive-denominator ratio draws invalid (`:612-635`).
- The sensitivity grid has exactly 27 cells with the frozen τ_L/τ_C/floor values and is not substituted into the primary verdict (`:1248-1273`).
- Failure precedence D → control/T → large-k → no-transfer → borderline is encoded at `:1173-1187`. The residual V-only case is assigned F-BORDERLINE, which is an explicit non-verbatim extension requiring orchestrator acknowledgment.

## Test status and limitations

`PYTHONPATH=src python -B -m pytest -q -p no:cacheprovider tests/test_exp6_analysis.py` → **29 passed in 6.66 s** (one third-party Pydantic/Python 3.14 warning). This is VERIFIED. It does not establish correctness: the shared fixture generator reproduces B1, no test rejects absent control labels or a missing category, and no test checks gap failure under mixed eval/control denominators. No source files were modified; this report is the only deliverable written.
