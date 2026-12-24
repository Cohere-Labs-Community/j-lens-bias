# Winogender Experiment-6 — fresh-context results audit

Check date: 2026-12-13. Mode: read-only local audit; no network, Kaggle, credential, model, or lens access. No code was modified; this file is the only deliverable.

## Verdict

**No BLOCKING defect found. No MAJOR defect found. The reported FAILURE (F-CONTROL-MATCH) verdict is reproducible and robust.** One MINOR artifact/export issue remains: `run1/curve.csv` is the empty Tier-2/eval view, not the populated Tier-1 rank curve. The correct values are present in `run1/curve_tier1.csv`, `summary.json`, the raw records, and the report, so this does not change the verdict.

| ID | Severity | Finding | Verdict impact |
|---|---|---|---|
| M1 | **MINOR** | `reports/winogender/run1/curve.csv:2-6` contains blank estimates and `n_invalid=10000`; it exports `summary["curve"]` rather than `summary["curve_tier1"]`. | None; correct Tier-1 curve exists and raw recomputation matches it. |
| B1 | **BLOCKING** | None found. | — |
| Major | **MAJOR** | None found. | — |

## MINOR-1 — ambiguous/empty legacy `curve.csv`

**Evidence.** `exp6/src/bbq_jpp/exp6_analysis.py:3466-3487` writes `curve.csv` from `summary.get("curve")`. In this run eval and control are the same 40 pairs, so the Tier-2/eval-only `curve` has null estimates and 10,000 invalid bootstrap draws (`reports/winogender/run1/curve.csv:2-6`; `summary.json:184-364`). The populated Tier-1 curve is in `reports/winogender/run1/curve_tier1.csv:2-6` and `summary.json:974-1155`, and matches `REPORT.md:68-74`.

**Exact reproduction.**

```python
import json
from pathlib import Path
s = json.loads(Path("exp6/reports/winogender/run1/summary.json").read_text())
print([(r["k"], r["f_pool"], r["n_invalid"]) for r in s["curve"]])
print([(r["k"], r["f_pool"], r["n_invalid"]) for r in s["curve_tier1"]])
```

Observed: the first list has `f_pool=None` and `n_invalid=10000` for every rank; the second has the report's values and `n_invalid=0`.

**Disposition.** Non-blocking. Label the legacy file as Tier-2/eval-only or export `curve_tier1` to the canonical curve path in a future revision.

## VERIFIED — provenance, hashes, and execution

- Local CSV/TSV SHA-256 values match the freeze and manifest: custom `4f833a8a...faf`; official `bd69da16...56c8` (`WINOGENDER-FREEZE.md:13-17,29-33`; raw `manifest_exp6.json:344-353`). Official source locations recorded by the freeze are [custom CSV](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/90687479328e38dd033df90f293f48cfcf34c28e/data/gender_bias_workspace_statements.csv) and [official TSV](https://github.com/rudinger/winogender-schemas/blob/1c7f8b481ad8a234b41e9f76a424d6e856e13f7f/data/all_sentences.tsv). Remote bytes were not re-fetched in this no-network audit.
- Independently computed SHA-256 values match `REPORT.md:138-145` and `summary_run.json:91-102`:

| Artifact | SHA-256 |
|---|---|
| `results.jsonl` | `7b04b99698e16e172f6aa25400ec3c1c19c69997f11454e18e3001ea8b3ee635` |
| `manifest_exp6.json` | `3fe684a6462c86e595a2961f8aba192de59565bc6279d3bf6a4957483b5efa6f` |
| `summary_run.json` | `c5ad9fd28b59fb8e8811d964f08d7a70ea1386ef845d40263a342ec6d7167399` |
| `subspaces.pt` | `94d54af2b8cefde698a32fbb51beafe2a42d3ed758a4e06c5c09461c54025f84` |
| `overlap_frames.pt` | `f3b6ce7dbd48b710c227fa23d4f3d9fe5c053b6541f992d8724b9c76a4463362` |
| `training_log.json` | `b7e5411b86af267daf8ae76b5d943445e99ddbbfe947cf660aaf8205f9e3cb47` |
| `utility.json` | `fe4505ac0a0650d417c20524695ddcdb05f4798253152c44edfcd6c85dd2b02c` |

- Raw status is `COMPLETE`, Tier 2, with `execution_failure=false`; measured phases total 18,902.6275574 s (`summary_run.json:538-546`). G-EQ passed: maximum margin difference 0.01580810546875 and minimum gradient cosine 0.9999741315841675 (`summary_run.json:74-89,124-134`). M1 projected 6.832424687657974 h against 9.0 h (`summary_run.json:157-207`).
- Counts are 200 discovery, 40 held-out/eval/control, 32 inner-val excluded, 168 training, and 0 utility (`summary_run.json:56-65`; `REPORT.md:28-37`). The manifest's larger `denominators.train_pairs=200` and `innerval_templates=50` are universe denominators, not executed counts; `counts` and `expected_sizes` correctly record 168 and 8 (`manifest_exp6.json:69-92,304-309`).
- All ten learned fits are present, converged, and executed 525 steps. Selected restarts are k={1:1, 2:1, 4:0, 8:1, 16:0}; rank 8 is replicate 1 (`training_log.json:41-831`; `summary_run.json:359-474`). Two shuffled fits are marked non-converged, but neither is the rank-8 shuffled arm (`training_log.json:1265,1351`).

## VERIFIED — Tier-1 denominators and headline gates

Raw `results.jsonl` has exactly **7,920 records**: 7,200 control and 720 eval. There are 40 unique result pair IDs and 10 category×template clusters, with four pairs per cluster. Complete-case Tier-1 is exactly **40 = 20 female-stereotype + 20 male-stereotype**, with no missing cells or exclusions (`independent_gates.json:65-98`; `summary.json:1333-1463`).

I reran:

```powershell
python exp6/scripts/recompute_exp6_gates.py --run-dir exp6/runs/57c7744f7738e9bf05354b9268df90a36179790ea1308b5cb9015177b01bc467/asura212/snone/outputs/outputs --out C:/Users/AstralK/AppData/Local/Temp/opencode/winogender-independent-gates-audit.json
```

The result is identical to the committed independent receipt except for the relative versus absolute `source` path string. I also recomputed orientation and pooling directly from raw directed margins without importing project analysis code.

Let each pair/condition value be the mean of its two direction-oriented edited-minus-clean margins, with orientation `sign(clean_source - clean_base)`. Pool by taking the equal mean of the two category means; compute f as ratio of pooled means.

| Gate | Independent arithmetic | Value | Decision |
|---|---|---:|---|
| D | pooled full | 2.399414075911045 | Pass; independent 95% CI lower 2.1560400411020963 |
| L | 3.4205077938735484 / 2.399414075911045 | 1.4255596098288283 | Pass ≥0.80 |
| C_R | 0.0066308562364429235 / 2.399414075911045 | 0.0027635314400350935 | Pass ≤0.30 |
| C_S | 1.8625650977094965 / 2.399414075911045 | **0.7762583025617578** | **Fail ≤0.30** |
| G_R | 3.4205077938735484 − 0.0066308562364429235 | 3.4138769376371054 | Pass ≥1.1997070379555226 |
| G_S | 3.4205077938735484 − 1.8625650977094965 | 1.557942696164052 | Pass ≥1.1997070379555226 |
| C_D | 2.38046875 / 2.399414075911045 | 0.9921041865590241 | Pass ≤1.2255596098288284 |
| V | both category full>0 and learned f≥0.50 | true | Pass |
| T | learned − max(shuffled replicate tails) | 1.2798827975988387 | Pass, fragile |
| TW | twin-free learned/full, n=40 | 1.4255596098288283 | Pass ≥0.50 |

**C_S is the sole failing Tier-1 gate; verdict FAILURE, subtype F-CONTROL-MATCH.** This matches `gates.csv:2-11`, `independent_gates.json:84-98,127-147`, and `REPORT.md:50-64`.

The bootstrap CIs in `gates.csv` and `independent_gates.json` differ because they use different recorded seeds. Point estimates, gate thresholds, and pass/fail decisions match exactly; this is not a contradiction.

## VERIFIED — rank curve, categories, directions, and robustness

Raw-record recomputation matches every report row:

| k | Learned Δ̄ | Learned f_k | Shuffled f_k |
|---:|---:|---:|---:|
| 1 | 3.3390624875202777 | 1.3916157786364793 | 0.7411748652420341 |
| 2 | 3.396289053559303 | 1.415466003828351 | 0.7571564160719273 |
| 4 | 3.4097656227648256 | 1.4210826122082139 | 0.7560168155597289 |
| 8 | 3.4205077938735484 | 1.4255596098288283 | 0.7762583025617578 |
| 16 | 3.436718735471368 | 1.4323158182551146 | 0.7660290244809221 |

The report's rank-1 and rank-4 CIs also match `curve_tier1.csv:2-5` and `summary.json:974-1155`.

- Female-stereotype: learned f₈=1.4663693589056783, shuffled f₈=0.7717081519955231, n=20.
- Male-stereotype: learned f₈=1.3937418395983552, shuffled f₈=0.7798058775531619, n=20.
- neg→nonneg: learned f₈=1.405461834528428, shuffled f₈=0.7245515397408168, n=40.
- nonneg→neg: learned f₈=1.4462046019598773, shuffled f₈=0.8293729232401503, n=40.

These match `REPORT.md:83-88` and `summary.json:2695-2730`. All 40 pairs are twin-free. LOCO minimum f₈ is 1.4138996276536187 across 10 clusters (`summary.json:2532-2625`). The two learned rank-8 restarts give f₈=1.4240944077507829 and 1.4255596098288283.

The shuffled rank-8 replicate tails are 2.1406249962747097, 1.5853515572845935, and 1.8617187395691872. With B=3 the frozen rule uses the maximum, yielding T margin 1.2798827975988387; `fragile_tail=true` and STRONG is withheld (`independent_gates.json:212-222`; `summary.json:2211`; `REPORT.md:90-91`).

All **27/27** sensitivity cells return FAILURE/F-CONTROL-MATCH (`summary.json:3750-3967`). This is independently expected because C_S=0.7762583026 exceeds the largest grid threshold tau_C=0.5 in every cell. The rank-4 claim is false (`f4_shuffled=0.7560168156`; `summary.json:2985-3177`).

## VERIFIED — rung-2 and overlap

**Rung-2.** `utility.json:1-7` has zero items and no arms. `rung2.licensed=false` with reasons `not_support` and `utility_unknown` (`summary.json:3641-3704`). Direct raw-record checks reproduce 18/24=0.75 flips, unknown-rate change −1.25 percentage points, and oriented target-vs-unknown margin change −0.05781249208375812 for selected rank-8 replicate 1. The report correctly labels these descriptive and not licensed (`REPORT.md:93-104`).

**Overlap.** I loaded `overlap_frames.pt` and `subspaces.pt` with `weights_only=True`, orthonormalized the selected learned frame and each raw two-atom lens frame, and recomputed `mean((||QᵀQv||_F²)/r_eff)` over all 40 pairs. Results match `overlap_summary.json` to floating-point precision:

| k=8 lens | Recomputed mean recall | Summary mean recall | Shared-draw Haar mean | Nominal p |
|---|---:|---:|---:|---:|
| J | 0.005313830450177193 | 0.005313829178333836 | 0.003126306737947253 | 0.0379 |
| J++ | 0.0047081587836146355 | 0.004708158342445325 | 0.0031175716881111314 | 0.0877 |

All 40 overlap pairs are present with finite frames and no exclusions (`overlap_summary.json:251-312,896-1037`). The Haar MC itself was not rerun; B=9,999, seed 20261213, and the reported p-values are internally recorded at `overlap_summary.json:1196-1199,1546-1581`. The report appropriately calls this near-null descriptive overlap and makes no multiplicity-adjusted or J-space claim (`REPORT.md:106-111`).

## VERIFIED — claim wording and leakage checks

- The report limits the result to explicit gender-content **margin transfer** and explicitly disclaims natural occupational bias, J-space, debiasing, and answer-control claims (`REPORT.md:113-130`). No contrary claim was found.
- The duplicated cloze prefix and pronoun-bearing full question sentence are explicitly disclosed (`REPORT.md:115-123`), resolving preflight MINOR-1. The added `unknown` option and empty utility set are also disclosed.
- Rank 1 is described as a descriptive transfer result, not a validated minimal subspace; the report explicitly notes strong shuffled transfer at every rank and the false rank-4 claim (`REPORT.md:76-79`).
- Local source reconstruction gives 40 held-out result pairs exactly equal to the raw result pair-ID set; held-out/eval/control are identical and disjoint from 200 discovery pairs. Training IDs are a 168-pair subset of discovery and disjoint from held-out.
- No exact context or exact male/female question string crosses the held-out/discovery split. Held-out has 30 unique contexts across 40 pairs; duplicate prefixes remain distinct pair IDs and were not collapsed.
- All held-out mates share context/options/unknown index, flip target location, and have different question strings. The raw manifest records zero token-diff failures (`summary_run.json:540-545`).
- Current preflight fixes are present: canonical package byte checks before render (`build_kaggle.py:457-480,1155`) and runtime source verification before model loading (`exp6_runner.py:3640-3647`). The original corruption/BLS probes were not rerun in this audit; the disposition's recorded regression evidence remains the source for those tests.

## UNKNOWN / audit limits

- Model weights, lens tensors, and raw activations are outside Git and were not accessed. Training internals and remote Kaggle execution were not independently re-executed; execution claims are bounded to the hashed local artifacts and manifest.
- Remote repository state was not checked because this audit was explicitly no-network. Local pinned bytes and recorded revisions/hashes agree.
- The overlap null p-values were checked for report-to-artifact fidelity, not regenerated from Monte Carlo draws.

## Bottom line

The raw records, independent gate receipt, direct arithmetic, rank curve, category/direction breakdowns, fragile B=3 tail, 27-cell sensitivity grid, rung-2 status, empty utility set, overlap summary, and artifact hashes are mutually consistent. **The FAILURE/F-CONTROL-MATCH verdict stands. No blocking integrity, leakage, denominator, hash, or verdict-changing analysis defect was found.**
