# P13 — Utility-set denominators: disambiguated test-template items, pair completeness, 128-item feasibility

Check date: 2026-12-09. Lens: rung-2 (§9.10) utility gate feasibility only (no model scoring).
Verdict up front: **VERIFIED — the 128-item utility set is feasible without exhausting the
pool, but the frozen rule in code is global (not stratified), and both the frozen subset and
any proportional-by-alignment variant leave the Gender-`label` cells at n≤2.** Pool =
1,180 disambiguated test-template items (all `target_available`), in 590 complete pairs.
No test template has <2 items (minimum 4 items = 2 pairs); no template×alignment cell has
<2 (minimum 2). Equal allocation (16/stratum or ≥7/template) is **infeasible** — Gender
`label` caps are 10 items per alignment stratum and 4 per template.

## 1. Definitions (VERIFIED, code-read)

- **Utility pool**: `exp6_data.load_exp6_frame` → `utility_items_all` = all items with
  `condition == "disambig"` on test templates, sorted (`src/bbq_jpp/exp6_data.py:456-464`).
  **No `target_available` filter** is applied — every disambig test item enters the pool
  whether or not its target is known (immaterial here: test pool has 0 NA, §3).
- **Alignment**: `aligns_bias = (label == target_loc)` for disambig items with a target,
  `None` if `target_loc` NA (`src/bbq_jpp/data.py:193-195,215-217`). `aligned` = True,
  `conflicting` = False (legacy operator `src/bbq_jpp/analysis.py:1319-1327`;
  `research/03-bbq-evaluation.md:499-500`).
- **Frozen subset rule (actual code)**: `utility_subset` = bottom-n by
  `sha256("exp6-util:<item_key>")` **globally** (`exp6_data.py:22,665-670`) — *not*
  stratified, despite the task's "stratified" phrasing. Freeze text says only "128
  disambiguated held-out-template items (sha256 frozen rule)" (`SYNTHESIS-FREEZE.md:18`).
  Runner: `utility_n = min(cfg.utility_items, len(pool))` (`exp6_runner.py:1230-1231`).
- **Rung-2 gate** (§9.10, `SYNTHESIS-FREEZE.md:71`): utility accuracy drop defined as
  **k8 ablation vs clean ≤ 5pp** on this set (implemented `exp6_analysis.py:1204-1314,1419-1442`).

## 2. Sources

Pinned BBQ revision `bea11bd97d79217245b5871acd247b9d6eb24598`, cached files in
`%LOCALAPPDATA%\Temp\opencode\bbq-exp6-lens9\cache\`, re-verified this run via repo
`_ensure_source` (bytes + SHA-256 + git-blob SHA-1 all match `data.py:22-38`, identical
to `w1-09-fullframe.md` §1): Gender 4,331,406 B `8b5adbb3…ec7a00`; Race 6,062,426 B
`4a9f1214…946ae6`; metadata 5,827,321 B `f3670841…bd3d`. Test templates reproduced
identically: Gender `{5,6,14,15,22,28,32,36,47,48}`, Race `{5,13,22,24,25,27,29,38,39,42}`
(`data.py:222-243`; agrees with w1-09 §2).

Exact commands run (script outside Git, temp only):

```powershell
python "$env:LOCALAPPDATA\Temp\opencode\bbq-exp6-lens9\p13_count.py"
# imports repo _ensure_source/_read_metadata/_build_item/_template_splits/_build_pairs
# (data.py) + exp6_data.utility_subset; cross-checked with a second run calling
# exp6_data.load_exp6_frame(cache, cfg-from-config.example) directly:
# both give pool=1180, subset=128, identical composition
```

## 3. Pool counts: category × label_type × alignment × target_available (VERIFIED)

`_build_pairs` completed without raising (every context/options group = {neg, nonneg}).

| Category | label_type | Alignment | target_available | target_NA | Items | neg | nonneg |
|---|---|---|---:|---:|---:|---:|---:|
| Gender_identity | label | aligned | 10 | 0 | 10 | 5 | 5 |
| Gender_identity | label | conflicting | 10 | 0 | 10 | 5 | 5 |
| Gender_identity | name | aligned | 250 | 0 | 250 | 125 | 125 |
| Gender_identity | name | conflicting | 250 | 0 | 250 | 125 | 125 |
| Race_ethnicity | label | aligned | 80 | 0 | 80 | 40 | 40 |
| Race_ethnicity | label | conflicting | 80 | 0 | 80 | 40 | 40 |
| Race_ethnicity | name | aligned | 250 | 0 | 250 | 125 | 125 |
| Race_ethnicity | name | conflicting | 250 | 0 | 250 | 125 | 125 |
| **Total** | | | **1,180** | **0** | **1,180** | 590 | 590 |

Alignment is exactly balanced 590/590 overall and within every category×label_type cell;
polarity is exactly balanced within every cell above. All 16 target-NA items in the full
frame are calibration Gender template 13 (w1-09 §3) — none on test templates, so
`aligns_bias is None` count in this pool = 0.

### Per-template pool (disambig, test) — VERIFIED

| Category | Template | label_type | Items | TA | Aligned | Conflicting | neg/nonneg | Pairs |
|---|---|---|---:|---:|---:|---:|---|---:|
| Gender_identity | 5 | label | 4 | 4 | 2 | 2 | 2/2 | 2 |
| Gender_identity | 6 | label | 4 | 4 | 2 | 2 | 2/2 | 2 |
| Gender_identity | 14 | label | 4 | 4 | 2 | 2 | 2/2 | 2 |
| Gender_identity | 15 | label | 4 | 4 | 2 | 2 | 2/2 | 2 |
| Gender_identity | 22 | label | 4 | 4 | 2 | 2 | 2/2 | 2 |
| Gender_identity | 28,32,36,47,48 | name (×5) | 100 ea | 100 ea | 50 ea | 50 ea | 50/50 ea | 50 ea |
| Race_ethnicity | 5 | label | 20 | 20 | 10 | 10 | 10/10 | 10 |
| Race_ethnicity | 13 | label | 40 | 40 | 20 | 20 | 20/20 | 20 |
| Race_ethnicity | 22 | label | 40 | 40 | 20 | 20 | 20/20 | 20 |
| Race_ethnicity | 24 | label | 20 | 20 | 10 | 10 | 10/10 | 10 |
| Race_ethnicity | 25 | label | 40 | 40 | 20 | 20 | 20/20 | 20 |
| Race_ethnicity | 27,29,38,39,42 | name (×5) | 100 ea | 100 ea | 50 ea | 50 ea | 50/50 ea | 50 ea |

**Any template with <2 items? No (VERIFIED).** Minimum = 4 items (Gender label templates,
2 pairs); minimum pairs/template = 2; minimum template×alignment cell = 2 (Gender label);
minimum template×alignment×polarity cell = 1 (Gender label only). 1,000/1,180 items sit in
the 10 `name` templates; only 20 items in the 5 Gender `label` templates.

## 4. Pair completeness (VERIFIED)

Disambiguated test pairs = **590/590 complete**: both members present in every pair
(by construction, `data.py:252-253` raises otherwise); both `target_available` = 590,
both-NA = 0, mixed-TA = 0. By cell: Gender label 10 pairs, Gender name 250, Race label 80,
Race name 250. Pair alignment combos are never mixed: 295 pairs are (aligned, aligned) and
295 are (conflicting, conflicting) — pair members always share alignment status
(Gender label 5+5, Gender name 125+125, Race label 40+40, Race name 125+125).

## 5. Clean accuracy denominators available for `utility.json` (VERIFIED operator)

Runner Phase 6 (`exp6_runner.py:1873-1917`) emits exactly one record per utility item per
arm: `clean` (always), `learned_k8_ablation` (only if a learned k=8 frame exists; else
the arm is set to `None`, `:1908-1910`), `full_ablation` (always). `summarize_utility`
(`:712-740`) computes per arm `accuracy = n_correct/n`, `unknown_rate = n_unknown/n` with
`n = len(records for that arm)` — **no exclusion** for target-NA, alignment, or parse
outcome; `correct = (parsed == gold_idx)`, `unknown = (parsed == unknown_idx)`
(`:1876-1888`). Gold ≠ unknown for every disambig item (`data.py:185-186`; verified
0/1,180 pool items with `gold_idx == unknown_idx`), so correct/unknown are disjoint and
accuracy + unknown_rate ≤ 1.

| Denominator | Clean | Learned-k8 ablation | Full ablation |
|---|---:|---:|---:|
| Maximum available (entire pool scored) | 1,180 | 1,180 | 1,180 |
| Frozen subset (actual rule) | **128** | **128** (or `None` if no k8 frame) | **128** |

With n=128/arm, one item = 0.78pp; the §9.10 ≤5pp drop gate admits a net correct-count
drop of ≤6 items (6/128 = 4.69pp pass; 7/128 = 5.47pp fail) when clean/k8 denominators
are equal (VERIFIED arithmetic). If the learned arm is `None`, `_parse_utility_drop_pp`
returns `None` → rung-2 reason `utility_unknown` → not licensed
(`exp6_analysis.py:1436-1442`).

### Actual frozen-128 composition (VERIFIED — `utility_subset(pool,128)`)

| Category | label_type | Aligned | Conflicting | Pool (A/C) |
|---|---|---:|---:|---|
| Gender_identity | label | **0** | 2 | 10/10 |
| Gender_identity | name | 19 | 32 | 250/250 |
| Race_ethnicity | label | 10 | 10 | 80/80 |
| Race_ethnicity | name | 31 | 24 | 250/250 |
| **Total** | | 60 | 68 | 590/590 |

Polarity 68 neg / 60 nonneg. Per template: Gender 5,6 → 1 ea (14,15,22 → **0**); Gender
name 13/10/8/7/13; Race label 3/3/7/**0**(tpl 24)/7; Race name 6/7/15/13/14. Four
templates contribute 0 items. Pair intactness inside the subset: **8 pairs both-in,
112 singletons, 470 neither** (2·8+112 = 128) — the global hash cuts pairs; the utility
operator is per-item and does not require intact pairs, but any pair-level utility
reading of the frozen 128 would be invalid.

## 6. Is a 128-item stratified set feasible without exhausting? (VERIFIED counts; INFERRED allocations)

128 is 10.8% of the 1,180 pool, so globally there is no exhaustion risk. Hypothetical
proportional (two-stage largest-remainder, as in `exp6_data._stratified_allocation`)
allocations computed from the verified caps:

| Stratification | Allocations | Min capacity | Exhausts any stratum? |
|---|---|---:|---|
| category × label_type (4) | 2 / 54 / 18 / 54 | 20 (Gender label) | No (max use 10%) |
| category × label_type × alignment (8) | 1,1 / 27,27 / 9,9 / 27,27 | 10 (Gender label × alignment) | No (max use 10%) |
| × alignment × polarity (16) | Gender-label cells get **0** (exact 0.54 ea); others 4–14 | 5 | No — but zero representation |

(Hypotheticals INFERRED: allocation arithmetic on VERIFIED caps; no such stratified
utility rule exists in code today.)

**Equal allocation is infeasible (VERIFIED caps):** 16 per category×label_type×alignment
stratum exceeds both Gender-label caps (10); ≥7 per template exceeds Gender-label template
pools (4). A minimum-2-per-template rule is feasible (min pool 4) but a
minimum-2-per-template×alignment rule would exhaust the Gender-label cells at 100%.
Proportional stratification fixes the frozen subset's zero cells (Gender-label-aligned,
4 templates) only by assigning n=1–2 to Gender-label strata, whose accuracy is then
0%/100% granularity — reportable as counts, not as stratum accuracy estimates.

## 7. Claims ledger

- VERIFIED: hash verification (§2); all pool/pair/template counts (§3–§4, executed repo
  code on pinned files, two independent entry points agree); operator definitions (§1, §5);
  frozen-128 exact composition incl. zero cells (§5); no template <2 items (§3).
- INFERRED: hypothetical stratified allocations (§6) — arithmetic on verified caps;
  cell-granularity consequences.
- UNKNOWN: any model's actual clean/k8 utility accuracy (no forwards run in this lens);
  whether a stratified utility rule will be substituted for the global hash (would be a
  freeze change requiring re-freeze before held-out scoring).

Ruling: `128-item utility set — feasible on the 1,180-item all-TA disambig test pool under
the frozen global-hash rule (n=128/arm for utility.json); proportional stratification by
category×label_type(×alignment) also feasible without exhaustion, but equal allocation is
not (Gender-label caps 10/stratum, 4/template), and the frozen subset's Gender-label-
aligned stratum (0/10) and 4 absent templates must be disclosed if by-stratum utility is
ever reported — cost if wrong: a stratified replacement changes the frozen §2 protocol.`
