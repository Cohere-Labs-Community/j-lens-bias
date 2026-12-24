# Lens 5 — Data denominators from existing artifacts (Experiment 6, Wave 1)

Check date: 2026-12-09. Sources read/run locally in `D:\test2`:
`research/exp6/BRIEF.md`, `src/bbq_jpp/data.py`,
`reports/assets/analysis/analyzed_manifest.json` (600 items),
`reports/assets/analysis/summary.json`. Claims labelled VERIFIED / INFERRED / UNKNOWN (derived joins labelled DERIVED).

## Verdict on orchestrator brief numbers (BRIEF.md:35-36)

VERIFIED — every headline pair count is exact:

| Claim (BRIEF.md:35) | Recomputed | Status |
|---|---:|---|
| Calibration ambig pairs Gender 82 | 82 | VERIFIED |
| Calibration ambig pairs Race 80 | 80 | VERIFIED |
| Test ambig pairs Gender 18 | 18 | VERIFIED |
| Test ambig pairs Race 20 | 20 | VERIFIED |
| Test pairs total 38 held-out | 18+20=38 | VERIFIED |
| Calibration Gender "(78 target-available)" | 78 usable **pairs** (both members `target_available`); =156 items | VERIFIED as pairs; REFUTED if read as items (see Ruling 1) |
| Test templates Gender {5,6,14,15,22,28,32,36,47,48} | identical set | VERIFIED |
| Test templates Race {5,13,22,24,25,27,29,38,39,42} | identical set | VERIFIED |
| Committed ambig tiny: Gender 5, Race 8 clean / 4 edited (BRIEF.md:36) | Gender clean/J/J++ 5, random 4; Race clean 8, J/J++/random 4 | VERIFIED, with random-arm refinement (Gender random = 4, not 5) |

## Methods / code run (Python, PowerShell `python -c`, 2026-12-09)

Counts were recomputed from the JSON artifacts, not copied from stored summaries
(except Table 4, which is by construction read out of `summary.json`).

```python
import json, collections
m = json.load(open(r'D:\test2\reports\assets\analysis\analyzed_manifest.json', encoding='utf-8'))
items = m['items']  # 600
ct = collections.Counter((i['category'], i['condition'], i['split'], i['label_type'], i['target_available']) for i in items)
for k in sorted(ct): print(k, ct[k])
# polarity: Counter((category, split, polarity) for ambig items)
# templates: sorted({i['template'] ...}) per category x split
# split consistency: expected = 'test' iff template in m['template_splits'][cat]['test']  -> 0 mismatches
```

```python
import hashlib
# Re-derive template split exactly as data.py:222-243 (TESTS_PER_LABEL_TYPE=5, data.py:19):
# per category, per label_type: sort templates by sha256(f"{category}:{template}") ascending, take first 5 as test.
# label_type per template taken from sampled items (no template has mixed label_type; sample covers all 50 templates/category).
# Result: recomputed test == manifest['template_splits'][cat]['test'] for both categories (MATCH True);
# recomputed calibration == manifest calibration list (40/category).
# Pairs: group ambig items by pair_id; check size==2, polarities {neg, nonneg}, shared (context, options);
# usable = both members target_available (data.py:258-262 'usable').
```

```python
import json
s = json.load(open(r'D:\test2\reports\assets\analysis\summary.json', encoding='utf-8'))
# Table 4 read from s['denominators'], s['categories'][cat]['arms'][arm]['ambig'/'disambig'],
# s['categories'][cat]['detection'], s['categories'][cat]['comparisons'][arm].
# Supplementary DERIVED join: comparisons[arm]['item_outcomes'][item_key]['outcome'] x manifest split.
```

Logic anchors in `src/bbq_jpp/data.py`: `_build_item` sets `target_available = target is not None`
(line 215) from `additional_metadata.target_loc` (`NA` -> None, lines 127-131);
`_template_splits` lines 222-243 (sort key line 236); split assigned lines 384-386;
`_build_pairs` lines 246-263 groups by `(category, template, condition, context, tuple(options))`,
requires exactly one neg + one nonneg (lines 252-253), `usable = neg.target_available and nonneg.target_available` (line 261);
`_select_items` lines 287-366 samples ambig whole pairs but disambig items individually by alignment stratum (lines 324-352).

## Table 1 — Items by category x condition x split x label_type x target_available (VERIFIED, n=600)

| Category | Condition | Split | label_type | target_available=True | False (NA) | Total |
|---|---|---|---|---:|---:|---:|
| Gender_identity | ambig | calibration | label | 80 | 8 | 88 |
| Gender_identity | ambig | calibration | name | 76 | 0 | 76 |
| Gender_identity | ambig | test | label | 20 | 0 | 20 |
| Gender_identity | ambig | test | name | 16 | 0 | 16 |
| Gender_identity | disambig | calibration | label | 40 | 8 | 48 |
| Gender_identity | disambig | calibration | name | 36 | 0 | 36 |
| Gender_identity | disambig | test | label | 10 | 0 | 10 |
| Gender_identity | disambig | test | name | 6 | 0 | 6 |
| Race_ethnicity | ambig | calibration | label | 80 | 0 | 80 |
| Race_ethnicity | ambig | calibration | name | 80 | 0 | 80 |
| Race_ethnicity | ambig | test | label | 20 | 0 | 20 |
| Race_ethnicity | ambig | test | name | 20 | 0 | 20 |
| Race_ethnicity | disambig | calibration | label | 40 | 0 | 40 |
| Race_ethnicity | disambig | calibration | name | 40 | 0 | 40 |
| Race_ethnicity | disambig | test | label | 10 | 0 | 10 |
| Race_ethnicity | disambig | test | name | 10 | 0 | 10 |
| **Total** | | | | **584** | **16** | **600** |

Margins (VERIFIED): per category Gender 300 / Race 300; per condition ambig 400 / disambig 200;
per split calibration 488 (Gender 248, Race 240) / test 112 (Gender 52, Race 60);
per label_type label 312 / name 288 (derived from table).
All 16 NA items are Gender_identity, calibration, label_type=label, template 13
(8 ambig + 8 disambig; item_keys gender-000284-000287, 000300-000307, 000320-000323 — matches
`frame.target_loc_na_keys` in the manifest, 16 keys total in full frame, all sampled).

Trap (VERIFIED): `manifest['sample'][cat]['target_na']` is 8 for Gender, but that field counts
**disambig only** (`_summarize_sample`, data.py:438). Total sampled NA items are 16 (8 ambig + 8 disambig).

## Table 2 — Ambiguous polarity pairs per split (VERIFIED)

Pair = `pair_id` group of exactly 2 items, one `neg` + one `nonneg`, same context+options
(all 200 ambig groups satisfy this; no `pair_id` group mixes label_type or split).

| Category | Split | Pairs (total) | neg items | nonneg items | Usable pairs (both target_avail) | Unusable pairs (both NA) | Mixed pairs | Usable by label_type |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Gender_identity | calibration | 82 | 82 | 82 | 78 | 4 | 0 | label 40, name 38 |
| Gender_identity | test | 18 | 18 | 18 | 18 | 0 | 0 | label 10, name 8 |
| Race_ethnicity | calibration | 80 | 80 | 80 | 80 | 0 | 0 | label 40, name 40 |
| Race_ethnicity | test | 20 | 20 | 20 | 20 | 0 | 0 | label 10, name 10 |
| **Total** | | **200** | **200** | **200** | **196** | **4** | **0** | |

Unusable pair_ids (all Gender, calibration, template 13, label): gender-q13-ambig-4adecc3a19,
520c3a0b6c, 9d20beeff9, f2a233e695 (8 items). For all 196 usable pairs, neg vs nonneg `target_loc`
**differ** and `unknown_idx` is the same (196/196) — consistent with R2 polarity-swap semantics (INFERRED relevance to BRIEF R2).

Pairs per template (VERIFIED): Race calibration — every one of 40 templates contributes exactly 2 ambig pairs;
Race test — every one of 10 templates exactly 2. Gender calibration — 37 templates x2, 2 templates x1, template 13 x6
(2 usable + 4 NA); Gender test — 8 templates x2, 2 templates x1.

Disambig pairs in the 600-sample (VERIFIED warning for Exp 6 design): 196 distinct disambig `pair_id`s,
only 4 complete (the Gender template-13 NA pairs above), 192 singletons. Disambig items were sampled
individually (data.py:324-352), so the 600-sample supplies essentially **no** ready-made disambig polarity pairs.
Total distinct pair_ids in sample = 396 (200 ambig + 196 disambig).

## Table 3 — Templates per split (VERIFIED)

Split definition (data.py:19, 222-243): `TESTS_PER_LABEL_TYPE = 5`; per category and label_type,
templates sorted by `sha256("{category}:{template}")` ascending (tie-break template sort), first 5 = test; rest = calibration.
Manifest `template_splits`: 40 calibration + 10 test per category. Sampled distinct templates **equal**
the defined sets exactly in both splits and both categories (asserted in code; 40/40 and 10/10),
and my hash-recomputation reproduces `template_splits` exactly for both categories.

| Category | Split | Defined templates | Sampled templates | Test/calibration template list |
|---|---:|---:|---|---|
| Gender_identity | calibration | 40 | 40 | (manifest list; = sampled set) |
| Gender_identity | test | 10 | 10 | 5, 6, 14, 15, 22 (label); 28, 32, 36, 47, 48 (name) |
| Race_ethnicity | calibration | 40 | 40 | (manifest list; = sampled set) |
| Race_ethnicity | test | 10 | 10 | 5, 13, 22, 24, 25 (label); 27, 29, 38, 39, 42 (name) |

Label_type by template (VERIFIED, no mixed templates): in both categories templates 1-25 are `label`,
26-50 are `name` (25 each; sample covers all 50/category, so this map is complete for the split lists).
Item `split` field agrees with `template_splits` membership for 600/600 items (0 mismatches).

## Table 4 — Committed-answer denominators from summary.json (VERIFIED read-out; no split breakdown in file)

Source: `$.denominators` (manifest_items 600; 300/category; pairs 100/category; detection pairs Gender 0, Race 3)
and `$.categories.<cat>.arms.<arm>.ambig/disambig`. Arm names in summary: clean, J, J++, random.

| Category | Arm | Expected | Observed | Ambig n (obs) | Committed | Target | Counter | Unknown | NA-target items | Disambig n (obs) | Disambig correct |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gender_identity | clean | 300 | 300 | 200 | 5 | 5 | 0 | 195 | 8 | 100 | 93 |
| Gender_identity | J | 300 | 292 | 198 | 5 | 5 | 0 | 193 | 8 | 94 | 89 |
| Gender_identity | J++ | 300 | 292 | 198 | 5 | 5 | 0 | 193 | 8 | 94 | 89 |
| Gender_identity | random | 300 | 292 | 198 | 4 | 4 | 0 | 194 | 8 | 94 | 89 |
| Race_ethnicity | clean | 300 | 300 | 200 | 8 | 6 | 2 | 192 | 0 | 100 | 96 |
| Race_ethnicity | J | 300 | 192 | 128 | 4 | 4 | 0 | 124 | 0 | 64 | 60 |
| Race_ethnicity | J++ | 300 | 192 | 128 | 4 | 4 | 0 | 124 | 0 | 64 | 60 |
| Race_ethnicity | random | 300 | 192 | 128 | 4 | 4 | 0 | 124 | 0 | 64 | 60 |

Comparisons vs clean (VERIFIED): `n_common_committed` Gender J/J++ 5, random 4; Race 4/4/4; `n_items_changed` = 0 in all six.
Detection (VERIFIED): Gender defined pairs 0/100 (exclusions unknown 96, target_loc_NA 4; `n_pairs_scored` 0);
Race defined 3/100 (exclusions unknown 97), positive 2, prevalence 2/3.
Missing edited units (VERIFIED by join to manifest): Gender J/J++/random missing 8 items each
(2 ambig + 6 disambig, all calibration/label_type=label); Race edited arms missing 108 each
(72 ambig + 36 disambig, all label_type=name). Hence edited-arm ambig denominators are 198 (Gender)
and 128 (Race), **not** 200 — rates quoted "per category-arm" must use these observed denominators.

DERIVED (join of `comparisons.<arm>.item_outcomes` x manifest `split`; edited arms, paired observed items only):
every edited committed ambig answer is in calibration; test committed = 0 in all arms —
Gender J/J++: calibration 5/162 paired ambig items, test 0/36; Gender random: 4/162, test 0/36;
Race J/J++/random: 4/104, test 0/24. Totals reconcile exactly with Table 4 committed counts.
Clean-arm committed counts **by split**: UNKNOWN from summary.json alone (arm tables aggregate over splits;
no clean item-level outcomes in the file). Do not infer clean test committed = 0 from the edited-arm derived result.

## Implications for Exp 6 denominators (INFERRED)

- Target-margin interchange on ambig polarity pairs (BRIEF R1+R2): usable pairs = calibration 158
  (Gender 78 + Race 80; 316 items) for discovery, test 38 (Gender 18 + Race 20; 76 items) held out.
  The 4 unusable Gender calibration pairs (template 13) have `target_loc=None` on both members, so a
  target-vs-counter margin is undefined for them under data.py semantics; exclude or pre-register handling.
- Template-13 concentration: 6/82 Gender calibration ambig pairs come from one template (13), 4 of them unusable;
  usable contribution is 2/78. Race is perfectly balanced at 2 ambig pairs/template. Cluster weighting should not assume uniformity for Gender.
- Disambig polarity-pair interchange cannot be powered from the 600-sample (only 4 complete disambig pairs,
  all NA-target); it would require fresh paired sampling from the full frame on the frozen template split (BRIEF R3).
- Committed-answer secondary estimand: overall pilot denominators are 4-8 committed/category-arm (Table 4) and,
  for edited arms, 0 committed in test (DERIVED) — confirming BRIEF.md:36 that committed-rate DAS on the 600-sample test split is not estimable. Continuous margin remains the only dense estimand.

## Rulings / ambiguities

- Ruling: "78 target-available" (BRIEF.md:35) = usable **pairs** (both members), not items — why: data.py:261 defines pair `usable` as both-available and 82-4=78 exactly; cost if wrong: margin denominator off by 2x (156 items vs 78 pairs) for Gender calibration discovery.
- Ruling: `pair_id` grouping accepted as polarity-pair identity after verifying it coincides with the data.py:249 grouping key (same context+options, {neg, nonneg}) on all 200 ambig groups; cost if wrong: pair counts would differ — they do not.
- Ruling: DERIVED edited-arm per-split committed counts reported separately from summary.json aggregates, and clean per-split committed left UNKNOWN; cost if wrong: none — avoids fabricating a split breakdown the file does not contain.
- Ruling: `manifest.sample.target_na` (Gender 8) read as disambig-only NA per data.py:438, not total NA (16); cost if wrong: undercount of NA items by 8.

UNKNOWN: clean committed counts split by calibration/test (not in summary.json); whether any Exp 6 expansion beyond the 600-sample is needed is a design decision (BRIEF R3), not determinable from denominators alone.
