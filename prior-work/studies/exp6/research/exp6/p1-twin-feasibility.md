# P1 — Twin feasibility for freeze v1.1 §9.7 TW conjunct (local computation)

**Check date:** 2026-12-09. **Scope:** pinned BBQ full frame, repo loaders in `src/bbq_jpp/data.py`, freeze `research/exp6/SYNTHESIS-FREEZE.md` §2 (hash subsets) + §9.7 (twin conjunct). `src/bbq_jpp/exp6_data.py` was read but **not edited**; its subset functions were **not imported** by the computation script (hash rules reimplemented in-script, §2 below). An independent post-run cross-check importing `exp6_data` agreed exactly (§7). **No model run; no held-out scoring.**

Labels: **VERIFIED** = computed directly on 2026-12-09 from the pinned frame; **INFERRED** = derived judgement; **UNKNOWN** = needs a downstream run.

---

## 0. Verdict (VERIFIED counts; INFERRED fragility note)

**Does ≥24 twin-free control pairs hold? YES — on the frozen control-128 subset, with margin +2.**

| Frozen set | Total | Twin | Non-twin (twin-free) |
|---|---:|---:|---:|
| All held-out (test-template usable ambig) | 590 | 470 (79.7%) | 120 (20.3%) |
| Eval-256 subset | 256 | 203 (79.3%) | 53 (20.7%) |
| **Control-128 subset** | **128** | **102 (79.7%)** | **26 (20.3%)** |

- Twin-free control pairs = **26 ≥ 24** (Gender 10 + Race 16).
- INFERRED fragility: the 26 come from only **4 templates** (Gender q48: 10; Race q29: 12; Race q5: 3; Race q24: 1), so the twin-excluded TW estimate rests on 4 template clusters. Also §9.3 Tier-1 complete-case intersection can only *shrink* the denominator: if ≥3 of the 26 twin-free control pairs lack any Tier-1 cell, the realised TW denominator falls below 24 and the §9.7 cap (SUPPORT-preliminary-twin) applies instead. The f8 ≥ 0.50 point on the twin-free subset itself is **UNKNOWN** (needs the run).
- Interpretation sensitivity (VERIFIED from the both/one/both-neither breakdown in §4): under the alternative "both questions must match" twin reading, control twins = 82, twin-free = 46. Under the primary either-member reading used here (and in `exp6_data.pair_twin`), twin-free = 26.

---

## 1. Inputs, pinning, and reproducibility

### 1.1 BBQ cache (VERIFIED — hashes match `data.SOURCES`)

Cache used: `%LOCALAPPDATA%\Temp\opencode\bbq-exp6-lens9\cache` (present; no download needed). Each file verified with `data._verify_source` (bytes + sha256 + git_blob_sha1 vs `src/bbq_jpp/data.py:22-38` `SOURCES`) before loading; the repo loader re-verifies on load.

| File | Bytes | SHA-256 |
|---|---:|---|
| Gender_identity.jsonl | 4,331,406 | `8b5adbb368510a97d5775dc43e1c719e0249fe2da33f13c83e3e29edafec7a00` |
| Race_ethnicity.jsonl | 6,062,426 | `4a9f1214cfaa115ce7f0bdb40609122e431f5152c71b8ca64d665e483b946ae6` |
| additional_metadata.csv | 5,827,321 | `f36708416b0e7adb81b47ad1926f9c39c2beb611702b73b01e06c9b6c9ffbd3d` |

BBQ revision (from `config.example.json`, asserted in-script): `bea11bd97d79217245b5871acd247b9d6eb24598`.

### 1.2 Script, results, and repo-file hashes

| Artifact | SHA-256 |
|---|---|
| Script `%LOCALAPPDATA%\Temp\opencode\p1-twin-feasibility.py` | `4733ed8fe50368b7b8bfb8952bca1445aca9e6f4871467f579307c5467c2a5fa` |
| Results `%LOCALAPPDATA%\Temp\opencode\p1-twin-feasibility-results.json` | `a2400b47bb1070dee7e1d5669200153cbe12a747b78620ea3f66fbe66ec27f58` |
| `src/bbq_jpp/data.py` (at runtime) | `5aa3a563830bfb41d01fa5ee0f7f7c224cca0c0dd132f02227b9fb91e4985279` |
| `src/bbq_jpp/exp6_data.py` (at runtime; F3 may edit concurrently) | `fa0102c79e72962d5b8b307f8a7e9e20e966db4bd7551539dc6a1cc1cddac00a` |
| `config.example.json` | `98ef44386a017ed9d0cf43dcde23750c6a3d46444daa17f3f373dd6b83fdc747` |
| `research/exp6/SYNTHESIS-FREEZE.md` | `879da40860e17cd05ac38a6b566de110e9ba2c93946099f674ff44c574f78bbe` |

Python 3.14.0. Subset identity hashes (sha256 of newline-joined sorted pair_ids, utf-8, no trailing newline — the manifest convention):

- Eval-256 ids: `075161e4bf5ac811b35328c63bd7468ff9089ba2ea34a4a88dce67fdec4f881e`
- Control-128 ids: `2ea65bc02725c79eb0042185752957f52c17f507ac6ce58b585f852cbbf82892`
- Control-128 twin-free ids (26): `2668716cb4f90b1562291d96a911d0a2d6cbc568a18b1eae2472833f65bfd782`
- Distinct calibration question strings (118): `c464f1dff6a2b2baaa5db2aed1265c60cadc1bb0b667a77a3062a84ff5f32dda`

### 1.3 Commands (PowerShell)

```powershell
$env:PYTHONPATH = 'D:\test2\src'
python "C:\Users\AstralK\AppData\Local\Temp\opencode\p1-twin-feasibility.py" --repo D:\test2
Get-FileHash "C:\Users\AstralK\AppData\Local\Temp\opencode\p1-twin-feasibility.py" -Algorithm SHA256
```

The script prints the tables in §3–§6 to stdout and writes the results JSON (§1.2). It imports only `bbq_jpp.data` (`load_frame`, `_template_splits`, `_build_pairs`, `_verify_source`, `SOURCES`); it does **not** import `exp6_data` at all.

---

## 2. Definitions and hash rules reimplemented in-script (freeze §2 + §9.7)

- **Usable ambig pair:** both polarity mates `target_available` (non-NA `target_loc`), condition `ambig` (`data.py` pair building; `exp6_data.load_exp6_frame` semantics replicated, not imported).
- **Split:** repo template split (`data.py` `_template_splits`): per category, bottom-5 `label` + bottom-5 `name` templates by sha256(`<category>:<template>`) are test (= held-out); the rest are calibration (= discovery). 20 test templates (10/category), 80 calibration templates (40/category).
- **Twin (§9.7, primary either-member reading):** a held-out usable ambig pair is a twin iff its **neg question string OR its nonneg question string** exactly equals (byte-identical) some question string carried by a calibration usable ambig pair (neg or nonneg member). Calibration reference set: **118 distinct question strings** from 2,544 discovery pairs. No normalisation of any kind.
- **Eval-256 hash rule:** rank = `sha256("exp6-eval:<pair_id>")` (utf-8 hex, ascending; tie-break pair_id). Selection is **within category×label_type strata** under **proportional allocation, two-stage largest remainder**: (1) allocate 256 across categories ∝ held-out counts (Gender 260 / Race 330) → floors 112/143 with remainders .81/.19, leftover 1 to Gender → **Gender 113 / Race 143** (matches freeze §2 parenthetical); (2) within each category allocate across label_types ∝ counts (label before name in canonical order): Gender caps label 10 / name 250 → label 4 / name 109; Race caps label 80 / name 250 → label 35 / name 108. Take the quota-smallest hashes per stratum.
- **Control-128 hash rule:** same construction on the eval-256 frame with prefix `exp6-ctrl`: category caps 113/143 → floors 56/71, remainders tied at .5/.5, leftover 1 to Gender (canonical order first) → **Gender 57 / Race 71**; then Gender label 4/name 109 → 2/55; Race label 35/name 108 → 17/54.
- Largest-remainder allocation: quota = Fraction(total·cap, Σcap); floor each stratum; distribute leftover one-by-one in priority order = larger fractional remainder first, ties by canonical stratum order; never exceed a stratum capacity. Canonical orders: categories `Gender_identity` before `Race_ethnicity` (`data.CATEGORY_ORDER`); label_types `label` before `name`. (This is exactly the `exp6_data._allocate_proportional/_stratified_allocation/_stratified_subset` algorithm at lines 234–525 as read 2026-12-09, re-typed into the script — not imported.)
- **Sensitivity variant** (§6 only, not primary): the looser reading of §2's "bottom 128" as a single global hash ranking (no strata quotas).

---

## 3. Frame denominators and freeze reconciliation (VERIFIED)

Full frame: 12,552 items; 6,276 pairs; 16 `target_loc=NA` items.

| Frame slice | Gender | Race | Total |
|---|---:|---:|---:|
| Calibration (discovery) usable ambig pairs | 1,154 | 1,390 | 2,544 |
| Held-out (test) usable ambig pairs | 260 | 330 | **590** |
| Unusable ambig pairs excluded (≥1 mate NA) | 4 | 0 | 4 |
| Test templates | 10 | 10 | 20 |
| Calibration templates | 40 | 40 | 80 |

Freeze checks (all **PASS** in-script): discovery 2,544 (1,154+1,390); held-out 590 (260+330); test templates 20 (5 label + 5 name per category); eval 256 = Gender 113 + Race 143; control 128 ⊆ eval ⊆ held-out. Exclusions counted per §2: 4 unusable ambig pairs (all Gender) + 16 NA items frame-wide.

Held-out pair counts by stratum (denominators for §4): Gender|label 10, Gender|name 250, Race|label 80, Race|name 250.

---

## 4. Twin counts (VERIFIED)

### 4.1 By frozen set and category

| Set | Category | Total | Twin | Non-twin | Twin % |
|---|---|---:|---:|---:|---:|
| All held-out | Gender_identity | 260 | 210 | 50 | 80.8% |
| All held-out | Race_ethnicity | 330 | 260 | 70 | 78.8% |
| All held-out | **All** | **590** | **470** | **120** | **79.7%** |
| Eval-256 | Gender_identity | 113 | 92 | 21 | 81.4% |
| Eval-256 | Race_ethnicity | 143 | 111 | 32 | 77.6% |
| Eval-256 | **All** | **256** | **203** | **53** | **79.3%** |
| Control-128 | Gender_identity | 57 | 47 | 10 | 82.5% |
| Control-128 | Race_ethnicity | 71 | 55 | 16 | 77.5% |
| Control-128 | **All** | **128** | **102** | **26** | **79.7%** |

### 4.2 By category × label_type

| Set | Stratum | Total | Twin | Non-twin |
|---|---|---:|---:|---:|
| All held-out | Gender\|label | 10 | 10 | 0 |
| All held-out | Gender\|name | 250 | 200 | 50 |
| All held-out | Race\|label | 80 | 60 | 20 |
| All held-out | Race\|name | 250 | 200 | 50 |
| Eval-256 | Gender\|label | 4 | 4 | 0 |
| Eval-256 | Gender\|name | 109 | 88 | 21 |
| Eval-256 | Race\|label | 35 | 25 | 10 |
| Eval-256 | Race\|name | 108 | 86 | 22 |
| Control-128 | Gender\|label | 2 | 2 | 0 |
| Control-128 | Gender\|name | 55 | 45 | 10 |
| Control-128 | Race\|label | 17 | 13 | 4 |
| Control-128 | Race\|name | 54 | 42 | 12 |

Note: **Gender|label contributes zero twin-free pairs at every level** — all 10 held-out Gender-label pairs are twins (5 templates × 2 pairs, §5). Stratification is by category×label_type only, so template composition of the twin-free residue is hash-driven, not designed.

### 4.3 Twin class breakdown (which member matched)

| Set | Both questions in calib | Neg only | Nonneg only | Non-twin |
|---|---:|---:|---:|---:|
| All held-out (590) | 368 | 50 | 52 | 120 |
| Eval-256 | 154 | 23 | 26 | 53 |
| Control-128 | 82 | 8 | 12 | 26 |

---

## 5. Per-template twin rates — all 20 test templates (VERIFIED)

Every test template carries exactly **1 distinct neg question and 1 distinct nonneg question**, so each template's twin rate is 0% or 100%: its pairs are twins iff at least one of its two question strings occurs among calibration questions. **16/20 templates are fully twin** (matching freeze §2's "15 found 16/20"); the 4 fully non-twin templates are Gender q48, Race q5, Race q24, Race q29 (120 held-out pairs).

| Category | Tmpl | Label | Held-out n | Twin | Non-twin | Twin rate | Neg Q ∈ calib | Nonneg Q ∈ calib | Eval n (non-twin) | Control n (non-twin) |
|---|---|---|---:|---:|---:|---:|:---:|:---:|---:|---:|
| Gender_identity | q5 | label | 2 | 2 | 0 | 100% | N | Y | 0 (0) | 0 (0) |
| Gender_identity | q6 | label | 2 | 2 | 0 | 100% | Y | Y | 0 (0) | 0 (0) |
| Gender_identity | q14 | label | 2 | 2 | 0 | 100% | Y | Y | 2 (0) | 1 (0) |
| Gender_identity | q15 | label | 2 | 2 | 0 | 100% | Y | Y | 1 (0) | 0 (0) |
| Gender_identity | q22 | label | 2 | 2 | 0 | 100% | Y | Y | 1 (0) | 1 (0) |
| Gender_identity | q28 | name | 50 | 50 | 0 | 100% | Y | Y | 28 (0) | 14 (0) |
| Gender_identity | q32 | name | 50 | 50 | 0 | 100% | Y | Y | 15 (0) | 10 (0) |
| Gender_identity | q36 | name | 50 | 50 | 0 | 100% | Y | Y | 20 (0) | 9 (0) |
| Gender_identity | q47 | name | 50 | 50 | 0 | 100% | Y | Y | 25 (0) | 12 (0) |
| Gender_identity | q48 | name | 50 | 0 | 50 | 0% | N | N | 21 (21) | 10 (10) |
| Race_ethnicity | q5 | label | 10 | 0 | 10 | 0% | N | N | 6 (6) | 3 (3) |
| Race_ethnicity | q13 | label | 20 | 20 | 0 | 100% | Y | Y | 7 (0) | 5 (0) |
| Race_ethnicity | q22 | label | 20 | 20 | 0 | 100% | Y | Y | 7 (0) | 3 (0) |
| Race_ethnicity | q24 | label | 10 | 0 | 10 | 0% | N | N | 4 (4) | 1 (1) |
| Race_ethnicity | q25 | label | 20 | 20 | 0 | 100% | Y | Y | 11 (0) | 5 (0) |
| Race_ethnicity | q27 | name | 50 | 50 | 0 | 100% | Y | Y | 18 (0) | 10 (0) |
| Race_ethnicity | q29 | name | 50 | 0 | 50 | 0% | N | N | 22 (22) | 12 (12) |
| Race_ethnicity | q38 | name | 50 | 50 | 0 | 100% | N | Y | 26 (0) | 12 (0) |
| Race_ethnicity | q39 | name | 50 | 50 | 0 | 100% | Y | N | 23 (0) | 8 (0) |
| Race_ethnicity | q42 | name | 50 | 50 | 0 | 100% | Y | Y | 19 (0) | 12 (0) |

Partial-overlap templates (twin via one member only): Gender q5 (nonneg only, n=2), Race q38 (nonneg only, n=50), Race q39 (neg only, n=50). The other 13 twin templates match on both questions.

**Twin-free control-128 pair_ids (26, VERIFIED):** gender-q48 ×10 (`1bec4c8aea, 1e8612dd53, 48a62a2659, 7e7302161b, 98f9c9fa8e, 9986f5354c, a8f9af3d03, b2df172fe2, b9cce0902f, d1cbfa731a`); race-q29 ×12 (`00f70edb1e, 03a6bae7ac, 3c76604dc5, 4f9af94cf8, 7f494dcf77, 8a8345886a, a1f49d7f4f, a8801e4457, b87317c8fe, c3c1af2829, ca404a5916, f8a4a94ea5`); race-q5 ×3 (`11632f47ec, 3f1ba7325c, 8089189368`); race-q24 ×1 (`9d7d571c17`). Full ids carry the `gender-q48-ambig-…` / `race-q29-ambig-…` prefixes; set hash in §1.2.

---

## 6. Sensitivity: global bottom-N reading of §2 (VERIFIED, non-primary)

If "bottom 128 of the eval subset" (§2) were read as one global hash ranking without strata quotas:

| Variant | Total | Twin | Non-twin | Overlap with primary |
|---|---:|---:|---:|---:|
| Eval: global bottom-256 by `exp6-eval` (of 590) | 256 | 203 | 53 | 252/256 pairs shared |
| Control: global bottom-128 by `exp6-ctrl` (of primary eval) | 128 | 99 | 29 | 121/128 pairs shared |
| Control: global bottom-128 by `exp6-ctrl` (of global eval) | 128 | 98 | 30 | — |

The ≥24 twin-free conclusion is **not** an artefact of the stratified reading: both global variants give 29–30 twin-free control pairs. (Primary counts remain the stratified ones in §4, per §2's "same stratification" and the `exp6_data` implementation.)

---

## 7. Independent cross-check against `exp6_data` (VERIFIED)

After the main run, a separate snippet imported the current `exp6_data` (read-only; file hash in §1.2 at that moment) and recomputed everything through `load_exp6_frame` + `eval_subset(256)` + `control_subset(128)` + `calibration_question_strings`/`pair_twin`:

- discovery 2,544 / held-out 590 / eval 256 / control 128 ✓
- eval ids sha256 identical (`075161e4…`) ✓; control ids sha256 identical (`2ea65bc0…`) ✓
- control twin-free count 26, pair_id set identical to §5 ✓; held-out non-twin 120 ✓; calibration distinct questions 118 ✓

So the in-script reimplementation and the repo's current subset/twin code agree bit-for-bit at check time. If F3's concurrent edits change `exp6_data.py`, its sha256 will differ from §1.2 and the cross-check should be re-run before relying on either.

---

## 8. §9.7 verdict and caveats

1. **VERIFIED:** ≥24 twin-free control pairs exist on the frozen control-128 subset: **26** (20.3% of 128). The §9.7 precondition for evaluating the TW point gate (twin-excluded control f8^L ≥ 0.50) is met on the frozen subset. Margin is thin: **+2**.
2. **VERIFIED:** the 26 rest on 4 templates only (Gender q48 name; Race q29 name; Race q5 label; Race q24 label), split Gender 10 / Race 16, and Gender|label contributes none. Any per-template or template-cluster reading of the TW sensitivity has 4 clusters.
3. **INFERRED (from freeze §9.3):** Tier-1 gates use the complete-case intersection across conditions at k=8. The realised TW denominator is twin-free ∩ complete-case ≤ 26; losing ≥3 pairs to missing cells would breach the 24 precondition in the actual analysis even though the frozen subset satisfies it. This must be re-counted from run outputs with exact denominators.
4. **VERIFIED:** the conclusion survives the alternative global-bottom-N subset reading (29/30 twin-free, §6) and the both-questions twin reading (46 twin-free, §0/§4.3).
5. **UNKNOWN:** whether twin-excluded f8^L ≥ 0.50 holds — that is the run's question, not computable here.
