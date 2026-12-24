# Audit lens 22 — exp6_data subsets / hash determinism

- **Check date:** 2026-12-09. **Scope:** `src/bbq_jpp/exp6_data.py` subset functions
  (`eval_subset` 256 / `control_subset` 128 / `train_subsample` 512 round-robin /
  `utility_subset` 128), largest-remainder allocation, dict-order independence,
  manifest hash canonicalization. Freeze `research/exp6/SYNTHESIS-FREEZE.md` §2.
- **Mode:** read-only probes (in-memory + local pinned BBQ cache); no source edits,
  no subagents. This file is the sole deliverable write.
- **Status:** **PASS for the frozen frame** — every allocation, hash selection, and
  real-frame subset hash recomputed independently matches the code. One LOW
  residual (list-order sensitivity of `manifest_sha256` for caller-supplied
  embedded summaries; subset hashes unaffected) and one snapshot warning (below).

## 0. Snapshot / F7-in-flight warning (VERIFIED)

`exp6_data.py` changed **three times during this audit** (F7 in flight):

| Observation (UTC) | Size | Note |
|---|---:|---|
| 2026-12-09T15:03:34Z | 53,952 | audit start |
| 2026-12-09T15:05:08Z | 57,320 | mid-audit |
| 2026-12-09T15:06:36.888313Z | 57,743 | **final snapshot below; stable through final check + pytest** |

Final snapshot: mtime `2026-12-09T15:06:36.888313+00:00`, size 57,743,
sha256 `268cb6c88c1ee7577c5fce7d8ca7036220fd7d5cf93157cdec5d909a7fda031f`
(`git status`: modified vs HEAD). `git diff` hunks vs HEAD touch only
`innerval_templates` per-category guard (:529+), `exp6_manifest` docstring,
split-membership validation (:873+), and twin canonicalization — **not**
`_allocate_proportional`, `_stratified_*`, `train_subsample` round-robin,
`utility_subset`, or the hash helpers. All line numbers below are for this
snapshot; if F7 lands further edits, re-run §5 probes before relying on them.
Tests at snapshot: `tests/test_exp6_data.py` (mtime 15:07:42Z) — **23 passed**
(VERIFIED, `PYTHONPATH=src python -m pytest tests/test_exp6_data.py -q`).

## 1. Expected allocations recomputed from freeze §2 (VERIFIED)

Freeze §2 (`SYNTHESIS-FREEZE.md:16-18`): held-out frame 590 = Gender 260 + Race 330;
eval 256 proportional (parenthetical: Gender 113 / Race 143); control 128 same
stratification. Stratum caps from the pinned frame (`w1-09-fullframe.md:156-158`,
recomputed on the real cache in §4): held-out Gender|label 10, Gender|name 250,
Race|label 80, Race|name 250.

Independent exact-`Fraction` recomputation (two-stage: category, then label_type
within category; ties → larger remainder, then canonical order Gender before Race,
label before name):

**Eval 256 — stage 1 (category):** Gender quota 256·260/590 = 6656/59 = 112 + 48/59;
Race 256·330/590 = 8448/59 = 143 + 11/59. Floors 112/143, leftover 1 → Gender
(48/59 > 11/59) ⇒ **Gender 113 / Race 143** — matches freeze parenthetical exactly.

**Eval 256 — stage 2 (label within category):**
Gender (113 over 10/250): label 113/26 = 4 + 9/26, name 2825/26 = 108 + 17/26,
leftover 1 → name ⇒ **4 / 109**.
Race (143 over 80/250): label 104/3 = 34 + 2/3, name 325/3 = 108 + 1/3,
leftover 1 → label ⇒ **35 / 108**.
Total: 4+109+35+108 = 256. ✓

**Control 128 — stage 1:** quotas 113/2 = 56 + 1/2 and 143/2 = 71 + 1/2 — exact
tie; leftover 1 → Gender (canonical first) ⇒ **57 / 71**.
**Control 128 — stage 2:** Gender (57 over 4/109): 228/113 = 2 + 2/113 vs
6213/113 = 54 + 111/113 ⇒ **2 / 55**. Race (71 over 35/108): 2485/143 = 17 + 54/143
vs 7668/143 = 53 + 89/143 ⇒ **17 / 54**. Total 128. ✓

These agree with `p1-twin-feasibility.md:74-75` and `r3-r2-data.md:31-38`.
**VERIFIED:** a flat 4-way largest-remainder on the same caps yields the identical
eval (4/109/35/108) and control (2/55/17/54) allocations on this frame — so the
freeze's failure to say "two-stage" vs "flat" is immaterial for the frozen run
(code's two-stage reading is recorded in manifest `hash_rules`, `exp6_data.py:1193-1194`).

## 2. Largest-remainder logic (VERIFIED)

- `_allocate_proportional` (`exp6_data.py:234-273`): quotas as exact `Fraction`
  (`:249`), floors, leftover distributed in priority order
  `(−remainder, canonical rank)` (`:254-257`), capacity-checked (`:264`),
  fail-closed guards (`:238-239,268-272`). Correct: with exact fractions,
  leftover = Σ remainders < #positive strata and every positive-remainder stratum
  has floor < cap (quota < cap unless total = cap_sum, where remainder = 0 and
  leftover = 0), so the pass loop always terminates within capacity.
  Probe: capacities `{a:3,b:3}`, n=5 → `{a:3,b:2}` in both dict insertion orders.
- `_stratified_allocation` (`:480-492`): categories sorted by `_category_key`
  (Gender before Race per `data.CATEGORY_ORDER`, unknown categories after,
  alphabetical — `:108-113`), label_types by `_label_type_key` (label < name — `:116-117`);
  stage 1 over categories, stage 2 over label_types within category.
- `_stratified_subset` (`:495-513`): per-stratum pool sorted by
  `(sha256("<prefix>:<pair_id>"), pair_id)` (`:509`), quota taken, result returned
  sorted by `pair_id` (`:513`); internal `len(selected) != n` assert (`:511-512`).
- Probes (VERIFIED): code allocation on synthetic pairs with the real caps equals
  the §1 expected allocations for both eval and control; code selections equal an
  independent in-probe hash re-sort per stratum; existing tests pin the small
  tie cases (`tests/test_exp6_data.py:154-165`).

## 3. Train 512 round-robin + utility 128

**Train (VERIFIED):** `train_subsample` (`:604-669`) excludes innerval-template
pairs (recomputed internally, `:621`), groups eligible pairs by
category×label_type×template (`:644-647`), visits strata in canonical order
(category key, label key, numeric template key, then raw stratum strings —
`:648-651`; numeric templates sort numerically via `data._template_sort_key`,
`data.py:148-149`), pools hash-sorted by `sha256("exp6-train:<pair_id>")` (`:653`),
round-robin one per stratum per cycle until n (`:658-668`), returns sorted by
`pair_id`. Independent re-simulation matched: synthetic exhausting-stratum probe
(sizes 2/10/10/10, n=13 → counts 2/4/4/3, i.e. exhausted strata redistribute to
later cycles) and the real frame (§4). Note round-robin is **not** proportional:
on the real frame the final partial cycles advantage early canonical strata —
inherent to the frozen rule, deterministic.

**Utility (VERIFIED):** `utility_subset` (`:672-677`) is a *global* bottom-n by
`sha256("exp6-util:<item_key>")` (tie-break item_key), returned sorted by item_key.
Freeze §2:18 names no stratification/prefix; code + manifest `hash_rules` (`:1197`)
record the global rule. Composition is therefore hash-driven, not stratified (§4).

## 4. Real-frame recomputation (VERIFIED)

Pinned cache (`%LOCALAPPDATA%\Temp\opencode\bbq-exp6-lens9\cache`, bbq rev
`bea11bd9…` from `config.example.json`), loaded via `exp6_data.load_exp6_frame`:
discovery 2,544 (Gender 1,154 + Race 1,390), held-out 590 (caps as §1),
utility_all 1,180 (20/500/160/500 by cat|label), unusable 4. Independent
in-probe selections (hash re-sorts + round-robin re-simulation, quotas from §1)
match the code bit-for-bit:

| Subset | n | Allocation / composition | sha256 (sorted ids, §6 rule) |
|---|---:|---|---|
| eval | 256 | G\|label 4, G\|name 109, R\|label 35, R\|name 108 | `075161e4bf5ac811b35328c63bd7468ff9089ba2ea34a4a88dce67fdec4f881e` |
| control | 128 | 2 / 55 / 17 / 54 | `2ea65bc02725c79eb0042185752957f52c17f507ac6ce58b585f852cbbf82892` |
| train | 512 | G\|label 72, G\|name 152, R\|label 144, R\|name 144 | `905e6705bb271a86a38a689fc3dce570cf382f4bfb15a46718e831b71960487f` |
| utility | 128 | G\|label 2, G\|name 51, R\|label 20, R\|name 55 | `3a40ccdd98971a1c4d1b876a0e262b80c4fdbfca8db62288a55535995f9c2450` |

Eval/control shas also match the independent p1 computation
(`p1-twin-feasibility.md:52-53,196-197`). Train context: innerval bottom-4 =
Gender [1, 4, 18, 46], Race [8, 19, 31, 33] (independent re-sort agrees); 226
discovery pairs excluded ⇒ eligible pool 2,318 over 72 strata; all 72 strata
touched, per-stratum counts 2–8, 12 strata exhausted. A full `exp6_manifest`
over the real frame attests sizes 256/128/512/128 with
`expected = min(requested, available)` (train available = 2,318) and its
`manifest_sha256` recomputes by the §6 rule (probe value `229e7318…` corresponds
to probe inputs with internally-computed token audit — not a production
expected value, since the runner supplies its own audit results).

## 5. Dict-order / input-order independence (VERIFIED probes)

| Perturbation | Result |
|---|---|
| Reverse input pair/item list order (eval, train, utility, **full manifest equality**) | identical subset ids and `manifest == manifest2` |
| Reverse `capacities` dict order into `_allocate_proportional` | identical allocation (order argument governs) |
| Reverse `template_splits` dict key order | identical manifest incl. `manifest_sha256` |
| Reverse key insertion order inside every pair/member dict | identical manifest |
| `PYTHONHASHSEED` = default / 0 / 12345 (eval, control, innerval fingerprints) | identical (`e774d0b1…` / `800733f7…` synthetic) |
| Resize/reorder equivalence below (§6, LOW-22-1) | **subset hashes identical; `manifest_sha256` differs** |

Code basis: every enumeration that reaches output is explicitly sorted —
strata (`:481,487,505,648-651`), pools `(hash, id)` (`:509,653,676`), outputs by
id (`:513,669,677`), innerval ids `sorted(...)` (`:1041`), counters via
`dict(sorted(...))`. No set-iteration order reaches any emitted list
(`_pair_label_type`'s `next(iter(values))` is guarded to a singleton, `:197-199`).

## 6. Manifest hash canonicalization (VERIFIED + 1 LOW)

- Rank hashes: `sha256("<prefix>:<key>")` utf-8 hex, ascending (`:96-101`);
  prefixes `exp6-eval/ctrl/train/innerval/util` (`:79-83`) match freeze §2 verbatim
  (utility prefix is code-defined, recorded at `:1197`).
- Subset hashes: `sha256("\n".join(sorted(ids)))` utf-8, no trailing newline
  (`:104-105`; rule restated `:1198`); empty set ⇒ sha256("") (probe ✓). Sorted =
  Python codepoint order — locale/platform independent. Innerval hash sorts
  `"category:template"` strings lexicographically (`:1041`, so `:10` < `:2`)
  while `templates_by_category` displays numeric order — recomputation must use
  the lexicographic string sort (real-frame innerval sha `92549e8e…` ✓).
- `manifest_sha256`: sha256 of `json.dumps(manifest_without_that_key,
  sort_keys=True, separators=(",",":"), ensure_ascii=True)` utf-8 (`:1247-1250`) —
  verified by pop-and-recompute on synthetic and real manifests. Dict key order
  therefore cannot affect it; the runner's post-hoc execution merge uses the
  identical canonical dump (`exp6_runner.py:320-323`).

**LOW-22-1 — `manifest_sha256` is list-order-sensitive for embedded caller
summaries (reproduced; subset hashes unaffected).** `frame_summary` and
`template_splits` are embedded verbatim (`:1243-1244`). Reversing the lists
inside `template_splits` (or `frame_summary["target_loc_na_keys"]`) changes
`manifest_sha256` while every subset hash stays identical (probe, §5).
Same residual as `audit-03-data.md:85`. Production path is mitigated:
`data._template_splits` emits sorted template lists (`data.py:240-241`) and
`_load` emits sorted NA keys (`data.py:400`), so the runner's manifest is
deterministic; but the public `exp6_manifest` API gives different attestation
hashes for semantically equal inputs. **INFERRED** severity LOW: an external
verifier recomputing over the embedded lists as-is still verifies; what breaks
is "same protocol ⇒ same `manifest_sha256`" across equivalent serializations.
Fix (optional, F7 scope): normalize embedded lists (templates by
`_template_key`, NA keys sorted) before hashing.

## 7. Residuals / UNKNOWN

- **INFERRED (wording, not code):** freeze §2 under-specifies two-stage vs flat
  allocation, the utility prefix/global rule, and "canonical order" for train.
  Code + manifest `hash_rules` (`:1193-1198`) pin all three; §1 shows the
  eval/control ambiguity is numerically immaterial on the frozen frame.
- **UNKNOWN:** whether F7's final `exp6_data.py` (post-snapshot edits) preserves
  these paths — the diffs observed do not touch them, but the file was still
  being written during the audit (§0). Re-run §4/§5 probes on the landed version.
- **UNKNOWN (out of lens):** whether the runner's produced Kaggle manifest
  matches the §4 hashes — requires a run artifact, not computable here.
  Cross-version float rendering inside `frame_summary` fractions could in
  principle move `manifest_sha256`; core subset hashes (ids/strings only) are immune.

## Bottom line

**VERIFIED on the pinned frame at snapshot `268cb6c8…`:** eval 256 = 4/109/35/108,
control 128 = 2/55/17/54 (stage-1 tie correctly to Gender), train 512 = round-robin
over 72 eligible strata (2–8/stratum, 12 exhausted), utility 128 = global bottom-hash;
largest-remainder arithmetic is exact-`Fraction` with canonical tie-breaks; subsets
are independent of input list order, dict key order, and `PYTHONHASHSEED`;
subset and manifest hashes canonicalize as documented and recompute independently.
Only residual: LOW-22-1 embedded-list-order sensitivity of `manifest_sha256`
(production-mitigated), plus the F7 snapshot caveat.
