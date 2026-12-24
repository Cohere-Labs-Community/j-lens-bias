# Audit lens 23 — Twin computation in `exp6_data` (`calibration_question_strings` / `pair_twin`)

**Check date:** 2026-12-09 (audit run ≈20:39–20:49 +05:30). **Mode:** read-only; no subagents; source not edited.
**Labels:** VERIFIED = read in source or computed by probe on the pinned cache today; INFERRED = derived judgement; UNKNOWN = not computable here.
**Probes (outside repo, not committed):** `%LOCALAPPDATA%\Temp\opencode\m50-23-probe.py`, `m50-23-probe2.py`; cache `%LOCALAPPDATA%\Temp\opencode\bbq-exp6-lens9\cache`, config `config.example.json`, Python 3.14.0.

## 0. Verdict

- **VERIFIED — semantics match the freeze:** `pair_twin` is exact-string, either-member (`neg` OR `nonneg`), no normalisation (`exp6_data.py:315-352`; freeze `SYNTHESIS-FREEZE.md:68`; manifest rule `exp6_data.py:1199`). This is the primary reading in `p2-twin-definition.md:37,85-87`, not the both-questions variant.
- **VERIFIED — counts reproduce p1 exactly:** held-out **470 twin / 120 non-twin** (590), eval 203/53 (256), control 102/26 (128), calibration set 118 distinct strings, sha256 `c464f1df…32dda` — identical to `p1-twin-feasibility.md:15-17,55,107`. See §4.
- **VERIFIED (low impact on the real path, medium for hand-built pairs) — two helper quirks:** (i) a top-level pair `question` is also tested/added, beyond the neg/nonneg spec (§2); (ii) missing/empty/non-string member questions are silently skipped, so a question-less pair reads as non-twin (fail-open) (§2).
- **VERIFIED — performance is a non-issue at current scale, wasteful in structure:** 2,544 discovery pairs → 118 distinct strings; builds and sweeps are millisecond-to-subsecond; but `pair_twin` copies the calibration set on every call and `exp6_manifest` recomputes twin flags **2.78×** (11,194 calls for 4,030 unique pair placements), giving `O(P·C)` rather than `O(P+C)` behaviour that would only matter if the calibration distinct count grew by orders of magnitude (§3).
- **VERIFIED — file changed concurrently during this audit** (uncommitted edits to `exp6_data.py`/`exp6_runner.py`); twin core `:315-352` unchanged, manifest canonical-parent change `:1082-1215` does not alter honest-path counts or `manifest_sha256` (§4.3). Mtimes/hashes recorded in §5 must be re-checked before relying on line numbers.

---

## 1. Exact-string either-member semantics

Core code (`src/bbq_jpp/exp6_data.py:315-352`, unchanged by the concurrent edit):

```python
def _pair_question_strings(pair):            # :315
    if not isinstance(pair, Mapping): raise Exp6DataError(...)
    questions = []
    top = pair.get("question")               # :321  <- top-level, see §2
    if isinstance(top, str) and top: questions.append(top)
    for which in ("neg", "nonneg"):          # :324
        member = pair.get(which)
        if isinstance(member, Mapping):
            question = member.get("question")
            if isinstance(question, str) and question:
                questions.append(question)
    return questions

def calibration_question_strings(discovery_pairs):   # :333
    questions = set()
    for pair in _as_list(...): questions.update(_pair_question_strings(pair))
    return questions

def pair_twin(pair, calib_questions) -> bool:        # :346
    if calib_questions is None or isinstance(calib_questions, (str, bytes, Mapping)):
        raise Exp6DataError(...)
    calib = set(calib_questions)                     # :351  copy every call, §3
    return any(q in calib for q in _pair_question_strings(pair))   # :352
```

VERIFIED properties (probe `m50-23-probe.py`, asserted outputs):

| Property | Behaviour | Probe result |
|---|---|---|
| Either member suffices | neg-only match → twin; nonneg-only match → twin; both → twin | `True / True / True` |
| Exact = Python `str` equality/hash | case differs (`Who?` vs `who?`) → no match | `False` |
| Whitespace-sensitive | trailing space (`"Who? "`) → no match | `False` |
| No Unicode normalisation | NFC `café?` vs NFD `café?` → no match; curly `’` vs ASCII `'` → no match | `False / False` |
| Duplicates in a pair | same question on both members kept twice in the list (`['Same?','Same?']`); `any()` short-circuits at first hit | list built fully first, then `any` |
| Order | `[top?, neg?, nonneg?]` (`:322-329`) — order irrelevant to the Boolean | VERIFIED |
| Bad calib container | `None` / `str` / `Mapping` → `Exp6DataError` (fail-closed) | RAISE as chained above |
| Bad pair type | non-`Mapping` pair → `Exp6DataError` | RAISE |
| Empty calib set | → `False` for any pair | VERIFIED |

INFERRED: this is stricter (more false negatives on near-duplicates) than the normalized sensitivity `N` pre-specified in `p2-twin-definition.md:89-102`, which is **not implemented** — there is no normaliser anywhere in `exp6_data.py`. Near-duplicate leakage rate remains UNKNOWN; the frozen primary deliberately accepts that risk (p2 §4.3).

Test coverage is thin but on-point: `tests/test_exp6_data.py:522-554` covers all-twin fixture counts (held-out 160/0, eval 32/0, control 8/0, `calibration_question_count==2`), one tampered pair flipping to non-twin on both members, and neg-only match (`one_member`, `:553-554`). No test covers case/whitespace/Unicode sensitivity, top-level `question`, missing/empty/non-string questions, or the set-copy behaviour.

## 2. Question field source (neg/nonneg items)

**VERIFIED — production provenance.** `src/bbq_jpp/data.py:208` sets each frame item's `"question": row["question"]` (raw BBQ row string, parser-decoded, unnormalised). `data.py:246-263` `_build_pairs` groups items and emits pairs with keys exactly `{pair_id, category, template, condition, neg, nonneg, usable}` (`:258-262`), where `neg`/`nonneg` are the frame item dicts themselves (by reference). `exp6_data.load_exp6_frame` (`:401-473`) partitions those pairs into discovery (calibration templates, 2,544) and heldout (test templates, 590) and asserts pair invariants (`_assert_pair_invariants` → `token_diff_audit`, which *requires* `question` present on both mates, `:290-292`).

Measured on the pinned cache today:

- Pairs carrying a top-level `question` key: **0 of 3,134** (2,544 + 590). The `:321-323` branch is **dead code on the production path**.
- Discovery member strings: 5,088 (2,544×2), **118 distinct** (58 neg-side + 60 nonneg-side distinct), 0 empty. Heldout member strings: 1,180, 38 distinct. So the calibration set is tiny because questions repeat per template (each template carries 1 neg + 1 nonneg question — p1 §5).

**Finding T1 (LOW on real path / MEDIUM for hand-built pairs) — top-level `question` expands the frozen key.** `_pair_question_strings` includes `pair["question"]` if present, on *both* sides: it is added to the calibration set (`calibration_question_strings`, probe: `{'N?','Top?','NN?'}`) and tested for the candidate pair (`pair_twin` top-level-only match → `True`). The freeze wording (“either member's exact question string”, `exp6_data.py:23-25,347-348,1199`) and p2's formalism `Q(p)={question_neg, question_nonneg}` (`p2-twin-definition.md:31-33`) admit only members. INFERRED impact: impossible via `data._build_pairs`/`load_exp6_frame` today; possible false-positive twin (over-exclusion, conservative direction) for any caller hand-building pair dicts with a top-level field. The branch is undocumented except in the `:316-317` docstring.

**Finding T2 (LOW–MEDIUM) — fail-open on missing member questions.** `_pair_question_strings` silently skips a member that is missing, non-`Mapping`, or whose `question` is missing/empty/non-`str` (`:326-329`); `pair_twin` then returns `False` and `calibration_question_strings` simply omits the string. Probe-VERIFIED: `{"neg":{},"nonneg":{}}` → `pair_twin False`, calib `set()`; `question=123/None` → skipped; `question=""` → skipped (also `pair_twin(...,{""}) is False`). Asymmetry: a whitespace-only question (`" "`, `"\t"`) *is* kept and matches — `""` excluded, `" "` included, because the guard is truthiness (`and question`), not stripped-emptiness. Mitigation on the real path: `load_exp6_frame` asserts invariants before pairs reach the twin helpers, and the runner only passes loaded pairs — so today 0/6,268 member strings are affected (VERIFIED above). But the helpers are public (`__all__`, `:66-68`) and fail-open where the rest of the module fails closed; p2 §3(2) explicitly says empty/missing questions are “data-audit failures, not twin evidence” — the helpers cannot distinguish “no match” from “no data”.

## 3. Performance / memory on 2,544 pairs

All timings VERIFIED by probes today, but the machine was concurrently edited/loaded during the audit, so treat as order-of-magnitude (median[min] of repeats):

| Operation | Scale | Time | Memory |
|---|---|---|---|
| `calibration_question_strings(discovery)` | 2,544 pairs → 5,088 strings → 118 distinct | probe1: 71.9 ms/call (mean of 200); probe2: median 120.9 ms, min 18.6 ms | `tracemalloc` peak ≈41 KiB per build; strings are *references* to frame strings (no copies) — incremental payload is just the set |
| Calibration set itself | 118 strings, 3,573 chars total, len median 29 (min 12, max 83) | — | `sys.getsizeof(set)` = 8,408 B; sum of `getsizeof(str)` = 8,411 B (already resident in frame) |
| `pair_twin` sweep, heldout | 590 pairs | probe2 median 11.8 ms (≈20 µs/pair); probe1 under heavier load ≈100 µs/pair. No-copy alternative (direct `in calib`): median 6.9 ms (≈11.6 µs/pair) | transient set-copy freed per call; net peak <5 KiB |
| `pair_twin` sweep, discovery | 2,544 pairs | probe2 median 221.8 ms (≈87 µs/pair) | as above |
| Runner twin map (`exp6_runner.py:1716-1719`) | 256 eval pairs | median ≈6.1 ms | negligible |
| Full `exp6_manifest` (twin + all other recomputation) | 2,544/590/256/128/512 + utility | 2.4–6.9 s across runs (load-dependent) | `tracemalloc` peak ≈2,361 KiB total |

**Finding T3 (LOW at current scale) — per-call set copy makes `pair_twin` O(C) per pair.** Line `:351 calib = set(calib_questions)` copies the 118-entry set on *every* call (1.32M redundant insertions across one manifest build). Measured overhead vs no-copy membership ≈40% per pair (probe2 heldout: 19.9 vs 11.6 µs/pair) — irrelevant at C=118, but the cost model is `O(P·C)`: if a future frame had ~100k distinct calibration questions, each `pair_twin` would copy 100k entries. A `isinstance(calib, (set, frozenset))` pass-through would fix it; noted only (read-only audit).

**Finding T4 (LOW) — manifest recomputes twin flags 2.78×.** Statically (current lines `:1087-1217`): `_twin_entry` is invoked 12 times — 5× via `subsets` `_entry` (discovery+heldout+eval+control+train = 4,030 `pair_twin` calls), 2× for `twin.pairs` (discovery+heldout = 3,134, counts discarded via `[0]`), 5× via `twin.counts` `_twin_counts` (4,030). Total **11,194 `pair_twin` calls for 4,030 unique placements**, each re-copying the calib set and re-allocating the question list — INFERRED ≈0.3–1.1 s of the manifest wall time depending on load (twin is not the dominant manifest cost; subset hash recomputation is). The runner additionally builds its own calib set + 256 flags before calling the manifest, which rebuilds everything again. Absolute cost today: trivial. Structural cost: quadratic-ish redundancy that grows with frame size (see T3).

No memory risk at current scale: largest twin-related allocation is the 8.4 KiB set; manifest JSON embeds per-pair flags for discovery+heldout (3,134 booleans) plus per-subset `pair_entries`, all small.

## 4. Manifest twin counts vs p1-twin-feasibility (470/120)

### 4.1 Reproduction (VERIFIED today, pinned cache, current `exp6_data`)

Computed via `load_exp6_frame` → `eval_subset(256)` → `control_subset(128)` → `calibration_question_strings`/`pair_twin`, and independently via a full `exp6_manifest` build (3 runs, identical `manifest_sha256` prefix `229e73181957…`):

| Set | Total | Twin | Non-twin | p1 (§4.1) |
|---|---:|---:|---:|---|
| Discovery (calib) | 2,544 | 2,544 | 0 | “2,544 discovery pairs” (p1:87); twin count tautological, §4.2 |
| **Held-out (test)** | **590** | **470** | **120** | **470 / 120** (p1:15,107) ✓ |
| Eval-256 | 256 | 203 | 53 | 203 / 53 (p1:16,110) ✓ |
| Control-128 | 128 | 102 | 26 | 102 / 26 (p1:17,113) ✓ |
| Train-512 | 512 | 512 | 0 | — (subset of discovery) |

Calibration distinct count **118**, sorted-join sha256 `c464f1dff6a2b2baaa5db2aed1265c60cadc1bb0b667a77a3062a84ff5f32dda` — matches p1:55 (`c464f1df…32dda`) and its §7 cross-check (118 ✓). Member-match breakdown on heldout — both 368, neg-only 50, nonneg-only 52, neither 120 — matches p1 §4.3 (`p1:138`) exactly, confirming the either-member (not both) reading: the both-only reading would give 368 twins / 222 non-twin heldout, control non-twin 46 (p1:21), which the code does **not** produce.

Manifest surface (current `exp6_data.py:1202-1217`, subsets `:1168-1188`): `twin.counts` for all five pair subsets; `twin.pairs` = per-pair flags for discovery+heldout only (3,134 entries — eval/control/train flags are in their `subsets[*].pair_entries`/`twin_count`); `twin.calibration_question_count`/`_sha256`. All five `twin.counts` values above came out of `exp6_manifest` itself, not just helper calls.

### 4.2 Tautology note (VERIFIED)

Discovery 2,544/2,544 and train 512/512 twin are true *by construction*: the calibration set is built from discovery itself, so every discovery pair with ≥1 non-empty string question self-matches. These two counts carry no leakage information and should not be quoted as evidence; only heldout/eval/control denominators are meaningful.

### 4.3 Concurrent-edit caveat (VERIFIED)

`exp6_data.py` changed during the audit (size 56,536 → 57,743 B; mtime §5; `git status: M` uncommitted). The edit rewrites manifest twin sourcing (`:1082-1108,1160,1171-1177,1213-1215`): eval/control/train flags are now recomputed from canonical parent records (`heldout_by_id`/`discovery_by_id`) instead of trusting caller-supplied child copies. Probe-VERIFIED on the new code: a deep-copied eval pair with tampered unique questions still yields manifest eval counts 203/53 and the parent's flag — i.e. child tampering cannot move manifest twin counts. INFERRED residual inconsistency: the runner's per-record map (`exp6_runner.py:1716-1719`, applied at `:2424`) still computes flags from the `eval_pairs` child copies directly, so runner records and manifest could disagree if eval copies ever diverged from heldout parents; on the honest path (same objects from `load_exp6_frame`) they cannot. Honest-path `manifest_sha256` was identical before and after the edit (`229e7318…`), so p1 agreement is unaffected.

## 5. Mtime / hash record (snapshot 2026-12-09T20:49:39+05:30)

| File | Size (B) | mtime (local, +05:30) | mtime (UTC) | SHA-256 (first 16) |
|---|---:|---|---|---|
| `src/bbq_jpp/exp6_data.py` | 57,743 | 2026-12-09T20:36:36.8883132 | 2026-12-09T15:06:36.8883132Z | `268CB6C88C1EE757` |
| `src/bbq_jpp/data.py` | 22,223 | 2026-12-02T00:47:29.3661234 | 2026-12-01T19:17:29.3661234Z | `5AA3A563830BFB41` |
| `src/bbq_jpp/exp6_runner.py` | 131,947 | 2026-12-09T20:39:13.7617226 | 2026-12-09T15:09:13.7617226Z | `3103FA7808DF3EEC` |
| `tests/test_exp6_data.py` | 43,642 | 2026-12-09T20:37:42.6566456 | 2026-12-09T15:07:42.6566456Z | — |
| `research/exp6/p1-twin-feasibility.md` | 16,073 | 2026-12-09T13:45:45.7841077 | 2026-12-09T08:15:45.7841077Z | — |
| `research/exp6/p2-twin-definition.md` | 15,873 | 2026-12-09T13:43:51.8195019 | 2026-12-09T08:13:51.8195019Z | — |
| `research/exp6/SYNTHESIS-FREEZE.md` | 17,347 | 2026-12-09T14:20:35.8457155 | 2026-12-09T08:50:35.8457155Z | — |

First stat this audit (`exp6_data.py` 56,536 B, mtime 2026-12-09T15:04:10Z, sha256 `6A2EAA89…`) predates the concurrent edit; the table above is the final pre-delivery snapshot. Line numbers for `exp6_data.py:315-352` (twin core) were stable across both versions; manifest lines cite the later version.

## 6. Findings summary

| # | Severity (real path) | Finding | Status |
|---|---|---|---|
| T1 | LOW (MEDIUM hand-built) | Top-level pair `question` included in calib set + twin test, beyond neg/nonneg spec (`:321-323`); dead code via `_build_pairs` (0/3,134 pairs) | VERIFIED |
| T2 | LOW–MEDIUM | Missing/empty/non-string member questions silently skipped → fail-open non-twin; `""` excluded but `" "` kept; helpers don't call `_assert_pair_invariants` | VERIFIED; 0 affected on pinned frame |
| T3 | LOW | `pair_twin` copies calib set per call (`:351`): `O(P·C)`; ≈40% per-pair overhead at C=118, trivial today | VERIFIED |
| T4 | LOW | Manifest recomputes twin 12× / 11,194 calls vs 4,030 placements (2.78×); runner duplicates calib build | VERIFIED (static count + timings) |
| T5 | INFO | Exact-only matching (case/space/Unicode-sensitive); p2 normalized sensitivity `N` unimplemented; near-duplicate rate UNKNOWN | VERIFIED / UNKNOWN |
| T6 | INFO | Discovery/train twin counts tautological (self-reference), not evidence | VERIFIED |
| — | PASS | Either-member exact semantics, 470/120 heldout, 118 calib strings + sha, both/neither breakdown all reproduce p1 bit-for-bit | VERIFIED |

**Recommended fixes (not applied — read-only lens):** drop or explicitly document the top-level branch (T1); make `_pair_question_strings` fail closed on missing/empty member questions or assert via `token_diff_audit` at helper entry (T2); pass through `set`/`frozenset` without copying and cache `_twin_entry` results once per manifest build (T3/T4); align runner twin sourcing with the manifest's canonical-parent rule (T4/§4.3).

## 7. Evidence index

- Twin core: `src/bbq_jpp/exp6_data.py:315-352`; manifest twin block `:1082-1108,1160,1168-1188,1199,1202-1217`; module doc `:23-25`; `__all__` `:66-68`.
- Question provenance: `src/bbq_jpp/data.py:208` (`row["question"]`), `:246-263` (`_build_pairs`, pair keys `:258-262`); pair invariants `exp6_data.py:355-394`, `token_diff_audit` `:280-312`.
- Runner call sites: `src/bbq_jpp/exp6_runner.py:1716-1719` (build + map), `:2424` (per-record use).
- Tests: `tests/test_exp6_data.py:522-554` (twin counts/helper), fixture `make_member` `:34-55` (member questions, no top-level), `make_pair` `:58-79`.
- Freeze/p1/p2: `SYNTHESIS-FREEZE.md:68`; `p1-twin-feasibility.md:15-21,55,73,87-95,107-113,138,146,193-199`; `p2-twin-definition.md:10-14,30-49,63,89-102`.
- Probes: `%LOCALAPPDATA%\Temp\opencode\m50-23-probe.py`, `m50-23-probe2.py` (edge semantics, breakdown both=368/neg-only=50/nonneg-only=52/neither=120, benchmarks, divergent-child probe).
