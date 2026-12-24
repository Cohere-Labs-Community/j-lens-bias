# Audit 03 — Experiment 6 data protocol

- **Check date:** 2026-12-09
- **Scope:** `src/bbq_jpp/exp6_data.py` and `tests/test_exp6_data.py`; freeze `research/exp6/SYNTHESIS-FREEZE.md` §§2 and 9 (especially §§9.7 and 9.12).
- **Mode:** Read-only source audit; no subagents; no source/test edits.
- **Status:** **CHANGES REQUESTED — three fail-closed API gaps reproduced.** The checked-in test file passes, but does not cover these gaps.

## Verification evidence

**VERIFIED:** `tests/test_exp6_data.py` passes:

```text
$env:PYTHONPATH='D:\test2\src'; python -m pytest tests/test_exp6_data.py -q
18 passed in 4.30s
```

The initial invocation without `PYTHONPATH=src` failed during collection with `ModuleNotFoundError: No module named 'bbq_jpp'`; this was an environment/package-path issue, not a test failure. One unrelated Pydantic/Python 3.14 compatibility warning was emitted.

**VERIFIED:** Independent in-memory probes using the test module's fixtures were run from a temporary file outside Git. They exercised the public APIs directly rather than modifying repository files. Reproduced results are quoted under each finding.

## Findings

### A03-01 — HIGH — Manifest does not verify discovery/heldout membership against `template_splits`

**Evidence:** `exp6_manifest` checks disjointness and subset nesting (`src/bbq_jpp/exp6_data.py:864-879`) and compares each child's stratum to the supplied parent (`:884-896`), but never asserts that a discovery pair's `(category, template)` is in `template_splits[category]["calibration"]` or that a heldout pair's is in `["test"]`. Membership recomputation (`:949-966`) trusts whichever parent list the caller supplied. `load_exp6_frame` performs the correct split check (`:441-448`), but that protection is absent from the manifest's fail-closed boundary.

**Reproduction:** Added a synthetic discovery pair whose template was `"101"`, a held-out template in the supplied Gender split, recomputed a valid 25-pair train subset from that forged discovery parent, and called `exp6_manifest` with `expected_train_n=25`.

```text
ACCEPTED
forged_record_in_train = true
```

This contradicts freeze §2's calibration=discovery/test=held-out rule and §9.12's fail-closed manifest requirement. **INFERRED:** The current runner is not immediately exploitable through this path because it obtains parents from `load_exp6_frame` (`src/bbq_jpp/exp6_runner.py:1641-1645`), but the public manifest does not enforce the invariant it claims to attest.

**Required fix:** In `exp6_manifest`, validate every discovery and heldout pair against the supplied split map before any membership recomputation. Add negative tests for test-template pairs in discovery and calibration-template pairs in heldout.

### A03-02 — HIGH — Same-ID child records may diverge from their parents, including contradictory twin flags

**Evidence:** `_assert_same_strata` compares only `(category, label_type, template)` (`src/bbq_jpp/exp6_data.py:881-896`). The manifest's global `twin.pairs` map is computed from discovery+heldout (`:1016-1028`), whereas per-subset twin entries are computed from each supplied child copy (`:1079-1083`). Neither question strings nor other record content are checked for parent/child equality.

**Reproduction:** Deep-copied eval/control lists and changed both member questions of one nested eval/control pair to unique strings, leaving its pair ID and stratum unchanged. The parent heldout copy retained calibration-matching questions. `exp6_manifest` accepted the records and emitted:

```text
accepted = true
global_twin = true
eval_subset_twin = false
control_subset_twin = false
```

The same pair therefore has contradictory twin values within one manifest. This undermines freeze §9.7's “computed in exp6_data, recorded per pair” requirement and the fail-closed attestation. **INFERRED:** The current runner shares record objects between parents and children, so this specific inconsistency is unlikely in its present call path; the manifest API nevertheless accepts untrusted divergent copies.

**Required fix:** Either require child records to be exactly the corresponding parent records (at minimum canonical full-record equality), or derive all child metadata/twin/audit values exclusively from canonical parent records and reject conflicting copies. Add a same-ID/different-question regression test.

### A03-03 — MEDIUM — `train_subsample` exposes an override of the frozen bottom-4 innerval rule

**Evidence:** Freeze §2 fixes bottom-4 innerval templates and §9.12 says innerval is recomputed internally with no caller-supplied set. `train_subsample` does recompute internally, but publicly accepts `innerval_per_category` and forwards it to `innerval_templates` (`src/bbq_jpp/exp6_data.py:597-614`). Thus callers can change the frozen rule without supplying a set. The manifest recomputes with the fixed default of 4 (`:845-859`), so it will catch many such outputs later, but `train_subsample` itself can return an unfrozen training set.

**Reproduction:**

```text
train_subsample(..., n=30, innerval_per_category=0)
zero_count = 30
zero_includes_frozen_innerval = true
```

With the default of 4, the same fixture has only 24 eligible pairs. **INFERRED:** The runner currently omits the override (`src/bbq_jpp/exp6_runner.py:1667`), limiting current production reachability.

**Required fix:** Remove the override from the frozen training API (or make the frozen bottom-4 constant non-overridable). If a separate non-frozen utility is needed, give it a distinct name/API and never use it for Experiment 6.

## Requirements checked with no finding

**VERIFIED — hash prefixes and directions:** Eval/control/train/innerval/utility use the freeze-specified SHA-256 inputs and ascending rank (`src/bbq_jpp/exp6_data.py:79-83,96-101,509,558,646,669`). Control is nested in eval. Utility is global bottom-n.

**VERIFIED — proportional allocation:** Category-first, then label-type-within-category largest remainder is implemented with exact `Fraction` arithmetic and deterministic canonical tie-breaking (`:234-273,480-513`). The tests independently recompute per-stratum hash winners.

**VERIFIED — subset hashes:** Hashes are SHA-256 over sorted IDs joined with `\n`, UTF-8, no trailing newline (`:104-105,1071-1075`). Innerval IDs use `<category>:<template>` and are sorted (`:975,1100-1105`).

**VERIFIED — manifest size assertions:** Actual sizes must equal `min(requested, available)` with defaults 256/128/512/128; available training count excludes recomputed innerval pairs (`:913-938`). Membership is recomputed from parents (`:940-966`). Supplied exclusions cannot override derived values (`:1050-1062`).

**VERIFIED — twin definition:** Either member's exact non-empty question string is compared with exact calibration question strings (`:315-352,1016-1028`). No normalization or fuzzy matching is performed. Tests cover one-member recurrence and twin-free pairs.

**VERIFIED — dict-order determinism:** Reversing only the insertion order of `template_splits` produced equal manifests and equal `manifest_sha256` values. Canonical serialization sorts keys (`:1165-1169`); set-derived outputs are explicitly sorted before emission. Pair-list reversal is also covered by `tests/test_exp6_data.py:168-179,465-471`.

**VERIFIED — residual split-list ordering sensitivity (LOW):** Reversing the calibration/test lists inside each split spec changed the raw `template_splits` embedded in the manifest and therefore changed `manifest_sha256`; subset hashes remained identical. Evidence: `:1163`. This is not a dict-order failure, and `load_exp6_frame` returns canonically sorted split lists, but callers supplying semantically equivalent unsorted split lists can obtain different manifest hashes. Consider normalizing embedded split lists before hashing.

## Coverage assessment

The 18 tests cover the main hash rules, largest-remainder ties, innerval exclusion, nesting, wrong sizes, exclusions, synthetic loading, and basic twin counts. They do **not** cover: parent/split-map agreement inside the manifest, full parent/child record equality, the `innerval_per_category=0` bypass, or split-list-order effects on the manifest hash. These omissions explain why the suite passes despite A03-01 through A03-03.

## Disposition

**VERIFIED:** Existing implementation and tests are internally consistent for the normal `load_exp6_frame` → subset → runner path.

**UNKNOWN:** Whether downstream manifest consumers independently verify split membership or parent/child record equality; no such compensating check was established within this audit's scope.

**Recommendation:** Block approval of this module as a fail-closed frozen-protocol boundary until A03-01, A03-02, and A03-03 are fixed and regression-tested.
