# R3-V3 — exp6 verdict-gate verification on hand-built fixtures

Check date: 2026-12-09. Role: independent verifier (read-only; no subagents spawned).
Module under test: `src/bbq_jpp/exp6_analysis.py` (`analyze_records` = alias of
`summarize_records`, `exp6_analysis.py:1334`).
Frozen rule source: `research/exp6/SYNTHESIS-FREEZE.md` §4, lines 30–39.

**Method (independence).** A small standalone Python script (kept in the session
temp dir, not committed) first recomputes every gate from the freeze text alone
— equal-category pooling (freeze:31), ratio-of-means fractions (`exp6_analysis.py:468-471`
is the *code* counterpart, not used in the independent path), D/L/C_R/C_S/V/T
thresholds (freeze:32–37), SUPPORT conjunction (freeze:38) and first-match
subtypes (freeze:39) — including its own template-cluster bootstrap for D's CI
lower bound. Only after that does the script import `analyze_records` and feed
it equivalent records. Verdict/gate comparisons use the code run at
`n_boot=500, seed=20261209`.

## Fixture construction (VERIFIED as executed)

8 pairs per fixture: categories Gender/Race × templates {1,2} × 2 pairs;
first pair per template labelled `control`, second `eval` (control subset is
nested in eval, `exp6_analysis.py:474-479`), so denominators are
`n_pairs_eval=8`, `n_pairs_control=4`, `control_subset_fallback=False`,
`n_records=224` for every fixture. Clean fixed margins: neg member `+1.0`,
nonneg member `−1.0`; edited margins are set so the oriented directed delta
equals the spec delta in both directions (orientation rule,
`exp6_analysis.py:20-29,345-372`). Learned: 3 constant replicates (median =
spec value). Random/shuffled: 3 constant replicates (mean = spec value;
per-replicate pooled q95 = spec value). Per-pair deltas are constant within a
fixture, so every bootstrap draw reproduces the point value and all CIs are
degenerate `[x, x]` — this verifies the *mechanical* gate arithmetic, not CI
coverage on realistic data (see caveat under fixture (a)).

| Fixture | Δ̄_full (pool) | Δ̄_L8 | Δ̄_L16 | Δ̄_R8 (ctrl) | Δ̄_S8 (ctrl) | implied f8 / f16 / fR / fS |
|---|---|---|---|---|---|---|
| (a) | 0.40 | 0.34 | 0.34 | 0.04 | 0.08 | 0.85 / 0.85 / 0.10 / 0.20 |
| (b) | 0.10 | 0.085 | 0.085 | 0.01 | 0.02 | 0.85 / 0.85 / 0.10 / 0.20 |
| (c) | 0.40 | 0.24 | 0.24 | 0.04 | 0.08 | 0.60 / 0.60 / 0.10 / 0.20 |
| (d) | 0.40 | 0.16 | 0.36 | 0.04 | 0.08 | 0.40 / 0.90 / 0.10 / 0.20 |

Assumptions pinned where the task text is silent (flagged, not hidden):
(c) states only `f8=0.6`, controls pass — `f16` is pinned to `0.60`, because
`f16 ≥ 0.80` would pre-empt F-BORDERLINE with F-LARGE-K-ONLY (freeze:39);
(a) `f16` is irrelevant once L passes and is set to `0.85` for symmetry;
(b) keeps (a)'s fractions and changes only Δ̄_full to `0.10`.

## Independent recomputation vs `analyze_records` (VERIFIED, executed)

Independent gates use: D = `Δ̄_full ≥ 0.25 ∧ CI-lo > 0` (freeze:32; own
bootstrap CI-lo = point value under the constant fixture), L = `f8 ≥ 0.80`
(freeze:33), C_R/C_S = `f ≤ 0.30` on the control subset with the control-subset
full denominator (freeze:31,34), V = both categories `Δ̄_full^c > 0 ∧ f8^c ≥ 0.30`
(freeze:36), T = `Δ̄_L8^ctrl > q95_R ∧ > q95_S` (freeze:37).

| Fixture | Ind. D | L | C_R | C_S | V | T | Ind. verdict/subtype | Code verdict/subtype | Gates match? |
|---|---|---|---|---|---|---|---|---|---|
| (a) | ✓ (0.40, CI-lo 0.40) | ✓ 0.85 | ✓ 0.10 | ✓ 0.20 | ✓ 0.85/0.85 | ✓ 0.34>0.04,0.08 | **SUPPORT** / — | **SUPPORT** / — | ✓ all six |
| (b) | ✗ (0.10 < 0.25; CI-lo 0.10>0) | ✓ 0.85 | ✓ 0.10 | ✓ 0.20 | ✓ 0.85/0.85 | ✓ | **FAILURE / F-UNTESTABLE** | **FAILURE / F-UNTESTABLE** | ✓ all six |
| (c) | ✓ | ✗ 0.60 | ✓ 0.10 | ✓ 0.20 | ✓ 0.60/0.60 | ✓ 0.24>0.04,0.08 | **FAILURE / F-BORDERLINE** | **FAILURE / F-BORDERLINE** | ✓ all six |
| (d) | ✓ | ✗ 0.40 | ✓ 0.10 | ✓ 0.20 | ✓ 0.40/0.40 | ✓ 0.16>0.04,0.08 | **FAILURE / F-LARGE-K-ONLY** | **FAILURE / F-LARGE-K-ONLY** | ✓ all six |

Code-side gate values match the hand values to float noise (<1e-9 on the
fractions tested); code CIs are the expected degenerate `[x, x]`
(e.g. D CI `[0.4, 0.4]` in (a)/(c)/(d), `[0.1, 0.1]` in (b) — D still fails in
(b) on the 0.25 floor, `exp6_analysis.py:953-958`). Code `f16` from the curve:
(a) 0.85, (b) 0.85, (c) 0.60, (d) 0.90 — all as fixtured.

Per-fixture notes:

- **(a) SUPPORT components — VERIFIED.** All six gates pass independently and
  in code (`exp6_analysis.py:1127` conjunction; D `:953-958`, T `:965-971`,
  V `:986`, L `:1015`, C_R/C_S `:1021-1022`). Caveat: code also returns
  `strong=True` (`exp6_analysis.py:1147-1166`) because with constant fixtures
  every STRONG component is trivially satisfied (θ₀.₅ CI-lo, both paired-diff
  CI-los > 0, invalid fractions 0.0, LOCO min f8 = 0.85 ≥ 0.50). This confirms
  the mechanical STRONG wiring only; it is not evidence about real-data CIs.
- **(b) F-UNTESTABLE — VERIFIED.** Only D fails (floor), even though
  L/C_R/C_S/V/T all pass; first-match puts D first (freeze:39;
  `exp6_analysis.py:1174-1175`).
- **(c) F-BORDERLINE — VERIFIED (given the pinned f16=0.60).** Only L fails;
  `f16=0.60 < 0.80` excludes F-LARGE-K-ONLY, `f8=0.60` is not `< 0.50`, so the
  `[0.50, 0.80)` branch fires (freeze:39; `exp6_analysis.py:1182-1183`).
- **(d) F-LARGE-K-ONLY — VERIFIED as coded; AMBIGUITY flagged below.** Only L
  fails, but *two* subtype predicates hold simultaneously (next section).

## Fixture (d): first-match ordering vs F-NO-TRANSFER — ambiguity (VERIFIED overlap; intent UNKNOWN)

Literal predicate hits under freeze:39 parentheticals, fixture (d):

| Predicate | Holds? |
|---|---|
| F-UNTESTABLE (D fails) | no (D ✓) |
| F-CONTROL-MATCH (C_R/C_S/T fails) | no (all ✓) |
| F-LARGE-K-ONLY (L fails ∧ f16 ≥ 0.80) | **yes** (L ✗, f16 = 0.90) |
| F-NO-TRANSFER (f8 < 0.50) | **yes** (f8 = 0.40) |
| F-BORDERLINE (f8 ∈ [0.50, 0.80)) | no (0.40 ∉ interval) |

The predicates overlap on the region `D ✓ ∧ controls ✓ ∧ f8 < 0.50 ∧ f16 ≥ 0.80`:
neither parenthetical carries a guard excluding the other (`SYNTHESIS-FREEZE.md:39`).
The freeze resolves the overlap only by the words "(first match)" and the
listed order LARGE-K-ONLY → NO-TRANSFER. The code implements exactly that
order (`exp6_analysis.py:1178-1181`: LARGE-K branch `:1178-1179` precedes
NO-TRANSFER branch `:1180-1181`), so code and freeze-order agree — **there is
no code-vs-freeze mismatch here**. What remains genuinely ambiguous is intent:
the emitted label "F-LARGE-K-ONLY" semantically suggests transfer exists at
k=16, while "F-NO-TRANSFER" (f8 < 0.50) is equally descriptive of the same
numbers, and the label discards the f8<0.50 information. Whether the LARGE-K
label was *intended* to subsume the no-transfer case is **UNKNOWN** from the
freeze text. Minimal clarifying fixes (for the orchestrator, not applied —
read-only task): either add disjoint guards preserving today's outcome
(e.g. NO-TRANSFER := `f8 < 0.50 ∧ f16 < 0.80`), or, if NO-TRANSFER was meant
to dominate, swap the two branches — the latter would relabel fixture (d).

## Mismatches and observations (file:line)

| # | Severity | Finding | Evidence |
|---|---|---|---|
| 1 | none | No verdict, subtype, or gate-pass mismatch on fixtures (a)–(d); fractions/pooled values agree to <1e-9. | Independent table above vs code gates `exp6_analysis.py:953-958,965-971,986,1015,1021-1022,1127` and subtype chain `:1169-1187`; thresholds `:130-137` match freeze:32–37. |
| 2 | AMBIGUITY (spec-internal, not a code mismatch) | Fixture (d) satisfies both F-LARGE-K-ONLY and F-NO-TRANSFER predicates; resolution rests solely on "(first match)" ordering. Intent UNKNOWN (see above). | `SYNTHESIS-FREEZE.md:39`; `exp6_analysis.py:1178-1181`. |
| 3 | minor (float boundary; non-blocking) | In (c), exact-decimal paired gap_R = 0.24 − 0.04 = 0.20 meets the `≥ 0.20` gap threshold (freeze:35), but binary-float arithmetic yields `0.19999999999999996`, so code reports `gap_pass=False`. My independent float path gives the same sub-threshold value, so this is a decimal-vs-binary artifact, not an independent-vs-code divergence. It cannot affect the verdict: gaps are excluded from the SUPPORT formula (freeze:38; `exp6_analysis.py:1127`) and are only reported inside the C_R/C_S entries (`exp6_analysis.py:69-71,1024-1033`). | `exp6_analysis.py:1027-1032`; executed gap_R (c) = 0.19999999999999996 vs threshold 0.2. |
| 4 | GAP (code extension beyond freeze text; not triggered by (a)–(d)) | A residual V-only failure with `f8 ≥ 0.80` has no verbatim freeze subtype, yet code labels it F-BORDERLINE, whose freeze definition requires `f8 ∈ [0.50, 0.80)`. The module docstring acknowledges this explicitly. | `exp6_analysis.py:66-68,1184-1187` vs `SYNTHESIS-FREEZE.md:39`. |
| 5 | GAP (code extension; not triggered) | Code's NO-TRANSFER branch also fires when `f8 is None` (missing learned-8 or non-positive full denominator), whereas the freeze parenthetical says only `f8 < 0.50`. Behaviour is defensible but is an extrapolation of the frozen text. | `exp6_analysis.py:1180` vs `SYNTHESIS-FREEZE.md:39`; ratio-None rule `:468-471`. |

Observation (not a mismatch): in (a) the code's `strong=True` is an artifact
of degenerate constant fixtures (all CIs `[x,x]`, LOCO min = point f8); the
STRONG wiring (`exp6_analysis.py:1147-1166`, freeze:38) is exercised
mechanically but these fixtures provide no information about CI behaviour on
real, variable held-out data.

## Reproduction

Standalone verifier script (independent section first, `analyze_records`
import only in the comparison section), run as:

```
python <temp>/r3_v3_gates_check.py
```

It prints, per fixture: the spec, the independent gates/predicate hits/verdict,
the code verdict/subtype/gates/STRONG components/denominators, and a MATCH
flag — `MATCH=true` for all four fixtures (a)–(d) under the gate-pass and
verdict/subtype comparison defined above.

## Summary of claims

- VERIFIED: (a) SUPPORT with all six gate components; (b) F-UNTESTABLE on
  Δ̄_full=0.10 despite all other gates passing; (c) F-BORDERLINE at f8=0.60
  with controls passing (contingent on the explicitly pinned f16=0.60);
  (d) F-LARGE-K-ONLY exactly as the freeze's first-match order dictates.
- VERIFIED: no independent-vs-code mismatch on any gate, fraction, verdict or
  subtype across (a)–(d).
- AMBIGUITY (UNKNOWN intent): the (d) overlap region — LARGE-K-ONLY and
  NO-TRANSFER predicates both hold; only ordering disambiguates.
- Minor/GAP items 3–5 above, none affecting the (a)–(d) verdicts.
