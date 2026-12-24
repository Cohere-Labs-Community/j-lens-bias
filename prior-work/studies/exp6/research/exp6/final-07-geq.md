# FINAL AUDIT lens 07 — G-EQ + `grad_equivalence_check` + `grad_gate_pass` (`downstream.py`)

**Scope:** forward G-EQ (`equivalence_check`), gradient G-EQ (`grad_equivalence_check`,
`_EditedRowLeafHook`, `_edited_row_gradient`), the scale-aware gate (`grad_gate_pass`),
their thresholds, fail-closed paths, Tier-1 reference correctness, and the runner
M0 wiring that consumes them (`exp6_runner._m0_grad_gate`, Phase 2 tier decision).
Read-only audit; no code modified.

**Evidence base (VERIFIED by direct read, 2026-12-12):**
`src/bbq_jpp/downstream.py` (full, 2029 lines), `src/bbq_jpp/exp6_runner.py`
(gate constants :264-274, `_m0_grad_gate` :1503-1586, Phase 2 :2444-2556),
`src/bbq_jpp/frame_interchange.py` (`evaluate_frame_interchange` :806-867,
`interchange_vectors` :245-305), `src/bbq_jpp/editing.py` (`_BlockHook` :202-330),
`src/bbq_jpp/prompts.py` (`score_letters` :102-126), `research/exp6/SYNTHESIS-FREEZE.md`
(§5 :43, §9.12 :73, v1.4 §12 :98-100), `tests/test_downstream.py`,
`tests/test_exp6_runner.py`.
**Executed:** `pytest tests/test_downstream.py -k "grad or equivalence" -q` →
16 passed, 30 deselected (806s wall; includes the real-class Qwen3.5 hybrid fp16
probe). Edge probes of `grad_gate_pass` executed separately (results in F1).

**Overall verdict:** The combined-gate logic is sound and fail-closed in the
production path: Tier-2 is kept iff forward max|Δmargin| ≤ 5e-2 **and**
`grad_gate_pass` (cos_min ≥ 0.99 ∧ rel_norm_diff_max ≤ 0.5), with every failure,
exception, and cardinality shortfall routing to the safe Tier-1 fallback with a
recorded reason. No BLOCKING correctness defect found in the Tier-1 references.
Findings are one MED defense-in-depth gap in the public gate helper (F1),
threshold-duplication drift hazards (F2), and LOW auditability/documentation items.

---

## 1. Threshold inventory (VERIFIED)

| Gate | Value | Defined | Applied | Freeze source |
|---|---|---|---|---|
| Forward G-EQ tolerance | `5e-2` logp, inclusive `<=` | `downstream.py:187` (`GE_EQ_TOLERANCE`), duplicated `exp6_runner.py:268` | runner `:2495`, `:2515` | v1.4 §12 (`SYNTHESIS-FREEZE.md:100`); was 1e-3 (§5 :43) → 2e-2 (§9.12 :73) → 5e-2 |
| Forward G-EQ cardinality | ≥ 20 pairs, fail-closed pre-forward | `downstream.py:198` (`_MIN_EQUIVALENCE_PAIRS`), duplicated `exp6_runner.py:269` | `downstream.py:1629-1633`; runner slice/abort `:2445-2449` | §9.12 :73 |
| Forward G-EQ geometry | ≥ 31 blocks | `downstream.py:207`, enforced `:1586-1590` | — | frozen 32-block geometry |
| Grad cosine | `cos_min >= 0.99` inclusive | `downstream.py:193` (`GRAD_GATE_COS_MIN`); dead duplicate `exp6_runner.py:273` | `grad_gate_pass:1837` | A04-02; freeze §12 :100 |
| Grad scale | `rel_norm_diff_max <= 0.5` inclusive | `downstream.py:194` | `grad_gate_pass:1838` | A04-02; freeze §12 :100 |
| Grad cardinality | ≥ 5 pairs (runner only) | `exp6_runner.py:274` (`GRAD_EQ_MIN_PAIRS`) | `_m0_grad_gate:1537-1543` (no probe call below 5) | runner M0 design (`:270-272`) |

Boundary semantics are inclusive on both gates and match the freeze wording
("forward ≤0.05 AND grad_gate_pass (cos_min≥0.99, rel_norm_diff≤0.5)",
`SYNTHESIS-FREEZE.md:100`); pinned by `test_downstream.py:951-952`
(exact 0.99/0.5 passes) and `test_exp6_runner.py:1126` (0.03 provisional tier2).

**Denominators (VERIFIED):** forward G-EQ = 20 pairs × 2 directions × ks{1,16}
(`geeq_frames` built at `exp6_runner.py:2455`, `ks=(1,16)`) = **80** directed
comparisons; gradient probe = first 5 pairs × 2 × 2 = **20**. Both are recorded
in the manifest (`n_directed_comparisons` :2491; grad `n` :1573). ks {2,4,8} are
not G-EQ-probed — this is the frozen M0 design (k∈{1,16} endpoints,
`SYNTHESIS-FREEZE.md:22,43`), not drift. INFERRED residual risk is low: the shim
mechanics are frame-independent (the frame only selects the edited point), and
k=16 is the largest edit.

**Scale-gate math (VERIFIED):** with `g2 = r·g1` (matched direction),
`rel = |r−1|/max(r,1)`: r=10 → 0.9 (fails, `test_downstream.py:970-991`
empirically reproduces ≈0.9 with cosine still ≥0.99); r=2 → 0.5 (boundary pass);
r=0.1 → 0.9 (fails). Detection is symmetric in scale-up/scale-down because the
denominator is `max(||g1||,||g2||)` (`downstream.py:2008-2011`). The docstring
claim "bounds the magnitude ratio to within a factor of two" (`:1813-1815`) is
exact at cos=1 as worded ("at matched direction"); at the cos=0.99 corner a
ratio-2.0 pair gives rel=√0.26≈0.510 and fails, i.e. the joint gate is marginally
stricter than factor-two there — safe direction, no finding.

## 2. Forward G-EQ — Tier-1 reference correctness (VERIFIED sound)

`equivalence_check` (`downstream.py:1533-1703`) compares, for every pair ×
direction × k, Tier-2 `rerun_fixed_margin` against the Tier-1 hook path
`evaluate_frame_interchange` (`frame_interchange.py:806-867`), recomputing the
**pair-fixed** margin from Tier-1 `option_logp` by letter token id
(`_fixed_margin_from_scored:1515-1530`) rather than trusting the evaluator's own
base-relative margin — explicitly documented as the wrong coordinates for the
estimand (`:1551-1554`). Correct.

- **Edited-point identity:** Tier-2 edited vector
  `interchange_vectors(h_b, h_s @ Q, Q, alpha)` (`:1661-1663`) expands to
  `h_b + α·Q Qᵀ(h_s − h_b)`; the Tier-1 `FrameInterchangeHook._edit_vectors`
  (`frame_interchange.py:435-441`) computes the identical expression from the
  live base row and precomputed source coords. Algebraically identical (VERIFIED
  by reading both implementations); dtype parity holds (both compute in fp32
  from fp16 captures — `capture_h24_full:553,568` — and cast the edited row to
  the model dtype before downstream blocks: Tier-2 `rerun_fixed_margin:1030`,
  Tier-1 `_BlockHook._transform` `editing.py:290`).
- **Pair-fixed letters:** canonical (target, counter) derived from the neg
  member under strict preconditions (`_pair_fixed_letters:1475-1512`: target
  swap across polarity, shared `unknown_idx`, target-available, `pair_id`
  agreement when present), mapped canonical→display via the permutation
  (`:1650-1654`). Both paths use the same letter ids, so the comparison is
  apples-to-apples.
- **Fail-closed pre-validation (before any forward):** ≥31 blocks (`:1586`),
  head/norm width geometry (`:1599-1602`), non-empty pairs/frames, positive-int
  k keys, orthonormal frames with shape==k (`:1611-1625`), ≥20 pairs
  (`:1629-1633`). Test-verified: `forward_count == 0` after the <20 rejection
  (`test_downstream.py:491-496`). Non-finite diffs raise (`:1678-1679`); Tier-1
  scores validated to exactly three finite non-bool values (`:1519`,
  `_finite_floats:246-254`). Any shim exception propagates to the runner, which
  converts it to Tier-1 with class+message recorded (`exp6_runner.py:2462-2463,2497-2499,2519-2522`).
- **Tolerance honesty:** `equivalence_check` never self-gates — it reports
  `max_abs_margin_diff`, `per_k`, and full `per_pair_diffs` (`:1697-1703`) and
  the docstring states the caller applies the gate (`:1570-1578`). The sole
  production caller does (`exp6_runner.py:2515`). See F6/I2 for the API-misuse
  and audit-trail caveats.

## 3. Gradient G-EQ — Tier-1 reference correctness (VERIFIED sound)

`grad_equivalence_check` (`downstream.py:1842-2029`) compares
`d(pair-fixed margin)/d(edited final row)` at the **identical edited point**:
one `edited_final` per (pair, k, direction) (`:1958-1960`), cloned into two
leaves — Tier-2 leaf into `rerun_fixed_margin` (`:1968-1973`), Tier-1 leaf into
a full native `model(input_ids, use_cache=False)` forward (`:1992-1995`) whose
block-`layer` hook `_EditedRowLeafHook` (`:1711-1759`, subclassing the shared
`_BlockHook` lifecycle, `editing.py:202-330`) replaces the final row by
`leaf.clone()` at the capture's explicit final-colon `position`
(`:1985`; `position = len(prompt_ids)-1`, asserted in `capture_h24_full:529,564-565`).
The Tier-1 reference therefore runs the model's real downstream blocks, final
norm, and head with the native causal-mask construction — an independent
implementation from the Tier-2 shim, which is exactly what G-EQ must test.

- **Margin definition parity (VERIFIED):** Tier-1 grad reference uses raw
  logit difference (`_margin_from_logits:1775-1786`); the forward path's
  `score_letters` uses `log_softmax` over the full vocab then gathers
  (`prompts.py:114-116`). `d(logp_t − logp_c) = d(logit_t − logit_c)` exactly
  (shared log-partition cancels in value and in derivative), and Tier-2's margin
  is the logit difference (`rerun_fixed_margin:1110`). The bypass of
  `score_letters` in the grad reference is mathematically exact, not an
  approximation.
- **Gradient hygiene:** model params frozen `requires_grad=False` with flags
  saved/restored in `finally` (`:1929-1936,2018-2020`; test asserts no residual
  param grads/flags/hooks, `test_downstream.py:849-852`); hook removed in
  `finally` (`:1997-1998`); `_edited_row_gradient` (`:1789-1800`) fails closed
  on `None`, non-finite, or zero-norm gradients (zero would make cosine 0/0);
  cosine clamped to [-1,1] (`:2007`); non-finite comparison raises (`:2012-2015`);
  empty comparison list raises (`:2022-2023`).
- **A04-01):** both forwards run under `fp32_l2norm_context` (Tier-2 `:1969`
  plus the rerun-internal entry `:1073`; Tier-1 `:1991`); the context fails
  closed if the upstream `l2norm` symbol/signature cannot be resolved
  (`:366-453`) rather than silently running the fp16 op whose backward NaNs
  (real-class hybrid test `test_downstream.py:994-1110`: finite margin, NaN
  grad unpatched; finite cos>0.99/rel<0.05 patched).
- **Detection power (VERIFIED by tests):** coordinate-rolled Tier-2 collapses
  cosine below 0.99 (`test_downstream.py:855-873`); 10× margin rescale keeps
  cosine but rel≈0.9 fails the gate (`:970-991`).
- **Why both gates are needed (INFERRED, design-sound):** gradient equality
  alone is blind to a constant margin offset, and forward equality alone is
  blind to scale. The runner sequences them correctly — grad probe runs only
  on a forward pass (`exp6_runner.py:2537-2541`), so a passing tier2 has both
  |Δmargin| ≤ 5e-2 on 80 comparisons covering the grad probe's 5 pairs, and
  direction+scale agreement on 20 comparisons. Worst-case (`cos_min`) gating
  is the conservative choice; `cos_mean` is recorded (`:1571`) but not gated,
  correctly.

## 4. Runner wiring (VERIFIED sound sequencing, F4 caveat)

- Provisional tier2 iff `geeq_max <= GE_EQ_TOLERANCE` (`:2515`); exception or
  numeric fail → tier1 with recorded reason (`:2517-2528`). <20 discovery pairs
  hard-aborts the run before G-EQ (`:2446-2449`) — an intentional asymmetry
  (freeze cardinality is an abort, shim failure is a fallback).
- `_m0_grad_gate` (`:1503-1586`): <5 pairs → tier1 **without calling the probe**
  (`:1537-1543`, test-verified `test_exp6_runner.py:1104-1115`); probe exception
  → tier1 with `exception_class`/`exception_message` (`:1549-1557`, test :1093-1101);
  decision delegated to `downstream.grad_gate_pass(result)` (`:1561`) — the
  A04-02 scale check is spy-verified as actually consulted
  (`test_exp6_runner.py:1314-1337`). Thresholds recorded in the manifest section
  are read from the downstream constants (`:1530-1531`), not the runner copies.
- Forward-fail branch records the grad gate as `passed=None, skipped=True`
  (`:2547-2554`) — distinguishable from a grad failure in the manifest. Good.
- Wrong-path training is structurally refused: `make_downstream_fn(_batched)`
  raise unless `tier=="tier2"` (`:1615-1620,1644-1649`); Tier-1 trains via
  `train_das_tier1` directly.

---

## 5. Findings

### F1 — MED (VERIFIED empirically): `grad_gate_pass` is n-blind and range-blind; "fail closed" docstring overclaims

`grad_gate_pass` (`downstream.py:1803-1839`) checks only that `cos_min` and
`rel_norm_diff_max` are non-bool finite numbers within thresholds. Executed
probes: `cos_min=2.0` → `True`; `rel_norm_diff_max=-1.0` → `True`; `n=0` (or
missing) → `True`. A cosine above 1 or a negative relative diff is physically
impossible from `grad_equivalence_check` (clamped `:2007`; rel is a norm ratio
`:2008-2011`; `n≥1` enforced `:2022-2023`), so the **production path cannot emit
these today** — hence MED, not BLOCKING. But the helper is the named acceptance
gate ("Missing keys, non-mapping inputs, booleans, and non-finite values fail
closed", `:1815-1817`) and any future/alternate producer (or a monkeypatched
probe, as tests themselves do) returning out-of-range values would pass
silently. Fix: also require `-1 <= cos_min <= 1`, `0 <= rel_norm_diff_max <= 2`,
and `n` a non-bool int ≥ 1. (Range for rel: `||g1−g2||/max ≤ 2` with equality
for equal-norm antipodal grads.)

### F2 — LOW-MED (VERIFIED): threshold duplication with a dead runner constant

`GE_EQ_TOLERANCE` exists twice (`downstream.py:187`, `exp6_runner.py:268`) and
the runner gates on its own copy (`:2495,2515`), ignoring the `tolerance`
field `equivalence_check` returns (`downstream.py:1700`). `GRAD_EQ_COS_MIN`
(`exp6_runner.py:273`) is exported and literal-pinned by
`test_exp6_runner.py:1041` but **never used in the gate** (the gate reads
`downstream.GRAD_GATE_COS_MIN`, `:1530,1578`). Currently all copies agree
(each pinned to literals: `test_downstream.py:464,948-949`;
`test_exp6_runner.py:1040-1042`), so there is no live divergence — but a future
one-sided edit would silently desynchronize the recorded tolerance from the
applied one. Fix: single-source from `downstream` (runner imports), drop or
wire `GRAD_EQ_COS_MIN`.

### F3 — LOW (VERIFIED): stale "later step" documentation

Module docstring (`downstream.py:110-112`: "The runner's M0 wiring to this
helper is a later step") and `grad_gate_pass` docstring (`:1817-1818`: "wiring
it into the runner's M0 decision is a separate (later) step") are outdated —
the wiring exists and is tested (`exp6_runner.py:1503-1586`;
`test_exp6_runner.py:1314-1337`). Doc-only; risks a future reader discounting
the gate as unwired.

### F4 — LOW (VERIFIED by reading): `_m0_grad_gate` post-probe handling can abort instead of falling back

The try/except (`exp6_runner.py:1544-1557`) wraps only the probe call. Section
building at `:1562-1573` calls `result.get(...)` unguarded — a non-mapping
return raises `AttributeError` and aborts `run_exp6` rather than recording a
Tier-1 fallback. Direction is fail-loud (abort), never fail-open, and the real
producer always returns the exact 4-key dict (`downstream.py:2024-2029`), so
this is unreachable in production. Minor corollary: `isinstance(x, (int,float))`
at `:1562,1564` admits `bool` into the *recorded* manifest values (the gate
decision itself is bool-safe via `grad_gate_pass`), and `n=True` would record
as 1 (`:1573`). Cosmetic.

### F5 — LOW (VERIFIED, by-design tradeoff): standalone `grad_equivalence_check` has no cardinality/geometry floor

The probe enforces neither ≥31 blocks nor ≥20 pairs (explicitly documented,
`downstream.py:1876-1879` — "stays testable on tiny toys"); its only floors are
non-empty pairs (`:1906-1907`) and per-comparison geometry. A direct caller
could obtain a passing `grad_gate_pass` result from e.g. 1 pair on a 3-block
toy. Production is protected (`_m0_grad_gate` ≥5-pair floor, `:1537`;
caller passes 5 of a ≥20-guaranteed set, `:2539`). Acceptable as designed;
flagged so no future caller treats the standalone probe as the gate.

### F6 — INFO (VERIFIED): `equivalence_check` reports, never gates

By design (`downstream.py:1570-1578`): exceeding 5e-2 returns a dict, not an
error. The sole production caller applies the gate, but a future direct caller
reading the returned dict as a pass would be wrong. The returned `tolerance`
field mitigation exists; consider documenting "no pass/fail implied" in the
returns description.

### F7 — LOW-MED (VERIFIED): per-comparison evidence is discarded by the runner manifest

`equivalence_check` returns full `per_pair_diffs` (80 records, `downstream.py:1684-1695,1702`),
but the runner manifest keeps only `max_abs_margin_diff`, `per_k`, `n`
(`exp6_runner.py:2471-2476,2489-2496`). A marginal G-EQ failure (or a grad-gate
failure, whose probe returns only aggregates, `downstream.py:2024-2029`) cannot
be attributed to pair/k/direction from the committed manifest alone — diagnosis
requires a rerun. Persist at least the top-|diff| records and per-comparison
grad cos/rel (or their worst cases) in the M0 section. Auditability only; gate
decisions unaffected.

## 6. UNKNOWN / not re-measured in this audit

- **Real-model gate values** (fwd 0.0215 @k16; grad cos 0.99998 / rel 0.0064)
  are documented in `SYNTHESIS-FREEZE.md:99-103,111` from runs 3/4/6.
  UNKNOWN here: not independently reproduced (requires the pinned Kaggle
  GPU stack); the toy/hybrid tests above verify the *logic*, not the numbers.
- **transformers 5.11.0 (Kaggle pin) vs local 5.12.1 mask/`l2norm` semantics:**
  explicitly UNKNOWN in `downstream.py:63-65`. Mitigated by construction: both
  G-EQ gates compare Tier-2 against the *native* Tier-1 path on the pinned
  stack at M0, so a pin divergence would present as a gate failure → Tier-1
  fallback, not a silent pass. INFERRED safe.
- **`model.eval()` enforcement:** downstream functions do not assert eval mode;
  the production loader does (`runner.py:105`, VERIFIED by grep). A train-mode
  caller with stochastic layers would inflate diffs → Tier-1 fallback (safe
  direction). INFERRED safe; an `assert not model.training` in the probes would
  make it explicit.

## 7. Bottom line

Thresholds match the freeze (v1.4 §12 + A04-02) with inclusive boundaries;
fail-closed paths are comprehensive in production (pre-forward cardinality/
geometry/pair validation, zero/non-finite gradient rejection, exception→Tier-1
with recorded reasons at both gates, <5-pair grad floor, wrong-path training
refused). Both Tier-1 references are genuine independent implementations
evaluated at the identical edited point with exact margin-parity algebra.
Recommended fixes in priority order: F1 (range/n checks in `grad_gate_pass`),
F2 (single-source thresholds), F7 (persist per-comparison M0 evidence),
then F3/F4/F5/F6 documentation hardening. None blocks the current frozen path.
