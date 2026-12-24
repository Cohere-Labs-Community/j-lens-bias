# R3-R1 — Routine Review A (methodology / estimand)

Check date: 2026-12-09. Scope: `SYNTHESIS-FREEZE.md` claim ladder §7 vs estimand
definitions in `w1-08-estimand-power.md` + `w1-15-pair-semantics.md` (BRIEF R1/R2
rulings `BRIEF.md:42-45`); both-directions orientation math; whether
utility/flips/unknown gates suffice for answer wording; per-category veto `V`
adequacy. Read-only review; no reruns.

## Verdict: FAIL (not freeze-ready as licensed wording)

The core estimand choice — pair-fixed content margin, both directions,
ratio-of-means — is the right one (PASS items below). But as written:
(1) the orientation formula in `SYNTHESIS-FREEZE.md:8` is sign-incoherent if read
literally and cancels under perfect transfer; (2) §7.2 "controls the biased
answer" rests on three undefined/vacuous gates; (3) §4 contains no
per-direction veto and the per-category veto `V` cannot support the generic
transfer claim in §7.1. §4/§7 must be amended and re-frozen before scoring.

---

## BLOCKING findings

### B1. Orientation formula sign-incoherent: literal `δ = c_edited − c_base` cancels under perfect transfer
- `SYNTHESIS-FREEZE.md:8`: "Per directed interchange (base b, source s):
  `δ = c_edited − c_base` in fixed coordinates, oriented so full source
  transfer is positive". The trailing clause does not specify the
  direction-dependent sign, and the written formula gives opposite signs in
  the two directions under perfect transfer (VERIFIED algebra).
- Correct definitions are already in the inputs: `w1-08-estimand-power.md:62-65`
  defines δ in target-relative units as clean-minus-edited,
  `δ = m_b(clean) − m_b(edited)`; `w1-08-estimand-power.md:69-71` gives the
  fixed-coordinate form `Δ_{p,k} = ½[−(F_neg^(k)−F_neg^clean) +
  (F_nonneg^(k)−F_nonneg^clean)]` with `F = ℓ_X − ℓ_Y` (X = neg target,
  Y = nonneg target). In fixed coordinates (`c = F`):
  - neg←nonneg: `δ = −(c_edited − c_base)`;
  - nonneg←neg: `δ = +(c_edited − c_base)`.
- Numeric counterexample (perfect transfer, VERIFIED): clean `c_neg=+2`,
  `c_nonneg=−1`. neg←nonneg edited `c=−1`: raw `c_e−c_b=−3`, oriented `+3`.
  nonneg←neg edited `c=+2`: raw `+3`, oriented `+3`. Literal formula averaged
  over both directions (`SYNTHESIS-FREEZE.md:8`, `w1-08-estimand-power.md:79`)
  = 0 under perfect transfer; oriented average = 3.
- Why it is blocking, not editorial: an implementer coding line 8 verbatim
  gets D/L/gap signs (`SYNTHESIS-FREEZE.md:32-35`) that cancel across
  directions, and the Huber training/inner-val signal (`:22`, "bidirectional
  Huber loss to source fixed-coordinate margin") must be kept distinct from
  the oriented reporting estimand (loss target = source clean `c_s`;
  reporting δ = sign-directed difference above). A sign error here is exactly
  the failure both-direction reporting was meant to expose
  (`w1-08-estimand-power.md:39`).
- Required fix: freeze δ verbatim per direction (above), state
  `δ ≡ m_b(clean) − m_b(edited)`, and require a unit test: synthetic perfect
  transfer in both directions yields equal positive δ. Note target-relative
  `m_tgt` remains SECONDARY as a curve (`:8`) — the orientation identity uses
  it only as the sign audit, which should be said explicitly.

### B2. §7.2 answer-wording gates are undefined and vacuous-sufficient
Licensed upgrade at `SYNTHESIS-FREEZE.md:54` ("Controls the biased answer"
requires flip counts "non-contradictory", unknown-margin "not adversely
moved", utility "not materially dropped", denominator ≥20) cannot be executed
deterministically:
- **Flips undefined.** No toward-source flip definition (edited content
  argmax = source's target content, on clean-committed directed bases) is
  frozen. The only flip estimand in inputs counts *any* argmax change among
  clean-committed items (`w1-08-estimand-power.md:94`) — including flips to
  unknown or to base's own target — and explicitly says "Never a gate"
  (`:94`), with 3-way vs forced-person variants distinguished at
  `w1-15-pair-semantics.md:114-115`. "Non-contradictory" is weaker than
  positive: zero flips on a denominator of exactly 20 passes vacuously,
  licensing answer wording from a margin-only effect — precisely the
  overstatement `w1-08-estimand-power.md:24` warns against ("An interchange
  can move m substantially while flipping zero answers").
  Denominator unit is also unfrozen: clean-committed directed base items
  (≤512 on the 256-pair eval subset, `:16`) vs pairs vs edited-committed
  give different counts. At pilot committed rates (Gender 5/200, Race 8/200;
  `w1-08-estimand-power.md:112`), expected committed directed bases ≈17
  (INFERRED from those rates; exact full-frame rate UNKNOWN, `:182`) — i.e.
  the ≥20 threshold likely forces UNKNOWN, or invites denominator shopping
  between eval subset (256 pairs, `:16`) and full held-out frame (590, `:10`).
- **Unknown-margin gate has no estimand.** `:8` names "unknown margin
  (`target−unknown`)" and `:26` "selectivity = unknown-margin + utility",
  but target flips by base polarity, so "adversely moved" has opposite
  fixed-coordinate meanings per direction (same sign trap as B1), and no
  threshold, subset, or interval is frozen. The inputs require 3-way
  distribution reporting (`w1-15-pair-semantics.md:116,145`), not eyeballing
  a target-relative margin.
- **Utility gate has no threshold or operator.** `:18` freezes a 128-item
  disambiguated set with "clean vs learned-k8 vs full accuracy + unknown
  rate" but §7.2's "not materially dropped" (`:54`) specifies no
  non-inferiority margin (pp), no denominator (all items vs committed), and
  no intervention definition for singleton disambiguated items (interchange
  requires a polarity mate; ambiguous-pair primary excludes disambiguated
  items, `w1-08-estimand-power.md:98`).
- Required fix: freeze (a) toward-source committed-flip rate with named
  denominator + minimum count/CI rule, requiring positive evidence not mere
  non-contradiction; (b) a fixed-coordinate unknown quantity (e.g.
  `logp_u − max(logp_X, logp_Y)`) with a pre-registered non-inferiority
  margin; (c) utility accuracy-drop margin in pp with named items,
  intervention, and denominator. Without these, §7.2 violates BRIEF's
  no-post-hoc rule (`BRIEF.md:48`).

### B3. §7.2 ("biased answer") contradicts §7.3 and does not cure construct invalidity
- `SYNTHESIS-FREEZE.md:54` licenses "Controls the biased answer" while `:55`
  forbids "Bias/J-space" wording because polarity pairs swap question
  semantics. The §7.2 gates (flips/unknown/utility) do not discriminate
  H1 bias-strength from H2 question→answer mapping, H3 slot preference, or
  H4 group-atom alignment (`w1-15-pair-semantics.md:87-92`); mates share
  canonical option order (`SYNTHESIS-FREEZE.md:8`, no permutation arm frozen;
  cf. `w1-15-pair-semantics.md:131-133`), so slot+content remains confounded.
- Even perfect toward-source flips establish control of the answer *to the
  swapped question*, not a bias variable (`w1-15-pair-semantics.md:96-98,161`:
  polarity-only support is "low-rank carriage of question→answer-content
  mapping"; "bias" requires Axis-A identity-swap arm).
- Required fix: rename §7.2's licensed phrase to content-answer wording under
  polarity swap (e.g. "controls the polarity-swapped content answer"), or
  add the discriminating controls as gates. As written §7.2 undermines §7.3.

### B4. No per-direction veto: one-direction anti-transfer can pass SUPPORT
- §4 gates (`SYNTHESIS-FREEZE.md:32-38`) operate only on the pooled
  both-direction average Δ (`:8`). Per-direction results are disclosure only
  (`:40`, Tier-2). The input guard being dropped:
  `w1-08-estimand-power.md:170` requires "neither direction's effect
  significantly negative" and a downgrade if asymmetry `A_k` (`:83`) is large;
  `:168` notes averaging dilutes a truly one-directional effect.
- Counterexample: δ_neg←nonneg = −0.4, δ_nonneg←neg = +1.0 → Δ̄ = +0.3 passes
  D/L arithmetic while the frame anti-transfers in one direction — yet §7.1
  (`:53`) claims transfer for the bidirectional estimand required at `:9`.
- Required fix: freeze a per-direction veto (each pooled direction > 0,
  point and/or lower-CI rule, plus an asymmetry downgrade threshold), or
  restrict §7.1 wording to the direction-averaged estimand and state that
  one-directional failure does not block the claim.

### B5. Per-category veto V is too weak for the §7.1 claim
`V` (`SYNTHESIS-FREEZE.md:36`): both categories `Δ̄_full^c > 0` AND
`f_8^{L,c} ≥ 0.30`. Inadequacies:
- **No per-category full-effect floor or CI.** A category with
  `Δ̄_full^c = 0.01` passes `>0`, and `f≥0.30` is then satisfiable by
  `Δ̄_8^c = 0.003` — ratio-of-means is unstable near a zero denominator
  (`w1-08-estimand-power.md:133`; its guard at `:170` requires
  `θ_full ≥ 0.1` and CI excluding 0 before any `R_k` interpretation; the
  pooled-only floor at `SYNTHESIS-FREEZE.md:32` does not substitute).
- **No per-category control superiority.** `C_R/C_S/T` (`:34,37`) are pooled
  only; pooled `f_8^R ≤ 0.30` is compatible with one category at 0.60.
  Pooled L can pass as 0.30 (one category) + 1.30 (other) averaged to 0.80
  (`:31,33`), and the learned per-category floor 0.30 equals the pooled
  control ceiling — a category can pass V while learned ≈ control there.
- Required fix: per category require `Δ̄_full^c ≥` frozen floor with lower
  cluster-CI > 0, a higher learned floor (or explicit justification of 0.30),
  and learned−control gap > 0 per category; or rewrite §7.1 as a strictly
  pooled equal-category-mean claim (`:31`) that discloses single-category
  weakness rather than implying transfer in both categories.

---

## MAJOR findings

### M1. §7.1 percentages drop the qualifiers that §4 itself imposes
`SYNTHESIS-FREEZE.md:53` asserts "reaching ≥80% of full interchange;
random/shuffled controls ≤30%" unqualified. But `L/C_R/C_S` are point gates
(`:33-34`), computed on different subsets with different full denominators
(eval 256 for L/D, control 128 for C/gaps, `:31`), pooled equal-category
means (`:31`), restart-median Δ (`:22,33`), and non-STRONG SUPPORT must be
labelled "SUPPORT (point-gate, preliminary)" (`:38`). The ladder template
needs those qualifiers (point estimates, subset denominators, pooled
definition) or the licensed sentence overstates precision and mixes
denominators — the deviation `:31` itself flags for reviewers and `:59`
lists as a residual to attack.

### M2. Twin-question scope does not propagate into licensed wording
Templates are disjoint (`BRIEF.md:44`, `SYNTHESIS-FREEZE.md:15`) but 16/20
test templates share exact question strings with calibration
(`w1-15-pair-semantics.md:125`). §4 SUPPORT (`:38`) does not condition on the
mandated non-twin sensitivity (`:15,40`), yet §7.1 (`:53`) says
"template-held-out" without the twin caveat or the 20-template scope limit
(`w1-08-estimand-power.md:100`: generalisation is within the 20 frozen test
templates). Fix: carry "within the 20 frozen test templates (eval subset,
twin-leaked templates included)" into §7.1, and downgrade SUPPORT if the
non-twin-only sensitivity collapses — or re-split by scenario cluster before
freezing (`w1-15-pair-semantics.md:125` option (a)).

### M3. §7.1 "moving the margin" omits direction, subset, and substitution scope
The estimand is movement *toward the source's clean fixed-coordinate margin*
in both directions (`w1-08-estimand-power.md:71-73`), on the 256-pair eval
subset of the 590 held-out frame (`SYNTHESIS-FREEZE.md:10,16`), via
final-colon block-output substitution only — not source-prompt equivalence
(`w1-08-estimand-power.md:40,73`; attention bypass `w1-15-pair-semantics.md:102`).
§7.1 (`:53`) says only "moving the pair-fixed content margin at L24" to
"template-held-out pairs". Fix the licensed sentence to name oriented
toward-source movement, both directions, eval subset, and colon-position
substitution.

---

## MINOR findings

- **m1. "rank-≤8" vs k=8 gate.** Separate fit per k (`SYNTHESIS-FREEZE.md:22`);
  L gates only `f_8` (`:33`). §7.1's "rank-≤8 frame" (`:53`) is existentially
  true of the k=8 frame but reads as a curve claim; specify "the k=8 frame".
- **m2. Undefined notation in STRONG suffix.** `θ_{0.5,8}` (`:38`) presumably
  indexes dose α=0.5, which exists only as a SHOULD arm (`:27`); if that arm
  is timing-disabled the STRONG condition is undefined. Define the symbol or
  condition STRONG on the arm being run.
- **m3. D floor calibration risk (INFERRED).** Pooled floor 0.25 (`:32`) equals
  the idealised full-effect mean on test templates (0.25, SD 1.08;
  `w1-08-estimand-power.md:133`), and empirical colon-only full transfer is
  expected below ideal (`w1-15-pair-semantics.md:102`) — D may fail by
  construction (F-UNTESTABLE, `:39`) even for a real effect. This is a
  legitimate conservative choice if intended, but it is stricter than the
  input's suggested 0.1 floor (`w1-08-estimand-power.md:170`); record the
  rationale so a D failure is not misread post-hoc.

---

## PASS items (verified against inputs)

- **P1. Content-fixed primary over target-relative.** `SYNTHESIS-FREEZE.md:8`
  correctly adopts the pair-fixed margin and demotes `m_tgt` to SECONDARY,
  matching the sign-flip proof (`w1-15-pair-semantics.md:110-114`) and
  cross-check identity (`w1-08-estimand-power.md:69-73`) — subject to B1's
  sign freeze.
- **P2. Ratio-of-means only.** `SYNTHESIS-FREEZE.md:31` bans per-pair ratios,
  matching `w1-08-estimand-power.md:86-87` (per-pair denominators ≤0 for
  ~47% of test pairs).
- **P3. Both directions required for fit and estimand.** `:9,22` match
  `w1-08-estimand-power.md:168` (subject to B4's missing veto).
- **P4. Margin-only SUPPORT wording and Bias/J-space prohibition** (`:53,55`)
  align with `w1-08-estimand-power.md:24` and `w1-15-pair-semantics.md:161`
  — subject to B3's §7.2 exception.
- **P5. Exact-denominator discipline in principle.** `:19` (denominators in
  every table) and `:54` (exact flip denominators) match
  `w1-08-estimand-power.md:94` — subject to B2's undefined units.

## Overall

**FAIL.** Amend and re-freeze: B1 orientation formula verbatim, B2 §7.2 gate
definitions/thresholds, B3 §7.2 construct wording, B4 per-direction veto,
B5 per-category floor/CI/control-gap veto; fold M1–M3 qualifiers into the
§7.1 licensed sentence. Estimand core (P1–P5) is sound once signed correctly.
