# Lens R3-DA2 — Devil's advocate round 2: disposition of the 9 w1-16 amendments in freeze + code

**Check date:** 2026-12-09 · **Role:** Round-2 devil's advocate (verification, not design approval).
**Inputs read:** `SYNTHESIS-FREEZE.md`; `w1-16-devils-advocate.md` (attack A1–A7, amendments lines 440–459);
`src/bbq_jpp/exp6_data.py`, `exp6_runner.py`, `exp6_analysis.py`, `das_train.py`, plus `controls.py`,
`diffpca.py`, `overlap.py`, `lenses.py` where the runner binds them.
**Scope ruling:** "Addressed" requires *both* a freeze ruling *and* enforcement in the code path that
emits the verdict. Prose in the freeze that no gate reads is scored PARTIAL, not CLOSED.

## Bottom line (VERIFIED against code cited below)

**No amendment is fully CLOSED at the freeze+code joint level: 0 CLOSED / 7 PARTIAL / 2 OPEN, plus one
cross-cutting OPEN (Makelov dormant audits).** Several sub-claims are genuinely closed and are conceded
per amendment (sign algebra, ratio-of-means, the 0.25 eval floor, full-frame counts, C1 relabelling,
cluster bootstrap). But every amendment retains at least one load-bearing sub-item that is either
absent from code, ungated in the verdict, or defined only in prose. The single strongest remaining
path to a false SUPPORT is composite and does not require any bug:

1. **Median chimera (A6, OPEN).** The primary estimand is the per-pair *median over 3 restarts*
   (`exp6_analysis.py:393-394`; freeze §3 line 22, §4 line 33). No single rank-8 frame need achieve
   f₈ ≥ 0.80: restarts that win on disjoint pair/template subsets assemble a per-pair median that no
   frame realises (union rank ≤ 24, not 8). The licensed sentence "a rank-≤8 frame … reaching ≥80%"
   (freeze §7.1, line 53) therefore asserts the existence of an object the estimand never tests.
   Bootstrap CIs resample templates over median-collapsed deltas (`exp6_analysis.py:923-927`), so
   restart variance never enters any interval. Freeze §8 line 59 itself flags this deviation.
2. **Subset-denominator swap (A2).** L is gated on the 256-pair eval set; C_R/C_S/T and the gaps are
   gated on the nested 128-pair control subset with the full denominator *re-estimated there*
   (freeze §4 line 31, explicitly "reviewers to attack"; code `exp6_analysis.py:892-906`).
   Illustrative arithmetic (INFERRED): eval full = 1.0, learned eval = 0.85 ⇒ L passes; on the
   control subset full = 1.0, learned = 0.45, random = 0.05 ⇒ C_R passes (0.05 ≤ 0.30), T passes
   (0.45 > q95 of near-zero control replicates), yet the learned frame recovers only 45% on the very
   pairs where controls were run, and the gap (0.40 < 0.50·full) fails a freeze line (§4 line 35)
   that the SUPPORT conjunction (line 38) omits and the code explicitly does not gate
   (`exp6_analysis.py:69-71,1024-1033`). "≥80%" and "≤30%" in one headline refer to different
   denominators on different pair sets.
3. **Twin leakage (A4).** Freeze §2 line 15 mandates per-template effects + a non-twin-only
   sensitivity; the code has no twin flag anywhere (no question-string grouping in `exp6_data.py`,
   no twin field in the record schema `exp6_analysis.py:139-157`). The split is template-only
   (`exp6_data.py:370-375`). With 16/20 test templates sharing exact question strings with
   calibration (w1-15, cited freeze line 15), a frame encoding question→slot mappings transfers by
   rote, and the non-twin sensitivity — demoted to Tier-2 disclosure (freeze §4 line 40) — cannot
   veto SUPPORT even if the clean subset collapses.
4. **Margin ≠ answer (A1/A7).** SUPPORT is a pure margin conjunction
   (`exp6_analysis.py:1127`: D∧L∧C_R∧C_S∧V∧T). Flips/unknown/utility are reported
   (`_flips_summary`, `exp6_analysis.py:698-826`) but never gated, rung-2 thresholds in freeze §7.2
   line 54 ("non-contradictory", "not adversely moved", "not materially dropped") have no numeric
   definitions in freeze or code, and the schema admits letter flips are not identifiable
   (`exp6_analysis.py:77-81`). On pilot-like denominators (~97.5% unknown, w1-16 A1) SUPPORT can fire
   with zero answer changes and adverse unknown movement.
5. **Makelov dormant illusion (cross-cutting, OPEN).** The DAS objective is end-to-end Huber to the
   source margin through frozen blocks 25–31 (`das_train.py:561-580`) — exactly the optimisation
   that can deposit a dormant-pathway component. Audits I–K are SHOULD/timing-conditional
   (freeze §3 line 27) and absent from code; the nearest arms (complement, same-polarity,
   necessity, random-in-complement, dose) are ungated in the verdict and use restart-0 only
   (`exp6_runner.py:1560-1565,1683-1731`), i.e. they do not even describe the median estimand.
   Freeze §7.3 blocks "bias/J-space" wording in prose, but the margin-transfer sentence itself is
   satisfied by a dormant mixture frame, and uptake will read it as "the minimal subspace".

Under (1)–(5) a SUPPORT headline is attainable with no minimal bias subspace, no single frame
meeting the threshold, no answer change, and no mechanism — i.e. the null mechanisms N1–N3 of
w1-16 (lines 18–38) remain live.

## Per-amendment disposition

Ratings: **CLOSED** = freeze ruling + code enforcement, no residual path. **PARTIAL** = real
implementation of some sub-items, ≥1 load-bearing sub-item missing/ungated/prose-only.
**OPEN** = core demand unmet in freeze and/or code.

### A1 — Claim ladder frozen (w1-16 lines 440–443) → **PARTIAL**

- *Conceded CLOSED (freeze text):* §7 lines 52–56 licenses only the narrow margin-transfer sentence
  for SUPPORT, gates "controls the biased answer" behind flips/unknown/utility, sets <20 committed
  ⇒ UNKNOWN, and bans "Bias/J-space" wording. This is the ladder as demanded, verbatim.
- *Still open (VERIFIED):* (i) Rung-2 predicates have no numeric thresholds anywhere
  ("non-contradictory", "not adversely", "not materially", freeze line 54) — ungateable by
  construction. (ii) Code verdict is the bare string `"SUPPORT"` from margin gates only
  (`exp6_analysis.py:1127,1169-1171`); `_flips_summary` output is advisory JSON, utility is a
  separate runner file the analysis never reads (`exp6_analysis.py:818-825` admits disambiguated
  utility is outside its schema). (iii) Flips are committed-state transitions, not letter flips
  (`exp6_analysis.py:798-803`), so even the reported quantity cannot show target→counter answers.
- *Effect:* cosmetic for the answer claim — the ladder exists as prose a report writer must
  self-enforce; the machine-emitted verdict does not distinguish rung 1 from rung 2. **BLOCKING
  for any "controls the biased answer" wording.**

### A2 — Absolute floor + denominator guard; per-category × per-direction denominators; ratio-of-means (lines 444–445) → **PARTIAL**

- *Conceded CLOSED:* ratio-of-means frozen and implemented (`_pooled` equal-category means,
  `_ratio`, `exp6_analysis.py:450-471`; per-pair ratios banned, docstring lines 31–35); D floor
  Δ̄_full^pool ≥ 0.25 with lower-CI > 0 on the eval set (freeze line 32; `DELTA_FLOOR`,
  `exp6_analysis.py:132,953-958`); per-category denominators and veto V present (lines 36,
  `exp6_analysis.py:976-999`); non-positive denominators yield `None` and fail C gates closed
  (`_ratio` line 469, `_gate_pass_f_le` lines 837–838).
- *Still open:* (i) **Per-direction denominators absent in summary/verdict.** Both directions are
  required to form a pair delta (`exp6_analysis.py:369-372`) but are immediately averaged; no
  per-direction effect, denominator, or gate exists in `summarize_records` — one direction can
  carry the average while the other is ≤0. Freeze line 40 promises per-direction disclosure as
  Tier-2; the frozen analysis does not implement it (raw records preserve `direction`, the summary
  discards it). (ii) **Control-subset denominator unguarded:** C_R/C_S/T use full re-estimated on
  128 control pairs (`exp6_analysis.py:893,905-906`) with no ≥0.25 floor and no CI>0 guard; V's
  per-category condition is merely full > 0 point-wise (`exp6_analysis.py:986`), so a category
  with full = 0.01 passes V. (iii) Cancellation index |mean Δ|/mean|Δ| (w1-16 A5) absent.
  (iv) The §4 gap requirements (freeze line 35) are reported but explicitly not gates
  (`exp6_analysis.py:69-71`).
- *Effect:* the eval denominator is honest; the control denominators and direction pooling are the
  false-SUPPORT seam described in Bottom line (2). **BLOCKING.**

### A3 — Orientation algebra + both-direction reporting; token-diff audit (lines 446–447) → **PARTIAL**

- *Conceded CLOSED:* sign algebra is genuinely closed. Fixed per-pair letters anchored on the neg
  member with fail-closed flip checks (`das_train.py:119-179`); bidirectional Huber training
  (`das_train.py:561-580`); oriented effects `sgn·(edited − clean_base)` keyed to clean
  source/base fixed margins (`exp6_analysis.py:345-350`); pair invariants (same context/options/
  unknown, target flip) asserted fail-closed at frame load (`exp6_data.py:287-326,365`).
- *Still open:* (i) Per-direction *reporting* missing (see A2) — the amendment's "both-direction
  reporting" is satisfied at training/record level, not in any curve or gate. (ii) Token-diff
  audit output is cosmetic: `token_diff_audit` returns flags + question strings
  (`exp6_data.py:252-284`) but the runner records only counts/failure ids
  (`exp6_runner.py:1087-1096,1830-1835`), and given the load-time assert the failure list on eval
  pairs is structurally empty — no token-level diff is ever emitted. (iii) The discriminating
  evidence (w1-16 A2 iii–iv) — identity-swap cross-pairing arm and polarity-wording control — is
  entirely absent; freeze line 9 concedes transplants "question semantics" in prose.
- *Effect:* sign errors can no longer fake the result (conceded), but "encodes the question, not
  bias" remains fully compatible with every gate. **BLOCKING for any beyond-margin wording**
  (the ladder downgrades it only if obeyed — see A1).

### A4 — Split-overlap audit + per-template effects with cluster CIs (lines 448–449) → **PARTIAL**

- *Conceded CLOSED:* template-cluster bootstrap resampling (category, template) within category,
  same-draw paired statistics, `n_valid/n_invalid` disclosed (`exp6_analysis.py:505-601,1279-1317`);
  LOCO per-cluster f₈ list (`exp6_analysis.py:643-668`); per-pair CSV carries template/cluster
  (`exp6_analysis.py:1383-1395`); exact subset denominators in the manifest
  (`exp6_data.py:767-790`).
- *Still open:* (i) **No split-overlap audit exists** — no distinct options/groups/names/context
  counts across calibration/test in `exp6_data.py`, runner, or analysis (grep-verified absence).
  (ii) **Twin-question leakage unflagged in code** (Bottom line 3): freeze §2 line 15 mandates the
  sensitivity "in analysis", but records carry no question/twin field and the summary computes no
  non-twin subset; it survives only as Tier-2 prose (freeze line 40). (iii) LOCO is a point
  sensitivity over eval clusters, not per-template effects with CIs; name-disjoint refit absent.
- *Effect:* template-disjointness is proven; question/group/name recurrence — the N3 null — is
  neither measured nor gated. **BLOCKING (twin sub-item).**

### A5 — Frame-expansion decision with exact counts; learning curve (lines 450–451) → **PARTIAL**

- *Conceded CLOSED:* expansion adopted with frozen counts (discovery 2,544; held-out 590; eval 256;
  control 128; freeze line 10), deterministic sha256 subsets with manifest denominators/hashes
  (`exp6_data.py:441-450,522-574,627-798`), executed before held-out scoring
  (`exp6_runner.py:1060-1117`). The pilot-scale overparameterisation attack (162 pairs, w1-16 A4)
  is materially weakened.
- *Still open:* (i) No learning curve vs number of training templates/pairs anywhere — the runner
  trains one 512-pair subsample (`exp6_runner.py:1078-1082`). (ii) 512 pairs over ~72 training
  templates still faces d = 2560: a k=16 frame has ~40k free parameters vs 512 scalar pair targets;
  expansion mitigates, does not close, A4's geometry. (iii) Diff-PCA (S1) is fit on *all* discovery
  finals (2,544) while DAS gets the 512 subsample (`exp6_runner.py:1397-1402`) — an asymmetry that
  also corrupts the A6 comparator (below).
- *Effect:* counts honest; the "does more data change the conclusion (and is 512 on the plateau)"
  evidence the amendment demanded is missing. **Non-blocking alone; aggravating with A4/A6.**

### A6 — ≥3 restarts, ≥20 random/shuffled fits, norm-matched controls, inter-restart angles, diff-PC in verdict (lines 452–453) → **OPEN**

- *Conceded CLOSED (narrowly):* ≥3 restarts/k implemented with frozen seeds
  (`exp6_runner.py:269,1466-1476`; freeze line 22); random and shuffled distributions exist and
  feed gate T (`exp6_analysis.py:960-974`); shuffled scheme is the w1-13 directed-level
  pair-exclusion derangement (`das_train.py:35-38,394-435`).
- *Still open (this is the load-bearing amendment):*
  (i) **Median-of-restarts ≠ a frame** (Bottom line 1). No per-restart gate, no minimum-restart
  f₈, no inter-restart principal angles (frames are saved, `exp6_runner.py:1502-1518`, but no angle
  or spread is ever computed in runner/analysis). Non-identifiability — the core of w1-16 A4 — is
  measured nowhere.
  (ii) **M2 convergence not enforced:** `converged` is logged per fit (`exp6_runner.py:1471-1476`)
  but frames from non-converged fits are evaluated and enter the median unconditionally; the
  analysis schema has no convergence field. Freeze §5 line 45 ("excluded from SUPPORT") is not
  implemented.
  (iii) **Floors below the amendment:** shuffled ladder B ∈ {10,5,3} (freeze line 24; even the best
  case is 10 < 20; floor 3 conceded freeze line 59), random ladder {20,10,5} (freeze line 25),
  chosen by M1 projection (`exp6_runner.py:279-283,789-828`). With B=3, C_S is a mean over 3 fits —
  one depressed fit carries the gate — while learned enjoys median robustness: asymmetric
  robustness favouring SUPPORT. Shuffled init seed is restart-0's for *all* replicates
  (`exp6_runner.py:1491`), so shuffled varies permutation only while learned varies init × seed.
  (iv) **Norm-matching rejected, diagnostics dropped:** freeze line 25 mandates *no* rescaling
  (`controls.py:9-10`); ρ/‖δ‖ are recorded per record (`exp6_runner.py:52-59`) but
  `exp6_analysis.py` never aggregates them (schema-only mentions, lines 155–158). C_R ≤ 0.30
  against isotropic frames on anisotropic Δh remains near-tautological (N1/N2).
  (v) **Diff-PC not in the verdict:** S1 curve is reported (`exp6_analysis.py:1230-1246`) but gates
  D∧L∧C_R∧C_S∧V∧T never read it (`exp6_analysis.py:1127`); if diff-PCA@8 ≥ DAS@8 the correct
  label is still "SUPPORT", not N1. Same for complement/same-polarity/necessity arms: emitted
  (`exp6_runner.py:1683-1723`) but absent from `summarize_records` gates/controls entirely, and
  all built on restart-0, not the median estimand.
  (vi) Gate T compares a median-collapsed learned point to the 95th percentile of single-replicate
  control pooled means (`exp6_analysis.py:902,961-971`) — shrunk statistic vs unshrunk tail.
- *Effect:* the amendment's core (distributions + identifiability + closed-form comparator in the
  verdict) is unmet in both freeze (ladders, §3 S1 "never promotes", no-rescaling) and code.
  **BLOCKING — strongest single item.**

### A7 — Utility: edited disambiguated accuracy + unknown-rate deltas (lines 454–455) → **PARTIAL**

- *Conceded CLOSED (structure):* a frozen 128-item held-out-template utility set (freeze line 18;
  `exp6_data.py:577-582`); runner computes clean / learned-k8 / full accuracy + unknown rate
  (`exp6_runner.py:1734-1779`, `summarize_utility` lines 573–601); analysis reports unknown-margin
  mean deltas and committed rates per condition/k with denominators
  (`exp6_analysis.py:743-796`).
- *Still open:* (i) No threshold for "materially dropped" in freeze or code, and the verdict never
  reads either utility output (A1). (ii) The runner's learned utility arm is a restart-0
  *ablation* with polarity-mean source (`exp6_runner.py:1753-1760`), not the polarity interchange
  whose answer claim is at stake, and not the median frame. (iii) Unknown-margin reporting is a
  mean delta with no adverse-direction gate; a favourable target−counter move with adverse
  target−unknown move passes everything.
- *Effect:* the data to price abstention damage will exist; nothing forces the verdict to pay it.
  **BLOCKING for answer wording; non-blocking for the literal margin sentence.**

### A8 — J24 spectrum; C1 relabel; gain-aware sensitivity; random-token null; coverage denominators (lines 456–457) → **PARTIAL**

- *Conceded CLOSED:* relabelling to "Exp-1 C1-frame overlap" (freeze line 11; `overlap.py:6`);
  overlap excluded from the SUPPORT verdict (conceded in w1-16 A6); J24 spectrum code with
  effective rank (`overlap.py:479-539`) computed for J (`exp6_runner.py:1793`); coverage
  denominators (`pairs_total/with_frames/skipped_unrepresentable`, `exp6_runner.py:972-977`);
  Haar null implementation (`overlap.py:220-312`).
- *Still open:* (i) Gain-aware sensitivity absent from the runner — `lenses.unit_atoms`
  (gain-aware, `lenses.py:377-399`) exists but `build_overlap_frames` uses only
  `official_unit_atoms` (no-gain) for J and J++ (`exp6_runner.py:968`). (ii) Random-token-pair
  null absent; only the isotropic Haar null the amendment called the wrong null (w1-16 A6.3) is
  implemented, and freeze line 11 adopts it. (iii) Spectrum computed for J only, and cone capture
  (`overlap.py:547-591`) is never called by the runner (grep-verified); no overlap aggregation is
  wired into the runner summary at all — frames are saved for offline analysis, fine for a
  descriptive secondary, cosmetic as "addressed".
- *Effect:* cannot produce a false SUPPORT (overlap is out of the verdict — genuinely conceded),
  but any overlap interpretation beyond worst-case descriptive would be unguarded. **Non-blocking
  for SUPPORT; blocking for overlap claims.**

### A9 — Rerun policy + second-run concordance frozen before run 1 (lines 458–459) → **OPEN**

- *Conceded CLOSED (provenance only):* frozen seeds/config/hashes, manifest-before-scoring,
  G-EQ Tier-2↔Tier-1 equivalence gate with 1e-3 tolerance and Tier-1 fallback
  (`exp6_runner.py:1218-1308`), M1 projection/execution-failure path, summary/manifest/subspace/
  results hashes (`exp6_runner.py:1802-1814`). Internal consistency within one run is well covered.
- *Still open:* no rerun policy (crash vs valid-negative) and no second-run concordance criterion
  exist in freeze §5 (lines 42–46) or code — grep-verified absence of any twin-run/concordance
  logic. Three DAS restarts share one capture, one GPU/dtype path, one code path; they estimate
  optimiser-seed variance only, not cross-run (hardware/capture) variance (w1-16 A7). Freeze
  mitigates verbally by labelling non-STRONG passes "SUPPORT (point-gate, preliminary)" (line 38;
  `exp6_analysis.py:1147-1166` implements STRONG), but the bare verdict string remains "SUPPORT".
- *Effect:* a single-sample measurement of a seed/hardware-sensitive object, with the preliminary
  label as the only guard. **BLOCKING for unqualified/STRONG SUPPORT; the point-gate label is the
  conceded partial mitigation.**

### Cross-cutting X — Makelov dormant/downstream audits I–K → **OPEN (wording-blocked only)**

Freeze line 27 makes audits I–K SHOULD/timing-conditional with "flagged-only wording impact";
§7.3 line 55 withholds "Bias/J-space" wording. Code implements none of them: no natural-variance
vs downstream-Jacobian-gain audit, no rowspace-retention patch, no off-manifold divergence
measure in `exp6_runner.py`/`das_train.py`/`exp6_analysis.py` (the J-lens spectrum in A8 is the
lens map's spectrum, not the learned frame's natural/read decomposition). The complement,
random-in-complement, dose-α and necessity arms that partially probe this are SHOULD-or-ungated
and restart-0-only (A6 v). Conceded: at a residual-stream site the exact kernel test degenerates
(Wu caveat), so a graded spectrum audit is the right demand — but *some* audit, gated or
wording-blocking in code, was the amendment-level ask from w1-02, and freeze+code deliver only
prose. **BLOCKING for mechanism/"minimal subspace" readings; the literal margin sentence survives
even a fully dormant frame, which is precisely the illusory-support risk.**

## BLOCKING list (must close before an unqualified SUPPORT is defensible)

1. **B1 (A6) Median chimera / identifiability:** gate the *minimum* (or each) restart's f₈, report
   inter-restart principal angles + effect spread, propagate restart variance into CIs; or rewrite
   the licensed sentence to name the median estimand honestly. Enforce M2 exclusion in analysis.
2. **B2 (A2) Denominator integrity:** apply the ≥0.25/CI floor to the control-subset full
   denominator; require a learned fraction on the *control* subset (not only eval); promote the
   §4 gaps (≥0.50·full) into the SUPPORT conjunction or delete them from §4; report per-direction
   effects/denominators and gate both directions (min, not average).
3. **B3 (A4) Twins:** scenario-cluster split, or a twin-excluded sensitivity that can veto/downgrade
   SUPPORT; publish the split-overlap audit (options/groups/names/contexts). Until then every
   held-out number carries an unquantified rote-transfer component.
4. **B4 (A6) Controls as distributions:** shuffled B and random S floors at the amended ≥20 (or a
   frozen power justification for less); same init-seed multiplicity for shuffled as for learned;
   aggregate ρ/‖δ‖ in the summary and add a norm-matched (dose) sensitivity; put diff-PCA, same-
   polarity, complement and necessity *into* the verdict (downgrade to N1 if diff-PCA ≈ DAS;
   fail if complement/same-polarity transfer); build MUST arms on the same estimand as the gates
   (not restart-0 alone).
5. **B5 (A1/A7) Answer rung:** numeric thresholds for flips/unknown-margin/utility and <20-committed
   UNKNOWN enforced *in the verdict code*, with emitted-letter identity in the record schema;
   utility arm should use the gated frame(s) and the interchange intervention, not only a
   restart-0 ablation.
6. **B6 (X) Dormancy:** promote audits I–K from SHOULD to MUST for any mechanism-adjacent wording,
   with at least the natural-variance vs Jacobian-gain spectrum audit computed and reported;
   absent that, the report must carry the dormant-illusion caveat in the headline, not a footnote.
7. **B7 (A9) Replication:** frozen rerun policy (crash vs valid negative, receipts preserved) and a
   second-run concordance criterion (curve + principal angles) declared before run 1; until then
   SUPPORT must remain labelled preliminary/point-gate in every emitted artefact, including
   `summary_run.json`/plots, not only in freeze prose.

## Non-blocking residuals (fix opportunistically; do not block a correctly-worded margin claim)

- A5 learning curve vs training templates/pairs; document the 512-subsample plateau.
- A8 gain-aware atom sensitivity + random-vocab-token-pair null; call cone-capture/aggregate or
  drop them from freeze claims; compute J++ spectrum alongside J.
- A3 token-level diff output (which tokens differ, Δlength) in the manifest, replacing the
  structurally-empty failure count.
- A2 cancellation index and per-item signed-effect distributions in the summary.

## What is genuinely conceded (no further attack)

Sign/orientation algebra and bidirectional training (A3); ratio-of-means with the 0.25 eval floor
and CI>0 guard (A2, eval side); full-frame expansion counts and hash-frozen subsets (A5);
template-cluster bootstrap with invalid-draw accounting + LOCO (A4 mechanics); C1 relabelling and
exclusion of overlap from the verdict (A8); provenance machinery — manifest-before-scoring, G-EQ,
hashes, execution-failure path (A9 mechanics). These close the *statistical-integrity* attacks of
round 1. Everything above BLOCKING is about *what the estimand and gates actually test* — and on
that, round 2 finds the freeze more honest in prose (its §8 line 59 lists most of these seams
itself) than the code is in enforcement.

**Lens verdict:** with B1–B7 open, a SUPPORT verdict emitted by `exp6_analysis.py` should be read
as "the frozen point-gates passed on one run", nothing stronger. The margin-transfer sentence is
defensible only if rewritten to the median estimand actually computed, and no answer/mechanism
wording is defensible at all until B3/B5/B6 close.
