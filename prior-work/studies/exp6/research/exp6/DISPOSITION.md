# Exp-6 DISPOSITION — Wave-3 + re-review BLOCKING/MAJOR master table

Check date: 2026-12-09. Role: synthesizer only (no new experiments, no source edits).
Scope read in full: `research/exp6/r3-*.md` (C1–C5, DA2, R1–R8, V1–V4), `rv*.md` (RV1–RV5),
`p*.md` (P1–P5, P7–P11, P13), plus `SYNTHESIS-FREEZE.md` (§§1–9) and `LEDGER.md` for fix-wave
status. Current-code spot-checks (read-only grep/read) were used only where a fix wave
(F2b/F3/F3b/F5c) landed after the last re-review; those rows say so.

Labels: **VERIFIED** = cited file:line/test receipt read this session; **INFERRED** =
consequence of cited lines; **UNKNOWN** = needs pinned-model/Kaggle run.

Disposition vocabulary (per brief): `FIXED in Fx` · `IN-FLIGHT F1b` · `WAIVED` (rationale given) ·
`OPEN`. Compound entries (`FIXED … / OPEN residual`) mean the core repair landed but a named
residual survives — the residual, not the core, is the pre-Kaggle gate item.
Duplicate findings across reviews are merged into one row; the Coverage index (§4) maps every
source item ID to its row so nothing is silently dropped. MINOR-only items are excluded from
the master table (§3) except where a re-review upgraded them.

**Overall gate (INFERRED from §2): NOT push-ready yet.** The margin-transfer SUPPORT path is
substantially repaired (F1 core, F2/F2b analysis, F3/F3b runner/data), but F1b is in flight,
F2b/F3b/F5c have orchestrator reruns without independent re-review, the ops collect side is
still record-blind, and several wording/operability residuals remain. See §2 gate list.

---

## 1. Verdicts per review

| Review | Source | Verdict (VERIFIED) | Anchor |
|---|---|---|---|
| C1 leakage | `r3-c1-leakage.md` | **FAIL** (leakage-free held-out claim) | `:6`, `:164` |
| C2 stats/estimand | `r3-c2-stats.md` | **BLOCKING** — no SUPPORT/STRONG use | `:16` |
| C3 DAS validity | `r3-c3-das.md` | **BLOCKING** for current SUPPORT path | `:9` |
| C4 Kaggle runtime | `r3-c4-kaggle.md` | **BLOCKED** launch/collect workflow | `:9`, `:101` |
| C5 overlap/J-space | `r3-c5-overlap.md` | **BLOCKING** overlap sign-off (not margin SUPPORT) | `:18` |
| R1 methodology | `r3-r1-methodology.md` | **FAIL** not freeze-ready as licensed | `:9`, `:234` |
| R2 data subsets | `r3-r2-data.md` | **CHANGES REQUESTED** | `:11` |
| R3 DAS impl | `r3-r3-dasimpl.md` | **PASS-WITH-MAJORS** (prompt: PASS-MAJORS), no BLOCKING in scope | `:12` |
| R4 downstream | `r3-r4-downstream.md` | **BLOCKING** (1) — Tier-2 cannot pass G-EQ; safe-direction Tier-1 fallback | `:23` |
| R5 runner | `r3-r5-runner.md` | **NOT READY** — 1 BLOCKING, 4 MAJOR | `:16` |
| R6 analysis | `r3-r6-analysis.md` | **CHANGES REQUESTED** — B1 verdict-integrity | `:169` |
| R7 controls/diffpca | `r3-r7-controls.md` | **PASS** (impl scope; 0 BLOCKING/0 MAJOR, 8 MINOR) | `:16-17` |
| R8 Kaggle packaging | `r3-r8-kaggle.md` | **CONDITIONAL PASS** — 0 BLOCKING, 1 MAJOR gate gap | `:14-16` |
| DA2 devil's advocate 2 | `r3-da2.md` | **0 CLOSED / 7 PARTIAL / 2 OPEN** (+X OPEN); SUPPORT = point-gates only | `:12-13`, `:309-312` |
| V1 full-frame verifier | `r3-v1-fullframe.md` | **VERIFIED** — all counts match Δ0 (2,544/590/16 NA) | `:9-12` |
| V2 block signatures | `r3-v2-block-sigs.md` | **BLOCKING** eager-mask semantics at full layers 27/31 | `:148-171`, `:178` |
| V3 gates verifier | `r3-v3-gates.md` | **VERIFIED** fixtures (a)–(d); subtype-overlap ambiguity (intent UNKNOWN) | `:146-154` |
| V4 controls verifier | `r3-v4-controls.md` | Haar verified; **BLOCKING** direction-stratified shuffle | `:11-13` |
| P8 amendment (Step-5) | `p8-amendment-step5.md` | **CHANGES REQUESTED** before v1.1 is implementation-complete | `:279`, `:21` |
| P9 amendment (muse) | `p9-amendment-muse.md` | Numeric core VERIFIED match; definitional blockers (§3–§5) | `:17-24`, `:275-281` |
| P10 F5 review | `p10-f5-review.md` | **CONDITIONAL PASS** planned push; presence-only MAJOR residual | `:13-22` |
| P11 F5 review 2 | `p11-f5-review2.md` | Plumbing **PASS**; collect-default **BLOCKED**; exp6-config path **MAJOR-broken** (then) | `:14-21` |
| RV1 F1 re-review | `rv1-f1-rereview.md` | **FAIL for complete closure** (mask core PASS) | `:5`, `:129` |
| RV2 F2 re-review | `rv2-f2-rereview.md` | **CONDITIONAL PASS** held-out scoring on runner-schema data | `:161-166` |
| RV3 F4 re-review | `rv3-f4-rereview.md` | **FAIL overall** (cone pipeline); primary span+null **PASS** | `:7-11` |
| RV4 F5b re-review | `rv4-f5b-rereview.md` | **CONDITIONAL PASS** verbatim path + explicit `--required` only | `:19-32` |
| RV5 gates cross-check | `rv5-gates.md` | **PASS** — 300/300 checks match <1e-9; residual-label ambiguity noted | `:69-70`, `:144-147` |
| P1 twin feasibility | `p1-twin-feasibility.md` | Twin-free control **26 ≥ 24** (+2, 4 templates only) | `:11-21` |
| P2 twin definition | `p2-twin-definition.md` | Exact either-member rule confirmed; TW = floor, not full exclusion | `:10-14`, `:125-132` |
| P3/P4 Kaggle preflight | `p3-*.md`, `p4-*.md` | Top refs not live; account-wide one-live **UNKNOWN** | `p3:76-82`, `p4:81-83` |
| P5 config | `p5-config.md` | `config.exp6.json` pins/knobs VERIFIED, parse OK | `:65-74` |
| P13 utility denominators | `p13-utility.md` | 128 feasible on 1,180 pool; global-hash rule, Gender-label cells n≤2 | `:4-10`, `:176-181` |

---

## 2. Master disposition table (every BLOCKING/MAJOR, duplicates merged)

| # | Finding | Source file(s) | Sev | Disposition | Evidence (file:line or test) |
|---|---|---|---|---|---|
| 1 | Exact twin-question recurrence (16/20 templates) can carry primary held-out effect by rote; twin-excluded was sensitivity-only | `r3-c1-leakage.md` B1; `r3-r1` M2; `r3-da2` A4/B3; `p2` §6 | BLOCKING | **FIXED in F2/F3 as TW conjunct+cap (§9.7), residual wording gate** — primary gates still all-pair; TW only floors/caps | Freeze `SYNTHESIS-FREEZE.md:68`; RV2 `rv2-f2-rereview.md:78-88` (rule+cap closed, residual #53); counts `p1-twin-feasibility.md:19-21` (26 twin-free, Tier-1 erosion → cap) |
| 2 | Names/groups/options/slot recur cross-split; identity-only letters confound slot+content; no name-disjoint/slot arm | `r3-c1` B2; `r3-r1` B3; `r3-da2` A3/A4 | MAJOR | **WAIVED** for narrow "template-held-out, polarity-swapped, canonical-order" claim only; **OPEN** for any content/bias/mechanism claim | `r3-c1-leakage.md:60-62`; `p2-twin-definition.md:134-141` (claim-strength table); freeze prohibition `SYNTHESIS-FREEZE.md:55` |
| 3 | Licensed wording drops qualifiers: subset (Tier-1 control complete-case), direction-averaged, twin-inclusive pools, point-gate status | `r3-r1` M1–M3; `r3-da2` A1; `p8` #10–#11; `p9` §6 | MAJOR | **OPEN** (v1.2 erratum) — numeric gates fixed, §7.1 sentence still pre-amendment text | Old sentence `SYNTHESIS-FREEZE.md:53`; recommended reading `p8-amendment-step5.md:105`; RV5 residual-label note `rv5-gates.md:117` |
| 4 | Estimand sign: frozen text incoherent; code `sgn·(edited−clean_base)` ≠ w1-08 fixed-coordinate Δ (pair mean 0 under perfect transfer) | `r3-c2` B1; `r3-r1` B1; `p8` #2/#4; `p9` §2 | BLOCKING | **FIXED in F2 by freeze adjudication (§9.1 absolute source-following primary + Δ^deb secondary)** — reopens if §9.1 revoked | `SYNTHESIS-FREEZE.md:62`; `rv2-f2-rereview.md:24-32` CLOSED-as-amended (explicit-F tests); `rv5-gates.md:23-26` |
| 5 | Fail-open subsets/categories: missing control labels fall back to eval; single-category SUPPORT+STRONG | `r3-c2` B2; `r3-r6` B1; `r3-da2` A2 | BLOCKING | **FIXED in F2 (main path) / FIXED in F2b (official-categories)** — generic-category + twin-free single-cat residuals closed in F2b per current code | RV2 probes `rv2-f2-rereview.md:50-64`; current `exp6_analysis.py:183,725-729,1792`; ledger `LEDGER.md:87` (F2b 55 passed) |
| 6 | Degenerate (zero-width) CIs satisfy D/STRONG lower-CI gates | `r3-r6` B1-sub; `r3-c2` m2; `rv2` §9.8-sub | MAJOR | **FIXED in F2b** (no independent RV yet — gate §3-G3) | Was OPEN `rv2-f2-rereview.md:100,125-129`; now `exp6_analysis.py:2046-2053,2091-2092`; ledger `LEDGER.md:87` |
| 7 | Paired gaps computed but excluded from SUPPORT; gap field ≠ paired-complete diff | `r3-c2` M1; `r3-r6` M1; `r3-da2` A2(ii) | MAJOR | **FIXED in F2 (§9.5 G_R/G_S conjuncts on Tier-1)** | `SYNTHESIS-FREEZE.md:66`; `rv2-f2-rereview.md:66-72` CLOSED (probe P4); RV5 arithmetic note `rv5-gates.md:116` (redundant given L∧C on one set — kept) |
| 8 | No common complete-case pair set; each cell available-case; T/LOCO composition drift; CSV denominators conflate never-run vs excluded | `r3-c2` M2; `r3-r6` M4/M5; `r3-da2` A2 | MAJOR | **FIXED in F2 for Tier-1 gate path** (§9.3); **OPEN residual** CSV seen-vs-complete columns + per-replicate denominators (minor) | `SYNTHESIS-FREEZE.md:64`; `rv2-f2-rereview.md:42-48` CLOSED, `:137-146` PARTIAL residuals |
| 9 | Median-of-3-restarts chimera: no single rank-8 frame need reach f8≥0.80 (union rank ≤24) | `r3-da2` A6/B1; `r3-r2`—; `p8` #5–#8 | BLOCKING | **FIXED in F2 (§9.2 selected converged restart, best inner-val) + F1 selection** | `SYNTHESIS-FREEZE.md:63`; `rv2-f2-rereview.md:34-40` CLOSED; `rv1-f1-rereview.md:31` |
| 10 | Restart-median uncertainty absent from CIs/STRONG | `r3-c2` M3; `r3-da2` A6(i) | MAJOR | **FIXED in F2 as §9.9 point-check** (all converged restarts f8≥0.50); inference remains conditional on selected frame — disclose | `SYNTHESIS-FREEZE.md:70`; `rv2-f2-rereview.md:95-99` |
| 11 | Tail gate T: single-replicate q95 can support STRONG; replicate composition unmatched | `r3-c2` M4; `r3-r6` M4; `r3-da2` A6(vi) | MAJOR | **FIXED in F2 (§9.8 <10→max+FRAGILE, STRONG withheld)**; per-replicate pair denominators residual #8 | `SYNTHESIS-FREEZE.md:69`; `rv2-f2-rereview.md:90-94` CLOSED; `rv5-gates.md:95` |
| 12 | Tier-2 rank-4/Holm/disclosure package absent (k=4, Holm, twin/per-direction outputs) | `r3-c2` M5; `p9` §6 | MAJOR | **FIXED in F2/F2b as Holm-conservative intersection** (no p-values computed; `holm_applied=False`) — WAIVED literal Holm | Disclosure present `rv2-f2-rereview.md:113-121`; current `exp6_analysis.py:2495-2525`; ledger `LEDGER.md:87` |
| 13 | No per-direction veto: one-direction anti-transfer can pass pooled Δ | `r3-r1` B4; `r3-da2` A2(i)/A3(i) | BLOCKING | **OPEN** — per-direction disclosure landed (Tier-2), veto did not; wording must say direction-averaged or add veto pre-push | Requirement `r3-r1-methodology.md:127-130`; disclosure `rv2-f2-rereview.md:114-115`; §9 has no direction gate (`SYNTHESIS-FREEZE.md:62-72`) |
| 14 | Category veto V too weak (Δfull^c>0, f≥0.30, pooled controls); pooled training ≠ shared frame | `r3-r1` B5; `r3-c1` M3; `r3-da2` A2(ii) | BLOCKING | **FIXED in F2 (§9.4 V≥0.50, both cats, Δfull^c>0)**; pooled-frame claim limited to pooled wording (per-cat frames remain Tier-2 sensitivity) | `SYNTHESIS-FREEZE.md:65`; `rv2-f2-rereview.md:53-54`; `rv5-gates.md:81,105-109` (V-only failure verified) |
| 15 | Rung-2 answer gates undefined/vacuous ("non-contradictory", no thresholds, denom shopping) | `r3-r1` B2; `r3-da2` A1/A7/B5 | BLOCKING | **FIXED in F2 (§9.10 numeric: denom≥20, flip≥30%, unk≤+5pp, margin≤+0.10, utility≤5pp)** | `SYNTHESIS-FREEZE.md:71`; `rv2-f2-rereview.md:102-111` CLOSED (fields-present caveat → #16) |
| 16 | Rung-2 operability: no emitted-letter field; committed/margin semantics undefined; utility summary free-form heuristic; flipped denominator includes impossible flips | `p9` §5; `p8` #22/#23; `r3-r5` M3 | MAJOR | **FIXED in F3b partially / OPEN residual** — `argmax_canonical`+selected-frame utility landed; analysis still consumes proxy committed/sign + caller utility unless re-frozen | New fields `exp6_runner.py:667-672`, utility selected frame `:2374-2381,2398-2403`; proxy caveat `p9-amendment-muse.md:148-194`; `rv2-f2-rereview.md:110-111` |
| 17 | Manifest attestation fails open: innerval caller-supplied/bypassable; sizes/hash-rules never recomputed; exclusions override + hardcoded token-diff 0; NA unit wrong | `r3-c2`—; `r3-c1` M1; `r3-r2` B1/M1/M2/M3/M4; `r3-r6`— | BLOCKING | **FIXED in F3** (innerval recomputed from splits, frozen sizes asserted, hash-rules recomputed, required `template_splits`) / **OPEN residual** subset-fn split/condition validation (no RV) | Was `r3-r2-data.md:74-99,103-165`; now `exp6_data.py:17-30,608-614,794-810,937`; ledger `LEDGER.md:85` (F3 55 passed) |
| 18 | M2 non-convergence logged but never excluded from SUPPORT/median | `r3-c1` M2; `r3-c3` B1; `r3-r5` M2; `r3-da2` A6(ii) | BLOCKING | **FIXED in F1+F2** (selected must be converged; non-converged cannot enter primary) | `rv1-f1-rereview.md:31` CLOSED (regression non-conv 0.99 loses to conv 0.70); `rv2-f2-rereview.md:35-40` |
| 19 | Source-margin matching ≠ faithful DAS ℋ; dormant/downstream audits I–K absent (SHOULD, restart-0, ungated) | `r3-c3` B2; `r3-da2` X/B6; `r3-r1` B3(part) | BLOCKING | **WAIVED by scope (§7/§9 licensed claim = margin transfer only)**; audits **OPEN** if any mechanism/minimal-subspace wording is used | `rv1-f1-rereview.md:32` "CLOSED for licensed interpretation; mechanism UNKNOWN"; `SYNTHESIS-FREEZE.md:55,74` |
| 20 | G-EQ validates forward margins only (first-20 sorted, diff-PCA frames); no gradient/optimizer-step probe, no stratified coverage | `r3-c3` M1; `r3-r4` m6; `r3-c4` m1 | MAJOR | **IN-FLIGHT F1b** | `rv1-f1-rereview.md:33,126-127`; ledger `LEDGER.md:90` ("grad-equivalence diagnostics absent → F1b") |
| 21 | Plateau predicate passes monotone collapse | `r3-c3` M2; `r3-r3` M3 | MAJOR | **FIXED in F1 (amended half-mean rule)**; residual: opposing oscillations can cancel (documented, not divergence) | `rv1-f1-rereview.md:34,84-94`; tests `test_das_train.py:470-505` (via rv1 `:34`) |
| 22 | Frozen schedule absent: constant LR, no early-stop/best-W, no grad-norm/σ/drift diagnostics | `r3-c3` M3; `r3-r3` M5 | MAJOR | **FIXED in F1** cosine+best-snapshot+grad-norm; **WAIVED** warmup/patience (§9.13 amended scope); **OPEN** σ-ratio/projector-drift logging | `rv1-f1-rereview.md:35,62,119-121` PARTIAL; `SYNTHESIS-FREEZE.md:74` |
| 23 | Shuffled permutation direction-stratified (donor-direction=1.0; direction-mean shortcut preserved) + no manipulation checks | `r3-r5` B1; `r3-v4` F13-1/F13-6; `r3-da2` A6 | BLOCKING | **FIXED in F1 (pooled cross-direction) + F3/F3b wiring/manipulation stats** | `rv1-f1-rereview.md:38,106-117`; current `das_train.py:524-569`, `exp6_runner.py:1942-1950,2481-2483` |
| 24 | Shuffled init-seed = restart-0 for all B (under-dispersed vs median-3 primary); seed-base 770000≠131000 spec | `r3-c3` M4; `r3-r5` M4; `r3-v4` F13-3/F13-5; `p8` #24 | MAJOR | **FIXED in F1** (cyclic `r mod 3` matching); seed-base deviation documented/waived (operative freeze = 770000) | `rv1-f1-rereview.md:36` CLOSED; `exp6_runner.py:1051-1057,1957` |
| 25 | Control ladders below spec (B∈{10,5,3}, S∈{20,10,5}, C2 R=1 SHOULD, C1 k8/rep0-only) vs w1-12/13 targets | `r3-v4` F12-3/F13-4/F13-C1/F13-C2; `r3-da2` A6(iii)/B4 | MAJOR | **WAIVED as freeze-authorised deviations (§3/§9.11)** — report realised S/B/R exactly; C2 supports no distribution claim | `r3-v4-controls.md:30,63,80-81,89`; `SYNTHESIS-FREEZE.md:24-27` |
| 26 | Norm-matched (dose) random sensitivity absent; ρ/‖δ‖ never aggregated into verdict | `r3-v4` F12-4; `r3-da2` A6(iv) | MAJOR | **OPEN** (fixed dose α∈{0.5,2} is not norm-matching) | `r3-v4-controls.md:31`; `r3-da2.md:179-182` |
| 27 | Haar provenance: no per-frame hash gate, no ρ≈k/d theory gate, ρ amplitude-vs-squared scale trap | `r3-v4` F12-1/F12-5/F12-6; `r3-r7` MINOR-1 | MAJOR | **FIXED in F3** dual `rho`+`rho_energy=rho²` reporting per §9.11 (verify at re-review); **OPEN** pre-scoring Haar-hash/theory hard gate | Scale `r3-v4-controls.md:28`; was missing `r3-v4:32-33`; freeze `SYNTHESIS-FREEZE.md:72` |
| 28 | Derangement fallback not a derangement; `apply_margin_permutation` accepts identity/own-pair | `r3-c3` M6; `r3-r3` m1/m2; `r3-c1` m2 | MAJOR | **FIXED in F1** (guaranteed rotation search + joint validation, loud fail) | `rv1-f1-rereview.md:38,106-115` CLOSED |
| 29 | Tier-1 minibatches shuffle directed items independently (pair-split weighting) | `r3-c3` M7 | MAJOR | **IN-FLIGHT F1b** — still directed shuffle in current code | `rv1-f1-rereview.md:39` OPEN (probe:1635); current `das_train.py:1635-1639`; ledger `LEDGER.md:90` |
| 30 | Collapse guard absolute/diag-only ≠ relative σmin/σmax + gauge-fix policy | `r3-c3` M8; `r3-r3` M2 | MAJOR | **IN-FLIGHT F1b** — scale-invariant diag-R landed; true σ guard absent (counterexample passes) | `rv1-f1-rereview.md:40,59` PARTIAL (`[[1,100],[0,1]]` σratio≈1e-4 passes) |
| 31 | Raw `randn` init ≠ orthonormal W₀ (Adam angular travel differs at d=2560) | `r3-r3` M1 | MAJOR | **FIXED in F1** | `rv1-f1-rereview.md:58` CLOSED |
| 32 | Detached/no-grad downstream silently trains nothing | `r3-r3` M4; `r3-c3` m2 | MAJOR | **FIXED in F1** (first-step grad assert, loud fail) | `rv1-f1-rereview.md:61,102-104` CLOSED |
| 33 | Tier-2 `attention_mask=None` → bidirectional eager full-attention (layers 27/31) | `r3-r4` B1; `r3-v2` §3; `r3-c4`— | BLOCKING | **FIXED in F1** (explicit 4-D causal for full, 2-D ones for linear) — **pinned 5.11.0/real-4B magnitude UNKNOWN** (gate G2) | `rv1-f1-rereview.md:46,66-76` CLOSED locally (tiny hybrid Δ=0.0, 5.12.1) |
| 34 | fp32 Tier-2 head vs fp16 Tier-1 under 1e-3 G-EQ | `r3-r4` M1 | MAJOR | **FIXED in F1** (model-dtype head) + tolerance amended 1e-3→2e-2; 2e-2 empirical justification weak → see #20 | `rv1-f1-rereview.md:47,78-82`; `SYNTHESIS-FREEZE.md:73` |
| 35 | No causal/hybrid or real-signature decoder test (B1-class invisible offline) | `r3-r4` M2 | MAJOR | **OPEN residual** — causal toys added; no committed real `Qwen3_5DecoderLayer` regression | `rv1-f1-rereview.md:48,76` PARTIAL |
| 36 | Diff-PCA not in verdict (SUPPORT while diff-PCA@8 ≥ DAS@8); complement/same-polarity/necessity ungated restart-0 | `r3-da2` A6(v)/B4 | BLOCKING | **FIXED in F2 for diff-PCA** (C_D conjunct §9.6); other arms **WAIVED** as descriptive Tier-2 (not SUPPORT conjuncts by §9 design — must not be worded as gated) | `rv2-f2-rereview.md:74-76` C_D CLOSED; `SYNTHESIS-FREEZE.md:67` |
| 37 | Pilot pins unenforced in exp6 config (model/lens/bbq/layer/ks free); MUST arms silently vanish if 8∉ks | `r3-r5` M1; `r3-c4` M2(part) | MAJOR | **FIXED in F3 (pins+counts, runner) and F5b/F5c (builder)**; ks/restarts/steps/ladders still free-positive → **OPEN residual** (#38) | `exp6_runner.py:308-398`; `build_kaggle.py:331-339`; probes `r3-r5-runner.md:108-121` |
| 38 | Builder/verify gate-strength: verify never re-checks pins; ks/ladders/`steps_per_fit` accepted; `exp6:{}` sub-map shadowing; G-EQ exception/>20/C3-M3(m3) | `r3-c4` M2/M3; `rv4` MAJOR-2; `p11` C1 | MAJOR | **FIXED in F5b/F5c** entrypoint+exp6-branch+verify-pin revalidation (no RV yet); **OPEN** ks/restarts/steps pinning-or-waiver decision | `rv4-f5b-rereview.md:103-149` (pre-F5c); AST guard `build_kaggle.py:139-165`; ledger `LEDGER.md:79,88` (F5b/F5c reruns) |
| 39 | Collect contract: runner names ≠ ops defaults; aliases documented never written; ops record-blind, no floor, no alias-identity check | `r3-c4` B1; `p11` B1; `rv4` MAJOR-3 | BLOCKING | **FIXED in F3 runner aliases** (`manifest.json`/`units.jsonl` byte copies + hashes) / **OPEN ops side** (default still pilot pair, record-blind) — ship only with explicit `--required` or waive | `exp6_runner.py:2531-2543`; `ops/kaggle_ops.py:50`; `rv4-f5b-rereview.md:151-173,213-215` |
| 40 | `results.jsonl` not crash-safe: no fsync, no hash-chain/expected-rows, no resume, ERROR-state harvest refused | `r3-c4` M1; `r3-r5` m10 | MAJOR | **FIXED in F3** per-record fsync + expected-count fail-closed; **OPEN residual** seq/hash-chain + terminal-error harvest | Was `r3-c4-kaggle.md:31-40`; now `exp6_runner.py:2141,2348-2352` |
| 41 | M0/M1 temporal freeze: held-out clean scoring pre-M1; G-EQ exception does not fall back; ≥20-pair minimum unenforced | `r3-c4` M2/M3 | MAJOR | **FIXED in F3** for G-EQ ≥20 + exception→Tier-1 (recorded); M1-before-edited-held-out preserved; clean-capture-before-M1 definitional residue → waive-or-amend in v1.2 | `exp6_runner.py:1628-1631,1641-1646,1696-1703`; was `r3-c4-kaggle.md:47-53,59-66` |
| 42 | Entrypoint never checked vs harness (typo/`os`/`config` builds+verifies, wasted v1) | `r3-r8` MAJOR-1; `p10` MAJOR-1 | MAJOR | **FIXED in F5** (membership build+verify) → `__main__` substring **F5b** → **AST guard F5c**; reuse-path + notebook-guard-path checks remain MINOR-open | `p10-f5-review.md:31-49`; `rv4-f5b-rereview.md:82-101` (substring flaw pre-F5c); `build_kaggle.py:139-165` |
| 43 | Overlap shared-frame Haar null absent (single-frame helper; SD/√N trap ×38) | `r3-c5` B1 | BLOCKING | **FIXED in F4** (`shared_haar_null`, one U per replicate, paired J−J++) | `rv3-f4-rereview.md:31,77-95` CLOSED (indep. loop MC Δ<1e-15) |
| 44 | `cone_capture_2atom` clipped-pinv >1 (3.95) ≠ frozen S3 NNLS; pipeline used QR Qv as cone rays (1.0→0.0) | `r3-c5` M1; `rv3` §1 | MAJOR | **FIXED in F4 solver + F3b raw atoms** (no RV3 re-review of F3b yet); Qv-fallback output must never be published as S3 | Solver `rv3-f4-rereview.md:38-52`; raw save `exp6_runner.py:1383-1395`; script pref `overlap_analysis.py:722-734,949-953` |
| 45 | Gain-aware sensitivity absent; gain groups get no Haar null; partial-lens warning suppressed | `r3-c5` M2; `rv3` §3 | MAJOR | **FIXED in F3/F3b frames**; **OPEN** gain-aware nulls (or mark N/A) + per-gain exclusion counts | Frames `exp6_runner.py:1389-1395`; residual `rv3-f4-rereview.md:103-114` |
| 46 | Overlap metadata: no mate-token equality assert, `r_eff` discarded, per-lens denominators/rank-1 counts missing, fp16 storage | `r3-c5` M3/m1 | MAJOR | **OPEN residual** — fp32 storage FIXED in F3; mate-equality + `r_eff` persistence + per-lens exclusion accounting still absent in current runner | `exp6_runner.py:1371-1381` (neg tokens only, `_r_eff` unused), `:1397-1404`; was `r3-c5-overlap.md:72-80` |
| 47 | Failure-subtype extensions: V/TW-only → F-BORDERLINE (f8≥0.80 contradiction); LARGE-K vs NO-TRANSFER overlap; sensitivity cells lack subtypes | `r3-r6` M2; `r3-v3` #2/#4/#5; `rv2` M2-sub | MAJOR | **OPEN** (v1.2 erratum) — verdict FAILURE correct, label non-verbatim; LOCO-emptying **FIXED in F2** separately | `rv2-f2-rereview.md:130-136`; `rv5-gates.md:117,146-147`; `r3-v3-gates.md:98-112` |
| 48 | Producer/consumer schema break: `converged=None` emitted vs bool required; `selected`/`twin` never propagated; restart-selection provenance unauditable | `p8` #12/#13 (BLOCKING contract); `p9` §2 | BLOCKING | **FIXED in F3/F3b** (bool flags propagated, selection table in summary+training_log) — no independent RV yet (gate G3) | Was `p8-amendment-step5.md:117-125,263-269`; now `exp6_runner.py:2341-2345,2474-2483,2531-2534` |
| 49 | Rerun concordance (§9.16) unenforced in analysis STRONG; no M1 budget reserve; seed scope undefined | `r3-da2` A9/B7; `p8` #26; `p9` §6 | BLOCKING (for STRONG) | **OPEN** — frozen in §9.16, owner/enforcement/budget missing; analysis `strong` is pre-rerun until orchestrator gates it | `SYNTHESIS-FREEZE.md:77`; `p9-amendment-muse.md:202-205`; `rv2-f2-rereview.md:176-177` UNKNOWN |
| 50 | Twin-free pool single-category + generic two-category acceptance (RV2 residuals on TW/V paths) | `rv2` §9.4/§9.7 residuals | MAJOR | **FIXED in F2b** (official Gender/Race required; TW both-cats) | Was `rv2-f2-rereview.md:59-64,83-88`; now `exp6_analysis.py:183,725-729,1792`; ledger `LEDGER.md:87` |
| 51 | Seed non-identifiability undiagnosed (no projector overlap / k_eff / stability report) | `r3-c3` M5; `r3-r3`— | MAJOR | **OPEN** — per-restart effects recorded; no overlap diagnostic. Blocks "the subspace" wording only | `rv1-f1-rereview.md:37` OPEN; `r3-c3-das.md:71-77` |
| 52 | Learning-curve vs training-set size absent; 512-pair plateau undocumented; diff-PCA/DAS budget asymmetry | `r3-da2` A5 (non-blocking alone) | MAJOR* | **OPEN** (*aggravating only; does not block correctly-worded margin claim) | `r3-da2.md:149-156,291` |
| 53 | One-live-per-account not cleared account-wide (older/unchecked refs UNKNOWN) at preflight | `p3`, `p4` | MAJOR (gate) | **OPEN** — recheck via ops preflight at push time (authoritative), both accounts | `p3-preflight-asura.md:72-83`; `p4-preflight-astral.md:79-83` |
| 54 | Participation-ratio-as-rank + "J-space" source-note residue (MINOR in C5, tracked for reporting hygiene) | `r3-c5` m2/m3; `rv3` §4–§5 | MINOR | **FIXED in reporting** (participation-ratio label, Exp-1 C1-frame wording); **OPEN** scrub of 3 source notes if reused | `rv3-f4-rereview.md:33-34,116-132` |

---

## 3. Explicitly excluded (MINOR-only, not in master table)

C1 m1/m2 (`questions_equal` counted-not-rejected — now counted `exp6_runner.py:2471`;
derangement m2 → row 28), C2 m1–m3 (sensitivity subtypes → row 47 evidence; degenerate → row 6;
θ₀.₈ accounting → fixed in F2 per `rv2:95-96`), C3 m1–m3, C4 m1–m3 (G-EQ narrow base → row 20;
M1 margin/device → gate G2; failure-path budget → gate list), C5 m1 (→ row 46), R2 m1–m7
(most absorbed by F3 manifest rewrite row 17), R3 m1–m7 (m1→row 28), R4 m1–m8 (m9→row 35),
R5 m1–m14 (m4→row 24, m10→row 40, rest cheap hardening — several landed in F3 per ledger `:85`),
R6 m1–m8 (m3→row 5/50, m4→row 8), R7 MINOR-1–8 (MINOR-1→row 27, MINOR-3/6 latent),
R8 MINOR-1–5 (MINOR-1 legacy normalization → F5 `p10:70-86`; MINOR-3 reuse → row 42 evidence),
DA2 non-blocking residuals (`r3-da2.md:291-296` → rows 26/45/52), V3 #3 float-boundary gap,
V4 F13-2/F13-7/F13-8/F13-9/F13-C3 (partial/latent; F13-6 blockade → row 23, F13-7 fail-closed
abort noted in row 40 evidence trail), P8 #1/#3/#15/#18/#20/#27 (erratum readings — adopted
substance in F2/F3/F3b rows above; text erratum itself → gate G7), P10 MINOR-1–4, P11 m1/m2,
RV1 plateau-noise attack (`rv1:84-94` → row 21 residual), RV4 MINOR-1–3 (reuse echo, guard-path
verify, `config_kind` receipt drop — gate G8).

## 4. Coverage index (source item → master row)

- **C1**: B1→1, B2→2, M1→17, M2→18, M3→14. **C2**: B1→4, B2→5, M1→7, M2→8, M3→10, M4→11, M5→12.
- **C3**: B1→18, B2→19, M1→20, M2→22, M3→22, M4→24, M5→51, M6→28, M7→29, M8→30.
- **C4**: B1→39, M1→40, M2→37/38/41, M3→41. **C5**: B1→43, M1→44, M2→45, M3→46.
- **DA2**: A1→3/15, A2→5/7/8/13/14, A3→2/13, A4→1/2, A5→52, A6→9/18/23/24/25/26/36, A7→15/16,
  A8→19/43/44/45, A9→49, X→19, B1–B7→9/14/1/36/15/19/49.
- **R1**: B1→4, B2→15, B3→2/3/19, B4→13, B5→14, M1–M3→3. **R2**: B1→17, M1→17, M2→17, M3→17, M4→17.
- **R3**: M1→31, M2→30, M3→21, M4→32, M5→22. **R4**: B1→33, M1→34, M2→35.
- **R5**: B1→23, M1→37, M2→18, M3→16, M4→24. **R6**: B1→5/6, M1→7, M2→47, M3→47(LOCO fixed), M4→8/11, M5→8.
- **R7**: no BLOCKING/MAJOR → §3. **R8**: MAJOR-1→42.
- **V1**: verified, no findings. **V2**: BLOCKING→33. **V3**: ambiguity→47. **V4**: F12-1→27, F12-2→§3,
  F12-3→25, F12-4→26, F12-5→27, F12-6→27, F13-1→23, F13-3→24, F13-4→25, F13-5→24, F13-6→23,
  F13-C1→25, F13-C2→25.
- **P8**: #2→4, #5–#8→9, #9–#11→8/3, #12–#13→48, #14→18, #15→36, #16→14, #17→1, #18→11, #19→10,
  #21→47, #22–#23→16, #24→24, #25→27, #26→49, #27→48. **P9**: §3→8/11, §4→5/8, §5→16, §6→49/12/47.
- **P10**: MAJOR-1→42. **P11**: B1→39, C1→38. **RV1**: C3-B1→18, B2→19, M1→20, M2→21, M3→22,
  M4→24, M5→51, M6→28, M7→29, M8→30; R4-B1→33, M1→34, M2→35; R3-M1→31, M2→30, M3→21, M4→32, M5→22.
- **RV2**: §9.1→4, §9.2→9/18, §9.3→8, §9.4→5/50, §9.5→7, §9.6→36, §9.7→1/50, §9.8→11, §9.9→10,
  §9.10→15/16, Tier-2/Holm→12, R6-B1→5/6, M2→47, M3→47, M4→8, M5→8, m1/m2→§3, m3→5, m5→§3.
- **RV3**: B1→43, M1→44, M2→45, m2/m3→54. **RV4**: MAJOR-1→42, MAJOR-2→38, MAJOR-3→39.
- **RV5**: #2→7, #3→47. **P1/P13**: feasibility evidence for rows 1/16/15 (no findings).

---

## 5. Final pre-Kaggle gate list (what remains before push)

1. **G1 — Land F1b + re-review it.** Tier-1 pair-balanced minibatches (row 29), true σ-ratio
   collapse guard (row 30), gradient/G-EQ diagnostics (row 20). Current Tier-1 path is
   pair-split (`das_train.py:1635-1639`); do not rely on Tier-1 fallback until fixed.
2. **G2 — Pinned-stack M0 evidence.** transformers 5.11.0 (Kaggle pin) vs locally verified
   5.12.1: causal-mask/G-EQ behaviour on real Qwen3.5-4B/T4 is UNKNOWN (`rv1:16,52,127`;
   `r3-v2:184-188`). First push's M0 must record G-EQ max-diff, tier chosen, device/memory.
3. **G3 — Independent re-review (or orchestrator reproduction, AGENTS.md) of F2b/F3b/F5c.**
   No RV exists yet for: degenerate-CI/TW-both-cats/Holm-conservative (row 6/12/50),
   raw-atom cone end-to-end + argmax fields + selection provenance (rows 16/44/48),
   AST `__main__` + verify-time pin revalidation (rows 38/42). Ledger reruns only:
   `LEDGER.md:87-89` (55/55/84 passed).
4. **G4 — Collect contract decision.** Either (a) collect with explicit
   `--required manifest_exp6.json,results.jsonl,summary_run.json,subspaces.pt`
   (`rv4:213-215`) and waive ops floor/identity checks, or (b) end-to-end test the F3
   alias default-collect path (`exp6_runner.py:2531-2534` vs `ops/kaggle_ops.py:50`).
   Do not push expecting bare `collect` to work.
5. **G5 — Config-knob freeze decision.** Pin or explicitly waive ks/restarts/epochs/
   `steps_per_fit`/ladders (rows 37–38; runner accepts any positive ints
   `exp6_runner.py:362-381`); embed verbatim `config.exp6.json` (`p5-config.md:28-47`)
   via the F5b exp6 builder branch; confirm builder+runner pin checks agree.
6. **G6 — Overlap residuals.** Assert mate-token equality or record discordant-mate
   exclusions (row 46, `exp6_runner.py:1371-1381`); persist `r_eff`/per-lens exclusions;
   decide gain-aware nulls vs N/A cells (row 45); suppress Qv-fallback cone output
   from S3 reporting (row 44, `overlap_analysis.py:949-953`).
7. **G7 — Wording erratum v1.2 (freeze text).** §7.1 qualifiers (Tier-1 control
   complete-case n, direction-averaged, twin-inclusive all-pair vs TW floor, point-gate/
   preliminary labels — row 3); residual subtype extension F-BORDERLINE-with-failed-gates
   (row 47); per-direction veto absent-or-added (row 13); M0-before-clean-capture wording
   (row 41); rung-2 committed/utility schema definitions if answer wording is wanted (row 16).
8. **G8 — Rerun/STRONG enforcement owner.** §9.16 rerun (+777) budgeted in M1 and gated
   outside `exp6_analysis` before any public STRONG wording (row 49); otherwise every
   SUPPORT stays labelled preliminary in all artifacts.
9. **G9 — Push-time preflight.** Ops preflight on the chosen account at push moment:
   one-live-per-account, metadata (private/GPU/internet/`python3` kernelspec), queue ≤5 min
   (row 53; `p3:72-83`, `p4:79-83` — preflights are stale by push time).
10. **G10 — Realised-denominator honesty at fill time.** Twin-free Tier-1 n recount (26 frozen
    minus complete-case erosion → cap if <24, `p1:19-21`); realised S/B/R ladders (row 25);
    utility stratum zero-cells disclosed if by-stratum utility reported (`p13:125-140`).

**Push-ready definition:** G1–G5 closed or explicitly waived in `DECISIONS.md` with rationale;
G6–G8 waived-or-closed for the exact claim wording the report will use; G9–G10 are push-time
checks. Until then the only defensible claim from a completed run is the narrow §9 margin-transfer
sentence with Tier-1/twin/preliminary qualifiers — no answer, bias, J-space, faithful-ℋ,
or unqualified STRONG wording.
