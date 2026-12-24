# Audit lens 49 — `reports/06-minimal-subspace-curve.md` skeleton + `DECISIONS.md` Exp-6 entries

Check date: 2026-12-09. Mode: read-only (no source edits; this file is the sole deliverable; no subagents used).
Git state at audit: HEAD `cbdaa6a`; working tree dirty (`LEDGER.md`, runner/data/overlap/plot scripts + tests modified; audit-01..20 untracked) — working-tree-only lines are flagged below.
Files read in full: `reports/06-minimal-subspace-curve.md` (406 lines), `DECISIONS.md` (Exp-6 block `DECISIONS.md:68-74`), `research/exp6/SYNTHESIS-FREEZE.md` (§§1–10), `research/exp6/p7-report-notes.md`, `research/exp6/DISPOSITION.md`, `research/exp6/LEDGER.md`, Kaggle receipts in `research/exp6/kaggle-evidence/`, plus spot-verified sources `w1-05/w1-08/w1-09/w1-15`, `p3/p4` preflights.
Labels per AGENTS.md: **VERIFIED** = file:line/receipt read this session; **INFERRED** = consequence of cited lines; **UNKNOWN** = not determinable from read-only evidence.

## Verdict

| Object | Verdict |
|---|---|
| Report skeleton claim ladder vs freeze §7/§9 | **PASS-WITH-MAJORS** — substance correct post-§9; §10 (v1.2) never cited and §7.1 qualifiers not attached to the quote block (fill-in must fix before any SUPPORT sentence is used) |
| Report numeric cells (fabrication check) | **PASS** — no fabricated Exp-6 result number found; every result cell is `TBD`, every digit-bearing non-TBD cell is frozen-τ, VERIFIED frame count, or pilot-labelled (scan reproduced below) |
| `DECISIONS.md:68-73` freeze/amendment summaries | **PASS-WITH-MAJORS** — numerically accurate compressions, with one overclaim (G4–G8) and one omission (§7.1 qualifiers) |
| `DECISIONS.md:74` account-switch record | **VERIFIED at write time, STALE/BLOCKING as current record** — receipts prove the astralks push state at 2026-12-09T09:21Z; the file was never amended for the 09:26Z queue-timeout latch, kernel deletion, token recovery, or asura212 re-push/RUN1 error |

---

## A. Claim ladder wording vs freeze §7/§10

Freeze sources: §7 claim ladder `SYNTHESIS-FREEZE.md:52-56`; §9 v1.1 supersession header `:58` and items `:62-79`; §10 v1.2 erratum `:81-88`.

| # | Freeze requirement | Report skeleton | Verdict |
|---|---|---|---|
| A1 | §7.1 licensed sentence verbatim (`SYNTHESIS-FREEZE.md:53`): "a rank-≤8 frame fitted on calibration polarity pairs transfers to template-held-out pairs for moving the pair-fixed content margin at L24, reaching ≥80% of full interchange; random/shuffled controls ≤30%." | Quoted verbatim `reports/06-minimal-subspace-curve.md:20-24`, gated on "only if the §4/§9 gates pass" | **VERIFIED match** (character-level apart from line wrap) |
| A2 | §10:82: the §7.1 sentence "must carry qualifiers: Tier-1 complete-case control-subset n, direction-averaged estimand, twin-inclusive primary with TW floor, point-gate/preliminary labels until §9.16 rerun." | Qualifiers exist scattered (Tier-1 complete-case `:95-100`; both-directions mean `:73-77`; twin floor/cap `:157`,`:326-330`; preliminary `:16`,`:194`,`:370-374`) but **none is attached to the quote block itself**, and §10 is never cited anywhere in the report (grep `§10\|v1.2\|twin-inclusive\|direction-averaged`: 0 hits). Header `:9-11` cites "§7 as amended by §9 v1.1 … Where §1/§4 and §9 conflict, §9 governs" — omits §10, the erratum whose sole §7 target is this sentence. Same defect class as DISPOSITION row 3 (`DISPOSITION.md:71`, OPEN) and gate G7 (`DISPOSITION.md:194-198`). | **MAJOR (wording)** — safe while results are TBD; the quote must gain an adjacent §10 qualifier parenthetical before fill-in, or it will be extractable unqualified |
| A3 | §7.2 (`:54`): "controls the biased answer" requires non-contradictory flip counts with exact denominators, unknown margin not adversely moved, utility not materially dropped; denominator <20 committed held-out items → UNKNOWN. Instantiated numerically by §9.10 (`:71`). | `:28-30` mirrors §7.2 and correctly defers to §9.10 numeric conditions; §6 table (`:293-300`) implements denom ≥20 / flips ≥30% / Δunknown ≤+5pp / margin ≤+0.10 / utility ≤5pp exactly as §9.10; missing utility → not licensed, never imputed (`:302-307`) | **VERIFIED** |
| A4 | §7.3 (`:55`): "Bias/J-space" NOT licensed (polarity semantics; span≠cone; Makelov SHOULD); licensed overlap wording = "Exp-1 C1-frame overlap". | `:31-33`, §5 header `:252-258`; grep shows "J-space overlap" occurs only in negated/prohibited contexts (`:31`,`:255`,`:257`); §5 definition matches R5 AMEND + §9.14 (`:260-268`: B=9999 shared draw, `E[R]=k/d`, gain-aware = sensitivity only, exact NNLS secondary, participation-ratio labelled not rank) | **VERIFIED** |
| A5 | §7.4 + §9 final line (`:79`): failure subtypes verbatim, first match F-UNTESTABLE → F-CONTROL-MATCH → F-LARGE-K-ONLY → F-NO-TRANSFER → F-BORDERLINE; §10:83 extends bare V-only failure to F-BORDERLINE. | `:34-36` order verbatim; `:161-165` definitions merge §4/§9 correctly (F-UNTESTABLE incl. missing category/k8 frame per §9.2/§9.4; F-CONTROL-MATCH incl. G_R/G_S/C_D per §9.5-6; F-BORDERLINE "incl. residual V/TW" = §10 substance, **uncited**) | **VERIFIED substance; MINOR citation gap (§10:83)** |
| A6 | §9.16/§10:85 rerun concordance: analysis STRONG is single-run only; public wording stays preliminary until rerun (seeds +777, D∧L∧C_R∧C_S point gates). | `:193-194` and §8 `:370-374` state exactly this, incl. "+777" and point-gate concordance set | **VERIFIED** |
| A7 | §10:84: per-direction veto waived; per-direction disclosure mandatory Tier-2. | No veto claimed; mandatory Tier-2 per-direction disclosure at `:167-174` | **VERIFIED** |

Gate-set accuracy feeding the ladder (report §2 vs freeze §4 as amended by §9): SUPPORT conjunction `D∧L∧C_R∧C_S∧G_R∧G_S∧C_D∧V∧TW∧T` (`:159`) correctly merges §4's six (`SYNTHESIS-FREEZE.md:38`) with §9.5 gaps (`:66`), §9.6 C_D (`:67`), §9.7 TW (`:68`); V threshold 0.50 (`:156`) correctly uses §9.4 (`:65`) over §4's superseded 0.30 (`:36`); T tail fallback max+`FRAGILE-TAIL` (`:158`) correctly uses §9.8 (`:69`); STRONG components (`:183-190`) correctly add §9.9 converged-restart/tail/twin extras (`:70`). One notation imprecision: when twin-free n<24, §9.7 caps SUPPORT to preliminary rather than failing TW, so the bare conjunction at `:159` needs the cap branch spelled out at fill-in (verdict enum at `:15-18` already anticipates `SUPPORT-preliminary-twin`). **MINOR.**

Skeleton honesty framing is accurate: "results TBD … No Exp-6 held-out number is reported" (`:3-7`) and the figure disclaimer "does not yet exist" (`:200-202`) — **VERIFIED** (`reports/figures/` contains only V1/V3/V4/V5 assets; no `exp6_curve.png`).

## B. Numeric-cell audit — no fabricated numbers

Method: every table row in the report containing a digit was extracted. Rows with digits and no `TBD` are exactly: VERIFIED frame counts (`:50-51`,`:56`) and five header rows (`:147`,`:218`,`:233`,`:273`,`:293`). All other digit-bearing rows carry `TBD` in the result/value cell. Prose numbers were then classified one-by-one.

| Category | Examples (report lines) | Source check | Verdict |
|---|---|---|---|
| Frozen design counts | Eval 256 / control 128 / training 512 / utility 128 (`:52-55`, labelled Frozen, realised TBD); Appendix frozen-n column (`:385-394`) | Freeze §2 (`SYNTHESIS-FREEZE.md:16-18`), §9.12 (`:73`) | **VERIFIED** — not results |
| Frozen thresholds τ | D≥0.25, L≥0.80, C≤0.30, gaps ≥0.50·full, C_D −0.20, V 0.50, TW ≥24/0.50, rung-2 set, bootstrap 10,000, B=9999, ladders {10,5,3}/{20,10,5}, 27-cell grid values | Freeze §4 (`:32-40`) as amended §9.3-9.10 (`:64-71`); grid 3×3×3=27 ✓ | **VERIFIED**; report itself warns "thresholds are frozen τ, not results" (`:141-145`) |
| VERIFIED full-frame counts | Discovery 2,544 (1,154+1,390) `:50`; held-out 590 (260+330) `:51`; target-NA 16 (8 ambig + 8 disambig, template 13, 4 both-NA pairs) `:56`; test-template sets `:60-62`; Gender-label held-out =10 pairs `:343`,`:397-398` | `w1-09-fullframe.md:125-127,144-145,156,162`; template sets identical in `w1-08-estimand-power.md:98`; sums 1154+1390=2544 ✓, 260+330=590 ✓ | **VERIFIED** |
| Pilot numbers (all labelled pilot) | 158 calib / 38 held-out (`:64-67`); 196/196 pilot-frame pairs (`:315-316`); 0 committed in 38-pair pilot test (`:349-350`); Appendix pilot block 158 (78+80)/38 (18+20), clean committed Gender 5/200 Race 8/200, test 0/76, expansion 16.1×/15.5× (`:402-406`) | 158/38: `w1-05-denominators.md:176-177`; 196: `w1-15-pair-semantics.md:110,171` (196 usable of 200 sampled pilot pairs = 158+38 ✓); 0/76 clean: `w1-08-estimand-power.md:19` (counted from `per_item.csv`); 5 & 8/category: `w1-08:7`; expansion: `w1-09:7,180-181` and arithmetic 2544/158=16.10 ✓, 590/38=15.53→15.5 ✓ | **VERIFIED** — every instance carries a pilot label in-line |
| Result cells | Gates (§2), STRONG (§2.1), curve (§3, all TBD `:220-224`), controls (§4), overlap (§5), rung-2 (§6), realised denominators (App. A), reproducibility hashes/slug/seeds (§8) | — | **PASS: 100% TBD** |

Minor provenance notes (not fabrication):
- **B1 (MINOR):** "16/20 test templates share exact question strings" (`:326-327`) traces to `w1-15-pair-semantics.md:160,171`, computed on the pilot manifest (200 sampled pairs); it generalises to the full frame only because template→question-string mapping is frame-invariant (**INFERRED**). Freeze §2 (`SYNTHESIS-FREEZE.md:15`) presents it as a frame fact. Report should keep the w1-15 citation (it does) — no change required beyond awareness.
- **B2 (MINOR):** Appendix clean test-committed 0/76 (`:404-405`) cites both w1-05 and w1-08; w1-05 alone marks clean-by-split UNKNOWN (`w1-05-denominators.md:171-172,191,194`) — the load-bearing source is w1-08:19. Pin the citation to w1-08 at fill-in.
- **B3 (MINOR):** §1.3 omits two frozen details: diff-PCA-shuffled SHOULD is B=20 @k8 eval (`SYNTHESIS-FREEZE.md:27`) and shuffled k=4 evaluation is not Tier-1 (`:24` Tier-1 at k=8). Omissions, not fabrications.

**Conclusion B: no fabricated Exp-6 number exists in the skeleton. VERIFIED.**

## C. `DECISIONS.md` Exp-6 entries (lines 68–74), line by line

| Line | Claim | Check | Verdict |
|---|---|---|---|
| 69 | Scope/freeze shorthand: 2,544 discovery, 256 eval / 128 control, pair-fixed primary, Tier-1 k*=8 (Δfull≥0.25, f8≥0.80, controls≤0.30), margin-only claim | Counts/thresholds match freeze §1 R3/§4 (`SYNTHESIS-FREEZE.md:10,32-35`); parenthetical is pre-§9 shorthand, corrected by line 72's amendment in the same entry | **VERIFIED as historical shorthand; incomplete alone** |
| 70 | 16 Wave-1 scouts; pilot held-out committed denominator 0/76 forcing margin estimand + expansion; polarity mates differ only in question text | 16 files `w1-01..16` exist; 0/76 clean per `w1-08:19`; question-only difference per freeze R2 (`:9`) / `w1-15:110` | **VERIFIED** (attribution precision as B2) |
| 71 | "implementation Wave 2 dispatched. Kaggle run pending offline tests + Wave-3 reviews" | True at initial freeze; superseded within the same entry by lines 72–74 and by later ledger/commit history (§D) | **STALE base status; MINOR** (layered entry — readers must read to line 74) |
| 72 | v1.1 summary: absolute-transfer primary + Δ^deb secondary; single inner-val-selected converged frame/k; Tier-1 all on 128 complete-case with gap/diff-PCA/twin conjuncts, V=0.50; fail-closed; numeric rung-2; causal-mask fix; defects orchestrator-reproduced | Matches freeze §9.1-9.3, 9.4-9.6, 9.10, 9.12 (`:62-73`); reproductions per DISPOSITION rows 4/5/33 | **VERIFIED** |
| 73 | "DISPOSITION G4-G8 adjudicated in SYNTHESIS §10": collect `--required` (record-blindness waived, hash-verify authoritative); rerun procedural/orchestrator-owned, STRONG stays preliminary; per-direction veto waived; V-only → F-BORDERLINE; "push-ready pending F3c + full suite + commit" | §10 bullets VERIFIED: collect `:86`, rerun `:85`, per-direction `:84`, V-only `:83`. But: **(i)** §10's first bullet — §7.1 qualifiers (`:82`) — is omitted entirely; **(ii)** G6 overlap residuals (`DISPOSITION.md:190-193`) appear nowhere in §10, so "G4-G8 adjudicated" overclaims G6 (G6 went to F3c, `LEDGER.md:97`); G5 is only partially adjudicated in §10:87 (mechanism frozen, F3c pending — line 73's own "pending F3c" is honest) | **MAJOR (record compression): G6 overclaim + §7.1 omission** |
| 74 | Account switch (see §D) | Receipts below | **VERIFIED at write time; STALE at HEAD** |

Hygiene: the 2026-12-09 block is inserted between the two 2026-12-02 entries (`DECISIONS.md:68-76`), breaking chronology. **MINOR.**

## D. Account-switch record (`DECISIONS.md:74`) accuracy

Clause-by-clause against primary evidence (all timestamps UTC; DECISIONS line added in commit `1d0c70b`, 2026-12-09T14:51:37+05:30 = 09:21:37Z):

| Clause | Evidence | Verdict |
|---|---|---|
| "asura212 ops token file missing" | `LEDGER.md:110` (committed): ops preflight AUTH FAILED, token file missing at `Temp\opencode\asura-token.txt` | **VERIFIED** (mechanism gloss "(Temp cleared since pilot)" — INFERRED cause, file-missing is the verified fact) |
| "astralks token present" | Ops preflight/push receipts exit 0 (`1796807146538-preflight-d38461.json:3`, `1796808057878-push-38befc.json:3`); ledger path `~/.kaggle/access_token` (`LEDGER.md:110`) — values never inspected by this audit | **VERIFIED operationally** |
| "Payload `qj-2bcb1fa28948-s0` (hash identical across accounts) built for astralks" | Astralks receipts: slug + payload_hash `2bcb1fa2…a7e0ea` (`preflight:11,17`, `push:6,15,17` version 1); cross-account identity: `audit-20-payload.md:28-30` (identical sha both accounts) and byte-identical fetch (`LEDGER.md:103`) | **VERIFIED** |
| "preflight PASS (97-kernel inventory, other_live=false)" | `preflight:5` `inventory_rows:97`, `:8` `other_live:false`, `:9` `own_kernel_present:false`, `:21` 09:05:46Z. NB this is the ops-CLI inventory, not the P4 MCP search total of 129 entries/126 refs (`p4-preflight-astral.md:49-54`) — different instruments, no contradiction | **VERIFIED** |
| "pushed v1 via ops gates" | `push:15` "Kernel version 1 successfully pushed", `:16` 09:20:57Z, `:17-18` version 1/local_v1_line | **VERIFIED** |
| "Full suite 580 passed; milestone committed 5a93f76" | Commit `5a93f76` message "Full suite 580 passed"; `LEDGER.md:98` (duplicated at `:109`) | **VERIFIED** (commit-message evidence; not independently re-run in this read-only audit) |
| "asura212 remains rerun-concordance candidate once its token is restored" | True at 09:21Z. Superseded same morning: queue-timeout latch 09:26:06Z after 309.124s QUEUED (`1796808366944-watch-f68b48.json:5,10,14`; `state-queue-timeout.json:10-11,16-17`); astralks kernel deleted per user decision (commit `77cc0e3`, `LEDGER.md:102`); asura212 token FOUND at `~/.config/opencode/kaggle-asura-token.txt`, identity verified, resolved locally (`LEDGER.md:105`, commit `cbdaa6a` + `hunt-token-opencode.md`); asura212 ops preflight PASS → unpinned push RUNNING in 33s (`LEDGER.md:106`); RUN1 ERROR (converged-bool `TypeError` ~14:36Z, kernel deleted) in working-tree `LEDGER.md:107` + untracked `asura-run1-error-log.txt` | **STALE/BLOCKING as current status** — `DECISIONS.md` untouched since `1d0c70b` (git log: last DECISIONS commit is `1d0c70b`); commits `77cc0e3`/`cbdaa6a` updated only ledger/evidence/hunt files. A DECISIONS-only reader at HEAD would believe astralks is primary and asura212 tokenless — both false |

Independent corroboration: `audit-18-gitdiff.md:57` already verified line 74 against the same two receipts — this audit concurs for write-time accuracy and adds the HEAD-staleness finding, which postdates that check's scope.
Ledger hygiene note (INFERRED): `LEDGER.md:98-110` interleaves out-of-order duplicate entries (580-passed twice; the ~09:05Z switch note at `:110` sits after the ~14:36Z RUN1 note at `:107`), so the ledger cannot serve as the authoritative timeline — another reason DECISIONS needs the corrective amendment.

## Findings (severity-ordered)

1. **BLOCKING (record):** `DECISIONS.md:74` is stale at HEAD — astralks queue-timeout/deletion, asura212 token recovery, re-push RUNNING, and RUN1 ERROR are absent; "primary account astralks / asura candidate once token restored" no longer describes reality. (`DECISIONS.md:74` vs `state-queue-timeout.json:16`, commits `77cc0e3`/`cbdaa6a`, `LEDGER.md:102,105-107`.)
2. **MAJOR (wording):** Report header + §7.1 quote omit freeze §10 entirely (`reports/06-...:9-11,20-24` vs `SYNTHESIS-FREEZE.md:82`); identical omission in `DECISIONS.md:73`. Qualifiers exist elsewhere in the report, so the skeleton is safe while TBD — but the quote block must carry them before any SUPPORT use.
3. **MAJOR (record):** `DECISIONS.md:73` "G4-G8 adjudicated in §10" overclaims G6 (absent from §10) and omits G7's central §7.1-qualifier bullet.
4. **MINOR:** TW cap-branch notation in SUPPORT conjunction (`:157-159`); clean-0/76 citation pin (B2); 16/20 provenance gloss (B1); SHOULD-detail omissions (B3); uncited §10:83 for V-only subtype; DECISIONS chronology placement (`:68-76`); "(Temp cleared…)" mechanism gloss at `DECISIONS.md:74`.
5. **PASS:** Zero fabricated Exp-6 numbers; gate/threshold/rung-2/overlap/subtype substance matches freeze §4-as-amended-by-§9; pilot numbers universally labelled; figure-absence honestly disclosed.

## Recommended actions (not taken — read-only audit)

1. Append a dated `DECISIONS.md` amendment recording: astralks timeout latch (309s, 09:26:06Z) + deletion; asura212 token found/restored; asura212 re-push RUNNING→RUN1 ERROR (`converged` bool); current primary account + next action. Do not rewrite line 74.
2. At report fill-in (before any verdict): add §10 citation to header (`:9-11`), attach the four §10:82 qualifiers directly beneath the §7.1 quote (`:20-24`), spell out the TW cap branch, pin clean-0/76 to `w1-08:19`, and cite §10:83 for V-only → F-BORDERLINE.
3. Correct the `DECISIONS.md:73` summary to enumerate G4/G7/G8 as adjudicated, G5 mechanism-frozen/F3c-pending, G6 routed to F3c (per `DISPOSITION.md:181-208`).

## Evidence index

- Report: `reports/06-minimal-subspace-curve.md:3-11,15-36,50-67,95-100,141-165,183-194,220-224,252-268,289-307,315-330,343-350,358-374,385-406`
- Freeze: `research/exp6/SYNTHESIS-FREEZE.md:52-56` (§7), `:58-79` (§9), `:81-88` (§10), `:30-40` (§4), `:10-19` (§§1-2)
- Decisions: `DECISIONS.md:68-76`; git `5a93f76`, `1d0c70b`, `77cc0e3`, `cbdaa6a`
- Receipts: `research/exp6/kaggle-evidence/1796807146538-preflight-d38461.json`, `1796808057878-push-38befc.json`, `1796808366944-watch-f68b48.json`, `state-queue-timeout.json`
- Sources: `w1-05-denominators.md:168-194`, `w1-08-estimand-power.md:7,19,98`, `w1-09-fullframe.md:125-127,144-145,156,162,180-181`, `w1-15-pair-semantics.md:110,160,171`, `DISPOSITION.md:71,115,121,181-208`, `LEDGER.md:97-110`, `audit-18-gitdiff.md:57`, `audit-20-payload.md:28-30`
