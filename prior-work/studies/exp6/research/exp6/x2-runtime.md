# X2 — Exp-6 runtime / forward-pass budget

Check date: 2026-12-09. Scope: read-only arithmetic from runner code constants;
no run executed. Labels per AGENTS.md: VERIFIED = read in code/docs or recomputed
by executing `project_plan`; INFERRED = planning estimate from stated rates;
UNKNOWN = not in repo.

**FLAG (load-bearing):** under every pre-run rate combination sourced in-repo
(pilot anchor 0.597 s/full-forward; w1-14 TFLOP step rates), the runner's own
`project_plan` MUST projection exceeds the 5.5 h M1 gate even at the minimum
ladder (epochs 30, shuffled B=3 on ks {4,8}, random S=5). The runner would
therefore take its EXECUTION FAILURE path (diff-PCA S1 curve + clean/full only,
training skipped) unless the rates measured at M0 in-kernel are several-fold
faster than both in-repo planning rates. Arithmetic in §6.

## 0. Inputs (VERIFIED file:line)

| Input | Value | Source |
|---|---|---|
| ks / restarts / epochs (frozen) | [1,2,4,8,16] / 3 / 50 | `exp6_runner.py:227-229,382-405` |
| train cap / eval / control (nested) / utility | 512 / 256 / 128 / 128 pairs-items | `exp6_runner.py:396-399,420-430`; `exp6_data.py:74-77` |
| discovery / held-out frame | 2,544 / 590 pairs | SYNTHESIS-FREEZE §1 (R3 AMEND); `w1-09-fullframe.md:143-146`; `exp6_runner.py:899` |
| BATCH_PAIRS; steps/fit (auto) | 8; `epochs·ceil(512/8)=50·64=3,200` (30→1,920) | `exp6_runner.py:240,934,940`; `das_train.py:1018-1019,1764-1765` |
| Ladders | shuffled B∈{10,5,3}; random S∈{20,10,5}; SHOULD = random-in-complement, dose α∈{0.5,2} | `exp6_runner.py:410,926-929` |
| M1 gate / fallback order | MUST ≤5.5 h else degrade, else execution failure | `exp6_runner.py:239,849-872,1002-1044`; SYNTHESIS §5 |
| Pilot anchor | 1,910.894 s / 3,200 units = **0.597 s/unit**; /2,852 PASS = 0.670 s | `reports/01-run-integrity.md:25,47`; recomputed 2026-12-09 |
| w1-14 step costs (T=128, 16 seq/step, 6 TFLOP Tier-2 / 17 TFLOP Tier-1) | Tier-2 0.4 s/step @15 TF/s, 0.6 @10, 1.2 @5; Tier-1 1.13 / 1.7 / 3.4 | `w1-14-das-feasibility.md:277-295` (§6) |

Innerval size `N` is **not** a frozen constant: bottom-4 templates/category by
hash (`exp6_data.py:528-561`; runner `exp6_runner.py:1656-1668`). From w1-09 §3c
template pair-counts (Gender calib: 2×13,4,8,16,18×2,32×2,50×20 =1,154 over 40
templates; Race: 10×6,20×12,40,50×21 =1,390), `N`∈[48,400] pairs (VERIFIED
bounds: 4 smallest + 4 smallest; 4×50 + 4×50). Hash-independent expectation
`8/80·2,544≈254` pairs (INFERRED planning value, marked `N≈254` below; exact
value is runtime-computed and passed to `project_plan` at
`exp6_runner.py:1984`). `N`=254 is used in totals; sensitivity in §6.

## 1. Forward-pass counts by phase (arithmetic shown; VERIFIED formulas)

Counting conventions: a *full forward* = one item through the whole model
(capture, or `evaluate_frame_interchange` hooked eval, `frame_interchange.py`
via `exp6_runner.py:754`). A *Tier-2 rerun* = downstream-only (blocks 25–31)
forward on cached H24 (`downstream.py:rerun_fixed_margin`). Training calls are
fwd+bwd; innerval-eval calls are no-grad fwd. `clean` records cost 0 new
forwards (reuse capture scored, `exp6_runner.py:749-752`).

### Phase 0 — frame/manifest/audit: 0 forwards
Token-diff audit on all 256 eval pairs is string ops (`exp6_runner.py:1672-1684`).

### Phase 1 — discovery capture (`exp6_runner.py:1763-1774`)
- Finals: 2,544 pairs × 2 members = **5,088** full forwards.
- H24 (train subsample): 512 × 2 = **1,024** full forwards (`_ensure_h24`).
- H24 (innerval): `N` × 2 = **~508** at N≈254 (range 96–800).
- **Phase 1 total = 6,112 + 2N ≈ 6,620** full forwards.

### Phase 2 — M0 G-EQ + probes (`downstream.py:893-1060,1160-1319`; runner `:1779-1963`)
- Forward G-EQ: 20 pairs × k{1,16} × 2 directions = 80 comparisons; per pair
  2 fresh `capture_h24_full` (not cached, `downstream.py:1000-1003`) → **40 full
  forwards + 80 Tier-2 reruns (fwd) + 80 Tier-1 full forwards**.
- Gradient G-EQ (only if forward passes; 5 pairs × 2k × 2dir = 20 comparisons):
  **10 captures + 20 Tier-2 reruns (fwd+bwd) + 20 Tier-1 full (fwd+bwd)**.
- Probes: Tier-2 kept → 2 pairs × 2 dir = **4 Tier-2 reruns (fwd+bwd)** (+≤4
  `_ensure_h24` captures `:1893-1894`); Tier-1 → one real step = **16 full
  fwd+bwd** (innerval=[] in probe, `:1954-1957`). QR probe: 3× QR[2560,16], 0 forwards.
- `project_plan` prices only "+40 G-EQ captures" (`exp6_runner.py:952`); the rest
  is ~2 min at pilot rates — negligible either way (see §7).

### Phase 3 — M1 projection: 0 forwards (pure arithmetic, `:1971-2004`).

### Phase 4 — held-out capture (`:2006-2024`)
Eval finals 256×2=**512** + utility captures **128** = **640** full forwards.
Remaining held-out pairs (590−256=334) are *not* captured by the runner
(overlap Phase 8 needs no forwards; SYNTHESIS §5 "all-590 clean" SHOULD arm is
not implemented in `run_exp6`).

### Phase 5 — diff-PCA + gradient DAS (`:2026-2252`; `das_train.py:934-1117,1643-1871`)
Fits: learned 5k × 3 restarts = **15**; shuffled `B × |shuffled_ks|` (runner
tries all-5 ks first, `{4,8}` as fallback, `:993-1000`; SYNTHESIS §3 wording
"evaluated at k=8 and k=4" = intended `{4,8}` — both counted below).
Per fit: steps = epochs·64; per step 8 pairs × 2 directions = **16 directed
fwd+bwd calls** (`BATCH_PAIRS=8`; Tier-2 downstream rerun+bwd or Tier-1 full
fwd+bwd). Per fit directed calls = 3,200·16 = **51,200** (ep50) / 30,720 (ep30).
Innerval eval per fit: every 2 epochs = every 128 steps, `ceil(3200/128)=25`
evals (15 at ep30) × 2N directed no-grad calls (`das_train.py:858-897` Tier-2
reruns; `:1542-1568` Tier-1 full forwards) = **12,700 calls/fit** at N≈254 (ep50).

| Scenario | Fits | Train fwd+bwd calls | Innerval no-grad calls |
|---|---:|---:|---:|
| Runner-max (B=10, all 5 ks, ep50) | 15+50=65 | 65·51,200 = **3,328,000** | 65·25·508 = **825,500** |
| Intended (B=10, ks{4,8}, ep50) | 15+20=35 | **1,792,000** | **444,500** |
| Minimum ladder (B=3, ks{4,8}, ep30) | 15+6=21 | 21·30,720 = **645,120** | 21·15·508 = **160,020** |
| Execution failure | 0 | 0 | 0 |

Diff-PCA frames: 0 forwards (SVD on captured finals, `:2032`).

### Phase 6 — eval records (`:2377-2544`; breakdown `:1179-1264`)
Per directed eval item (512 = 256 pairs × 2; control 256 directed nested inside):
clean 1 (0 fwd) + full 1 + learned 5k×3=15 + diffpca 5 = **21 records / 20 forwards**.
Per directed *control* item additionally (MUST): random unique
`S+5·5−min(S,5)` (S=20→40, 10→30, 5→25) + shuffled `B·|sks|` + complement_full 1
+ same_polarity 1 + necessity 1 + necessity_random 1; SHOULD: random_in_complement
1 + dose 2. Nested-random identity verified in code (`:2444-2463`,
`expected_records_breakdown:1251-1252`).

| Scenario (Phase 6) | Records | Forwards (records − 512 clean) |
|---|---:|---:|
| Runner-max MUST (S20,B10,all5) | **35,328** | **34,816** (=512·21 + 256·(40+50+4)) |
| + SHOULD arms | 36,096 | 35,584 |
| Intended MUST (S20,B10,{4,8}) | 27,648 | 27,136 |
| Minimum MUST (S5,B3,{4,8}) | 20,224 | 19,712 |
| Execution failure (clean/full/diffpca) | 3,584 | 3,072 |

All non-clean Phase-6 records are **full hooked forwards** (even learned;
Tier-2 reruns are used only in training/G-EQ, `:754-759,2364-2375`).

### Phase 7 — utility (`:2570-2586`): clean 128 records/0 fwd (Phase-4 reuse) +
learned-k8 ablation 128 + full ablation 128 = **256 forwards** (128 in
execution-failure path: no learned frame, `:2572`). `project_plan` prices 2·128.

### Phase 8 — overlap (`:2606-2623,1435-1556`): **0 model forwards**; 590 held-out
pairs × 2 lenses (official + gain-aware) lens matvecs/QR. `project_plan` prices
590 × 0.05 s/pair = 29.5 s (placeholder default, `:829,969`).

### Phase 9 — summary/hashes/saves: 0 forwards. Note `torch.save(cache_h24.pt)`
(`:1965`): (512+N)·2 items × [T,2560] fp16 ≈ 1.0 GB at T=128 (INFERRED size).

### Totals (full forwards, no-grad, at N≈254)
Capture items priced by `project_plan` = 5,088+1,024+508+512+128+40 = **7,300**.
All-in full forwards: runner-max ≈ 6,620+40+80+640+34,816+256 = **42,452**
(+30 grad-gate if Tier-2 kept; +768 SHOULD); intended **34,772**; minimum
**27,348**; execution-failure **10,580**. Training directed calls are additional
and dominate FLOPs but are *not* full forwards on the Tier-2 path.

## 2. Rates (INFERRED planning brackets; M0 measured rates replace them in-run)

- **Capture/eval full-forward rate:** pilot anchor 0.597 s/unit (0.670 s/PASS-unit
  sensitivity), serial batch-1 on T4 FP16 (`reports/01:25`; `w1-09:190-196`).
  Caveats: pilot total embeds model download/load overhead (split UNKNOWN);
  pilot units are not identical work to a bare capture, so this is a planning
  bracket, not a measurement of Exp-6 captures. TFLOP cross-check: full fwd
  ≈0.86 TFLOP/item (`w1-14:297`) @5–15 TF/s = 0.06–0.17 s + overhead ⇒
  ~0.10–0.34 s (`w1-14:271-275` ×1.5–2 factor). Both brackets carried below.
- **Training step rate (16 directed calls):** w1-14 TFLOP: Tier-2 0.4–1.2 s/step,
  Tier-1 1.13–3.4 s/step (§6.2–6.3). Pilot-derived stress case (0.597 s/full-fwd
  scaled by FLOP fractions: Tier-2 step ≈16·(7/32)·3·0.597≈6.3 s; Tier-1
  ≈16·(1+14/32)·0.597≈13.8 s) is 5–15× slower — shown only to bound overhead
  dominance; the M0 probes (`:1889-1962`) exist precisely to resolve this.

## 3. `project_plan` internal logic (VERIFIED by reading + executing it)

Location `exp6_runner.py:809-1067`. MUST =
capture(`7,300` items at N≈254) + learned(15 fits) + shuffled(`B·|sks|` fits),
each fit priced `steps·step_rate + n_evals·2N·step_rate/16` (`:942-947`), +
eval MUST forwards (`:958-967`, matches §1 Phase 6) + utility 256 + overlap
29.5 s, all capture terms at measured `capture_sec_per_item`. Decision order
(`:1002-1030`): epochs [50,30] → shuffled_ks [all, {4,8}] → B desc → S desc,
first MUST ≤5.5 h wins; SHOULD arms (RIC 256 fwd, dose 512 fwd) added greedily
while fitting (`:1011-1016`); if nothing fits, returns min-ladder totals with
`execution_failure=True` (`:1032-1044`). Executed 2026-12-09 at N=254:

| Rates (cap, step) | Chosen | MUST (projected) |
|---|---|---|
| 0.597, Tier-2 0.4 / 0.6 / 1.2 | exec-fail (ep30,B3,S5,{4,8}) | **10.12 / 12.92 / 21.30 h** |
| 0.597, Tier-1 1.13 / 1.7 / 3.4 | exec-fail | **20.33 / 28.29 / 52.06 h** |
| 0.17, Tier-2 0.4 | exec-fail | **6.89 h** |
| 0.17, Tier-1 1.13 | exec-fail | **17.09 h** |
| 0.10, Tier-2 0.1 / 0.2 (artificial) | ep50 fits (B5/S20/all; B3/S10/{4,8}) | 5.45 / 5.46 h |

Thresholds (solving MUST=5.5 h, VERIFIED arithmetic): minimum ladder needs
step_rate ≤ **0.069 s/step @cap 0.597** (4.3 ms/directed call), ≤0.30 @cap 0.17,
≤0.34 @cap 0.10 — i.e. 1.2–17× faster than w1-14 Tier-2 estimates, 16–49× faster
than Tier-1. Runner-max ladder needs ≤0.048 s/step even @cap 0.17 (fixed
capture+eval alone = 7.04 h @cap 0.597, 2.01 h @cap 0.17). Nominal-max MUST at
(cap 0.597, Tier-2 0.4) replicates to **35.9 h** (train 28.8 h + capture/eval
7.0 h); intended `{4,8}` B=10 = **21.3 h**. Innerval sensitivity (cap 0.597,
Tier-2 0.4): N=0→8.93 h, 48→9.15 h, 254→10.12 h, 400→10.81 h — still exec-fail;
N does not rescue the gate. **Conclusion: MUST projection exceeds the 5.5 h gate
internally at all in-repo planning rates; execution-failure is the expected
in-runner outcome unless M0 measures capture ≲0.2 s *and* Tier-2 step ≲0.25 s**
(at cap 0.20/step 0.25 the min-ladder MUST ≈5.0 h and fits — INFERRED boundary).

Important: exec-failure projection ≠ exec-failure runtime. On that path training
and control arms are skipped (`:2044,2438-2442`); actual runtime ≈10,580 full
forwards ≈ **1.8–2.0 h @pilot cap** (0.5 h @cap 0.17) + download/load, diff-PCA
SVD (2,544×2560), overlap matvecs, ~1 GB cache save (all UNKNOWN, allow +0.5 h).

## 4. Wall-clock ranges if training were forced (INFERRED; pilot cap for full
forwards, w1-14 TFLOP steps for training, Tier-2 innerval fwd-only
0.19 TFLOP/call ≈0.013–0.038 s, Tier-1 innerval full fwd 0.057–0.172 s)

| Path | Full-fwd h (@0.597–0.670) | Train h | Innerval h | Total ≈ |
|---|---:|---:|---:|---:|
| Runner-max Tier-2 (65 fits ep50) | 7.0–7.9 | 23.1–69.3 | 2.9–8.6 | **33–86 h** |
| Runner-max Tier-1 | 7.0–7.9 | 65.3–196 | 13.1–39.4 | **85–243 h** |
| Intended Tier-2 (35 fits) | 5.8–6.5 | 12.4–37.3 | 1.5–4.6 | **20–48 h** |
| Intended Tier-1 | 5.8–6.5 | 35.1–105.8 | 7.0–21.2 | **48–133 h** |
| Minimum Tier-2 (21 fits ep30) | 4.5–5.1 | 4.5–13.4 | 0.6–1.7 | **10–20 h** |
| Minimum Tier-1 | 4.5–5.1 | 12.7–38.0 | 2.5–7.6 | **20–51 h** |
| Execution failure (either tier) | 1.8–2.0 | 0 | 0 | **~2–2.5 h** |

Ranges pair optimistic↔pessimistic corners across methods; M0 measurement
collapses them. No non-exec-failure scenario fits in 5.5 h, let alone a single
6 h watch — but see §5: the watch cap is not the binding constraint.

## 5. Ops watch 6 h vs Kaggle session limit

- **Ops watch (VERIFIED):** `POLL_TOTAL_CAP_S = 6*3600` (`ops/kaggle_ops.py:45`);
  `watch()` sets `deadline = clock() + max_total` per invocation (`:777,789`),
  polls every 20 s, and on expiry writes a `poll_deadline_exceeded` receipt and
  raises (`:851-853`) **without** latching `state.state` to a terminal value —
  state stays `running`/`pushed`, and `watch` accepts
  {pushed,queued,running,complete} (`:782-783`), so re-invoking `watch` starts a
  fresh 6 h deadline (queue-origin 300 s budget is preserved from
  `push_accepted_at`, `:784,805` — relevant only while QUEUED). Corroborated:
  `reviews/10-kaggle-collection-review.md:27,86` ("6 h cap … re-runnable").
  **The 6 h cap is per-invocation overhead, not a kernel-runtime limit.**
- **Kaggle kernel session limit: UNKNOWN (not in repo).** No session-duration
  constant, doc, or verified receipt exists in-repo (`w1-07-kaggle-audit.md:322`
  "UNKNOWN, not in repo"; `w1-09:260-261` UNKNOWN). The only other mention,
  "Kaggle's 9/12-hour limit" (`reviews/11-results-readiness-review.md:354`), is
  phrased as an open question in an UNKNOWN list — not citable as a limit.
  AGENTS.md constrains only queue (5 min) and one-live-job. Any runtime above
  needs the session limit verified out-of-repo before relying on it; per task
  instruction it is recorded UNKNOWN here.

## 6. Pricing discrepancies in `project_plan` vs actual runner (VERIFIED reading)

1. **Innerval overpricing (conservative):** priced at training per-call rate
   `step/16` (fwd+bwd, `:935,947`) but executed no-grad fwd-only — overstates
   Tier-2 innerval ~3×, Tier-1 ~1.4×; at ep50 adds 24.8% to each fit vs true
   ~8–17%. Inflates MUST, biases toward ladder cuts — cannot rescue §3.
2. **M0 underpricing (minor):** only 40 captures priced; ~80 Tier-1 full +
   80 Tier-2 reruns (+ grad gate/probes if run) unpriced ≈2 min at pilot rates.
3. **Eval priced at capture rate:** Phase-6 hooked forwards include per-call
   diagnostics (`.tolist()` etc., `w1-14:48-53`) absent from captures; true eval
   rate ≥ capture rate. MUST is, if anything, optimistic here.
4. **Direct-call footgun:** `project_plan` defaults (`innerval_pairs=0`, `:900`)
   undercount capture by 2N and innerval eval entirely; `run_exp6` passes the
   true N (`:1984`) so the kernel path is correct — only standalone callers err.
5. **Unpriced fixed costs:** model download/load, `cache_h24.pt` ~1 GB save,
   per-record fsync ×35k (`:2338-2339`), overlap real cost vs 0.05 s/pair
   placeholder. All small vs §4 totals except download/load (pilot-embedded,
   split UNKNOWN).
6. **Shuffled-ks ambiguity:** runner tries all-5 ks first (`:993-998`) while
   SYNTHESIS §3 froze shuffled evaluation at k∈{4,8}; runner-max counts above
   use the code behavior, intended counts the freeze text. Either exceeds gate.

## 7. Claims ledger

- **VERIFIED:** all §1 counts/formulas (code-read + `expected_records_breakdown`
  / `project_plan` executed 2026-12-09); pilot anchor arithmetic; watch-cap
  per-invocation semantics; decision order and 5.5 h gate logic.
- **INFERRED:** N≈254 planning value (bounds 48–400 VERIFIED); all §2/§4
  wall-clock ranges; "~2–2.5 h" exec-failure runtime; fit-boundary rates in §3.
- **UNKNOWN:** exact innerval N; M0-measured capture/step rates (Tier-2 vs
  Tier-1 outcome); Kaggle kernel session limit; download/load and per-phase
  overhead splits; overlap matvec wall time.

**Bottom line:** the freeze as coded does not fit its own 5.5 h M1 gate at any
in-repo planning rate; expect EXECUTION FAILURE (S1 curve) unless M0 measures
rates well below w1-14 Tier-2 TFLOP estimates (see §3 thresholds). If it fits, it fits only at/near the
minimum ladder and still needs ≳10 h of kernel session (UNKNOWN limit) watched
via repeated 6 h polls.
