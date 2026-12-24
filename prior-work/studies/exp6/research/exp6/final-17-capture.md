# FINAL-17 — Runner capture phases audit (discovery / held-out)

Lens: finals vs h24 storage, clone/detach, scaffold asserts, clean scored correctness.
Check date: 2026-12-12. Base: HEAD `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`
(`git status --short -- src tests` clean at audit time). Supersedes the capture
sections of `m50-33-capture.md` (base `cbdaa6a`) at current line numbers; F33
findings re-verified below, not repeated by reference alone. Read-only audit;
no model run. Labels: VERIFIED (read in code / test executed), INFERRED
(derived argument), UNKNOWN. Focused tests executed 2026-12-12:
`test_capture_shapes_cloning_and_one_forward`,
`test_capture_scaffold_assert_fails_closed`,
`test_capture_final_colon_captures_clone_at_final_position` — **3 passed**
(PowerShell stderr warning only; pytest `[100%] 3 passed in 88.91s`).

## Verdict

**PASS with one inherited MAJOR consistency/efficiency defect (F17-1) that is
unchanged since F33-1.** Capture itself — scaffold fail-closed before any
forward, detached owned clones, one-forward clean scoring, pair-fixed margin
extraction, phase ordering (held-out capture strictly after M1) — is correct
and test-covered at HEAD. The double-forward split-consumer structure persists
verbatim: train/innerval items are forwarded twice in Phase 1, the two
captures are never compared, and diff-PCA/G-EQ/probe/polarity-means consume
one forward while all DAS training (Tier-1 and Tier-2) consumes the other.
No correctness defect found in either capture primitive.

## F17-1 (MAJOR, inherited F33-1): Phase 1 double-forward, split consumers, no equality assert

VERIFIED. `exp6_runner.py:2422-2431`: `_capture_final` runs on **all**
discovery members first (2,544 pairs = 5,088 items at the frozen frame),
storing `discovery_finals`/`discovery_scored` (`:2426-2427`); then
`_ensure_h24` (`:2409-2419`, called `:2428-2431` for `train_pairs` +
`innerval_pairs_list`) re-forwards the overlap through
`downstream.capture_h24_full` (`:2397`), storing a second
`h24_scored`/`h24_finals` pair from a distinct forward. Idempotence is
per-member (`if member_key in entry: continue`, `:2413-2414`) — the M0 Tier-2
probe additionally `_ensure_h24`s the first `BATCH_PAIRS=8` G-EQ pairs
(`:2575-2576`; `BATCH_PAIRS` `:279`), which may add up to 8 pairs not in
train/innerval before the save at `:2670`. No equality check exists anywhere
between `discovery_finals[k]` and `h24_finals[k]`, between the two scored
dicts, or between the two `prompt_ids` lists (`prompt_ids_by_item_key[k]` is
silently overwritten by the H24 forward, `:2392` then `:2400`).

Consumers split across the two forwards (VERIFIED):

- **Finals-forward consumers:** G-EQ diff-PCA frames
  (`first20_finals` `:2450-2455`), Tier-1 step probe source vectors and
  margins (`:2619-2634`), full-discovery diff-PCA (`:2744-2749`) and
  shuffled diff-PCA (`:2765-2770`), polarity means (`:3089`).
- **H24-forward consumers:** every DAS fit. `_captured_for` (`:2795-2809`)
  builds `CapturedPair`s exclusively from `h24_cache`/`h24_finals`/
  `h24_scored`; Tier-2 trains on those (`_fit_das` `:1729-1735`) and Tier-1
  training expands the *same* CapturedPairs
  (`expand_directed_pairs_tier1`, `das_train.py:2041-2112`, finals+margins
  from the H24 forward) via `_fit_das` `:1705-1707`. So at HEAD the split is
  sharper than F33 described: Tier-1 *training* is H24-sourced; only the
  Tier-1 *probe* is finals-sourced.

INFERRED impact: the two forwards should agree (eval-mode loader,
`requires_grad_(False)`; fp16→fp32 upcasts exact), so divergence is a
nondeterminism-contingent risk, not an observed defect — but if kernels ever
diverged, diff-PCA directions, G-EQ frames, polarity means, and the Tier-1
probe rate would be measured on different activations than training targets,
with no assert to catch it. Cost is structural and certain: overlap items
= 2·(192 train pairs [v1.5 cap, `exp6_data.py:79`] + innerval pairs
[data-dependent count, UNKNOWN from source alone; recorded in manifest]) —
down from run-1's 512-train overlap, but still one redundant full forward per
overlap item. A single `capture_h24_full` pass would suffice for the overlap
(`h_final` is its last row, `downstream.py:568`); finals-only capture is
needed only for non-overlap discovery items.

## F17-2 (VERIFIED): finals vs h24 storage — correct split, unconditional 1 GiB-class save

- Finals-only path (discovery non-overlap, all eval, all utility):
  `frame_interchange.capture_final_colon` stores residual `[d]` fp32 CPU
  (`frame_interchange.py:643`) + `clean_scored` (`:648`). Runner keeps
  `discovery_finals`/`discovery_scored` (`exp6_runner.py:2426-2427`),
  `eval_finals`/`eval_scored`/`eval_cand` (`:2731-2733`), `utility_finals`/
  `utility_scored` (`:2739-2740`). This is sufficient because held-out eval
  uses hooked full forwards (`evaluate_and_record` → `evaluate_frame_interchange`,
  `:842-847`), never Tier-2 reruns.
- Full-sequence path: `capture_h24_full` stores `h24_full` fp16 CPU `[T,d]`
  (`downstream.py:553`) plus `h_final` fp32 `[d]` = fp16 last row upcast
  (`:568`, 10 KB/item duplicate — negligible). Full sequence is genuinely
  required only for Tier-2 reruns (blocks 25+ re-attend over all positions).
  RAM: ~52 MB discovery finals fp32 + ~15 MB-class `h24_finals` — dwarfed by
  `h24_cache` itself (~0.96 GiB measured for run-1's 1,476 items at T∈[115,161],
  F33-2; at HEAD's 192-train cap the cache is proportionally smaller —
  INFERRED, exact size UNKNOWN without a run).
- **Waste persists (F33-2a/F33-7):** `torch.save(h24_cache, out/"cache_h24.pt")`
  at `exp6_runner.py:2670` is still unconditional — written before M1
  (`:2676-2721`), so on Tier-1-fallback or execution-failure runs the cache
  is saved and never read again (Tier-1 training does not rerun from it;
  analyzer never reads it). The sha256 is recorded in the summary; the file
  remains outside `--required` collect. OBSERVABILITY FIXED since run-1:
  Phase 1 now prints via `_phase_done` with capture count/rate
  (`:2432-2439`) and M0/M1 decisions print (`:2659-2668`, `:2709-2720`) —
  F33-6's silent-log attribution loss cannot recur the same way.

## F17-3 (VERIFIED correct, one asymmetry): clone/detach, hook lifecycle

- H24: `tensor[0].detach().clone().to("cpu", fp16).clone()` (`downstream.py:553`)
  — detached, owned storage, no view onto the live `[1,S,d]`. Redundant
  clones only (GPU pre-clone + CPU post-clone, ~0.7 MB wasted ×2/item).
  `h_final` is `.float().clone()` of the fp16 last row (`:568`).
- Finals: `tensor[0, position, :].detach().clone().cpu().float()`
  (`frame_interchange.py:643`) — owned fp32 CPU residual.
- Both remove the hook in `finally` (`downstream.py:558-559`;
  `frame_interchange.py:652-653`), raise if the hook never fired
  (`downstream.py:561-562`; `frame_interchange.py:655-656`), and tests pin
  clone-not-view by mutating the live block output
  (`tests/test_downstream.py:306-308`; `tests/test_frame_interchange.py:566-571`)
  and hooks-emptied (`test_downstream.py:305`; `test_frame_interchange.py:571`).
- **Asymmetry (LOW, new vs F33-3):** downstream validates `[1,S,d]`,
  `S == len(prompt_ids)`, `position < S` (`downstream.py:538-550`) plus a
  post-forward last-row check (`:564-565`); the finals hook validates only
  tensor-ness, `dim==3`, `position < S` (`frame_interchange.py:633-642`) —
  no batch==1 or S==len check, so a hypothetical `[B,S,d]`/length-mismatched
  output would silently capture batch row 0. INFERRED harmless in runner use
  (always a single `[1,T]` input, `frame_interchange.py:594`), but the
  invariant is weaker than its sibling.
- **Finite-gap persists (LOW):** neither capture asserts finiteness/dtype of
  the captured tensor in the hook. Downstream mitigation: `CapturedPair.__post_init__`
  clones + finite-checks both finals and full sequences before any training
  use (`das_train.py:523-540`); eval finals flow into hooked eval and records
  pass `_three_floats` finite validation (`exp6_runner.py:529,692-693`).
  Diff-PCA input (`discovery_finals`) has no finite gate at capture —
  a non-finite residual would surface in SVD, not silently pass.

## F17-4 (VERIFIED correct): scaffold asserts, duplicated constants

Both paths assert **before any forward**: render via `render_prompt`
(chat-template/non-thinking asserts, `prompts.py:64-71`), then
`len ≥ 9`, `prompt_ids[-9:-2] == [248045,74455,198,248068,271,248069,271]`,
`prompt_ids[-2:] == [15666,25]`, explicit `position = len−1`
(`downstream.py:520-529`; `frame_interchange.py:584-594` via `_prepare_prompt`),
and `candidate_ids(..., expected={A:357,B:417,C:351})` with
boundary-preservation (`prompts.py:74-89`; called `downstream.py:528`,
`frame_interchange.py:592`). Fail-closed-before-forward is test-pinned
(`test_downstream.py:321-325`, `forward_count == 0`) and re-passed today.
Drift hazard unchanged: constants are independent literals in `runner.py:28`,
`frame_interchange.py:94-95`, `downstream.py:203-205` (plus
`das_train.LETTER_TOKEN_IDS` for the letter map) — currently identical
(VERIFIED by read), enforced by no cross-copy test (m50-44 §4). Capture does
not assert model/tokenizer revision (config pins; loader-side out of lens).

## F17-5 (VERIFIED correct): clean scored — same forward, pair-fixed, zero-forward clean arms

- **Same forward:** both captures register the hook then call `score_letters`
  once (`downstream.py:556-557`; `frame_interchange.py:647-648`):
  `@torch.no_grad`, full-vocab log-softmax in fp32 at the last position —
  which *is* the final colon (`prompts.py:102-126`, `logits[0,-1]`).
  `clean_scored` therefore describes the identical forward as the captured
  activations; no recompute, no second forward. Downstream test asserts
  `forward_count == 1` (`tests/test_downstream.py:304`).
- **Pair-fixed margin:** `fixed_margin_from_scored` extracts
  `option_logp[t_id] − option_logp[c_id]` by token id with membership
  validation (`exp6_runner.py:548-561`); `(t,c,u)` are anchored on the neg
  member via `das_train.fixed_pair_letters` (`das_train.py:197-249`: shared
  options/unknown enforced, nonneg target must equal neg counter — fail
  closed). Identical `(t,c)` applied to both mates in `build_captured_pair`
  (`exp6_runner.py:1970-1979`) and to clean records (`:694-695,722-723`).
  Logp-difference ≡ logit-difference (partition cancels) — matches the
  rerun logit-row diff up to the G-EQ-tolerated dtype asymmetry (M0 gate,
  not capture).
- **Clean records:** `evaluate_and_record` clean branch requires
  `clean_scored` and runs **no forward** (`exp6_runner.py:837-840`), with
  `rho=delta=0` hardcoded (`:605-606,725-726`). The eval loop passes the base
  item's own captured dict (`:3224` `eval_scored[base_key]`); utility clean
  likewise (`:3424`). Fallback letter-id path (`_letter_id_to_display`
  `:533-545`) only fires on a stripped/fabricated dict — production scored
  dicts always carry `candidate_ids` (`prompts.py:124`).
- **Held-out ordering:** Phase 4 capture (`:2723-2741`, eval 256×2 finals +
  128 utility finals) executes strictly after M1 logging (`:2697-2721`) in
  `run_exp6` sequence — no held-out forward precedes the M1 decision
  (VERIFIED by code order). Only the frozen 256-pair eval subset is captured;
  the remaining held-out pairs (590−256) are never forwarded by the runner
  (overlap frames need tokenizer only, `:2039-2040`).

## Claims ledger

- **VERIFIED:** double-forward structure, split consumers incl. Tier-1
  training on H24 captures (F17-1); finals-only held-out/utility path,
  full-seq storage split, unconditional `cache_h24.pt` save (F17-2);
  clone/detach + hook lifecycle + tests re-passed 2026-12-12 (F17-3);
  scaffold asserts pre-forward in both paths, duplicated-but-identical
  constants (F17-4); one-forward clean scoring, pair-fixed margin path,
  zero-forward clean arms, post-M1 held-out ordering (F17-5).
- **INFERRED:** finals/H24 forward equivalence (eval-mode determinism; no
  assert, no paired data audited); batch/length asymmetry in the finals hook
  is harmless under single-item `[1,T]` runner inputs; HEAD cache size
  scales down with the 192-train cap.
- **UNKNOWN:** exact innerval pair count and HEAD `cache_h24.pt` size
  (data/manifest-dependent, no run in this audit); Kaggle numerics/dtype at
  capture; whether any run-11 diagnostic would have caught a finals/H24
  divergence (none exists in code).

## Recommendations (no code changed by this audit)

1. Single-pass Phase 1 for the overlap: capture H24 once, derive finals from
   its last row; assert equality wherever both captures exist.
2. Add batch==1 and S==len checks to the finals hook (`frame_interchange.py:631-642`)
   to match downstream; add a cross-copy constants-equality test.
3. Gate the `torch.save(h24_cache)` at `:2670` on tier/exec-failure; drop the
   redundant clones at `downstream.py:553`; finite-check captured tensors in-hook.
