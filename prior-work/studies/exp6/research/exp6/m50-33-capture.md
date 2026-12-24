# M50-33 — Runner capture phase audit (REAL model path)

Lens: `capture_h24_full` usage, finals-only vs full-sequence storage, memory,
clone/detach, scaffold asserts, clean-margin computation; run1 timing cross-check.
Check date: 2026-12-09. Base: working tree at `cbdaa6a` (uncommitted edits present;
all `file:line` below re-read in the working tree at audit time). Read-only audit;
no code executed on a model, no subagents. Labels: VERIFIED (read in code / recomputed
from the recovered artifact), INFERRED (arithmetic from stated rates), UNKNOWN.

## Verdict

Capture on the real path is **correct but wasteful**: scaffold, one-forward
clean scoring, and clone/detach are sound and test-covered. The costs are
structural — every train/innerval item is forwarded **twice** in Phase 1
(finals capture, then full-H24 capture), the full-sequence cache is ~0.96 GiB
even when Tier-1/exec-failure never reads it, and run1's silent log makes the
tier/G-EQ outcome unrecoverable from evidence (timing arithmetic strongly
implies the exec-failure path). No correctness defect found in capture itself;
one observability defect (no per-phase prints) directly caused the loss of
run1 attribution.

## F33-1 (MAJOR efficiency / MINOR consistency): train+innerval items forwarded twice

VERIFIED. Phase 1 (`exp6_runner.py:1792-1803`) first runs `_capture_final`
(finals-only) on **all** 5,088 discovery items (`:1793-1798`), storing
`discovery_finals`/`discovery_scored`; then `_ensure_h24` (`:1780-1790`,
called `:1799-1802` for train+innerval) re-forwards the overlapping subset
through `capture_h24_full` (`:1766-1772`), storing a **second**
`h24_scored`/`h24_finals` pair from a different forward. Consumers split
across the two forwards with no equality check anywhere:

- diff-PCA frames and Tier-1 probe use the **finals** captures
  (`:1814-1819` G-EQ frames, `:1965` Tier-1 probe source, `:2057` diff-PCA);
- Tier-2 training pairs use the **H24** captures (`build_captured_pair`
  `:1435-1458`, fed `h24_scored` at `:2087-2088`).

The two forwards should agree (eval-mode, no dropout; bf16/fp16→fp32 upcasts
are exact for in-range activations), but nothing asserts
`discovery_finals[k] == h24_finals[k]` or equal scored dicts for items present
in both. INFERRED impact if they ever diverge (nondeterministic kernels):
diff-PCA directions and Tier-1 targets would be measured on slightly different
activations than Tier-2 training targets. Cost is not speculative: in run1 the
overlap was 1,476 items ≈ 18% of pre-eval full forwards (§F33-6). A single
`capture_h24_full` pass suffices — `h_final` is its last row
(`downstream.py:339`) — with finals-only capture kept only for items that
never need H24.

## F33-2 (VERIFIED, by design where used): full-seq only for train+innerval; ~0.96 GiB

`capture_h24_full` stores the full block-24 output `[T, d]` fp16 CPU
(`downstream.py:324`) plus `h_final` fp32 `[d]` (`:339`, a duplicate of the
last row, 10 KB/item — negligible). Full sequence is genuinely required only
on the Tier-2 path: `rerun_fixed_margin` clones the base `[1,T,d]`, replaces
only row −1, and runs blocks 25–31 over **all** positions (`downstream.py:702-705`),
so earlier rows are context (linear-attention state / full-attention K,V).
Held-out eval and utility correctly use finals-only capture
(`frame_interchange.py:643` residual `[d]`; runner `:2043,2051`) because eval
uses hooked full forwards, not reruns.

Memory, recomputed 2026-12-09 from the recovered artifact
`runs/run1-partial/outputs/cache_h24.pt` (file 1,035,990,183 B):
**1,476 tensors** (`cache_h24/data/0…1475`), every size divisible by
5,120 B (= 2,560 × fp16), T ∈ [115,161], mean 137.03, median 137;
202,256 token-rows; 1,035,550,720 tensor bytes = **0.964 GiB** (zip/pickle
overhead 439,463 B, 0.04%). Mean item ≈ 0.70 MB. 1,476 items = 738 pairs =
512 train + innerval (+ ≤2 pairs possibly added by the Tier-2 M0 probe's
`_ensure_h24` before the save at `exp6_runner.py:1994`, which runs **after**
M0, not after Phase 1) ⇒ innerval N ∈ [224,226] pairs (UNKNOWN exact split
from the zip alone; planning value 254 in `x2-runtime.md` was off by ~28).

Two waste notes. (a) The save at `:1994` is unconditional: if G-EQ falls back
to Tier-1, or M1 selects exec-failure, `h24_cache` is never read again
(Tier-1 trains from `prompt_ids_by_item_key` + discovery finals), yet ~350 s
of Phase-1 H24 forwards and a 1 GiB write already happened. (b) Per-item RAM
otherwise is modest: 5,088 discovery finals ≈ 52 MB fp32, `h24_finals`
≈ 15 MB, all dwarfed by model weights (not in lens).

**Artifact status correction:** `LEDGER.md:107` calls this file a "1.0GB
partial, unusable". VERIFIED here: it is a structurally **complete** torch.save
zip — 1,482 entries, central directory + EOCD present, `testzip()` passes
(all CRCs OK). UNKNOWN: semantic loadability — this audit deliberately did
not `torch.load` it (pickle execution on a recovered artifact). "Partial"
evidently describes the timed-out *download*, not the archive; the download
apparently completed the file. The analyzer never reads `cache_h24.pt`
(`x1-collect-contract.md`), so its value is forensic only.

## F33-3 (VERIFIED correct): clone/detach, hook lifecycle

`downstream.py:324`: `tensor[0].detach().clone().to("cpu", fp16).clone()` —
detached, owned storage, no view retaining the live `[1,S,d]` output.
Redundancy only: on the real GPU model the `.to(cpu, fp16)` already copies,
so the pre-clone (GPU) and post-clone (CPU) are two wasted ~0.7 MB copies per
item. `h_final` (`:339`) is `.float().clone()` of the fp16 last row.
Hook removed in `finally` (`:326-330`); missing-fire and geometry checks at
`:332-336`. Finals path mirrors this (`frame_interchange.py:643,652-653`).
Tests: one-forward count, hooks emptied, mutation of live output cannot
rewrite the clone (`tests/test_downstream.py:283-308`).

Gap (LOW): capture asserts no finiteness/dtype on `h24_full`; non-finite
activations would surface only downstream (`rerun_fixed_margin:673,703`
checks, G-EQ diff check `:1035` for 20 pairs only).

## F33-4 (VERIFIED correct): scaffold asserts, duplicated constants

Both capture paths assert, **before any forward**: `len ≥ 9`,
`prompt_ids[-9:-2] == [248045,74455,198,248068,271,248069,271]`,
`prompt_ids[-2:] == [15666,25]` ("Answer:"), `position = len−1` explicitly
(`downstream.py:291-301`; identical constants+assert in
`frame_interchange.py:94-96,586-594` via `_prepare_prompt`, itself backed by
`render_prompt`'s chat-template/non-thinking asserts, `prompts.py:64-71`).
Candidate ids must equal frozen `{A:357,B:417,C:351}` (`candidate_ids`,
`prompts.py:74-89`, incl. boundary-preservation). Hook additionally validates
`[1,S,d]`, `S == len(prompt_ids)`, `position < S` (`downstream.py:309-321`).
Fail-closed-before-forward is test-covered (`test_downstream.py:321-325`,
`forward_count == 0`). Risk is drift-only: the constants are duplicated in
two modules (currently byte-identical — VERIFIED) because downstream avoids
importing the HF stack; a tokenizer revision change must edit both. Capture
itself does not assert model/tokenizer revision (config pins them,
`config.exp6.json:2-4`; loader side UNKNOWN/out of lens).

## F33-5 (VERIFIED correct): clean margin from the same forward, pair-fixed

`capture_h24_full` registers the hook then calls `score_letters` once
(`downstream.py:326-330`): `@torch.no_grad` full-vocab log-softmax at the
final position (`prompts.py:102-126`), so `clean_scored` is the same forward
as the captured activations — no extra forward, no recompute. The margin is
not computed at capture; later, `fixed_margin_from_scored`
(`exp6_runner.py:497-510`) extracts `option_logp[t] − option_logp[c]` by
token id, with `(t,c)` pair-fixed anchored on the neg member's target/counter
(`das_train.fixed_pair_letters:156-216`), applied identically to both mates in
`build_captured_pair` (`:1446-1455`). Logp-difference ≡ logit-difference
(partition cancels), matching `rerun_fixed_margin`'s model-dtype logit-row
diff; the fp16-rerun vs fp32-logsoftmax asymmetry is exactly what the 2e-2
G-EQ tolerance absorbs (M0 gate, not capture). Clean eval records reuse the
captured scored dict at zero forwards. Caveat carried from F33-1: Tier-2
training targets come from the H24 forward's dict, Tier-1/diff-PCA targets
from the finals forward's dict, unchecked against each other.

Timing bookkeeping (VERIFIED): `_capture_final`/`_capture_h24` share one
`capture_stats` counter (`:1758-1772`), so `capture_sec_per_item` blends
finals-only and full captures (extra ~0.7 MB GPU→CPU clone inflates the H24
component slightly) and includes render/tokenize/candidate encoding. Used
for M1 projection and the misnamed `capture_sec_per_item_first20` (actually
all Phase-1 captures, `:1804-1806,1859-1860` in prior numbering). Minor bias,
directionally conservative for held-out finals pricing.

## F33-6 (INFERRED, strong): run1 timing — exec-failure, tier UNKNOWN

Parsed `research/exp6/kaggle-evidence/asura-run1-error-log.txt` (336 data
rows): install ~10–23 s, model fetch complete **97.25 s**, then **zero**
stdout/stderr until the traceback at **t=2125.44 s** (`TypeError: converged
must be a bool` at first eval emit; `LEDGER.md:107`). Gap = 2,028.19 s with
no phase prints — `phase_timings` are computed (`:1803,2053`, …) but only
persisted to the manifest, never printed, so the crash destroyed attribution.

Reaching the first eval emit proves Phases 0–5 completed by 2125 s (incl.
Phase-4 held-out capture and diff-PCA; §F33-5 clean emit needs no forward).
Pre-eval full-forward accounting (exec-failure assumption): 5,088 finals +
1,476 H24 (zip-verified) + 640 Phase-4 + 40 G-EQ captures + 80 Tier-1 hooked
(+30 grad-gate if provisionally Tier-2; +16 Tier-1 probe step if Tier-1)
≈ **7,320–7,370 forwards** ⇒ implied ≤0.275 s/forward *including* tokenize/
scaffold per capture, SVD, the 1 GiB save, and any post-fetch model load —
i.e. true capture rate is faster than 0.275 s, ~2.2× the 0.597 s pilot
planning anchor (`x2-runtime.md:26`). VERIFIED arithmetic; attribution to
individual phases UNKNOWN (manifest lost with the deleted kernel; only
`config.json` + `cache_h24.pt` survive in `runs/run1-partial/`).

Completed-training alternative is arithmetically excluded (INFERRED): even
the minimum ladder needs 645,120 Tier-2 directed reruns; after ~7,300
captures in the same 2,028 s window that leaves ≲0.002 s per fwd+bwd rerun,
vs the in-repo Tier-2 floor 0.4 s/step ÷ 16 calls = 0.025 s/call
(`w1-14` via `x2-runtime.md:143-144`) — ≥4.5 h training alone. Hence run1
almost certainly took the **execution-failure** path (training skipped,
clean/full/diff-PCA only). Tier (Tier-1 vs Tier-2), G-EQ result, and measured
rates remain **UNKNOWN** — unrecoverable from the silent log. The converging
fix visible in current code (`evaluate_and_record` coerces `converged=None`
→ False at the wrapper boundary) post-dates run1's payload.

## F33-7 (operational): 1 GiB cache in the collect path

`torch.save(h24_cache, …)` (`:1994`) writes ~1 GiB unconditionally after M0;
its sha256 is recorded in the summary but the collect contract's
required set excludes it (`x1-collect-contract.md`, `LEDGER.md:100`), and the
analyzer never reads it. Run1's whole-output download nevertheless hauled it
and timed out. Recommend: save only when tier==tier2 ∧ ¬exec_failure, or
collect strictly via `--required`. Capture-phase cost itself (~1,476 forwards
before tier is even known) is the price of deciding Tier-1/Tier-2 at M0 —
unavoidable as structured, but the *save* is not.

## Claims ledger

- **VERIFIED:** double-forward structure and split consumers (F33-1); finals-only
  held-out path and full-seq need (F33-2); cache size/count/T-distribution and
  zip completeness from CRC recomputation (F33-2); clone/detach + hook lifecycle
  + tests (F33-3); scaffold asserts pre-forward, duplicated-but-identical
  constants (F33-4); one-forward clean scoring, pair-fixed margin path (F33-5);
  silent 97.25→2125.44 s log gap and crash site (F33-6).
- **INFERRED:** exec-failure path in run1 (training-completed excluded
  arithmetically); blended capture-rate ≤0.275 s/forward; innerval N∈[224,226];
  finals/H24 forward equivalence (no assert, no surviving paired data).
- **UNKNOWN:** run1 tier, G-EQ/grad-gate outcomes, measured M0 rates, per-phase
  timings, innerval exact N, semantic `torch.load` integrity of the recovered
  cache, Kaggle model dtype at capture (fp16-cast exactness argument is
  conditional on it).

## Recommendations (no code changed by this audit)

1. Single-pass Phase 1: capture H24 for train+innerval once, derive finals
   from it; assert equality where both captures coincidentally exist.
2. Print each `_phase_done` (name + seconds + capture count) to stdout —
   run1's attribution loss was an observability failure, not a capture failure.
3. Gate the 1 GiB `torch.save` on tier/exec-failure; keep `--required` collect.
4. Drop the redundant clones at `downstream.py:324` (keep detach + single `.to`).
5. Add a finiteness assert on captured `h24_full` (cheap, CPU `[T,d]`).
