# m50-17 — `frame_interchange.py` at real Qwen3.5 scale (AUDIT lens 17)

- **Scope:** `src/bbq_jpp/frame_interchange.py` (867 lines) against real
  Qwen3.5-4B geometry `d=2560`, `vocab=248320`, 32 text blocks, model dtype
  fp16 — specifically: `validate_orthonormal_frame` tolerance at `d=2560`, QR
  fp32 orthogonality drift, hook position/eval-once semantics, `full=True`
  path, tuple block outputs, fp16→fp32 casts. Tiny tests
  (`tests/test_frame_interchange.py`, `D=8`, fp32) are taken as passing; this
  lens hunts what they cannot see.
- **Geometry anchors (VERIFIED):** runner asserts
  `(num_hidden_layers, hidden_size, vocab_size) == (32, 2560, 248320)`
  (`src/bbq_jpp/runner.py:94-95`), loads `dtype=torch.float16`, `.eval()`,
  all params `requires_grad_(False)` (`runner.py:100-107`), tied head
  (`runner.py:120-121`).
- **Local probe env (check date 2026-12-09):** Python 3.14.0, torch
  2.10.0+cpu (2 threads), transformers 5.12.1 (local site-packages). Kaggle
  pins transformers 5.11.0 (`src/bbq_jpp/downstream.py:14-15`), so
  version-specific source claims below are **UNKNOWN for 5.11.0** unless
  noted. No CUDA locally: GPU QR/matmul numerics are **INFERRED** from CPU
  probes + margin analysis.
- **Probe scripts (outside Git):**
  `C:\Users\AstralK\AppData\Local\Temp\opencode\probe17.py` (real-scale
  numerics, `d=2560`), `probe17b.py` (fp16 tuple-hook semantics),
  `probe17c.py` (validate timing). All numbers below are from executing them
  unless marked INFERRED.

## Verdict

**No blocking numerical defect on production paths.** Production frames are
fp32 `k ≤ 16` (plus one `k=2544` complement frame, §F3), `full=True` is only
ever called with `frame=None`, batch is always 1, position is always the
explicit final colon, and scoring is a single `use_cache=False` forward.
The fp32-QR Gram error at `d=2560` is ≤ ~9e-7 even for a square frame —
>100× inside the `1e-4` tolerance. The real-scale risks are: repeated
`O(d·k²)` revalidation of the complement frame per record (time, §F3),
fp16 edited-row quantization that diagnostics do not reflect (§F4), a
silent fp16-frame acceptance path with only ~2× tolerance margin (§F2), and
eval-once/batch invariants that hold by construction of callees but are
enforced nowhere (§F7).

---

## F1 — `validate_orthonormal_frame` tol `1e-4` at `d=2560`: comfortable for fp32 frames (LOW)

Code: Gram computed in fp32 on CPU, `max|QᵀQ−I| > tol` rejects
(`frame_interchange.py:181-186`); input first cast to fp32
(`_frame_as_float_cpu`, `:143`).

Probe A (VERIFIED, `probe17.py`): `random_orthonormal_frame` (fp32 QR via
`orthonormalize:208`) at `d=2560`, Gram error re-evaluated in fp64 (truth)
and in fp32 (what the validator sees):

| k | fp32-QR GramErr (fp64 eval) | fp32 eval | fp64-QR→fp32 GramErr |
|---|---|---|---|
| 2 | 1.9–3.0e-07 | 2.4–4.8e-07 | 1.6–3.2e-09 |
| 8 | 2.4–3.9e-07 | 3.6–4.8e-07 | 1.6–2.4e-09 |
| 16 | 3.1–5.9e-07 | 3.6–7.2e-07 | 3.0–4.7e-09 |
| 64 | 5.4–6.5e-07 | 4.8–6.0e-07 | 3.6–4.9e-09 |
| 256 | 7.2–8.6e-07 | 7.2–9.5e-07 | 4.2–5.5e-09 |
| 2560 (square) | 8.1e-07, Frob 3.7e-05 | 9.5e-07, Frob 3.9e-05 | 5.9e-09, Frob 1.8e-06 |

- Margin to tol `1e-4` is **>100×** at every `k`, including square.
  Householder QR orthogonality error grows only weakly (max-entry stays
  ~1e-6 from `k=2` to `k=2560`); the fp32 Gram *measurement* inside the
  validator agrees with the fp64 truth to ~2e-7, so the gate is not
  measurement-limited at this scale.
- DAS learned frames come from an fp32 QR-Stiefel forward
  (`das_train.py:271`) — same fp32-QR regime, **INFERRED** same ~1e-6 Gram
  error on GPU (cuSOLVER). Haar control frames are fp64-QR→fp32
  (`controls.py:200-203`), Gram ~5e-9. DiffPCA frames are single-SVD
  prefixes (`diffpca.py:299-300`, dtype check in `_top_singular_frame`
  not re-probed). All ≪ tol. **GPU QR drift: UNKNOWN locally (no CUDA),
  but a >100× margin absorbs any plausible CPU/CUDA difference.**

## F2 — fp16 frame round-trip: silently accepted, margin collapses to ~2× (MED-LOW, latent)

`_frame_as_float_cpu` casts *any* real dtype to fp32 without warning
(`frame_interchange.py:143`), so an fp16 frame is validated as if fp32.

Probe A/B (VERIFIED): after `Q.half().float()` at `d=2560`:

| k | GramErr max-entry (fp64 eval) | Frob | `validate_orthonormal_frame` |
|---|---|---|---|
| 2 | 1.9–3.2e-05 | 2–3.6e-05 | PASS |
| 16 | 2.8–4.3e-05 | 1.0–1.2e-04 | PASS |
| 256 | 4.1–4.6e-05 | 1.5e-03 | PASS |
| 2560 | 4.8e-05 | 1.5e-02 | PASS |

- Max-entry margin shrinks from >100× to **~2×** (square). Pass/fail then
  depends on seed/frame: learned frames with larger/correlated entries
  could plausibly exceed `1e-4` stochastically — a flaky fail-closed
  rejection, or worse, acceptance of a frame whose projector error
  (Frobenius 1.5e-2 for square fp16) is 400× the fp32-QR projector error
  (3.7e-5) while the max-entry gate still passes. The gate is
  max-entry-only (`:182`); at large `k` it barely controls Frobenius
  projector error.
- **Mitigation in production (VERIFIED):** saved subspaces are forced fp32
  (`exp6_runner.py:2216-2227` `.to(dtype=torch.float32)`), DAS/haar/diffpca
  frames are fp32 in memory. No fp16 frame saver was found. Risk is latent:
  any future `torch.save(...half())`/fp16 cache of frames would degrade
  silently. `controls._validate_learned_q` routes through the same gate
  (`controls.py:136`), so the hole is shared.
- `overlap.py` already treats fp16 frames as a distinct case
  (`overlap.py:38-41,102-107`); `frame_interchange` does not.

## F3 — Complement frame `[2560, 2544]` is revalidated per record: `O(d·k²)` Gram ×256 (MED, time)

Production complement arm: `controls.complement_basis(learned8, seed=0)`
returns `[2560, 2544]` (`controls.py:237-263`; runner call
`exp6_runner.py:2328`), evaluated Tier-1 per directed control pair with
`frame_validated=True` (`exp6_runner.py:2512-2521`). Defaults:
`control_pairs=128` (`exp6_runner.py:8`), i.e. **256 directed evaluations**.

But `frame_validated` only skips the `_rho_delta` recomputation
(`exp6_runner.py:567-572`); the eval still goes
`evaluate_frame_interchange → build_frame_interchange_hook →
FrameInterchangeHook.__init__ → validate_orthonormal_frame` with default
tol (`frame_interchange.py:389`, `:181`), re-running the full Gram plus a
26 MB fp32 clone (`:187`) and sha256 over 26 MB (`:405-409`) **every
record**, and a 26 MB CPU→GPU frame transfer in `_edit_vectors` (`:436`).

Probe C/C2 (VERIFIED, local 2-thread CPU; absolute times env-specific,
flop counts are not): Gram `QᵀQ` for `k=2544` is `2560·2544² ≈ 1.66e10`
MACs → gram-only 2.09 s, full validate 2.47 s locally; `k=2560` similar
(2.18 s / 2.36 s). For `k≤256` the Gram is flop-trivial (validate time is
fixed-overhead dominated locally: k=16 avg ~0.20 s/call measured in this
throttled env — do not extrapolate that constant to Kaggle).

- Cost estimate: 256 × validate ≈ **4.3e12 MACs** of pure revalidation
  (locally ~10 min; Kaggle CPU unknown, plausibly 2–4× faster) — wasted
  work on an already-validated, immutable frame. One-time build cost is
  separately real: `complement_basis` runs two `orthonormalize` passes on
  `[2560,2544]` (QR+validate each, `controls.py:225,228`) + final validate
  (`:234`); one fp32 QR+validate at `k=2544` measured 23.0 s locally, so
  build ≈ ~1 min locally (one-time, acceptable; the per-record repeat is
  the finding).
- Numerical correctness is unaffected (same frame each time, Gram error
  7.1e-07 measured for a `k=2544` fp32-QR frame). Fix direction (not
  applied, read-only lens): thread `frame_validated` through to the hook
  build, or cache the validated+device frame on the hook factory.

## F4 — fp16→fp32→fp16 edited-row cast: diagnostics describe a vector that is never inserted (LOW-MED)

Tier-1 chain (VERIFIED by code + probe B): block output fp16 `[1,S,2560]`
→ `batched[:,pos,:].float()` (`editing.py:287`) → fp32 edit with fp32 frame
(`frame_interchange.py:423,436-441`) → `out[:,pos,:] = edited.to(batched.dtype)`
(`editing.py:290`). Sources are exact (fp16 capture → fp32,
`frame_interchange.py:643`), but the *edited* row is rounded back to fp16
before downstream blocks see it.

- Probe B (VERIFIED): diagnostics `coords_after` are computed on the fp32
  pre-cast vector (`frame_interchange.py:441,444`), while the inserted
  fp16 row differs measurably — tiny-model probe: value −0.8, diag
  −0.80000001 vs inserted −0.79980469 (max diff 1.95e-04 on that coord).
  At `d=2560` (Gaussian probe, ≥1000 rows): fp16 cast relative L2 error
  **2.08e-04**, max per-coord error ~1e-3 at σ=0.5, ~2e-3 at σ=1,
  ~4e-3 at σ=2 (entries scale with residual magnitude). `treatment_norms`
  (`:445-447`) are likewise pre-cast fp32 norms.
- **Tier consistency rescues G-EQ (VERIFIED):** Tier-2
  `rerun_fixed_margin` also casts the edited row to fp16
  (`downstream.py:705`), and its edited vector comes from
  `interchange_vectors` in fp32 (`downstream.py:1018-1020`). So Tier-1 and
  Tier-2 insert the *same* fp16-rounded row; the 2e-2 G-EQ tolerance
  (`downstream.py:119`) is not threatened by this cast. What is *not*
  established anywhere: margin sensitivity to the 2e-4-relative row
  quantization vs. an exact-fp32 edit — **UNKNOWN** at real scale
  (downstream blocks 25–31 Lipschitz unknown locally). For `full=True`
  with fp16-origin sources the cast is identity (source already fp16-valued
  after fp32 round-trip); for polarity-mean sources (fp32 averages,
  `controls.py:463`) full replacement is fp16-rounded — again Tier-consistent
  only if Tier-2 is the comparator.
- Tiny tests are blind here: the fake model is fp32 end-to-end
  (`test_frame_interchange.py:54-103`), so `.to(dtype)` is identity and
  `coords_after` matches insertion exactly (`:387-393` assertions).

## F5 — `interchange_vectors` is dtype-preserving; hook path is fp32 (LOW, latent inconsistency)

`interchange_vectors` sets `work_dtype = vectors.dtype` (`:278`) and casts
frame/source to it (`:282,302`): fp16 input ⇒ fp16 frame/coords/matmul.
The hook path always computes fp32 (§F4). Probe D (VERIFIED, `d=2560`,
`k=16`): fp16-input path vs fp32 path differ by **1.46e-02 L2 = 3.2e-03
relative to the edit delta** — 15× the §F4 cast error.

Production callers pass fp32 (`h_final = h24_full[...].float()`,
`downstream.py:339`; calls at `:1018`, `:1270`), so G-EQ comparisons are
fp32-vs-fp32. Latent only: any future fp16 caller silently gets a
different (Tier-inconsistent) edit. `interchange_delta_norm` forces fp32
(`:330-332`), so the three edit entry points have three dtype policies.

## F6 — Tuple block outputs: real Qwen3.5 text layer returns a tensor (LOW)

- VERIFIED (transformers 5.12.1 local): `Qwen3_5DecoderLayer.forward`
  returns `hidden_states` tensor only
  (`modeling_qwen3_5.py:769-809`, `return hidden_states` :809); the
  `(hidden, _)` unpack at `:792` is inside the block (attention). The
  tuple branches in `_BlockHook._hook` (`editing.py:267-271`), the capture
  hook (`frame_interchange.py:632`), and the downstream shim
  (`downstream.py:758-764`) are dead-but-harmless defensive code for the
  text path. When they do fire (probe B, synthetic tuple block), aux
  elements are preserved by reconstruction `(edited,) + output[1:]`
  (`editing.py:271`) — VERIFIED.
- **UNKNOWN for Kaggle-pinned 5.11.0** (downstream docstring flags the
  same version skew, `downstream.py:14-15,62-64`). Probe B also confirms
  the tuple path preserves dtype (`out_dtype` follows input) and the
  capture hook returning `None` is correct observe-only usage (`:631-653`).
- Related: `Qwen3_5DecoderLayer` is a `GradientCheckpointingLayer`
  (`modeling_qwen3_5.py:756`). Under the production regime (`@torch.no_grad`
  scorer `prompts.py:102`, eval + frozen params `runner.py:105-107`)
  checkpoint recompute does not engage. If this hook were ever used in a
  grad-enabled training forward, recompute would double-fire the hook and
  the `.tolist()` diagnostics (`frame_interchange.py:443-447`) would
  sync/graph-break (probe B emitted the grad-to-scalar UserWarning).
  DAS Tier-1 training does not use this hook (it differentiates
  `das_train.edited_row`, `das_train.py:384-396`) — **INFERRED** safe.

## F7 — Eval-once and batch semantics: true by construction, enforced nowhere (LOW)

- **Eval-once holds in production (VERIFIED by callee construction):**
  `score_letters` runs exactly one forward with `use_cache=False`
  (`prompts.py:114`); `Qwen3_5TextModel.forward` loops each decoder layer
  exactly once (`modeling_qwen3_5.py:1200-1211`); `evaluate_frame_interchange`
  reads diagnostics inside `try` and always removes the hook in `finally`
  (`frame_interchange.py:851-855`). `use_cache=False` also removes the
  KV-cache inconsistency a hook edit would otherwise cause (layer-24 K/V
  are computed pre-edit inside the block; only the returned hidden is
  edited) — any future `use_cache=True` caller would cache pre-edit K/V
  for layer 24 alongside post-edit K/V downstream.
- **Not enforced:** `evaluate_frame_interchange` never asserts
  `handle.calls == 1` after scoring (`:851-855`). Probe B (VERIFIED): a
  second forward simply increments `calls` and appends diagnostics — no
  once-guard in `_BlockHook` (`editing.py:266-292`) or the subclass. If a
  future transformers version called the block twice (checkpoint recompute,
  speculative steps), the margin would still be from an identically-edited
  forward (benign), but `diagnostics["coords_before"]` etc. silently
  describe the *last* call (`:464-466`).
- **Batch>1 latent (VERIFIED probe B):** `_transform` edits
  `batched[:, position, :]` for *every* batch row with the single source
  (`editing.py:287-290`), while `coords_before/after` record row 0 only
  (`frame_interchange.py:443-444`) and `diagnostics` reports
  `source_coords[0]` (`:461`). Production is batch=1 everywhere
  (capture/score build `[1,S]`, `:594`, `prompts.py:107-110`), so this is
  latent. `treatment_norms` does record all rows (`:445-447`).

## F8 — Position semantics (LOW)

- Production always passes explicit `position=len(prompt_ids)-1`
  (`frame_interchange.py:593,838-848`); `_resolve_position` bounds-checks
  against the actual sequence length (`editing.py:256-264`). No padding is
  used (`attention_mask` never passed by `score_letters`), so final-colon
  = last position on both sides. The `-1` default (`:361,479`) resolves to
  the last position of whatever sequence arrives — correct only for
  unpadded single-sequence forwards; fine as a default given production
  always overrides.
- Weaker geometry check than downstream: `capture_final_colon` only checks
  `position < shape[1]` (`:639-642`), whereas `capture_h24_full` also
  asserts `shape[1] == len(prompt_ids)` and batch==1
  (`downstream.py:309-317`). A hypothetical model-side truncation/padding
  would be caught by downstream but silently misread by this capture.
  **UNKNOWN** whether 5.11.0/5.12.1 text model ever alters length — 5.12.1
  embeds `input_ids` directly (`modeling_qwen3_5.py:1168-1169`).
- Scaffold assert (`:586-591`) fails closed with `RuntimeError` if the real
  tokenizer merges the frozen prefix differently; frozen ids
  (248045…248069, 15666, 25) and candidates {357,417,351} are all
  `< 248320` (VERIFIED statically, `:94-96`). End-to-end real-tokenizer
  behaviour **UNKNOWN** locally (no weights run in this lens); the pilot
  runner exercised the same scaffold contract (**INFERRED** from
  `runner.py` sharing `_NONTHINK_PREFIX`).

## F9 — `full=True` path: production (`frame=None`) clean; square-frame branch contradicts its own rationale (LOW)

- Production callers (VERIFIED grep): phase-6 full arm passes no frame
  (`exp6_runner.py:2439-2444` via `evaluate_and_record` default
  `frame=None`) and utility full ablation passes `frame=None` explicitly
  (`exp6_runner.py:2624-2627`). **No production caller passes a square
  frame.** The square branch is test-only surface.
- In that branch the module ruling promises the shortcut avoids "[d,d]
  matmul" (`:26-31`), but `_edit_vectors` reintroduces **two**
  `[1,2560]@[2560,2560]` matmuls per forward for diagnostics when
  `frame is not None` (`:428-431`), plus build-time `source_cpu @ frame`
  (`:384`, result unused by the edit) plus the `O(d³)` Gram validation
  (§F3 timing). Perf-only (~13M flops/forward is noise vs. a full
  forward; the Gram is the real cost), but the stated rationale is false
  for that branch.
- Numerics (VERIFIED probe F): shortcut `α(hs−h)` vs formula `αQQᵀ(hs−h)`
  with an fp32-QR square `Q` differ by **rel 1.25e-06** of `‖delta‖`
  (GramErr 8.1e-07). The claimed identity `QQᵀ=I` holds to projector
  Frobenius 3.7e-05. With an fp16-rounded `Q` (§F2) the discrepancy would
  be ~1e-4–1e-3 relative — still small, but then `full=True`+frame and
  `full=None` are *different treatments* while records mark both
  `full=True` (`runner.py:2442` vs utility `:2626` use the `None` form
  consistently, so production is self-consistent).
- `frame=None` skips validation entirely; `d_model` is derived from the
  source width (`:371`), so a wrong-width source fails only mid-forward
  (`:415-419`, acknowledged in the ruling `:41-46`) — wasted forward,
  hook still removed by `evaluate`'s `finally`. Diagnostics carry
  2560-float `source_coords`/coords lists (`:461,464-465`); the runner
  discards diagnostics except `scored` (`exp6_runner.py:782`), so no
  JSONL bloat in production (VERIFIED by code reading).

## F10 — `orthonormalize` rank gate is diag-only: ill-conditioned inputs accepted (LOW, latent)

Gate: `min|diag(R)| ≤ tol·max|diag(R)|` with `tol=1e-4` doubles as the
final Gram tol (`:215,223`). Probe G (VERIFIED): input `A=Q·R` with
`R=[[1,100],[0,1]]` (diag ratio 1.0, true singular ratio **1.0e-04**) is
**accepted** and returns an orthonormal `Q`; diag ratio 2e-4 accepted,
5e-5 rejected. The QR output is orthonormal regardless — the gate fails
to detect near-dependent *input* columns whose span direction is
numerically arbitrary. Contrast `das_train`'s QR-Stiefel guards: relative
diag `<1e-6` **and** true SVD ratio `<1e-3` on `R`
(`das_train.py:280,305`, with the same `[[1,100],[0,1]]` counterexample
noted at `:287-290`).

Production inputs to `orthonormalize` are Gaussians (well-conditioned
w.h.p.) and project-out-then-QR passes in `controls.py:225,228` (second
pass input is already ~orthonormal), so risk is **INFERRED low**; the gate
is simply weaker than the codebase's own DAS standard if ever fed a
learned/ill-conditioned matrix. Note also `random_orthonormal_frame`
(fp32 QR, `:241-242`) and `controls.haar_trajectory` (fp64 QR,
`controls.py:200`) produce *different* frames for the same seed — both
Haar in distribution, but `build_random_frame_interchange_hook` (fp32
path) has no production caller (VERIFIED grep: tests only); runner random
arms use `haar_trajectory` (`exp6_runner.py:2323`). CPU-vs-GPU QR sign
canonicalization (`:220-222`) can flip column signs across devices —
projector/margins invariant, `frame_sha256` (`:405-409`) is computed on
the CPU fp32 copy as passed, so provenance stays consistent.

## F11 — Minor real-scale items

- **Per-forward frame transfer (perf, LOW):** frame is moved CPU→GPU on
  every `_edit_vectors` call (`:425,429,436`), never cached on device.
  `k=16`: 160 KB/call (noise); complement: 26 MB × 256 (§F3). One build
  per record (`evaluate_frame_interchange:842`) makes this per-record
  regardless.
- **`block_output` retention:** `_transform` stores the full cloned
  `[1,S,2560]` output on the hook (`editing.py:289-291`); ~1 MB at
  S≈200, freed when the handle is GC'd after `remove()`. Benign.
- **Capture finite check absent:** `capture_final_colon` stores the
  residual without a finiteness assert (`:643`); downstream's Tier-2
  capture asserts fp16 finiteness (`downstream.py:703-704`). A non-finite
  capture surfaces later at hook build (`:368`) — fail-closed, just later.
- **Overflow:** fp32→fp16 insertion cast (`editing.py:290`) would saturate
  to `inf` only if `|edited| > 65504`; sources are fp16-origin or means
  thereof, dose arm uses `alpha=2.0` (`exp6_runner.py:2563`) interpolation/
  extrapolation stays ≪65504 for realistic residuals. **INFERRED benign;
  exact residual magnitudes at layer 24 UNKNOWN locally.**
- **`_frame_as_float_cpu` accepts integer frames** (only complex/bool
  rejected, `:135`): an int frame would cast to fp32 and almost surely
  fail the Gram gate. Fail-closed, cosmetic.
- **Vocab interaction:** none in this file beyond frozen ids (§F8). The
  `248320`-wide fp32 softmax in `score_letters` (`prompts.py:114-115`)
  dominates per-eval cost but is outside this lens.

## Summary table

| # | Finding | Severity | Status |
|---|---|---|---|
| F1 | tol 1e-4 margin >100× for fp32 frames at `d=2560` (even square) | info | VERIFIED (CPU probes) |
| F2 | fp16 frames silently accepted; margin ~2×, Frob projector error uncontrolled | MED-LOW latent | VERIFIED probe; production fp32 mitigates |
| F3 | complement `[2560,2544]` Gram revalidated per record ×256 (`frame_validated` doesn't reach hook) | MED (time) | VERIFIED code+timing |
| F4 | edited row fp16-cast before downstream; diagnostics are pre-cast fp32 (rel 2.1e-4) | LOW-MED | VERIFIED; Tier-2 consistent, margin impact UNKNOWN |
| F5 | `interchange_vectors` dtype-preserving vs hook fp32 (fp16 rel diff 3.2e-3) | LOW latent | VERIFIED probe; prod callers fp32 |
| F6 | real decoder layer returns tensor (5.12.1); tuple code dead; checkpointing dormant under no_grad | LOW | VERIFIED 5.12.1; 5.11.0 UNKNOWN |
| F7 | eval-once true by callee construction, no `calls==1` assert; batch>1 edits all rows, coords row-0-only | LOW latent | VERIFIED probe+code |
| F8 | position explicit & bounds-checked; capture seq-len check weaker than downstream | LOW | VERIFIED |
| F9 | `full=True` prod uses `frame=None`; square branch reintroduces the matmuls its ruling claims to avoid; shortcut≡formula rel 1.3e-6 | LOW | VERIFIED probe+grep |
| F10 | `orthonormalize` diag-only rank gate accepts sv-ratio 1e-4 inputs (DAS uses 1e-3 SVD guard) | LOW latent | VERIFIED probe |
| F11 | per-forward CPU→GPU frame transfer; capture finite check absent; overflow benign | LOW | VERIFIED/INFERRED |

**Bottom line:** at real scale the module's numerics are sound where it
matters (fp32 frames, `k≤16`, `frame=None` full arm): orthogonality drift
~1e-6, shortcut identity ~1e-6, fp16 row quantization 2e-4 relative and
Tier-consistent. The fixes worth queuing are all cheap: (1) stop
revalidating the complement frame per record, (2) assert `calls==1` in
`evaluate_frame_interchange`, (3) document or fix pre-cast diagnostics,
(4) reject or Frobenius-gate fp16 frame inputs, (5) align
`orthonormalize`'s rank guard with `das_train`'s SVD guard.
