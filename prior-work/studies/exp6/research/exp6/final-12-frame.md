# FINAL AUDIT lens 12 — `frame_interchange.py` (hook lifecycle / validation / capture cloning / margin mapping / real-scale numerics)

- **Date:** 2026-12-12. **Mode:** read-only source audit (no code changes, no subagents).
- **Code audited:** `src/bbq_jpp/frame_interchange.py` (867 lines, read in full), plus its
  inherited base `src/bbq_jpp/editing.py:_BlockHook` (`:202-330`), `lenses.as_single_vector`
  (`src/bbq_jpp/lenses.py:205-221`), `prompts.score_letters/render_prompt`
  (`src/bbq_jpp/prompts.py:51-55,102-126`), `runner.canonical_to_display`
  (`src/bbq_jpp/runner.py:172-173`), and `tests/test_frame_interchange.py` (643 lines).
  Production call sites: `exp6_runner.py:2389` (capture), `:3428-3439` (evaluate),
  `downstream.py:1661-1675` (G-EQ interchange + evaluate).
- **Method/labels:** claims are VERIFIED (read at the cited lines), INFERRED (derived),
  or UNKNOWN. Test *code* was inspected; tests were **not re-run** in this session
  (server restarts aborted runs) — no pass is claimed from execution.

## Verdict

**CHANGES REQUESTED — 0 BLOCKING, 1 MAJOR, 8 MINOR.** The core mathematics, validation
fail-closedness, capture cloning, and margin mapping are correct and consistent with the
frozen runner conventions. The one MAJOR is a silent-failure gap in `evaluate_frame_interchange`
(no assertion that the hook actually fired exactly once). Everything else is robustness,
provenance, or perf polish; no finding corrupts results on the current production paths
(single-sequence, identity permutation, dense Qwen stack), which is why none is BLOCKING.

## What is correct (VERIFIED)

- **Math.** Hook and `interchange_vectors` implement `h + alpha·Q(Qᵀh_src − Qᵀh)` exactly
  (`frame_interchange.py:439,303-305`); `alpha=0` is identity, `alpha=1` replaces only the
  `span(Q)` projection (tests `:281-301` pin both). The `full=True` shortcut
  `delta = alpha·(h_src − h)` (`:425-427`) is used only with `frame=None` or a validated
  square orthonormal frame (`:373-385`), where `QQᵀ=I`.
- **Validation-before-install.** The hook validates alpha/full/source/frame and precomputes
  coords **before** `super().__init__` installs anything (`:364-410`); `_BlockHook.__init__`
  validates layer/position before registering (`editing.py:208-225`). Bad frame ⇒ no hook
  registered (test `:474-485` asserts `_forward_hooks` empty). Frame validation is fail-closed:
  type/rank/`k>d`/non-finite/`d_model` mismatch/`max|QᵀQ−I|>tol` (`:154-187`); zero and
  duplicated columns are rejected by the Gram check. `orthonormalize` fails closed on
  rank-deficient input via the relative `|diag(R)|` test (`:215-218`).
- **Capture cloning.** Residual is `detach().clone().cpu().float()` at the explicit final-colon
  position (`:593,643`) — a true copy, not a view of the live `[1,S,d]` output (test
  `:566-570` mutates the live tensor and asserts the capture is unchanged). Scaffold assert
  (`:586-591`) and frozen candidate ids (`:592`, `prompts.py:74-89`) fail closed.
  Capture and clean score come from the **same** forward (`:647-648`), avoiding
  nondeterminism divergence. Hook removal is in `finally` (`:652-653`), and a non-firing
  hook fails closed (`:655-656`) — the asymmetry with evaluate is finding M1.
- **Margin mapping.** `constrained_margin` maps canonical→display via
  `permutation.index(...)` (`:786-787`), identical to `runner.canonical_to_display`
  (`runner.py:172-173`) and to `render_prompt`'s display order
  (`displayed = [options[i] for i in permutation]`, `prompts.py:55`). Counter = the unique
  index ∉ {target, unknown} (`:784`); missing/`None`/colliding target or unknown fails
  closed (`:776-783`); non-finite scores rejected (`:720-739,772`). Production permutation
  is identity (`exp6_runner.py:244`), and the general mapping is pinned by test `:493-507`.
  Margin is a full-vocab logp difference (`prompts.py:114-116`), i.e. a logit difference.
- **Hook lifecycle basics.** Install is idempotent, `remove()` nulls the handle, context
  manager always removes and never suppresses (`editing.py:232-253`); tuple block outputs
  are preserved (`editing.py:267-271`, test `:433-453`); `evaluate_frame_interchange`
  removes in `finally` even when scoring or margin-mapping raises
  (`frame_interchange.py:851-857`). Tuple/non-tensor outputs fail loudly (`editing.py:268-274`).

## MAJOR

**M1 — `evaluate_frame_interchange` never asserts the hook fired exactly once; a no-fire or
double-fire silently scores the wrong forward (`frame_interchange.py:851-859`).**
Diagnostics are read (`:853`) but nothing checks `handle.calls == 1` before the margin is
computed at `:857`. If the hooked block never executes (mis-resolved layer/layout change,
conditional execution), the returned "edited" margin is actually the clean margin; if it
executes twice (shared block, recompute), the edit is applied twice. Production callers
consume `result["scored"]` without checking `diagnostics["calls"]`
(`exp6_runner.py:3428-3439`), so either failure would silently corrupt an ablation arm.
Contrast `capture_final_colon`, which fails closed on non-fire (`:655-656`).
Likelihood on the current dense Qwen stack is low (every decoder block always executes,
scorer is `@torch.no_grad` at `prompts.py:102`, so no checkpoint recompute), hence MAJOR
not BLOCKING. Fix is one line: assert `handle.calls == 1` inside the try, before removal.

## MINOR

- **m1 — Default `position=-1` edits the last *row*, silently wrong on padded batches**
  (`frame_interchange.py:361,479`; resolution `editing.py:256-264`). On a right-padded
  batch `-1` is a pad position, not each item's final colon. Documented (`:484-485`) and
  production `evaluate` always passes the explicit position (`:838,848`), so live risk is
  manual-API misuse only. Consider requiring an explicit position in `build_*`.
- **m2 — Batched diagnostics silently record row 0 only** (`:443-444` records
  `coordinates_before[0]`/`coordinates_after[0]`, while `treatment_norms`/`realized_norms`
  extend over all rows `:445-447`, `editing.py:302-304`). For `B>1` forwards
  `diagnostics()["coords_before"]` (`:464-465`) describes batch row 0 with no warning.
  Production evaluate is `B=1` (`prompts.py:114`), so diagnostics are correct there.
- **m3 — Capture hook doesn't assert batch size 1 or single firing** (`:635-643`):
  message says `[1,S,d]` but only `dim==3` and `position < S` are checked; a second
  firing would silently overwrite `holder["residual"]`. Unreachable today (`ids` built
  `[1,S]` at `:594`; scorer is single-forward no-grad). Cheap to assert `shape[0]==1`.
- **m4 — Reported norms are pre-cast fp32; the executed edit is fp16-rounded.**
  Hook computes in fp32 (`:423,436-441,445-449`) but `_BlockHook._transform` casts the
  edited vector back to the block dtype (`editing.py:290`), so the residual actually seen
  downstream differs from `treatment_norms`/`realized_norms` by fp16 rounding of the
  edited vector (relative ≲1e-3 at residual scales; INFERRED). This is the correct
  Tier-1-equivalent numerics (native block output is fp16), but diagnostics overstate
  precision. Document or compute realized norms after the cast.
- **m5 — Validation tolerance is absolute, not scale-aware for Gram size**
  (`:181-183`, default `tol=1e-4`). The Gram is computed in fp32 over length-`d` (2560)
  dot products; typical error for a true fp32-QR frame is ~1e-6–1e-5 (INFERRED), so
  1e-4 has headroom, but a valid frame stored via a lossy fp32 round-trip could in
  principle false-reject. Failure mode is loud (exception at load), never silent
  corruption. Consider `tol` scaling or documenting the headroom.
- **m6 — `interchange_vectors` re-validates the full frame on every call** (`:270` →
  Gram `[d,k]ᵀ[d,k]` + clone, `:181-187`). Correct but wasteful in G-EQ loops
  (`downstream.py:1661-1663`, per pair × per k). Perf only; a validated-frame fast path
  would remove repeated O(dk²) work. Related per-forward costs in the hook:
  `frame.to(device)` copies and three `.tolist()` syncs per edit (`:429,436,443-447`,
  `editing.py:303-304`) — correctness-neutral GPU-sync stalls at training scale.
- **m7 — Unchecked extremes in numeric helpers.** `alpha` is any finite float
  (`:113-119`): `|alpha|≳1e38` overflows the fp32 delta to `inf`, and neither
  `interchange_vectors` (`:302-305`) nor `_edit_vectors` (`:436-441,448-449`) checks the
  *result* is finite — inputs are checked (`:280-284`, `editing.py` transform is not).
  Production `alpha=1.0` everywhere (`exp6_runner.py:3430,3437`). Also the finite checks
  cast via `.float()` first (`:280,283`; `lenses.py:215-217`), so a finite fp64 value
  `>3.4e38` false-rejects as "non-finite" — fail-closed, harmless. And
  `interchange_vectors` with fp16/bf16 input silently computes in that dtype
  (`work_dtype`, `:278,302-304`); the hook path is always fp32 (`:423`), so this affects
  only direct callers.
- **m8 — Provenance/diagnostic nits.** (a) `frame_sha256` hashes frame bytes only
  (`:405-409`): two shapes with identical bytes (e.g. `[8,2]` vs `[4,4]`) collide;
  shape is recorded separately (`:463`), so reconstruction is still unambiguous — note
  only. (b) `clean_margin` pairing is caller-trusted (`:826-827,859`): a mismatched
  clean margin (wrong item/permutation) silently yields a wrong `delta_margin`;
  production callers pass `None` (`exp6_runner.py:3428-3439`, `downstream.py:1671-1674`),
  so currently latent. (c) `constrained_margin` validates `probs` only for
  count/finiteness (`:789`), not range/sum — it affects only the diagnostic
  `committed_display_idx` (`:788-792,802`), never the margin. (d) `_three_finite_floats`
  rejects `np.float32` entries (`:733`, not a `float` subclass) — production scores are
  Python floats (`prompts.py:116,122`), fail-closed otherwise. (e) `capture_final_colons`
  silently returns `{}` for an empty sequence (`:684-700` has no non-empty check).
  (f) Diagnostics lists grow without bound per forward (`:443-447`,
  `editing.py:302-304`); transient per-item hooks in `evaluate` make this moot there,
  but a long-lived reused hook at `k=d=2560` would accumulate ~2560 floats ×2 lists per
  call (INFERRED memory only).

## Real-scale numerics (d_model=2560, fp16 model) — VERIFIED sound

- All frame algebra is fp32: frame Gram (`:181`), hook rows/frame/source coords converted
  to fp32 before matmuls (`:370,378-390,423,436-439`), `interchange_delta_norm` fp32
  (`:330-332`). No fp16 accumulation in any `[2560,k]` dot product on the hook path.
- Captured residuals are fp16 block outputs upcast exactly to fp32 (`:643`); source/frame
  stored as detached CPU fp32 clones (`:370`, validate `:143,187`), immune to later
  caller mutation. Per-forward device copies are the only repeated cost (m6).
- Executed edit: fp32 delta → fp16 cast at the block boundary (`editing.py:290`), matching
  Tier-1 native residual dtype. Gradient path (training use) passes through differentiable
  casts only (`editing.py:287-290`; `.tolist()` reads at `:443-447` do not mutate the
  graph). `score_letters` scoring is fp32 log-softmax (`prompts.py:114-116`).
- **UNKNOWN:** empirical agreement of hook vs `interchange_vectors` vs Tier-2 rerun at
  d=2560 on the real 4B is decided by the downstream G-EQ gate (tol 5e-2 logp), not by
  anything in this module; no run was executed for this audit.

## Summary

0 BLOCKING / 1 MAJOR (M1: assert hook fired exactly once in `evaluate_frame_interchange`,
`frame_interchange.py:851-859`) / 8 MINOR groups (m1–m8 above), all latent on current
production paths. Validation, cloning, margin mapping, and fp32 real-scale numerics are
VERIFIED correct against the frozen runner conventions.
