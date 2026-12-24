# AUDIT lens 45 — Pre-existing pilot `lenses.py` (vs `7caa069`)

Check date: 2026-12-09. Scope: read-only audit of `src/bbq_jpp/lenses.py` immutability,
gain semantics, adapter geometry asserts, FP32 transport, and Exp6 call sites
(`build_overlap_frames`). No source edits; one throwaway probe (temp dir) and local
test runs only. Labels: **VERIFIED** = in code or reproduced locally; **INFERRED** =
consequence of cited code; **UNKNOWN** = not established here.

## Verdict

**PASS with low-severity latent defects; no Exp6 misuse that corrupts frames.**
`build_overlap_frames` uses the no-gain primary correctly and keeps the gain-aware
sensitivity under separate keys. The one inherited defect Exp6 actually exposes is
conventional, not numerical: a missing primary layer surfaces as a bare `KeyError`
(not `LensError`) late in Phase 8, because Exp6 calls the atom methods with the
default `device=None`. It fails closed (no frames written), but wastes the run.

## Baseline immutability — VERIFIED

Git blob IDs for `src/bbq_jpp/lenses.py` are identical at `7caa069`, HEAD (`cbdaa6a`),
and in the working tree:

```text
19ae41fb51e4003c232e9b5e9ae49b9d36eed8f5   (all three)
```

`git diff 7caa069 HEAD -- src/bbq_jpp/lenses.py` and the working-tree diff are both
empty. (The working tree *does* modify `exp6_runner.py`, 88 lines, but no diff hunk
overlaps `build_overlap_frames`; WT lines below are the current ones, HEAD offset −7.)

Local evidence run 2026-12-09: `tests/test_lenses.py` **34 passed**;
`tests/test_exp6_runner.py -k build_overlap_frames` **2 passed, 48 deselected**.

## (a) `official_unit_atoms` vs `unit_atoms` gain semantics — VERIFIED

| Method | Definition | Count |
|---|---|---|
| `official_unit_atoms` (`lenses.py:352-375`) | `J^T u_t / ‖J^T u_t‖`, **no** final-norm gain | FP32 `[d, K]` via stack `:375` |
| `unit_atoms` (`:377-399`) | `J^T (g ⊙ u_t) / ‖…‖`, `g = 1 + norm.weight` | gain-aware; docstring `:378` "C1 editing uses official" |
| `unit_atom` singular (`:334-350`) | same gain-aware formula, one token | — |

Probe (tiny model, `g ≠ 1`): official matched hand no-gain oracle, `unit_atoms`
matched hand gain oracle, the two differ, and singular `unit_atom` equals the
plural gain-aware column exactly. Oracles also in `tests/test_lenses.py:255-265`
(gain, plus asserts `≠` no-gain) and `:277-283` (official no-gain).

Naming trap (**INFERRED**, latent): the `unit_*` names are the *gain-aware*
diagnostics; only `official_*` is the Exp-1/C1 no-gain atom. Pilot editing code
is correct despite a stale pseudocode line (`editing.py:7` says `unit_atom`):
production paths call `official_unit_atoms` (`editing.py:145-146,367`, with the
near-parallel `|cos|>0.999` guard at `:368-372`). One real mismatch: `find_atom_source`
duck-types on `unit_atoms` (`lenses.py:64-65`, gain-aware) while `_frame_for`
requires `official_unit_atoms` (`editing.py:144-149`) — a non-adapter source
exposing only `unit_atoms` would fail there. Exp6 never uses this path (it passes
real adapters directly), so exposure is pilot-only.

## (b) Adapter geometry asserts — mostly VERIFIED, with gaps reproduced by probe

Asserted at construction (`lenses.py:234-308`): `head_chunk_rows` positive
non-bool int; keys normalized to int with duplicate rejection; every map square
2-D and finite (checked via `.float()`); layers **contiguous** (`:252-254`); LM
head resolvable and 2-D; **every** map shape `== (d_model, d_model)` taken from
`lm_head.weight.shape[1]` (`:273-282`, which transitively forces uniform shapes);
gain length `== d_model` (`:286-288`); RMS eps finite and `> 0` (`:290-297`).
`load_maps` (`:93-174`) additionally enforces a uniform dtype (default expected
FP16, `:95`), source-layer/d-model metadata agreement, and optional
expected-layers/d-model — but Exp6's loader calls it bare (`exp6_runner.py:1605`).

Gaps (**VERIFIED by probe**, all pre-existing pilot behaviour):

- **G1 — missing layer leaks `KeyError` on the default-device path.** In all three
  atom methods, `device = self.maps[layer].device` (`:342,359,384`) runs *before*
  `_map_fp32`'s `LensError` (`:315-319`). Probe: `official_unit_atoms(24, …)` with
  default device raised `KeyError: 24`; with explicit `device="cpu"` it raised the
  intended `LensError`. Pilot editing guards `layer in adapter.maps` first
  (`editing.py:359-360`); Exp6 does not.
- **G2 — no coverage assert for the primary layer.** Contiguity only: maps
  `{5, 6}` constructed fine in the probe. Nothing at load or adapter time asserts
  layer 24 (or 0–30) exists; Exp6 discovers this, if ever, in Phase 8.
- **G3 — silent gain fallback.** Norm module present but weight absent →
  `gain = ones` silently (`:283-284`; only *both* absent raises, `:270-271`), and
  missing eps → `1e-6` (`:295`). Probe: `unit_atoms == official_unit_atoms`
  silently in that layout — a gain-aware sensitivity would duplicate the primary
  with no signal. Real Qwen has both weight and eps, so not triggered on the
  production model (**INFERRED**).
- **G4 — no finiteness check on head weight or gain at init.** Probe accepted an
  infinite gain. It surfaces later as degenerate/non-finite atoms (`:348,372,396`)
  on gain-aware/readout paths; official atoms are immune to gain but not to a
  non-finite head row.
- **G5 — adapter accepts mixed map dtypes** (probe: FP32+FP64). Uniformity is
  enforced only by the `load_maps` path, which production/Exp6 do use.
- **G6 — global atom-source registry** (`:41,48-56,307-308`): identity-keyed list,
  never cleared, adapters double-registered (raw + normalized maps) and retained
  for process lifetime. Not an Exp6 path; LOW.

## (c) FP32 transport — VERIFIED, with two caveats

- `_map_fp32` casts the selected map to FP32 on the target device (`:315-322`);
  `as_single_vector` forces `.float()` and rejects batches `>1` (`:205-221`);
  `transport` returns `h @ J[layer].T` in FP32 (`:325-332`). Probe with BF16
  residual + FP16 map: output FP32, matched the FP32-cast oracle exactly.
- **Caveat 1:** `transport` applies **no** RMSNorm and **no** gain — it is raw
  `h @ J^T` (probe: output ≠ gain-scaled). Only `readout` applies RMSNorm+gain
  before the chunked FP32 head (`:441-447,476-497`). Treating `transport` output
  as logits would be misuse; Exp6 never calls `transport`/`readout` from lenses
  (only the pilot runner does, `runner.py:257,289,327`). Exp6 uses only the atom
  methods and the raw map for the spectrum (`exp6_runner.py:2660`, cross-ref audit-07).
- **Caveat 2 (precision ceiling, INFERRED):** "FP32 transport" is an upcast of
  FP16-stored maps (`load_maps` default `:95`; Exp6 config pins the Neuronpedia
  FP16 lens files). It does not restore FP32 source precision.
- Atom rows are cast FP32 per token (`:344,369,393`); stacks are FP32 `[d, K]`;
  zero/non-finite atoms raise `LensError`. In the runner, `orthonormalize_atoms`
  computes in **float64** internally (`overlap.py:230,258`) and results are cast
  to FP32 for storage (`exp6_runner.py:1536,1549`) — compute wider than storage;
  the FP32 cast perturbs exact orthonormality at ~1e-7 level, negligible here
  (**INFERRED**; downstream `subspace_overlap` does not re-orthonormalize,
  `overlap.py:274-280`).

## (d) Exp6 call sites — no misuse found

Phase 8 builds one real `QwenLensAdapter` per lens (`exp6_runner.py:2653`) and
calls `build_overlap_frames(tokenizer, heldout_pairs, adapters, layer=layer)`
(zero/minus-tokens skipped at `:1516-1518`; see also `:2659` save).

- **Primary correct:** `official_unit_atoms(layer, neg_tokens)` (`:1534`) →
  `orthonormalize_atoms` FP64 → FP32 `Qv` under `J`/`JPP` (`:1535-1537`), raw
  atoms cloned FP32 under `J_atoms`/`JPP_atoms` (`:1540-1542`) for cone capture,
  `r_eff` persisted per lens. No gain contamination of primary keys.
- **Sensitivity correctly separated:** `unit_atoms` (`:1547`) is invoked only when
  callable (`:1508,1546`) and stored under `*_gainaware` / `*_gainaware_atoms` /
  `*_gainaware_r_eff` (`:1549-1553`); unavailable kinds are recorded (`:1564-1565`).
  Mate-token mismatch excludes a pair from *both* lenses before any adapter call
  (`:1525-1528`), with per-lens counts (`:1568-1584`). Token ids are Python ints,
  distinct, from `option_atom_tokens` (`prompts.py:159-174`), satisfying the
  lens-side strict-int/range checks (`lenses.py:363-368`). Covered by the 2 passing
  runner tests above (fp32+gainaware key set; mate-mismatch exclusion/`r_eff`).
- **LOW latent trusts (not exposed with the pinned production adapter):**
  (i) returned atoms are not shape/unit-norm validated beyond
  `orthonormalize_atoms`' finite-2D check (`overlap.py:73-89`) — a duck-typed
  adapter returning `[d,3]` would be stored raw as cone rays;
  (ii) `unit_atoms` is *assumed* gain-aware by name only (`:1508`) — a future
  adapter whose `unit_atoms` were no-gain would silently duplicate the primary
  sensitivity (compounds G3);
  (iii) no explicit `device=` (`:1534,1547`) → atoms land on the CPU map device
  even under a GPU model: correct, just per-token host transfers, and it selects
  the G1 `KeyError` convention.
- **Late-failure exposure (G1+G2):** layer-24 presence is first exercised in
  Phase 8, after all training phases. Fail-closed — exception propagates, no
  `overlap_frames.pt` — but a bad lens file would waste the run. Hash-pinned
  files make this unlikely (**INFERRED**; actual file layer coverage **UNKNOWN**,
  not inspected here).

## Residual limits

- **UNKNOWN:** real 4B/GPU behaviour, actual pinned lens-file contents, and any
  live Kaggle frames — none exercised by this audit.
- Working-tree edits to `exp6_runner.py` outside `build_overlap_frames` exist and
  were not reviewed here.

Suggested non-blocking fixes: raise `LensError` before the device lookup in the
three atom methods (or pass explicit `device` from Exp6 and pre-check
`layer in adapter.maps`); assert primary-layer presence at Exp6 lens load;
fail/warn if a norm module lacks a weight when gain-aware frames are requested;
finite-check gain/head at adapter init.
