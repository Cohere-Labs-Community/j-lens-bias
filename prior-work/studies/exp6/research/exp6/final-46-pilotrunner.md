# FINAL AUDIT lens 46 — Pilot `runner.py`/`lenses.py` unchanged vs `7caa069`; inherited hazards Exp6 relies on

Check date: 2026-12-12. Scope: read-only audit at HEAD `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`
vs baseline `7caa069da26d17dde109444a8823dc4e66fb9faf`. No subagents, no source edits (one
throwaway CPU stub probe). Labels: **VERIFIED** = observed in code/git or reproduced locally;
**INFERRED** = consequence of cited code; **UNKNOWN** = not established here. Builds on
`m50-44-pilotrunner.md` / `m50-45-pilotlenses.md`, whose line citations were re-checked at HEAD.

## Verdict

**PASS.** Both pilot files are byte-identical to the baseline at 7caa069, at HEAD, and in the
working tree. Exp6 production code never imports `capture_positions`, so its defects are avoided
by replacement, not inherited. The one directly inherited hazard is hard-coded **eager**
attention via `load_tokenizer_and_model`; Exp6's direct-block downstream shim mitigates the
eager `attention_mask=None` = bidirectional trap with explicit masks. Residual LOWs: Tier-1
`position=-1` trust with no scaffold check in `das_train`, the lenses missing-layer `KeyError`
leak (fail-closed but late), and duplicated frozen constants with no cross-copy test.

## (1) Blob immutability — VERIFIED

| File | `7caa069` blob | HEAD blob | working-tree `hash-object` |
|---|---|---|---|
| `src/bbq_jpp/runner.py` | `495eff1e59b70ce1c5151a08d9785243faeecdfd` | same | same |
| `src/bbq_jpp/lenses.py` | `19ae41fb51e4003c232e9b5e9ae49b9d36eed8f5` | same | same |

- `git diff --exit-code 7caa069 HEAD -- src/bbq_jpp/runner.py src/bbq_jpp/lenses.py` → exit 0, empty.
- `git status --short` shows neither file modified (the dirty files are `reports/` and
  untracked `research/exp6/final-*` notes only).
- Last commits touching them predate the baseline: `runner.py` `392d385`, `lenses.py` `6d3755a`.
- Context: `editing.py` is likewise unchanged since 7caa069 (`eea09445…` at both refs);
  `exp6_runner.py`, `downstream.py`, `frame_interchange.py`, `das_train.py` are new since
  7caa069 and clean in the working tree (hash-object == HEAD).

## (2) What Exp6 actually inherits from the pilot — VERIFIED

Direct production imports only:

- `exp6_runner.load_real_model` (`exp6_runner.py:2118-2122`) lazily imports
  `runner.load_tokenizer_and_model`; called once in `main` (`:3640`), discarding
  `_loading_info`/`_tokenizer_hash` (diagnostics lost, loader gates still fail closed — LOW).
- `exp6_runner.load_real_lens_maps` (`:2125-2130`) lazily imports `runner.download_lenses`
  and calls `lenses.load_maps(path)` bare (no expected-layers/d-model pins).
- Top-level `exp6_runner.py:178` imports `QwenLensAdapter, load_maps` from `lenses.py`;
  `frame_interchange.py:73` imports `as_single_vector`.
- `capture_positions`: **not imported anywhere in `src/` production code** — only mentioned in
  comments (`frame_interchange.py:611`, `downstream.py:513`) and used by
  `tests/test_real_qwen.py:11,44`. The scaffold assert and frozen candidate map enter Exp6 as
  locally re-implemented copies (see §5), not imports.

Loader fail-closed chain (`runner.py:81-122`, VERIFIED by read): CUDA required (`:82-83`);
text geometry `(32, 2560, 248320)` (`:94-95`); missing/mismatched/error loading keys raise
(`:108-109`); unexpected keys allowed only under `model.visual.`/`mtp.` (`:110-113`, text-only
trim via `config=text_config`); all-FP16 (`:116-117`); final-norm class name `Qwen3_5RMSNorm`
(`:118-119`, brittle to transformers renames — a loud failure, not silent corruption,
**INFERRED**); tied LM head (`:120-121`); `.eval()` + frozen params (`:105-107`).

## (3) Eager attention hazard — inherited, mitigated on the direct-block path

- **VERIFIED:** `attn_implementation="eager"` + FP16 are hard-coded at `runner.py:100-101`;
  there is no config knob (`exp6_runner._validate_frozen_pins` pins revisions/layer only), and
  `env.json` records `"eager"` (`runner.py:464`). Any SDPA/other-backend sensitivity run would
  require editing the frozen pilot file or monkeypatching — Exp6 cannot select a backend.
- **INFERRED (safe):** native full forwards are unaffected — the model builds its own causal
  mask internally even under eager (`downstream.py:32-37`).
- **VERIFIED (mitigated):** direct block calls are the hazard — under eager,
  `attention_mask=None` at a full-attention block means *bidirectional* attention
  (`downstream.py:38-49`). The shim never passes blanket `None`: `_causal_attention_mask`
  builds the explicit 4-D additive `[1,1,T,T]` `finfo.min` mask (`downstream.py:694-717`),
  `_block_attention_mask` routes 4-D causal to full-attention and 2-D padding to linear blocks
  (`:799-835`), `_block_kwargs` injects it whenever the signature accepts `attention_mask`
  (`:929-934`), and `rerun_fixed_margin` passes it per block (`:1066-1086`).
- **UNKNOWN:** eager FP16 numerics/memory cost and Kaggle-pinned transformers mask semantics
  on the real 4B (local evidence is transformers 5.12.1, `downstream.py:63-65`); no GPU run here.

## (4) `capture_positions` defects — present in pilot, avoided in Exp6 production

Pilot defects (`runner.py:156-169`):

| # | Defect | Evidence |
|---|---|---|
| D1 | Partial-registration hook leak: registration loop (`:160-164`) precedes the `try` (`:165`), so a bad layer index strands already-registered handles | **VERIFIED** fresh stub probe this audit: `capture_positions(m, [0, 5], 0)` raised `IndexError`, left **1 leaked hook** on layer 0 (also m50-44) |
| D2 | View retention: `tensor[0, position, :].detach()` (`:163`) with no clone shares storage with the full `[1,S,d]` block output | **VERIFIED** fresh stub probe this audit: captured row `[4,5,6]` at `data_ptr` offset 12 bytes into the block output, `untyped_storage().data_ptr()` equal — a view, not a clone (also m50-44) |
| D3 | No position validation: negative indices silently wrap (Python indexing); too-large indices raise only inside the hook during a forward | **VERIFIED** fresh stub probe this audit: `position=-1` silently captured the last row `[10,11,12]`; `position=99` raised `IndexError` during the forward, not at registration |
| D4 | Hard-coded `model.model.layers` (`:164`), batch row 0 only, dict entry overwritten on every forward while installed | **VERIFIED** by code read |

Avoidance in Exp6 (all **VERIFIED** by read at HEAD):

- `frame_interchange.capture_final_colon` (`:598-665`): layout-robust `resolve_blocks`,
  layer-bounds check (`:622-623`) *before* the single registration (`:645`), hook validates
  dim/position (`:635-642`), stores `.detach().clone().cpu().float()` (`:643`), `finally`
  removes the handle (`:652-653`), raises if the hook never fired (`:655-656`). Single-hook
  registration makes D1 structurally impossible; position is computed as `len(prompt_ids)-1`
  after the scaffold assert (`_prepare_prompt`, `:586-593`), never user-supplied `-1`.
  Caveat: no explicit `batch==1` assertion (inputs are internally built `[1,T]`).
- `downstream.capture_h24_full` (`:532-565`): stricter — checks dim 3, batch 1, sequence
  length == prompt length, position bounds (`:538-550`); clones detached to CPU FP16
  (`:553`); `finally` removal (`:558-559`); not-fired check (`:561-562`).
- `editing._BlockHook` (pilot-shared, also unchanged since 7caa069; used by Tier-1 DAS):
  layer bounds validated at init before install (`editing.py:212-225`), `position` bool/int
  checked (`:210-211`), negative positions resolved as `last` then bounds-raised
  (`_resolve_position`, `:256-264` — validated semantics, not D3's silent wrap), output cloned
  before edit (`:289`), and callers remove in `finally` (`das_train.py:2280-2281`).

Residual footgun (LOW, **INFERRED**): `_Tier1TrainHook` defaults `position=-1`
(`das_train.py:2136`) and `_normalize_tier1_item` (`:2169-2218`) contains **no scaffold
assert** — it trusts upstream frame/downstream captures already asserted the frozen prompt.
Safe on the reviewed pipeline; a direct `das_train` caller with non-scaffold `prompt_ids`
would edit the wrong token silently (bounds-checked last position, wrong semantics).

## (5) Frozen-constant duplication — identical now, unenforced

`NONTHINK_PREFIX`/`FROZEN_CANDIDATE_IDS` literals exist independently at `runner.py:28-29`,
`frame_interchange.py:94-96`, `downstream.py:203-205` (candidate map also
`das_train.py:125` ff.). All copies are currently identical (**VERIFIED** by read/grep). Per
m50-44, no test imports both a pilot constant and an Exp6 copy and asserts equality, so
agreement is audit-verified, not suite-enforced — a drift hazard only if the frozen pilot file
were ever edited (which §1 shows it has not been). Latent pilot aliasing: `base_record`
stores the mutable module list into records (`runner.py:215`, no copy) — LOW, pilot-only.

## (6) `lenses.py` hazards Exp6 relies on (blob-identical to m50-45 scope)

- **Gain semantics — correct use, VERIFIED:** `official_unit_atoms` is no-gain
  (`J^T u_t`, `lenses.py:352-375`); `unit_atoms` is gain-aware (`:377-399`). Exp6's primary
  frames call `official_unit_atoms` (`exp6_runner.py:2059`); `unit_atoms` (`:2072`) feeds only
  `*_gainaware` keys (`:2074-2077`). No gain contamination of primary keys.
- **G1 KeyError leak — exposed, LOW:** all three atom methods evaluate
  `device = self.maps[layer].device` (`lenses.py:342,359,384`) before `_map_fp32`'s
  `LensError` (`:315-319`). Exp6 calls with default `device=None` (`exp6_runner.py:2059,2072`)
  and no `layer in adapter.maps` precheck, so a missing layer 24 surfaces as a bare
  `KeyError` late in Phase 8 (adapters built at `:3463-3469`). Fail-closed (no
  `overlap_frames.pt`), but wastes the run.
- **G2 coverage:** contiguity only (`lenses.py:252-254`); nothing asserts layer 24/0–30
  exists at load/adapters time.
- **G3 silent gain fallback:** norm module present but weight absent → `gain = ones`
  (`lenses.py:283-284`); real Qwen has both weight and eps (**INFERRED** not triggered).
- **Not inherited:** FP32 `transport`/`readout` (`:325-332,402-520`) are pilot-runner-only;
  Exp6 uses only atom methods plus the raw map for the spectrum (`exp6_runner.py:3471`), so
  chunked-head/readout defects do not propagate. "FP32" is an upcast of FP16-stored maps
  (precision ceiling, **INFERRED**).

## Residual UNKNOWN

Real-4B/Kaggle behaviour under the pinned runtime (eager FP16 numerics/memory, norm class
name, mask semantics), actual pinned lens-file layer coverage, and any live frames — none
exercised here; source + CPU-stub evidence only.
