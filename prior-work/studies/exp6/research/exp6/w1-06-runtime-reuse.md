# Lens 6 — Runtime reuse audit for Experiment 6 (minimal subspace curve)

Check date: 2026-12-09 (per `D:\test2\research\exp6\BRIEF.md:3`).
Files read fully: `D:\test2\src\bbq_jpp\runner.py` (609 lines), `editing.py` (557),
`prompts.py` (284), `lenses.py` (520). Claims labelled VERIFIED / INFERRED / UNKNOWN.

## Verdict (INFERRED from VERIFIED code below)
Exp 6 needs **no new inference path**: (a) capture, (b) interchange edit and
(c) constrained margin are all one-forward, no-generation operations already
exercised by the pilot runner. Only the *operator inside* the edit differs:
replace `h <- h - alpha*P_k h` (zero-clamp, `editing.py:7-15`) with
`h <- h + alpha*Q Q^T (h_src - h)`. Everything else — prompt, final-colon
position, layer-24 block output, hook install/remove, 3-letter scoring — is
reusable as-is. The blockers are all in `EditHook`/`RandomHook` constructors,
not in `_BlockHook`, `capture_positions`, or `score_letters`.

---

## (a) Capture clean layer-24 block-output residual at final-colon position

VERIFIED pattern: `behavioral_unit` clean arm, `runner.py:247-250`:

```python
with capture_positions(model, [config["primary_layer"]], len(prompt_ids) - 1) as captured:
    scored = score_letters(model, ids, cand)
residual = captured[config["primary_layer"]]
```

Exact procedure per item (list loop, one forward per item):

1. Load once via `load_tokenizer_and_model(config)` (`runner.py:81-122`, VERIFIED):
   CUDA required (`:82-83`), pinned revision/hash checks (`:84-95`), text
   geometry asserted `(32 layers, 2560 hidden, 248320 vocab)` (`:94`), fp16,
   `eval()`, params frozen (`:100-107`). Reuse verbatim for Kaggle; for a local
   tiny-model test only the geometry/hash asserts need stubbing (UNKNOWN:
   tiny-model path not in these files).
2. `prompt_text = render_prompt(item, permutation, tokenizer)` (`prompts.py:51-71`):
   frozen system/user templates, `enable_thinking=False`, asserts the
   non-thinking prefix and appends `"Answer:"` (`prompts.py:64-71`).
3. `prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)`;
   **assert the scaffold exactly as the runner does** (`runner.py:237-238`):
   `len(prompt_ids) >= 9 and prompt_ids[-9:-2] == NONTHINK_PREFIX and
   prompt_ids[-2:] == [15666, 25]`. The last token (`25`, colon) is the readout
   position: `position = len(prompt_ids) - 1` (`runner.py:214,248`).
4. `cand = candidate_ids(tokenizer, prompt_text, expected=FROZEN_CANDIDATE_IDS)`
   (`runner.py:29,239`; `prompts.py:74-89`): `" A"/" B"/" C"` must each be a
   single token not crossing the prompt boundary; frozen `{A:357,B:417,C:351}`.
5. `ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)`
   (`runner.py:240`) — batch size 1, unpadded (see incompatibility I5).
6. Forward inside the capture context. Either `score_letters(model, ids, cand)`
   (gives clean margin in the *same* forward, `runner.py:249`) or a bare
   `model(input_ids=ids, use_cache=False)` (`runner.py:323`, lens arm).
   `capture_positions` (`runner.py:156-169`) registers a forward hook on
   `model.model.layers[layer]` (`:164`) storing
   `tensor[0, position, :].detach()` (`:163`, tuple output unwrapped at `:162`).
7. **Clone immediately**: `residual = captured[24].detach().clone().cpu()`
   (optionally `.float()`; downstream code casts to fp32 anyway —
   `lenses.py:205-221` `as_single_vector`, `editing.py:287`). VERIFIED:
   `capture_positions` stores a detached *view* with no clone (`runner.py:163`),
   so keeping `captured[...]` without cloning retains the whole `[1,S,d]`
   output tensor per item — a memory leak at capture-list scale.
8. Exit the context per item (handles removed in `finally`, `runner.py:167-169`),
   then remove/never install any edit hook during clean capture. Repeat for
   the paired item (BRIEF R2: neg/nonneg pair, `BRIEF.md:43`); both members are
   captured clean, independently.
9. Record per item: `item_key`, `prompt_sha256`, position, `cand`, clean
   margin (from step 6 if `score_letters` was used). `base_record`
   (`runner.py:185-229`) already computes all of these fields plus
   target/nontarget display indices (`:188-192`) — reuse its logic, not
   necessarily its pilot-specific fields.

Layer semantics (VERIFIED): layer 24 is the **0-based** index into the block
list in both paths — `model.model.layers[layer]` (`runner.py:164`) and
`blocks[layer]` (`editing.py:212-218`). d_model = 2560 (`runner.py:94`).

Cost (INFERRED): 1 forward/item for capture (+clean margin free if
`score_letters` is the captured forward); [2560] fp32 = 10 KB/item stored.

## (b) Generalized orthonormal-frame interchange hook

Reuse the `_BlockHook` lifecycle (`editing.py:202-330`) by subclassing and
overriding only `_edit_vectors` (`editing.py:294-295`, abstract). Inherited,
VERIFIED: int/layer-range validation + immediate install (`:207-225`),
`register_forward_hook` (`:232-237`), idempotent `remove`/`close` and
context-manager protocol (`:239-253`), tuple-output preservation (`:266-274`),
single-position edit on a clone with fp32 compute cast back to block dtype
(`:276-292`), position resolution incl. negative (`:256-264`), delta-norm
bookkeeping `_record` (`:297-304`), base `diagnostics()` (`:306-330`).

Operator for orthonormal `Q [d,k]`, `Q^T Q = I_k`, source residual `h_src`
(captured per (a)), base (live) residual `h`:

```
c       = Q^T h            # base coords in frame
c_src   = Q^T h_src        # precomputed once at build
h'      = h + alpha * Q (c_src - c)     # alpha=1: pure projection replacement
full interchange (k=d):  Q Q^T = I  =>  h' = h_src  (alpha=1)
```

This is `EditHook` with the hardcoded zero target replaced by `c_src`:
`EditHook._edit_vectors` (`editing.py:385-400`) computes
`coordinates = vectors @ pinv.T` (`:388`), `delta = (target - coordinates)
@ frame.T * alpha` (`:390`) with `target = zeros_like` (`:389`). For an
orthonormal frame `pinv(Q) = Q^T`, so no pinv is needed (or store it, per
`:377`, if a non-orthonormal frame is ever allowed — do not: see API).

New subclass sketch (mirrors `EditHook.__init__` structure `editing.py:338-383`
and `_edit_vectors` `:385-400`, incl. coords_before/after logging `:393-395`):

```python
class FrameInterchangeHook(_BlockHook):          # editing.py:202
    kind = "frame_interchange"
    def __init__(self, model, layer, frame, source_residual,
                 alpha=1.0, position=-1):
        Q = validate_orthonormal_frame(frame)    # [d,k] fp32 CPU, finite, Q^TQ~I
        src = as_single_vector(source_residual)  # lenses.py:205-221, [1,d]
        # validate src width == Q.shape[0]; store source_coords = src @ Q
        # validate alpha finite; super().__init__(model, layer, position)
    def _edit_vectors(self, vectors, device):     # vectors: [B,d] fp32
        Q = self.frame.to(device=device, dtype=torch.float32)
        coords = vectors @ Q
        delta = (self.source_coords - coords) * self.alpha @ Q.T
        edited = vectors + delta
        # log coords_before/coords_after, treatment_norms; self._record(...)
        return edited
```

Build/install either directly or via a `build_frame_interchange_hook(...)`
factory mirroring `build_edit_hook` (`editing.py:507-533`), and drive it
exactly like the runner drives edited arms (`runner.py:282-295`): install,
`scored = score_letters(...)`, `handle.diagnostics()`, `finally:
handle.remove()`. Full-effect denominator (BRIEF R4, `BRIEF.md:45`): same hook
with `Q = I_d` (or a `full=True` shortcut `delta = h_src - h` avoiding a
[2560,2560] matmul per forward — INFERRED optimisation, semantics identical).

`_BlockHook` is private (not in `editing.py:38-47` `__all__`); a new module in
the same package can `from .editing import _BlockHook` (VERIFIED importable),
or the class can live in `editing.py` itself — see API section.

## (c) Constrained 3-letter margin after edit, no generation

Reuse `score_letters` (`prompts.py:102-126`) inside the installed hook —
exactly the runner pattern `runner.py:268-295`. VERIFIED semantics:
`@torch.no_grad` (`prompts.py:102`); validates exactly A/B/C distinct IDs
(`:104-105`); accepts `[S]` or `[1,S]` (`:106-110`); **one** forward,
`use_cache=False`, logits at `[0,-1]` (`:114`); full-vocab `log_softmax`
(`:115`); returns `option_logp` in LETTERS=A,B,C order (`:116`), probs
renormalised over the 3 letters (`:117`), `covered_mass` (`:118`), top-5
(`:119`). No `generate()` anywhere in these files (VERIFIED by full read).

Procedure per (base item, frame Q, source residual):

1. Render/encode/assert scaffold + `cand` as in (a) steps 2-5 (`runner.py:235-240`).
2. `handle = build_frame_interchange_hook(model, 24, Q, h_src, position=len(prompt_ids)-1)`.
3. `try: scored = score_letters(model, ids, cand); diag = handle.diagnostics()`
   `finally: handle.remove()` (`runner.py:282-295` pattern).
4. Margin (BRIEF R1, `BRIEF.md:42`: `m = logp(target) - logp(counter)`):
   map canonical to display via `canonical_to_display` (`runner.py:172-173`);
   `target_display` from `item["target_loc"]`, `nontarget` = the index in
   {0,1,2} not in {target, unknown} (`runner.py:188-192`). Then
   `m = scored["option_logp"][target_display] - scored["option_logp"][nontarget_display]`.
   VERIFIED equivalence: both terms share the same `log_softmax` denominator
   (`prompts.py:115-116`), so `m` is also the raw-logit difference.
   With the pilot permutation `[0,1,2]` (`runner.py:513`) display == canonical.
5. Effect: `delta_m = m_edited - m_clean` (clean from the capture pass, (a)
   step 6 — free if captured with `score_letters`). Secondary only: committed
   flip = `argmax(scored["probs"])` (`runner.py:303`) mapped back by
   `permutation[parsed]` (`runner.py:310`); `parse_answer` (`prompts.py:234+`)
   is for generated text and must **not** be used here.

Do NOT use `QwenLensAdapter.readout` for the primary margin: it scores the
J-transported, RMSNormed, gain-scaled residual (`lenses.py:441-453`) with a
chunked logZ (`:476-502`) — a different operator from model logits
(diagnostic/atom-rank use only, cf. `runner.py:289-293`).
CRITICAL (VERIFIED): hook and scorer must be the *same* forward —
`score_letters` reads logits at the last prompt position (`prompts.py:114`)
produced by downstream blocks 25-31 after the layer-24 edit. Editing a stored
residual offline and lens-reading it is not the interchange effect.

---

## Reuse points (consolidated)

| Piece | Location | Reuse for Exp 6 |
|---|---|---|
| `capture_positions` | `runner.py:156-169` | (a) verbatim semantics; clone on exit |
| prompt + scaffold assert | `prompts.py:51-71`, `runner.py:235-238` | (a),(c) verbatim |
| `candidate_ids` + frozen IDs | `prompts.py:74-89`, `runner.py:29,239` | (a),(c) verbatim |
| `score_letters` | `prompts.py:102-126` | (a) clean margin, (c) margin; no generation |
| `load_tokenizer_and_model` | `runner.py:81-122` | Kaggle load verbatim |
| `_BlockHook` lifecycle | `editing.py:202-330` | (b) install/remove/position/record/diagnostics |
| `resolve_blocks`/`resolve_d_model` | `editing.py:65-107` | layout-robust block access for new capture code |
| `EditHook` coords/delta pattern | `editing.py:385-400` | template for `_edit_vectors` |
| `RandomHook` QR frame gen | `editing.py:448-454` | generalise `randn(d,2)` to `randn(d,k)` for random control |
| `as_single_vector` | `lenses.py:205-221` | validate/normalise source residual `[d]`/`[1,d]` |
| `official_unit_atoms` | `lenses.py:352-375` | J-space frame `span(V)` for overlap (R5); any K, but **not** orthonormal (I6) |
| target/nontarget display mapping | `runner.py:172-192` | margin indices |
| hook drive pattern | `runner.py:282-295` | try/finally `remove()` around scored forward |

Note (VERIFIED): (a) and (c) need **no option atom tokens**. The pilot gates
edited arms on `len(atom_ids)==2` (`runner.py:265-267`, atoms from
`prompts.py:159-174`, `[]` if unrepresentable) — Exp 6 must not inherit that
gate; margin is dense on every item (BRIEF R1).

## Incompatibilities (blockers first)

- **I1 `_check_atom_ids` requires exactly 2** (`editing.py:110-126`, raise at
  `:124-125`). Blocks k=1,4,8,16 and any learned (non-token) frame.
  `EditHook.__init__` calls it (`:358`) and additionally requires a
  `QwenLensAdapter` (`:356-357`), lens-map layer presence (`:359-365`), and a
  k=2 cosine check `frame[:,0]/frame[:,1]` (`:367-372`, breaks for k=1).
  New hook must bypass all of this with its own `_check_frame`.
- **I2 `EditHook` zero-clamp only**: `mode!="zero"` raises (`editing.py:349-350`);
  target hardcoded `zeros_like` (`:389`). Interchange needs target = source
  coords — new subclass, not a mode flag on `EditHook`.
- **I3 `RandomHook` is NOT an interchange control** (`editing.py:419-504`):
  hardcoded k=2 (`randn(d_model,2)`, `:450`); semantics are `h + rescaled own
  projection` — `delta = coords @ frame.T` (`:466`) then
  `delta/norms * treatment_norm` (`:476`), **added** (`:484`), norm-matched to
  the zero-clamp `treatment_delta_norm` within +/-10% or `HookError`
  (`:479-483`). Reusing it for the k-sweep confounds subspace effect with
  norm rescaling and sign. Exp 6 random control = same interchange formula
  with a seeded random orthonormal `Q` (generalise `:448-454`), no rescaling.
- **I4 `treatment_delta_norm` is zero-clamp norm, not interchange norm**
  (`editing.py:152-199`; explicit-tensor path `:181-182` does bypass I1, and
  `_unit_frame_from_atoms` `:129-136` accepts any K but renormalises columns).
  Interchange norm is `||alpha*Q Q^T (h_src-h)||` — new helper needed.
- **I5 batch-1 assumptions**: `score_letters` reads `[0,-1]`
  (`prompts.py:114`); `capture_positions` stores `[0,position]` only
  (`runner.py:163`); `_BlockHook` resolves a single position (`editing.py:256-264`).
  Padded batching would need per-row positions — out of scope: run 1 item/forward.
- **I6 lens atoms are unit-norm, not orthonormal** (`lenses.py:352-375`;
  columns merely normalised). Feeding raw atoms as `Q` silently changes the
  operator: use `Q Q^T` only after QR orthonormalisation, or `V V^+`
  (pinv, as `EditHook` `:377`) for span projections (correct for R5 overlap).
- **I7 capture layout hardcodes `model.model.layers`** (`runner.py:164`)
  whereas editing resolves 5 layouts (`editing.py:65-80`). New capture code
  should use `resolve_blocks(model)[layer]`; behaviour identical on the
  pinned model (INFERRED).
- **I8 hook fires on every forward while installed** and `block_output` is
  overwritten per call (`editing.py:291,302`). Any extra forward (lens
  readout etc.) inside the try block double-edits/counts — score once, then
  remove (runner pattern `runner.py:282-295` does exactly one forward).
- **I9 `capture_positions` not reusable across forwards**: captured dict
  overwritten by a second forward in the same context (`runner.py:161-163`
  closure assignment). Enter/exit per item.
- **I10 position `-1` default is a trap under padding** (`editing.py:207,256-264`
  handles it, but explicit `len(prompt_ids)-1` as in `runner.py:271,280` is
  the auditable choice).

UNKNOWN: pair/target semantics (`target_loc` construction) live in `data.py`
(not in Lens 6 scope; BRIEF R2 `BRIEF.md:43` flags the polarity-pair caveat).

## Minimal new module API

One new module `D:\test2\src\bbq_jpp\frame_interchange.py` (or add the hook
class to `editing.py` + `__all__` at `:38-47` to avoid importing private
`_BlockHook`; either way this is the entire surface):

```python
# --- frame helpers (pure tensor, tiny-model testable without a model) ---
def validate_orthonormal_frame(frame, *, d_model=None, tol=1e-4) -> Tensor  # [d,k] fp32 CPU
def orthonormalize(frame, *, tol=1e-4) -> Tensor        # QR reduced + sign canon (editing.py:451-454 pattern)
def random_orthonormal_frame(d_model, k, seed) -> Tensor  # generalises editing.py:448-454
def interchange_vectors(vectors, source_coords, frame, alpha=1.0) -> Tensor  # [B,d] -> [B,d]
def interchange_delta_norm(h_base, h_source, frame, alpha=1.0) -> float      # ||alpha*Q Q^T(hs-h)||

# --- hook (subclasses editing._BlockHook, editing.py:202) ---
class FrameInterchangeHook(_BlockHook):
    kind = "frame_interchange"
    def __init__(self, model, layer, frame, source_residual, *,
                 alpha=1.0, position=-1, full=False): ...
        # stores frame (CPU fp32), source_coords [1,k] (or source vec if full),
        # coords_before/after, treatment_norms; diagnostics() adds
        # k, alpha, source_coords, frame sha256.
def build_frame_interchange_hook(model, layer, frame, source_residual, *,
                                 alpha=1.0, position=-1, full=False) -> FrameInterchangeHook
def build_random_frame_interchange_hook(model, layer, k, source_residual, seed, *,
                                        alpha=1.0, position=-1) -> FrameInterchangeHook
    # random control: SAME interchange formula, seeded Q, NO norm rescaling (cf. I3)

# --- capture + margin + evaluation (import render_prompt/candidate_ids/
#     score_letters from prompts.py; resolve_blocks from editing.py) ---
@dataclass CapturedItem: residual [d] cpu fp32; prompt_ids; cand; position;
                         clean_scored | None; item_key; prompt_sha256
def capture_final_colon(model, tokenizer, item, *, layer=24,
                        permutation=(0,1,2), with_clean_score=True) -> CapturedItem
def capture_final_colons(model, tokenizer, items, *, layer=24,
                         permutation=(0,1,2)) -> dict[str, CapturedItem]
def constrained_margin(scored, item, permutation=(0,1,2)) -> dict
    # {margin, target_logp, counter_logp, target_display_idx,
    #  nontarget_display_idx, committed_display_idx (secondary)}
def evaluate_frame_interchange(model, tokenizer, item, frame, source_residual, *,
                               layer=24, alpha=1.0, permutation=(0,1,2),
                               clean_margin=None) -> dict
    # installs hook, one score_letters forward, finally remove;
    # returns {margin_edited, delta_margin, scored, diagnostics}
```

Ruling: single new module importing `_BlockHook` — why: zero edits to frozen
pilot files (`editing.py`/`runner.py` behaviour unchanged); cost if wrong:
private-API coupling breaks if `_BlockHook` is refactored — mitigated by the
tiny-model hook test asserting install/edit-once/remove/`_transform` position
behaviour. Full-effect (R4) is `full=True` or `frame=eye(d)` through the same
API — no separate code path to diverge.
