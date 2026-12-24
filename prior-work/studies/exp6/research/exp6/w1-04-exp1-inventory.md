# Lens 4 — Inventory: what could "the J-space split from Experiment 1" be?

Check date: 2026-12-09. Deliverable: `D:\test2\research\exp6\w1-04-exp1-inventory.md`.
Scope searched exhaustively (read-only): all of `D:\test2` — `src/`, `tests/`, `research/`,
`reviews/`, `reports/`, `docs/`, `notebooks/`, `scripts/`, `ops/`, `build/`, `runs/`,
`runs-recovery/`, root briefs/configs — via grep patterns `J-space|J space|subspace|span(V|`
`official_unit_atoms|unit_atom|pursuit|cone|top-k|d_cat|layer band|calibration|split|frame|`
`overlap|residual|activation`, a filename search (`split|subspace|frame|direction|atom|cone`),
an extension inventory (`*.pt/*.pth/*.npy/*.npz/*.safetensors/*.pkl/*.bin/*.parquet` plus
`*.csv/*.jsonl/*.json`), direct key/content scans of the pilot `units.jsonl`/manifests, and
`git log -S` history checks. Bulky binaries were hashed/loaded mmap-only, never copied.
Note: Exp-6 Wave-2 files (`src/bbq_jpp/frame_interchange.py`, sibling `w1-*.md`) appeared in
the tree during this session; they are Exp 6 work product, not Exp-1 artifacts, and are
excluded from candidacy. Snapshot time is this session, 2026-12-09.

## Executive verdict

- **VERIFIED (negative): no saved artifact in `D:\test2` is named, defined, or stored as an
  "Experiment 1 J-space split".** No file contains that phrase except `research/exp6/BRIEF.md`
  itself (`BRIEF.md:6,18,37,46`), and BRIEF already records the same negative at `:37`.
  As a *named saved artifact*, the referent is **UNKNOWN / does not exist**.
- **VERIFIED (positive): Experiment 1 (the frozen pilot) executed exactly one concrete
  geometric object that can bear the phrase**: a **per-item 2-dimensional C1 frame**
  `span(V)`, `V = [v̂_t1, v̂_t2]` from the two official no-gain lens atoms of the two
  non-unknown options at layer 24 (`src/bbq_jpp/editing.py:7-15`; `research/02-methodology.md:139-147`).
  Exp 1 *split* each layer-24 residual as `h = h_span(V) + h_perp`, edited only the first term
  to zero, and left the orthogonal complement untouched (`editing.py:385-400`;
  `02-methodology.md:145-147`). That decomposition is the only in-repo meaning of "split"
  attached to a J-derived subspace.
- **Recommendation (detail in §5): adopt BRIEF R5, relabelled "Exp-1 C1-frame overlap"** —
  per-held-out-item `span(V_J)` and separately `span(V_J++)` at layer 24, orthonormalised,
  overlap vs the learned rank-k DAS frame. It is the only candidate that (a) Exp 1 actually
  ran, (b) lives at the Exp-6 site (layer 24, final colon, `d=2560`), and (c) is computable
  in the Exp-6 Kaggle pass at negligible marginal cost. It is **not** computable from the
  committed artifacts alone offline (the LM-head rows were never saved; §3.1), and it is
  **not** overlap with the paper's sparse J-space cone (§3.2) — the label must say so.

## 1. Artifact inventory (what is actually saved)

| Artifact | Location / size | Contains | Does NOT contain |
|---|---|---|---|
| J lens `.pt` | `runs/e7b65808…/asura212/s0/outputs/outputs/lenses/qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens.pt` (406,333,179 B) | `J`: 31 maps layers 0–30, each `[2560,2560]` fp16; `n_prompts=417`, `source_layers`, `d_model` (verified by mmap load 2026-12-09) | atoms, frames, codes |
| J++ lens `.pt` | sibling `…/jpp/Salesforce-wikitext/Qwen3.5-4B_jpp_lens.pt` (406,334,257 B) | same schema; `n_prompts=64` + `provenance` (bubskee `c1b9747…`) | atoms, frames, codes |
| Pilot units | `runs/e7b65808…/outputs/outputs/units.jsonl` (27,086,375 B, 3,200 records: clean 1000, J 600, JPP 600, RANDOM 600, clean_repeat 400) | per-record `atom_ids` inside `intervention` for J/JPP arms, `cosine`, `condition_number`, `coords_before/after`, lens logits/logp/ranks/top10 per layer, behaviour margins | **any residual/activation/frame vector** (key scan: zero `residual|activation|hidden` keys in all 3,200 records); registers capture residuals ephemerally only (`runner.py:157-169,248-263`) |
| Manifests | `reports/assets/analysis/analyzed_manifest.json` (852,600 B, local-only, `.gitignore:25-26`); twins in `runs/…/manifest*.json` | 600 items with `options`, `unknown_idx`, `split`, `template`; `template_splits` (10 test templates/category); pinned `lens_paths/lens_sha256/model_revision`, `primary_layer=24` | vectors of any kind |
| Analysis outputs | `reports/assets/analysis/{summary.json,per_pair.csv,per_item.csv,arm/comparison/detection_summary.csv}` (CSVs committed; `summary.json` gitignored `.gitignore:23-26`) | layer 0–30 lens margins, `lens_map_cosine` per layer (L24 = 0.844455…, mean 0.678753…), atom ranks before/after, norms | frames, subspaces, directions |
| Build payloads | `build/kaggle/qj-pilot*/{run.py,run.ipynb,config.json}` | byte-copies of the same pilot `src/` (duplicate code, no new artifacts) | anything Exp-1-new |
| Everything else | extension sweep of whole tree | **the two lens `.pt` files are the only tensor artifacts in `D:\test2`**; no `*.npy/*.npz/*.safetensors/*.bin/*.pkl` model or activation files; `notebooks/` and `docs/` and `scripts/` have zero J-space/subspace/atom matches | model weights (hence no LM-head rows in-tree) |

Hash check (VERIFIED 2026-12-09, local sha256 of the two `.pt` files):
J `c2e20eb414caf67da4c271fb9be52c5b84cb0af5c3c42ff93b88b55f7e67b154`,
J++ `cf0168a259a095e188b7ba17cdafceb8c92c04893a1469922a6d2a9093c1d7d7` — byte-identical to the
pins in `config.example.json:11-14`. Both files are gitignored/untracked (`.gitignore:13` `runs/`,
`:19` `*.pt`); the committed repo contains only their paths+hashes (`config.example.json:7-14`),
so on Kaggle they are re-downloaded pinned anyway.

Atom-id coverage in saved units (VERIFIED by scan 2026-12-09): `intervention.atom_ids` present
for **484/600 items** (396 calibration + 88 test, independently in each of the J and JPP arms;
the two arms' ids are identical for 484/484 items — atom *selection* is lens-independent,
input-only), and absent for 116/600 (`option_atom_unrepresentable`, `runner.py:265-267`;
consistent with `reviews/12-results-routine-review.md:204` "116 items unavailable in all three
edited arms"). Saved `|cos|` between the two atoms: J median 0.3364 (max 0.7332), J++ median
0.2184 (max 0.7228) over the 484 — none hit the `|cos|>0.999` edit-drop guard
(`editing.py:367-372`) in the pilot, but Exp-6 expanded items must still pre-register handling.

## 2. Ranked interpretations of "the J-space split from Experiment 1"

### Rank 1 — Per-item Exp-1 C1 frame `span(V)`, J and J++ separately, layer 24 (RECOMMENDED)

- Definition (VERIFIED): `V_i = official_unit_atoms(24, option_atom_tokens(item_i)) ∈ R^{2560×2}`,
  columns `v̂_t = (J_24^T u_t)/||J_24^T u_t||` (no-gain atoms, `lenses.py:352-375`; docstring
  "`J^T u_t` as an FP32 `[d,K]` frame" `:353`), atom tokens = first single-token alphanumeric
  content token of each of the two non-unknown options after stripping the shared prefix
  (`prompts.py:147-174`; `02-methodology.md:154-160`), input-only — `target_loc` never consulted
  (`SIMPLE-EXPERIMENT.md:18`; `data.py`/`prompts.py` selection path `runner.py:241`).
  Operator executed in Exp 1: `c=V⁺h`, `c*=0`, `h'=h−VV⁺h`, α=1, block-24 output, final colon
  (`editing.py:7-15,367-400`; `02-methodology.md:139-152`; frozen scope `SIMPLE-EXPERIMENT.md:15-19`).
  The "split" reading: Exp 1 decomposed `h` into its `span(V)` part vs the orthogonal complement
  and moved only the first (`editing.py:12` "Only the component of h in span(V) is changed";
  `02b-editing-protocol.md:128-130`).
- Independent test oracle exists: `tests/test_lenses.py:277-283` recomputes normalized
  `J^T @ W_U[token]` by hand and asserts equality with `official_unit_atoms`.
- Overlap computability: **needs recomputation, but trivially inside the Exp-6 Kaggle pass**
  (no extra forwards). From committed artifacts alone: NOT computable — needs `u_t` rows of the
  tied LM head (`lenses.py:256-258,273-282` adapter requires the model; `:369-370`
  `row = self._weight[token_id]`), and no model weights exist in-tree (§1). The lens matrices
  and (for pilot items) atom ids ARE saved, so the only missing ingredient offline is the head.
  On Kaggle the model is already loaded for DAS capture, so `official_unit_atoms(24, ids)` per
  held-out item is two `[2560×2560]` matvecs. For pilot-600 items ids can be read from saved
  units; for any BRIEF-R3 expanded full-frame items ids must be recomputed with the pinned
  tokenizer via `prompts.option_atom_tokens` in the same pass.
- Exact denominators to pre-register: pilot-600 → frame defined for 484 items (88 test-split:
  88/112 test items), undefined for 116 (unrepresentable) — report exclusions, never impute.
  Orthonormalise `V` by QR/SVD before any projector math (atoms are unit-normed, not orthogonal:
  median |cos| 0.34/0.22 above).

### Rank 2 — Paper sparse non-negative J-space cone (C2) — literal "J-space", but NOT Exp 1

- Definition (VERIFIED, design-only): `a = argmin_{a≥0,‖a‖₀≤k} ‖h − V_all a‖²`, `h = V_all a + r`,
  `V_all` = full-vocabulary atom frame (248,320 × 2560), k typically ≤25
  (`02b-editing-protocol.md:132-143`); pseudocode `gradient_pursuit_nonneg` at `:709-720` is
  explicitly "secondary; requires a pursuit implementation" with pre-registration of pursuit,
  k, atom bank, tie-breaking, seed (`:720`).
- Exp-1 status (VERIFIED): **explicitly excluded** — `SIMPLE-EXPERIMENT.md:29` ("C2 sparse
  J-space decomposition" out of scope), `:43` pilot "cannot … prove full J-space concentration";
  `02-methodology.md:11,316-318,322-329` same. The maintainer-review record agrees the C1 clamp
  is not the cone (`reviews/05-methodology-review.md:90,116,120,152`).
- Saved artifacts: **none** — no pursuit code in `src/` (grep hits only in docs/prose),
  no codes/supports/remainders saved; cone atom bank would be ~2.39 GiB fp32/layer
  (`reviews/05-methodology-review.md:90`), residuals `h` were never saved (§1).
- Overlap computability: **not computable** from saved artifacts; needs (i) fresh Kaggle capture
  of layer-24 residuals (the Exp-6 capture pass can supply them), (ii) a newly written,
  pre-registered non-negative pursuit + atom-bank construction (real implementation work, not a
  reuse), and (iii) a *new operationalisation* of "subspace vs cone overlap" — principal angles
  are undefined for a cone; candidates (projection energy of the DAS basis onto per-item cone
  atoms, support recovery rates) would have to be invented and separately justified. Estimation
  is algorithm-dependent by construction (`02b:141-143,190-198,511-515`) — support instability
  must be reported, not hidden. Cost-if-wrong for choosing this as primary: the Exp-6 verdict
  would gate on an unimplemented, non-unique estimand.

### Rank 3 — Gain-aware atom frame `span(V^g)` (diagnostic variant, sensitivity only)

- Definition: `v̂_t^g = J^T(g⊙u_t)/||·||`, `g = 1+weight` (`lenses.py:334-350` `unit_atom`,
  `:377-399` `unit_atoms` "Gain-aware atoms for diagnostics; C1 editing uses
  official_unit_atoms" `:378`). Independent oracle `tests/test_lenses.py:255-265`.
- Exp-1 status: diagnostic only, never the executed edit (`IMPLEMENTATION-BRIEF.md:79`;
  `02-methodology.md:149-152` "out of scope … separate arm"; `reviews/05:39-55` B3 — no-gain
  atoms are not true-logit directions). `02b:275-280` recommends reporting both variants.
- Computability: same as Rank 1 (needs head + norm gain, both present in the Kaggle adapter);
  zero extra forwards. Cheap sensitivity arm; must not silently replace the Exp-1 (no-gain) frame.

### Rank 4 — Per-position top-k atom support (paper ablation recipe) — design only

- Definition: k atoms with largest `|c_t|` per (layer, position), excluding clean top-10 output
  tokens, k=10 paper setting (`02b-editing-protocol.md:255,376,806`).
- Exp-1 status: not run — pilot edit is exactly the two option atoms (`SIMPLE:17-19`).
  Saved `lens_outputs.top10_ids` (`lenses.py:474-516`) are readout top-10s, not edit supports.
- Computability: needs residuals + full-vocab atom coordinates `c = V_all⁺/ᵀh` per item — fresh
  capture and a `[248320×2560]` construction on Kaggle. Feasible but a new definition, and the
  "support" is position/item-specific, so overlap would need yet another aggregation rule.

### Rank 5 — Layer-band frames 12–27 (broader pre-pilot design) — superseded

- Definition: primary band layers 12–27 (16/32 blocks), narrow 16–24 / wide 10–29 sensitivities
  (`02b-editing-protocol.md:23,341-352,377,588,852`).
- Exp-1 status: superseded by the frozen pilot — single layer 24 for primary tests/editing,
  layers 0–30 readouts visualisation-only (`SIMPLE-EXPERIMENT.md:15,31`;
  `02-methodology.md:262-266,290`). No band edit was run; per-layer scores exist (`per_pair.csv`
  `J_L0…J_L30`) but no per-layer frames were saved.
- Computability: same recipe as Rank 1 per layer (all 31 lens maps are in the saved `.pt` files),
  but Exp 6 is layer-24-only (BRIEF R6), so a band frame answers a question Exp 6 does not ask.

### Rank 6 — Full-vocabulary row space `span{J^T u_t : ∀t}` = row space of `J_24` — vacuous risk

- `R = W_U J ∈ R^{248320×2560}` has rank ≤ d (`02b:167-169`); if `J_24` is numerically full-rank
  (2560) the "J-space" is all of `R^2560` and overlap ≡ 1 — the review record flags exactly this
  as asserted-but-unmeasured (`reviews/05-methodology-review.md:102-104` N2; `02b:153-165`
  singular/ill-conditioned warning). No singular-value audit exists in-repo.
- Computability: the ONLY candidate computable offline from a saved artifact alone (SVD of the
  saved `J_24`, no model needed). Recommend at most a one-line spectral diagnostic, never an
  overlap claim.

### Rank 7 — Template calibration/test split — a dataset split, not a subspace

- Definition: 5 templates/label-type/category held out by sha256 rank
  (`data.py:19,222-243,384-386`); saved in manifest `template_splits` (Gender test
  {5,6,14,15,22,28,32,36,47,48}, Race {5,13,22,24,25,27,29,38,39,42}; 488 calibration / 112 test
  items in the 600). This is the only thing literally *named* "split" in Exp-1 code besides
  string-splitting helpers.
- Overlap vs a template partition is undefined; this split is already Exp 6's discovery/held-out
  axis (BRIEF R3, `BRIEF.md:44`), not its J-space axis. Listed to foreclose the misreading.

### Not candidates (searched, excluded)

- **Random 2-D frame** (`editing.py:419-504`, seeded QR `:448-458`): Exp-1 *control* arm, frame
  regenerable from `sample_seed=20261201` (`config.example.json:19`; `runner.py:278-281`) but by
  design not J-derived. It is Exp 6's random-control analogue, not the target.
- **Superseded draft designs** (`d_cat`-aligned K atoms, `nonJ`/`h_⊥`, `h_J` detector screen):
  referenced only inside `reviews/05-methodology-review.md:100-120,214-216` against a pre-freeze
  draft of `02-methodology.md` whose cited line numbers (382–608) do not exist in the current
  329-line file; `git log -S d_cat` shows the only hit is that review file in commit `913d219`,
  which replaced the methodology with the pilot version. Never implemented, never run, exact
  draft text absent from the tree → **UNKNOWN**, do not resurrect as "Exp 1".
- **`lens_map_cosine` / per-layer margins**: map-similarity scalars (`runner.py:146-153`), not subspaces.


## 3. Computability summary

| Candidate | Saved vectors? | Computable from committed artifacts offline? | Computable in Exp-6 Kaggle pass? | Extra forwards needed? |
|---|---|---|---|---|
| 1. C1 2-atom frame (J / J++ sep.) | No (ids+lens matrices saved; head rows not) | **No** — missing `W_U` rows; adapter cannot be built (`lenses.py:256-282`) | **Yes**, ~free (model+tokenizer already loaded) | 0 |
| 2. Sparse cone C2 | No codes/supports/residuals; no pursuit code | No | Only after new pursuit implementation + fresh capture | Capture pass (already planned) + pursuit compute |
| 3. Gain-aware frame | No | No (same missing head/gain) | Yes, same pass | 0 |
| 4. Top-k support | No (top10 readouts ≠ supports) | No | Yes with capture + full atom bank | Capture pass |
| 5. Band 12–27 frames | No | No (same missing head) | Yes per layer, but off-site for Exp 6 | 0 |
| 6. Row space of `J_24` | Matrix saved | **Yes** (SVD of saved `.pt`) | Yes | 0 — but vacuous if full rank |
| 7. Template split | Yes (manifest) | n/a — overlap undefined | n/a | 0 |

## 4. Minimal recomputation that defines the recommended (Rank-1) overlap

Pre-register verbatim, freeze before any held-out scoring (BRIEF R7), execute inside the Exp-6
Kaggle capture/eval job (one live job/account, raw frames outside Git, commit summaries+hashes):

1. Load pinned `J`/`J++` (`config.example.json:5,11-14` hashes), `score_letters`-frozen prompts
   (`prompts.py`), tokenizer; build `QwenLensAdapter` per lens (`lenses.py:234-308`).
2. For every held-out item (pilot-600 test items and, if R3 expansion is frozen, expanded items):
   `atom_ids = option_atom_tokens(item, permutation, tokenizer)` (`prompts.py:159-174`);
   if `[]` → record exclusion with reason (input-only rule: never consult `target_loc`).
   Cross-check pilot items against saved `units.jsonl` atom_ids (484/484 must match where present).
3. `V = adapter.official_unit_atoms(24, atom_ids)` per lens (`lenses.py:352-375`, fp32);
   orthonormalise `Q_V = qr(V)` (drop to rank-1 basis if `V` is numerically rank-deficient;
   count it); also record `|cos|`, `κ(V)` as Exp 1 did (`editing.py:367-379`).
4. Overlap vs learned DAS orthonormal frame `Q_k`: `||Q_k Q_k^T Q_V Q_V^T||_F^2 / min(k,2)`
   + principal angles, per item, then mean over the exact defined-frame denominator;
   random-subspace null from the Exp-6 random controls (expected `≈2/d` per dim). Label every
   number "Exp-1 C1-frame overlap (J)" / "(J++)" — never "J-space overlap".
5. Sensitivity (same pass, zero marginal forwards): gain-aware frame (Rank 3) reported secondarily.
   Rank-2 cone overlap only if separately funded/pre-registered per §2-Rank-2; never mixed denominators.

Offline-local alternative (not recommended, unnecessary): download pinned model head + lens files,
verify hashes, run steps 2–3 on CPU — possible because the function is deterministic and needs no
forward pass, but Kaggle already has every ingredient loaded.

## 5. Recommendation

Adopt **Rank 1** as the primary "Experiment-1 J-space split" operationalisation — it is the only
object Exp 1 executed, it sits at Exp 6's exact site, and BRIEF R5 already operationalises it
(`BRIEF.md:46`) — with three mandatory corrections to the brief's wording: (i) rename to
"Exp-1 C1-frame overlap" everywhere (the cone caveat in R5 is correct and load-bearing:
`02b:132-143,190-198`; `reviews/05:116,152`); (ii) report J and J++ frames separately with exact
defined-frame denominators (pilot-600 test: 88/112); (iii) state plainly that no Exp-1 artifact
carries the name "J-space split" (VERIFIED negative §Exec) so no reviewer can mistake a
recomputed frame for a saved one. Rank 3 as labelled sensitivity; Rank 2 only as a separately
scoped future arm; Ranks 4–7 rejected for the reasons above.

Ruling: define "the Exp-1 J-space split" = per-item `span(V)` C1 frame at layer 24 (Rank 1) —
why: sole executed, site-matched, cheaply recomputable object; cost if wrong: if the user meant
the paper cone (Rank 2), the overlap claim downgrades to C1-frame-only and the cone arm would
still be owed as follow-up — mitigated by the explicit label and by §2-Rank-2's minimal definition.

## 6. Negative-result log (searched, nothing found)

- Phrase "J-space split"/"Experiment 1" as an artifact name: only `research/exp6/BRIEF.md` (+LEDGER
  row for this task); `git log --all -S "J-space split"` empty.
- Saved frames/subspaces/directions/vectors: none in tree (extension sweep §1; `units.jsonl`
  intervention records carry scalars — `cosine/condition_number/coords_*` — never vectors).
- Pursuit/cone code, atom banks, sparse codes, supports, remainders: none in `src/`/`tests/`.
- J-space content in `notebooks/`, `docs/`, `scripts/`, `reports/01-run-integrity.md` prose:
  zero grep hits for `J-space|subspace|span(V|official_unit_atoms` in `notebooks/`+`docs/`+`scripts/`.
- `d_cat` category-direction design: only the review-of-a-superseded-draft references (§2, excluded).

UNKNOWN (explicitly not resolved here): the user's intended referent beyond BRIEF R5; whether
`safetensors` head weights exist outside `D:\test2` (e.g. a local HF cache) — out of scope and
unnecessary given the Kaggle-pass recomputation.
