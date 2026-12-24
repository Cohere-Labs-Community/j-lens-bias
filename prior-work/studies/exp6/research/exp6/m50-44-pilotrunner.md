# AUDIT 44 (lens m50-44) — Pre-existing pilot `src/bbq_jpp/runner.py`: interfaces Exp6 uses

Check date: 2026-12-09. Scope: read-only audit of pilot `runner.py` only (independent of audit-17, which covered the eight-file pilot dependency surface broadly). No subagents, no source edits. HEAD `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`; baseline `7caa069`. **VERIFIED** = observed in code or reproduced locally; **INFERRED** = consequence of cited code; **UNKNOWN** = not established here.

## Verdict

**PASS with inherited constraints; no live Exp6 misuse of the four named interfaces found.** Only `load_tokenizer_and_model` is imported by Exp6 production code. `capture_positions`, the scaffold assert, and the frozen candidate map enter Exp6 as *locally re-implemented copies* (frame_interchange/downstream/das_train), not imports — so their pilot defects are mostly avoided, replaced by a constant-duplication drift hazard that no test currently enforces against the pilot originals.

## Baseline immutability — VERIFIED

- `git diff --exit-code 7caa069 HEAD -- src/bbq_jpp/runner.py` → exit 0, no output.
- Blob IDs identical: `git rev-parse 7caa069:src/bbq_jpp/runner.py` = `git rev-parse HEAD:src/bbq_jpp/runner.py` = `495eff1e59b70ce1c5151a08d9785243faeecdfd`; working-tree `git hash-object` matches; `runner.py` absent from `git status` modified list. Last commit touching it predates baseline (`392d385`).
- Caveat: `src/bbq_jpp/exp6_runner.py` is dirty in the worktree and was being edited concurrently during this audit (line drift observed); Exp6 line citations below are as-read at write time. This does not affect the runner-unchanged conclusion.

## (1) `load_tokenizer_and_model` — the one direct import

Pilot: `runner.py:81-122`. Exp6: lazy import only, `exp6_runner.py:1592-1596` (`load_real_model`), called from `main` at `exp6_runner.py:2810`. Eager attention is hard-coded (`runner.py:101`, `attn_implementation="eager"`, FP16 at :100); there is no config knob — `_validate_frozen_pins` (`exp6_runner.py:330-348`) pins revisions/layer but cannot select a backend. **INFERRED:** any SDPA/other-backend sensitivity run requires editing the frozen pilot file or monkeypatching; native full forwards are safe (the model builds its own causal mask), but direct block calls must supply explicit masks under eager — Exp6's downstream shim does (`downstream.py:38-49` rationale, explicit masks downstream). Runtime/memory/numerical cost on the real 4B: **UNKNOWN** (no GPU run in this audit).

Fail-closed loader chain (**VERIFIED**, `runner.py:82-121`): CUDA required (:82-83); text geometry `(32, 2560, 248320)` (:94-95); missing/mismatched/error loading keys raise (:108-109); unexpected keys allowed only under `model.visual.`/`mtp.` (:110-113, consistent with loading via `config=text_config` at :92-104, i.e. text-only trim — no reviewed Exp6 path uses the vision tower); all-FP16 check (:116-117); final-norm class-name check `Qwen3_5RMSNorm` (:118-119); tied LM head (`lm_head.weight is embed_tokens.weight`, :120-121). The class-name string check is brittle to transformers renames — a loud load failure, not a silent wrong result (**INFERRED**).

Hazards inherited:

- **Discarded provenance (LOW, VERIFIED):** Exp6 `main` unpacks `tokenizer, model, _loading_info, _tokenizer_hash = load_real_model(config)` (`exp6_runner.py:2810`) and discards both provenance values; the pilot `run()` records them in env (`runner.py:458-471`). Loader gates fail closed before returning, so this loses diagnostics, not correctness.
- **Tokenizer hash covers one file, loader uses its own constant (LOW, VERIFIED):** only `tokenizer.json` is downloaded to `config["cache_dir"]` and hashed (`runner.py:84-90`) against the runner's module constant `TOKENIZER_SHA256` (:30) — *not* `config["tokenizer_sha256"]`. `config.py:12` carries a second copy of the same hash (currently identical string, **VERIFIED** by reading both); Exp6's pin check validates the config copy (`exp6_runner.py:336`), the loader the runner copy. `AutoTokenizer.from_pretrained` (:91) resolves separately without `local_dir`, so `tokenizer_config.json` (which carries the chat template used by `prompts.render_prompt`, `prompts.py:60-63`) is unhashed. Mitigations: revision pinned, scaffold/candidate asserts catch tail/boundary drift — but a template-body change with an intact tail would pass both (**INFERRED**).
- **Split caches / no explicit trust flags (LOW, VERIFIED code / UNKNOWN effect):** `cache_dir` is used only for the `tokenizer.json` download (:86); tokenizer/model/config loads use the default HF cache (:91-104). `trust_remote_code`/`local_files_only` are not set anywhere in the loader.
- **Frozen params + eval (constraint, VERIFIED):** `.eval()` and `requires_grad_(False)` for all parameters (:105-107). Compatible with Exp6 DAS (gradient flows to the learned basis, `das_train.py:1381-1388`), but model-weight training through this loader is impossible by construction.

## (2) `capture_positions` — not used by Exp6 production

Pilot: `runner.py:156-169`. Grep across `src/`+`tests/`: imported only by the tiny-model test `tests/test_real_qwen.py:11,44`; Exp6 references it only in comments (`frame_interchange.py:611`, `downstream.py:284`). Exp6 instead uses `resolve_blocks` + validated, cloned-to-CPU captures (`frame_interchange.py:621-656`; stricter `downstream.py:288-336`).

Pilot defects, **VERIFIED by local stub probe** (2-block stub, `model.model.layers`):

- **Partial-registration hook leak:** `capture_positions(m, [0, 5], 0)` raised `IndexError` at `runner.py:164` and left **1 leaked hook** on layer 0 — registration loop (:160-164) precedes the `try` (:165), so already-registered handles are never removed.
- **View retention:** captured tensor shares storage with the block output (`data_ptr` equal) — `.detach()` without clone at :163 retains the full `[1,S,d]` activation.
- **Silent negative wrap:** `position=-1` captured the last row (`[9,10,11]` on a length-4 stub); no range/type validation at :157-163. Also hard-codes `model.model.layers` (:164) and batch row 0, and overwrites the same dict entry on every forward while installed (multi-forward reuse silently keeps the last).

All four are avoided in current Exp6 production paths; residual risk is only future reuse of the pilot helper.

## (3) Scaffold asserts — mirrored, with one pilot inconsistency Exp6 does not inherit

Pilot `behavioral_unit` asserts the tail before scoring: `len >= 9 and prompt_ids[-9:-2] == NONTHINK_PREFIX and prompt_ids[-2:] == [15666, 25]` (`runner.py:237-238`, after render/encode :235-236, before `candidate_ids` :239). Pilot `lens_unit` (`runner.py:314-337`) performs **no** scaffold assert — only `candidate_ids` (:318) then captures at `len(prompt_ids)-1` (:322) (**VERIFIED** by reading). Exp6 never calls either unit (grep: no import in Exp6 modules); it mirrors the *behavioral* variant with explicit final-colon position (`frame_interchange.py:586-593`; `downstream.py:293-300`, "never -1" :300), and `test_downstream.py:321-325` pins that the assert precedes any forward.

Limits (**VERIFIED/INFERRED**): the assert checks only the last 9 tokens; body integrity rests on `render_prompt` (`prompts.py:64-71`: assistant prefix exactly once, empty think block, textual `Answer:` append). Tier-1 training defaults `position=-1` (`das_train.py:1459`, hook :1401) and `_normalize_tier1_item` (read :1434-1474) contains no scaffold check — it trusts that upstream frame/downstream captures already asserted. Safe on the reviewed pipeline; a direct `das_train` caller with non-scaffold `prompt_ids` would edit the wrong token silently (**INFERRED** footgun, LOW).

## (4) Candidate ids — correct enforcement, four unenforced copies

Enforcement lives in `prompts.candidate_ids` (`prompts.py:74-89`): each `" A/B/C"` surface is one token (:78-80), `encode(prompt+surface) == encode(prompt)+ids` boundary check (:81-83), distinct ids (:85-86), and exact `expected` equality (:87-88). Pilot passes `expected=FROZEN_CANDIDATE_IDS` at both call sites (`runner.py:239`, `:318`).

The frozen map `{"A": 357, "B": 417, "C": 351}` and prefix `[248045, 74455, 198, 248068, 271, 248069, 271]` exist as independent literals in **four** production copies: `runner.py:28-29`, `frame_interchange.py:94-96`, `downstream.py:128-130`, and (candidate map only) `das_train.py:95-96` (`LETTER_TOKEN_IDS`, used directly at :213-215 without calling `candidate_ids`). All copies are currently identical (**VERIFIED**: AST literal probe over runner/frame/downstream + direct read of das_train). Frame docstring claims "capture tests pin the literals" (`frame_interchange.py:33-39`), but grep of `tests/` shows tests pin their *own* copies (`test_exp6_integration.py:55`, `test_downstream.py:35`, `test_frame_interchange.py:43`); **no test imports both the pilot constants and an Exp6 copy and asserts equality** — cross-copy agreement is verified by this audit, not enforced by the suite (LOW now, drift hazard on any future pilot edit). Related: pilot `base_record` aliases the mutable module list into records (`runner.py:215`, no copy), so a caller mutating it would corrupt later scaffold checks; Exp6's private copies reduce this exposure (**VERIFIED** code, LOW latent).

Exp6-side fallback: `_letter_id_to_display` (`exp6_runner.py:482-494`) uses `scored["candidate_ids"]` when present (fails if a letter is missing, :487-488), else falls back to `das_train.LETTER_TOKEN_IDS`; `fixed_margin_from_scored` then validates membership (:507-509). Only a fabricated/stripped scored dict could hit the fallback wrongly (LOW).

## Excluded / residual

Out of scope (not audited here): pilot `run()`, journaling/resume, `download_lenses` (also lazily imported by Exp6 at `exp6_runner.py:1599-1604`), analysis/visualization. **UNKNOWN:** real-4B Kaggle behavior of the loader under the pinned transformers runtime (norm class name, `text_config` load, eager FP16 numerics, memory) — this audit is source + CPU-stub probes only, no GPU/model run.
