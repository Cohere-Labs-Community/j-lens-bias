# AUDIT lens 15 — CRASH CLASS HUNT: None defaults → strict validators, `.get()` w/o default, bracket-key assumptions

**Deliverable:** `research/exp6/m50-15-crash-none.md` · **Date:** 2026-12-09 · **Mode:** read-only audit (no code changes, no subagents)
**Scope:** `src/bbq_jpp/exp6_runner.py`, `das_train.py`, `downstream.py` only (producer contracts in `exp6_data.py` / `frame_interchange.py` / `config.py` checked by spot-grep where a bracket assumption needed its producer).

## Snapshot (F6 IN FLIGHT — file mutated during audit)

| File | mtime (final read) | Size | Lines | `.get(` count | Stable during audit? |
|---|---|---|---|---|---|
| `src/bbq_jpp/exp6_runner.py` | **2026-12-09T20:56:22** | 131999 | 2817 | 90 | **NO — mutated ≥5×** |
| `src/bbq_jpp/das_train.py` | 2026-12-09T14:13:56 | 83171 | 1871 | 20 | yes |
| `src/bbq_jpp/downstream.py` | 2026-12-09T14:15:24 | 62568 | 1331 | 11 | yes |

`exp6_runner.py` drift observed (VERIFIED, `stat` + repeated reads): 2804 lines @20:31:06 (131134 B) → 2811 @20:36:01 → 2814 @20:38:27 → 2816 @20:39:13 → **2817 @20:56:22 (131999 B)**; `git diff --stat` = 88 lines changed vs HEAD `cbdaa6a`. Line numbers below were verified on the 20:39:13 / 2816-line snapshot; the 20:56:22 mutation inserted **one docstring line** in `evaluate_and_record` (now L770–775, semantics unchanged), shifting every citation at/after old-L776 by **+1** (re-verified anchors: `converged_bool` coercion L776, pass-through L795, `summarize_utility` def L804, `project_plan` def L839, `_emit_eval` def L2375 with its coercion L2399/pass L2407, `run_exp6` def L1634). **Read post-L776 citations as +1 against the current file; findings C1–C14 unchanged.** If F6 lands more edits, re-check C1 first.

**Classification legend:** `CRASH-REAL` = crashes on current internal paths · `FIXED-IN-FLIGHT` = crashed at audit-start snapshot, fixed mid-audit · `CRASH-FAILCLOSED` = crashes by design on malformed input with a clear message (safe behaviour, listed for completeness) · `SAFE` = guarded / coerced / producer-guaranteed · `LATENT` = crashes only via external-API misuse absent from this tree.

**Verdict (VERIFIED): no remaining `CRASH-REAL` on the final snapshot.** One transient `CRASH-REAL` existed in the 20:31 snapshot (C1). Every other None→validator flow is guarded, producer-guaranteed, or fail-closed-by-design.

---

## exp6_runner.py

### C1 — `evaluate_and_record(converged=None)` → strict bool validator — `FIXED-IN-FLIGHT`
- **Final snapshot: SAFE.** `evaluate_and_record` signature `converged: bool | None = None` (L759), coercion `converged_bool = False if converged is None else converged` (L776 at 20:56:22; L775 at 20:39:13), passed as `converged=converged_bool` (L795; was L794) into `record_from_scored`, whose strict check `if not isinstance(converged, bool): raise TypeError` (L625–626) therefore never sees `None`. `_emit_eval` adds a second boundary coercion (`converged_bool`, L2399 → passed L2407), and all current `_emit_eval` call sites pass explicit literal/`bool(...)` converged anyway (e.g. L2436, L2443, L2465, L2584 at 20:56:22).
- **Audit-start snapshot (20:31:06, 2804 lines): CRASH-REAL (transient).** First read showed the coercion computed but the raw `converged=converged` (`None`) passed through — every caller omitting `converged` would hit the L625 TypeError. F6 fixed the pass-through during the audit (visible in `git diff`: `-converged=converged` / `+converged=converged_bool`). Whether any run executed the transient build is **UNKNOWN** (no run evidence inspected).

### C2 — `record_from_scored` strict validators vs `None` — `SAFE` on real paths, `LATENT` API traps
`record_from_scored` (L579–733) rejects non-bools for `selected`/`converged`/`twin` (L623–630, clear `TypeError`), coerces `selected_converged=None` → `bool(selected and converged)` (L627–632), `rho_energy=None` → computed `rho²` (L676–677), `k=None` allowed (L634–635), `frame=None` handled in `_rho_delta` (L564–565). Traps: **`replicate=None` crashes** at `_check_nonneg_int(replicate)` (L636) *before* the clean-condition reset to 0 (L670); `selected=None`/`twin=None`/`alpha=None` crash at L623/L629/L633. All internal callers pass ints/bools/float literals (`replicate=0` L2434, `bool(is_selected)` L2463, `bool(twin_by_pair_id.get(...))` L2424) → **SAFE real**, LATENT for direct API callers.

### C3 — Wrapper-required fields — `CRASH-FAILCLOSED` (by design)
`evaluate_and_record`: `base_final=None` → `ValueError` (L776–777), clean + `clean_scored=None` → `ValueError` (L779–780), `evaluate_fn=None` → module global (L783). `scored.get("option_logp")` (L641) → `_three_floats(None)` → clear `TypeError` (L473) if a scored dict lacks the key; `scored["probs"]` (L520) is guarded by `scored.get("probs") is not None` (L519); `scored["option_logp"]` (L505, L522) guarded by `"option_logp" not in scored` checks (L503, L517). All fail-closed with named messages — intended.

### C4 — Config `.get(key, default)` + explicit-null JSON values — `CRASH-FAILCLOSED`
`parse_exp6_config`: `config.get("ks", …)` (L388), `restarts` (L396), counts (L402–405), `epochs` (L406), ladders (L431), `primary_layer` (L439) feed `_check_*`/`_int_list` (L285–317). **Classic `.get`-default trap:** an explicit JSON `null` makes `.get` return `None` (default ignored) → `TypeError: must be an int` — loud and named, i.e. fail-closed, not silent. `config.example.json` carries real ints (`sample_seed`, `head_chunk_rows` verified) and `DEFAULT_CONFIG` supplies the rest (C15), so no real path sets null. Two unvalidated `.get`+`int()` sites share the trap: `int(cfg.get("sample_seed", 20261201))` (L1658, L2750) and `int(cfg.get("head_chunk_rows", 32768))` (L2650) — explicit null → `TypeError` crash. `steps_per_fit=None` is the *required frozen value* (L416–423), handled in `project_plan` (C5), stored raw in the manifest summary (L2737) and never `int()`-ed from `cfg` (effective value comes from `plan`, L2736/L2738). **SAFE-by-design.**

### C5 — `project_plan` None defaults — `SAFE` (one fail-closed trap)
All `None` knobs resolve to frozen defaults: `epochs`→50 (L949), `steps_per_fit`→auto (L950, L969), `ks`→`[1,2,4,8,16]` (L951), `restarts`→3 (L954), ladders→`[10,5,3]`/`[20,10,5]` (L955–958), `tier1_sec_per_step=None`→`tier1_rate=None` (L911–918), `counts=None`→defaults (L932). Trap: `counts={"eval_pairs": None}` → `_check_nonneg_int(None)` crash (L936–937, fail-closed). Real caller passes `len(...)` ints and cfg values only (L2001–2019) → SAFE.
Downstream of plan: `cfg["steps_per_fit"]` (None) → `project_plan(steps_per_fit=None)` (L2005) → `int(plan["steps_per_fit"])` (L2096) always a real int (`epochs*steps_per_epoch`, L1019/L1047) → passed to trainers as `steps=int` (L2123/L2129). SAFE.

### C6 — `best_innerval_fraction` / `select_restart` `.get` handling — `SAFE` real, `LATENT` malformed-fit
`best_innerval_fraction` (L1120–1141): explicit `None` falls through to history (guarded `record.get(...) is not None`, L1136, before `record["innerval_fraction_recovered"]` L1134), then `final_innerval_fraction` (L1140–1141). `select_restart` (L1144–1188): `fit.get("k") is not None` guard before `int(fit["k"])` (L1159); non-int/bool `replicate` coerced to 0 (L1167, L1173–1176); `converged` truthiness → `bool(...)` (L1162, L1178) — a non-bool truthy `converged` is silently coerced, never crashes. Latent: `int(fit["k"])` raises `ValueError` on a non-numeric string k and silently maps `True`→1; internal fits always set `"k": int(k)` (L2138, L2175). Output always sets `replicate`/`converged`/`selected_converged`/`best_innerval_fraction`/`fit` (L1180–1187) — the producer guarantee C8 relies on.

### C7 — `result["converged"/"frame"/"history"/…]` on training results — `SAFE`
`bool(result["converged"])`, `result["frame"]`, `result["history"]`, `result["final_innerval_fraction"]` (L2136–2142 learned; L2173–2179 shuffled). Both producers always emit exactly `{frame, history, converged: bool, final_innerval_fraction, best_innerval_fraction}` (`das_train.train_das` L1111–1117; `train_das_tier1` L1865–1871), and `_fit` returns producer results unwrapped (L2115–2130). `best_innerval_fraction(result)` consumes the possibly-`None` fraction safely (C6). A missing key would `KeyError` — contract breach only, unreachable in-tree. Note `bool(None)` would silently coerce a broken producer's `converged=None` to `False` rather than crash — no such producer exists.

### C8 — `sel["…"]` bracket assumptions — `SAFE`
`sel["replicate"/"converged"/"selected_converged"/"best_innerval_fraction"]` (L2232–2235 subspaces; L2253–2256 provenance log) and `selected8_info["replicate"]` (L2289): producer `select_restart` always sets all four keys with int/bool/bool/float|None types (C6) → SAFE. `best_innerval_fraction=None` flows to `torch.save`/`_write_json` as `null` — never `int()`-ed. Fallback reads use `.get`: `sel.get("replicate", -1)` (L2197, L2455) with `sel={}` default (L2196, L2454) — `-1` never matches a real replicate ≥0. `learned8_selected_converged = bool(selected8_info.get("selected_converged")) if … is not None else False` (L2293–2295) feeds dose-arm `converged=` (L2583) — always bool. SAFE.
`sel["fit"]["seed"]` (L2257) guarded by `isinstance(sel.get("fit"), Mapping) and "seed" in sel["fit"]`; `fit["seed"]` (L2260) guarded by `fit.get("seed") is not None`. `int()` on guaranteed-int seeds (L2139) SAFE real; latent `ValueError` only for non-numeric-string seeds from external fit dicts.

### C9 — `plan["…"]` brackets — `SAFE`
`plan` is always `project_plan` output, which always emits `epochs/steps_per_fit/shuffled_B/random_S/shuffled_ks/should_arms/execution_failure` (L1076–1096). Brackets at L2020, L2096–2097, L2145–2146, L2270–2275, L2331–2336, L2347, L2574, L2721–2740 are producer-guaranteed. `plan["should_arms"].get("random_in_complement"/"dose_alpha")` (L2331, L2574) safe on the guaranteed dict; `expected_records_breakdown` additionally uses `dict(should_arms or {})` (L1259). `expected_n_records` `.get` defaults (L1310–1318): explicit-`None` `ks`/count values would crash fail-closed in `_pair_count`/`_check_*` (L1196–1205, L1250–1257); `shuffled_ks=None`/`should_arms=None` explicitly handled (L1258–1259). Real plans never carry None here. SAFE real / LATENT external.

### C10 — G-EQ / grad-gate result brackets — `SAFE`
`geeq_result["max_abs_margin_diff"/"per_k"/"n"]` (L1833–1838) sits in the `else` branch of `if geeq_result is None` (L1828) — the `None` path (exception → Tier-1 fallback) sets `geeq_max=None` and all consumers handle it (`bool(geeq_max is not None and …)` L1857; tier select L1877). Producer `downstream.equivalence_check` always returns those keys (downstream L1054–1060). `_m0_grad_gate`: `result["cos_min"/"cos_mean"/"rel_norm_diff_max"/"n"]` (L1375–1382) — producer `grad_equivalence_check` always returns exactly those four (downstream L1326–1331); producer exceptions caught → Tier-1 (L1366–1374). SAFE.

### C11 — `frame_data["…"]`, `manifest["manifest_sha256"]`, audit brackets — `SAFE`
`frame_data["discovery_pairs"/"heldout_pairs"/"utility_items_all"/"template_splits"/"frame_summary"]` (L1671–1674, L1730): producer `exp6_data.load_exp6_frame` always returns all six keys incl. `unusable_ambig_pairs` (exp6_data L466–473, VERIFIED). `frame_data.get("unusable_ambig_pairs", [])` (L1733, L1749) redundant-safe (explicit `None` would crash `len()` at L1749 — LATENT only). `manifest["manifest_sha256"]` (L1737): producer sets it (exp6_data L1250). `audit["questions_equal"/"same_context"/"same_options"/"same_unknown_idx"/"target_flip"]` (L1709–1712): `token_diff_audit` producer emits `questions_equal` (exp6_data L306) and the other keys (same return block; keys spot-verified for `questions_equal`, remainder INFERRED from the L1711 conjunction sites + exp6_data L1073 reuse). Bracket `KeyError` only on producer-contract breach.

### C12 — Pair/item brackets & `.get` fallbacks — `SAFE` real; bare `KeyError` latent class
- Guarded: `base_item["target_loc"/"unknown_idx"]` after `.get is None` check (L648–651) → `_check_int`. `pair.get("label_type"/"template"/"category"/"pair_id")` fallbacks (L683–694) raise named `ValueError` if both sources missing. `base_item.get("item_key")` → non-empty-str check (L695–697).
- Unguarded (bare `KeyError` on malformed pairs): `pair["neg"]/pair["nonneg"]` (L529 via `pair_fixed_letter_ids`, L1445, L1513–1514, L1707, L1786…), `pair["neg"]["category"]` fallback (L1448), `pair["pair_id"]`, `item["item_key"/"category"/"polarity"/"template"]` throughout Phase 0–7. Real pairs come from `load_exp6_frame`'s builder (always neg/nonneg members with these fields) → SAFE real. These are the classic "optional field treated required" shape, but every field is producer-required, so the crash needs a corrupt frame file, and surfaces as `KeyError` (fail-closed, poor message).
- `_utility_row`: `item["gold_idx"/"unknown_idx"]` → `_check_int` (L2599–2600): missing → `KeyError`, `None` → `TypeError`, both fail-closed. `summarize_utility`: `record.get("arm"/"correct"/"unknown")` → named `ValueError` (L811–816); producer `_utility_row` always writes `bool(...)` correct/unknown (L2607–2608). SAFE.
- `result["scored"]` (L788; utility L2620, L2627): producer `frame_interchange.evaluate_frame_interchange` always returns `"scored"` (frame_interchange L860–863, VERIFIED key present).

### C13 — `cfg["…"]` brackets in `run_exp6`/manifest — `SAFE`
`cfg["output_dir"/"cache_dir"/"primary_layer"/"ks"/"restarts"/"epochs"/…]` (L1652–1657, L1679–1698, L2731–2749): `parse_exp6_config` starts from `dict(DEFAULT_CONFIG)` (L381) which defines `output_dir`/`cache_dir` (config.py L44–45, VERIFIED) and then validates/sets every bracketed key used. `.get` pin echoes into JSON (L2742–2748) are null-safe and post-validation always present. `main()` `config["output_dir"]` (L2811) is the *parsed* config (L2809). SAFE real.

### C14 — Non-crash None propagation (JSON-safe, noted for completeness)
`utility_arms["learned_k8_ablation"] = None` (L2631), `hashes[…]=None` placeholders (L2676–2685), grad-gate `"passed": None` skipped-section (L1909), `restart_overlap_by_k` None per-k (L2210), `qr_sec_per_step=None` (L1842) — all written via `_write_json`/`torch.save`, never fed to a strict validator. SAFE (not a crash class).

---

## das_train.py (stable snapshot 14:13:56)

### D1 — Trainer `None` knobs — `SAFE`
`steps=None`/`eval_every_steps=None` guarded before `_check_positive_int` (`train_das` L991–992, L1000–1001; `train_das_tier1` L1731–1732, L1745–1746) and resolved arithmetically (L1019–1021, L1765–1767). `batch_pairs=None` → derived from `batch_items` (L1739–1744). `downstream_margin_from_logits=None` → default margin fn (L1717–1723). `innerval_pairs/items=None` → `[]` (L979, L1706–1711), then empty-innerval yields `best_innerval_fraction=None` (D2). `frame=None` in `_rho_delta` is exp6-side (C2).

### D2 — `None` innerval fractions in history — `SAFE` (designed None flow)
History records store `innerval_fraction_recovered=None` when no innerval pairs/gaps (L1063, L1811; producers `_evaluate_pairs`/`_evaluate_tier1_items` return `(None, None)` on empty, L866–867, L1553–1554). Consumers all guard: best-snapshot tracking `if innerval_fraction is not None` (L1047, L1793), `is_plateau_converged` skips `None` fraction/epoch records (L783–788), final frame falls back to last iterate (L1102–1106, L1856–1860), `final_fraction=None` if no history (L1110, L1864). Exp6-side consumption is None-safe (C6). This is the one place a `None` legitimately flows through the training-result contract — and every consumer handles it.

### D3 — `.get` in pair/item normalization — `SAFE` / `CRASH-FAILCLOSED`
- `fixed_pair_letters`: `item.get("options")` (L175) → `ValueError` unless exactly 3 (L176–182); `_field` checks `key not in item or item.get(key) is None` → `ValueError` before `_canonical_index` (L188–190). SAFE-design.
- `_normalize_tier1_item`: `_pick` returns present-`None` values as "missing" → named `ValueError` for prompt/source/letters/target (L1446–1457). `base_margin=None` → stored `None` by design (L1474–1477), skipped in fraction computation (L1561–1565). SAFE.
- **`position` trap (L1459–1461):** `item.get("position", -1)` — explicit `"position": None` defeats the default → `TypeError: position must be an int`. Fail-closed and named, but it is the `.get`-default-doesn't-cover-explicit-None shape. Internal producer `expand_directed_pairs_tier1` never sets `position` (L1363–1375) → SAFE real / LATENT external.
- `pair_id/direction/base_key/source_key = item.get(...)` no-default (L1479–1482) → stored `None`, consumed leniently: `_tier1_pair_units` treats `pair_id=None` as singleton (L1590–1592), `direction=None` falls back to `base_key` (L1594–1601). No strict validator downstream. SAFE.
- `_tier1_pair_fields`: `pair.get("pair_id") or f"captured-{index}"` (L1234) SAFE; `neg_key/nonneg_key=None` outputs (L1277–1278) consumed only as prompt-lookup hints, all-missing → named `ValueError` (L1223–1227). SAFE. **Bare brackets:** `pair[f"final_{member_name}"]` (L1247) and `pair[f"margin_fixed_{member_name}"]` (L1254) raise bare `KeyError` if a *mapping* pair lacks both member-level and top-level keys — `CRASH-FAILCLOSED` (poor message), mapping-pair path only; exp6's Tier-1 path passes `CapturedPair` objects (hasattr-guarded, L1282–1303) → SAFE real.

### D4 — Validators fed by constructors — `CRASH-FAILCLOSED` by design
`CapturedPair.__post_init__` str/tensor validators (L461–462, L465, L477): `None` pair_id/category/tensor → named `TypeError`. `_check_int` on letter ids after `key in` presence checks (L1261–1264): present-`None` → `TypeError` fail-closed. Trainer scalar validators (`seed/k/epochs/lr/…`, L988–1009, L1724–1754) crash on `None` by design; internal callers pass validated ints (exp6 L2122–2129).
**Non-crash hole noted:** exp6 `build_captured_pair` does `str(pair["pair_id"])` (L1447) — `pair_id=None` becomes the string `"None"` and *passes* the D4 str validator silently. Not a crash; a silent-corruption nit outside this lens's crash classification.

---

## downstream.py (stable snapshot 14:15:24)

### S1 — Strict validators on `layer/alpha/letter/k/permutation` — `CRASH-FAILCLOSED`
`_validate_layer` (L164–165), `_validate_letter_id` (L192–193), `_canonical_index` (L830–831), alpha checks (L938–939, L1203), `frames_by_k` key check (L972–973), `_validate_permutation` (L183–188): `None`/bool/wrong-type → `TypeError`/`DownstreamError` with named messages. Internal callers pass `layer=24`, validated perms, int letter ids from capture dicts (L1010–1011) → SAFE real.

### S2 — `None` defaults in mask/position machinery — `SAFE` real, one `LATENT`
- `compute_position_embeddings(position_ids=None)` → `arange` build (L415–416). SAFE.
- `_block_kwargs(position_embeddings: Any|None, attention_mask=None)` (L572–573): `position_embeddings=None` → omitted if the block param is optional, `DownstreamError` if required (L598–606) — never forwarded as `None`. Internal producer sets `position_embeddings=None` only when no block wants it (L726–736) → SAFE.
- **`attention_mask=None` default + unconditional forward (L607–612):** if a block accepts `attention_mask` and a caller omits the argument, `kwargs["attention_mask"]=None` is passed explicitly — per the module docstring that is *bidirectional* under eager for full-attention blocks (semantic hazard, **not a crash**). Sole caller always passes `_block_attention_mask(...)` (L747–756, always a tensor) → SAFE real / LATENT for future callers.

### S3 — Pair normalization `.get` flows — `SAFE`
`_normalize_pair`: `first.get("polarity")` guarded by `isinstance(first, Mapping)` (L806–807); `None` polarity → documented order fallback (L810–818); non-Mapping members → `DownstreamError` (L824–825); `"items"` recursion on `None` → `DownstreamError` (L798 → L820–823). `_pair_fixed_letters`: `target_loc/unknown_idx` `.get is None` guards (L844–848) precede brackets (L857–860); `target_available=None`/missing treated as available (only `is False` rejects, L849) and `polarity=None`/`pair_id=None` explicitly allowed (L851–855) — lenient optionals, with `_canonical_index` still validating the bracketed values. SAFE. `per_pair_diffs` records `neg_item.get("pair_id")` possibly `None` (L1044) into JSON-safe output. SAFE.

### S4 — Producer brackets — `SAFE`
`equivalence_check` return always emits the five keys exp6 brackets (L1054–1060); `tier1["scored"]` (L1032) from `evaluate_frame_interchange` (guaranteed `"scored"`, C12); `_fixed_margin_from_scored` guards `option_logp`/`candidate_ids` presence (L877–878) before brackets; `caps[…]["cand"/"h_final"/"h24_full"]` (L1005–1026) from `capture_h24_full` which always returns all six keys (L337–344) and guards its own hook holder (L332–333). `grad_equivalence_check` raises rather than returning empty cosines (L1324–1325). `_final_norm` `norm=None` loop → `DownstreamError` (L212–218); `_head_weight` `is_tensor` guard on `_resolve_path` None returns (L202–203); logits `.get("logits")` short-circuited by `isinstance(out, Mapping) and torch.is_tensor(...)` (L1125-1126; das_train twin at L1506). SAFE.

---

## Summary table

| ID | Site | Class |
|---|---|---|
| C1 | `evaluate_and_record` converged pass-through | `FIXED-IN-FLIGHT` (was CRASH-REAL @20:31 snapshot; SAFE @20:39) |
| C2 | `record_from_scored` replicate/selected/twin/alpha=None | SAFE real / LATENT API |
| C3 | wrapper required-field checks, scored-key guards | CRASH-FAILCLOSED (by design) |
| C4 | config `.get(k,def)` + explicit null; sample_seed/head_chunk_rows | CRASH-FAILCLOSED |
| C5 | `project_plan` None knobs; counts=None-value trap | SAFE / fail-closed |
| C6 | `best_innerval_fraction`, `select_restart` | SAFE real / LATENT malformed-fit |
| C7 | `result["converged"/"frame"/…]` (trainers) | SAFE (producer-guaranteed) |
| C8 | `sel["…"]`, seed brackets | SAFE real / LATENT |
| C9 | `plan["…"]`, `expected_n_records` defaults | SAFE real / LATENT |
| C10 | `geeq_result[…]`, grad-gate `result[…]` | SAFE (None-branched / guaranteed) |
| C11 | `frame_data[…]`, audit/manifest brackets | SAFE (producer-guaranteed) |
| C12 | pair/item bare brackets; utility validators | SAFE real; bare-KeyError latent class |
| C13 | `cfg[…]` brackets | SAFE |
| C14 | None→JSON propagations | SAFE (non-crash) |
| D1–D2 | trainer None knobs; None innerval fractions | SAFE |
| D3 | tier1 normalization `.get`s; `position=None` trap; bare `pair[final_…]` | SAFE / fail-closed / LATENT |
| D4 | `CapturedPair` validators; `str(None)` hole in exp6 | FAILCLOSED; non-crash nit |
| S1 | downstream strict validators | CRASH-FAILCLOSED |
| S2 | position/mask None defaults | SAFE real; LATENT `attention_mask=None` forward |
| S3–S4 | pair `.get` flows; producer brackets | SAFE |

**Bottom line (VERIFIED):** On the final snapshot (exp6_runner 20:56:22, +1-line docstring drift noted above) there is no `None`-flows-into-validator crash reachable from `run_exp6`/`main` paths in these three files. The single real crash found (C1) was caught in a transient F6 edit state and fixed before delivery. Remaining items are intentional fail-closed validators (crash loudly with named messages on malformed input — arguably correct for a frozen confirmatory pipeline) and latent API traps (`replicate=None`, `position=None`, explicit-null config values, `_block_kwargs` mask default) worth hardening only if these helpers gain external callers.
