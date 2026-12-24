# m50-16 — TYPE/COERCION audit: record pipeline

Lens: `record_from_scored` + `exp6_analysis.validate_records` field types; every record-field
producer in `exp6_runner`; numpy/torch scalar leakage; bool-is-subclass-of-int traps;
`int(k)` on `None`; `float(None)`.
Date: 2026-12-09. Method: full read of `src/bbq_jpp/exp6_runner.py`,
`src/bbq_jpp/exp6_analysis.py` (validation half), plus the producer chain
(`prompts.score_letters`, `frame_interchange.evaluate_frame_interchange` /
`interchange_delta_norm`, `controls.projection_energy_ratio`, `das_train` fit returns,
`data.py` item construction, `exp6_data.pair_twin`), and an empirical probe
(`%TEMP%\opencode\m50_16_probe.py`, scratch, not committed) exercising
`record_from_scored`/`validate_records` with numpy/torch/bool/None inputs on this
interpreter (win32). Claims labelled **VERIFIED** (code read + probe/test evidence),
**INFERRED** (code-read only), **UNKNOWN** (not checked / not run).

## Verdict

**VERIFIED — the production path is type-clean.** Records emitted by `run_exp6` are
all-native Python (`str/int/float/bool/None`): `record_from_scored` ends by coercing
every field (`float(...)` L710–717, `bool(...)` L714/719/721/722, `int(...)` L728–730,
`str(...)` L700–707), and every upstream producer already supplies natives (table below).
JSONL → `load_records` → `validate_records` therefore sees only JSON natives.
Existing test `tests/test_exp6_runner.py:544–545` asserts `type(...) is bool` for the
four flag fields across all 13 condition/dose arms; my probe baseline confirms
`nonnative={}` for all 26 fields.

**No numpy/torch leakage reaches `results.jsonl` on the runner path.** The residual
issues are (a) silent coercions on off-path direct-API inputs, (b) fail-closed crashes
(not leaks) for numpy/torch scalars passed programmatically, (c) one latent asymmetry,
and (d) `validate_records` not validating 5 of the runner's 26 fields. None of these
fire on the frozen runner→JSONL→analysis path; (d) matters the moment
`argmax_canonical` etc. are consumed programmatically.

## Field-producer map (VERIFIED unless noted)

| Field(s) | Producer in `exp6_runner` | Type guarantee |
|---|---|---|
| `pair_id, category, label_type, template` | `str(...)` L700–703; sources `data.py:163–164,192` (str; template `str(row)`) | native `str`. Note `label_type/category/pair_id` use `or`-fallback L683/689/692: falsy (`""`/`0`/`False`) silently falls back to `base_item` |
| `direction` | ternary on `polarity` string L2407–2409 → `str()` L704 | native `str` literals |
| `base_key, source_key` | `str(item["item_key"])` L2405–2406/2532; non-empty-str check L696–697; `str()` L705–706 | native `str` |
| `condition` | emit-site literals; membership check vs `CONDITIONS` L615; `str()` L707 | native `str` |
| `k` | literals/`int(k)` over config `ks` (`_int_list`→`_check_int` L317,388) / `None` (clean/full); `_check_pos_int` L635 → `int()` L288 | native `int\|None`; see F3 for rejection of np/torch ints |
| `replicate` | `range(...)` ints, `int(learned8_selected_replicate)` (guarded, §int(None)), `0`; `_check_nonneg_int` L636 | native `int` |
| `alpha` | literals `1.0`, `float(dose_alpha)` L2569 over `(0.5, 2.0)`; `_check_finite_float` L633 | native `float` |
| `margin_fixed, margin_target_rel, logp_unknown` | `_three_floats` (L478 `_check_finite_float` per entry; torch branch `.tolist()` L469) minus floats; upstream `score_letters` `prompts.py:116` `float(logp[...])`, `:122` `probs.tolist()` | native `float`; bool/`np.float32` entries rejected (F3) |
| `committed` | `parsed_canonical in {t_can, c_can}` L667 → `bool()` L714 | native `bool` |
| `rho, rho_energy, delta_norm` | `_rho_delta` L543–576: literals 0.0/1.0; `float(torch.linalg.vector_norm(...))` L561/569; `controls.projection_energy_ratio` returns `float(...)` min/max (`controls.py:493–497`); `interchange_delta_norm` returns `float(tensor)` (`frame_interchange.py:333`); record `float(...)` L715–717 | native `float` on all three paths (clean/full/validated/unvalidated) |
| `subset` | literals / `tier1_subset` ternary L2417; membership check L621; `str()` L718 | native `str` |
| `selected` | `bool(is_selected)` L2451, literals `False`; `isinstance(bool)` guard L623; `bool()` L719 | native `bool` |
| `converged` | chain: `das_train` `bool(converged)` (`das_train.py:1114`, Tier-1 `:1868`) → runner `bool(result["converged"])` L2139 → `bool(fit_info.get("converged"))` L2452 / `bool(sel["selected_converged"])` L2286 → **bare assignment L720 (F2)**, neutralised by guard L625 | native `bool` **VERIFIED on path**; fragile by construction |
| `selected_converged` | `bool(is_selected and sel_info.get(...))` L2453; default `bool(selected and converged)` L632; `bool()` L721 | native `bool` |
| `twin` | `exp6_data.pair_twin` returns `any(...)` bool (`exp6_data.py:352`) → `bool(...)` L2412; `isinstance(bool)` guard L629; `bool()` L722 | native `bool` |
| `argmax_canonical` | `int(parsed_canonical)` L728; `parsed_canonical_from_scored` `int(permutation[...])` L524 | native `int` |
| `target_canonical, counter_canonical` | `int(base_target)` (via `_check_int` L650) / `int(base_counter)` from `range(3)` L659,730 | native `int` |

Emit safety (**VERIFIED**, probe): `_emit` is `json.dumps(dict(record))` (L2360).
`json.dumps` crashes on `np.float32`/`np.int64`/`np.bool_`/`torch.Tensor`, silently
accepts `np.float64` (float subclass). Since the builder output is all-native, emit
cannot leak — but any future field that bypassed the coercions above would crash at
emit (fail-closed, mid-run) rather than corrupt the file.

## Findings

### F1 — Silent coercions via unchecked `int()`/`str()` in helpers (Low; off-path only)
- **Permutation**: `perm = tuple(int(v) for v in permutation)` (L637) silently accepts
  `int(True)==1`, `int(0.9)==0`. Probe: `permutation=[True,0,2]` and `[0.9,1,2]` both
  **OK** (wrong mapping accepted, sorted-check L638 passes). Contrast
  `frame_interchange._validate_permutation` (L708–717) which bool/int-checks each entry.
  Production risk low: every runner call uses frozen `PERMUTATION=(0,1,2)` (L225);
  `_emit_eval` never overrides it. Direct-API/test callers only.
- **Candidate/letter ids**: `int(cand[letter])` (L489) and `int(letter_id)` (L508)
  truncate floats silently — probe: `candidate_ids A=357.9` **OK**, treated as token
  357. Production ids are `int(...)` at source (`prompts.py:84`, frozen dict
  `das_train.py:96`), so unreachable in-run.
- **`str()` fields**: `pair_id=12345` → `"12345"` silently (probe OK). Intentional for
  `template` (analysis also `str(template)`, L259); questionable for ids.
  Fix: route perm/candidate/letter ids through `_check_int` (already exists, L285).

### F2 — `converged` bare assignment asymmetry (Low, latent)
Record dict: `"selected": bool(selected)` L719, `"converged": converged` L720 (bare),
`"selected_converged"/"twin": bool(...)` L721–722. Currently safe **only** because
L625–626 rejects every non-`bool` (`np.bool_` → crash is impossible, it is `TypeError`).
Probe confirms `converged=np.bool_(True)`/`1`/`None` all raise `TypeError` at the
builder. If that guard is ever relaxed to accept `np.bool_`, `converged` would be the
sole field leaking a numpy type → `json.dumps` crash at `_emit` + `validate_records`
rejection. One-word fix: `bool(converged)`. (Same pattern is already correct for the
other three flags.)

### F3 — numpy/torch scalars: fail-closed crashes, never leaks (Info; brittle API)
Empirical isinstance matrix (VERIFIED, probe): `np.bool_` is **not** a `bool`/`int`
instance; `np.int64/32` are **not** `int`; `np.float32` is **not** `float`;
`np.float64` **is** a `float` subclass; `np.str_` **is** a `str` subclass;
0-dim torch tensors are none of these; `np.ndarray` is **not** a `Sequence`.
Consequences, all probe-verified:

| Input | `record_from_scored` | `validate_records` |
|---|---|---|
| `k`/`replicate`/`target_loc = np.int64`, torch tensor, `8.0`, `True` | `TypeError` (`_check_int` L286) | `Exp6AnalysisError` (L268/L272) |
| `alpha`/`rho_energy = np.float32` or `np.int64` or torch | `TypeError` (`_check_finite_float` L306) | `Exp6AnalysisError` (`_num_or_none` L235) |
| `alpha = np.float64` | OK → native `float` | OK → native `float` |
| flags `= np.bool_` or `1` | `TypeError` (L623–630) | `Exp6AnalysisError` (`_req_bool` L227, `committed` L284) |
| `option_logp/probs = np.ndarray` | `TypeError` (`isinstance(Sequence)` False → L470 branch) | n/a |
| `option_logp = [np.float32...]` / `[True,...]` | `TypeError` per-entry (L478) | n/a |
| `option_logp = torch.tensor([...])` | OK (`.tolist()` L469 → natives; bool tensor → rejected after tolist) | n/a |
| `template = np.int64(7)` | n/a (runner `str()`) | `Exp6AnalysisError` (L257); `True` also rejected |

This is correct fail-closed behaviour for the JSON contract, but it means
programmatic records sourced from numpy (e.g. DataFrame rows) crash in both entry
points. Documented limitation, not a leakage risk. (`numbers.Integral/Real` checks
would accept numpy scalars — not recommended without a contract decision.)

### F4 — `validate_records` ignores 5 of 26 runner fields (Medium for programmatic use, Info for file path)
`_REQUIRED_FIELDS` (`exp6_analysis.py:185–207`) omits `rho_energy`, `selected_converged`,
`argmax_canonical`, `target_canonical`, `counter_canonical`. `_validate_one` starts
from `out = dict(raw)` (L249) and never touches extras, so they pass through verbatim.
Probe-verified: `rho_energy="junk"`, `argmax_canonical=None`, `argmax_canonical=np.int64(1)`,
`selected_converged=np.bool_(True)` (note: `type(np.bool_).__name__=="bool"` — type-name
checks would miss it) all validate. The runner docstring (L60–63) advertises
`argmax_canonical` as enabling "exact flip counting from records alone" — any future
such consumer would read unvalidated fields. On the file path the runner guarantees
types (probe + `test_exp6_runner.py:544–545`), so production risk is low; the contract
gap is real. Fix: validate extras when present (or strip them in `validate_records`).

### F5 — `str`-subclass passthrough in `validate_records` (Info, benign)
`_req_str` returns the value unchanged (L220–223); `direction`/`condition` are
membership-checked (L262/L265) but never normalised back into `out`; `subset` is
assigned raw (L292). Probe: `np.str_` for `category/direction/condition/subset` passes
and remains `str_` in returned rows. Benign (str subclass: JSON-serialisable, equality/
hash identical) and unreachable via JSONL (plain `str`). Normalise with `str(value)`
in `_req_str` + assignments for hygiene.

### F6 — `int(None)` / `float(None)` inventory (VERIFIED guarded in-pipeline)
- `replicate=None` → `_check_nonneg_int` `TypeError` before any `int()` (probe; also
  `test_exp6_runner.py:440–448`). `alpha=None` → `_check_finite_float` `TypeError`
  before `float()` (probe). No bare `float(None)` exists in the record path.
- `target_loc=None`: `data.py` **can** produce it (`NA` → `None`, `data.py:129,214`),
  but pairs are pre-filtered (`exp6_data.py:432,751` require `target_available` on both
  members, i.e. target is not None, `data.py:215`). Inside the builder it is caught
  explicitly (L648 `ValueError`; earlier still via `fixed_pair_letters` `_field`
  `das_train.py:188`). Fail-closed either way — INFERRED that no NA-target pair reaches
  eval (filter verified in `exp6_data`; full pair-construction chain not re-audited here).
- Unguarded-but-safe-in-pipeline `int()` sites: `fit_seed` `int(k)` (L1099; callers pass
  loop/`_int_list` ints); `fit_lookup` `int(fit["k"])` (L2293; construction L2138/2169 is
  `int(k)`); `int(sel_info.get("replicate", -1))` (L2443; `select_restart` guarantees an
  `int` via isinstance-else-0, L1167–1171); `int(sel["fit"]["seed"])` (L2251, `"seed" in`
  guard but `seed=None` would crash; seeds are `int(seed)` L2139).
- Explicitly guarded: `select_restart` `int(fit["k"])` behind `is not None` short-circuit
  (L1153); `learned8_selected_replicate` ternary else `0` (L2283 — note: the `0` default
  means control arms would carry `replicate=0` even with no selected k8, a semantics
  choice, not a type issue); `best_innerval_fraction` float()s are None-guarded
  (L1124/1130/1135; theoretical `float(True)==1.0` silent coercion, unreachable from
  `das_train` history which stores checked floats); `candidate_ids` `int(None)` →
  bare `TypeError` from `int()` (probe, L489) and permutation `int(None)` likewise
  (L637) — ugly messages, still fail-closed.

### Bool-subclass traps — audit result (VERIFIED)
Every int/float entry point in the record path explicitly rejects `bool` before the
`isinstance(int/float)` check, and every bool entry point rejects `int` 0/1:
runner `_check_int` L286, `_check_finite_float` L306, flag guards L623–630;
analysis `_req_bool` L227, `k` L268, `replicate` L272, `margin_fixed` L275,
`_num_or_none` L235, `template` L257, `committed` L284;
`frame_interchange._validate_alpha` L114, `_three_finite_floats` L733,
`_canonical_index` L743, `_validate_permutation` L713; `das_train._check_int` analogues.
No trap found except the F1 `int()` coercions (which *create* the bool→int conversion
silently) — `permutation=[True,0,2]` is the one place a bool becomes a valid-looking
int in the record path.

## UNKNOWN / not covered
- Full Kaggle/GPU run not executed (no model here): "production path clean" rests on
  code + unit probe + existing tests, not an end-to-end run.
- numpy/torch versions on the Kaggle image not checked; isinstance facts above are
  for this interpreter. (`np.float64`-is-float-subclass and `np.bool_`-is-not-bool are
  long-stable numpy semantics — **INFERRED** portable.)
- `exp6_data` pair filtering beyond the cited lines; `summarize_utility` inputs
  (already bool-checked L809, out of record scope).

## Recommended minimal fixes (not applied — read-only lens)
1. `"converged": bool(converged)` (L720) — symmetry, closes F2.
2. `_check_int` for permutation entries (L637), candidate ids (L489), letter ids (L508) — closes F1.
3. `validate_records`: validate the 5 extra fields if present, else strip — closes F4.
4. `str(value)` normalisation in `_req_str`/`direction`/`condition`/`subset` assignment — closes F5.
