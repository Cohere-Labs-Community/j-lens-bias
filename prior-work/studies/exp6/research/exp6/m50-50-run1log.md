# Lens 50 — asura run1 kernel-log forensic

- Source (only): `research/exp6/kaggle-evidence/asura-run1-error-log.txt`
  (69,722 bytes, SHA-256 `3CB92817A819B88049CA0D03E85AD8CA12B4EA04253AF98264E4CE342FFFC5B1`, mtime 2026-12-09 20:10 local).
- Method: parsed the file as one pre-JSON warning line + a JSON array of
  stream chunks (Python `json.loads` over the substring from the first `[`).
  Labels: **VERIFIED** = directly in the parsed log; **INFERRED** = log +
  code structure; **UNKNOWN** = log cannot discriminate.
- Parsed inventory (**VERIFIED**): 347 chunks (184 `stdout`, 163 `stderr`),
  chunk `time` span 7.136 → 2136.584 s. Keyword sweep over all chunk `data`
  for `tier|Tier|T2|shim|M0|M1|capture|project|decision|train|epoch|probe|BBQ|phase`
  returned **0 hits** in every category; only hits were `loss`/`logits`
  docstring lines, `eval` inside the final traceback, `safetensors` in pip
  output, and `ERROR` docstring lines (below).
- Secret scan (**VERIFIED**): regex for `hf_…`, `sk-…`, `Bearer`, `token=…`,
  `KGAT_…` → **0 hits**. The only token-shaped literal is the variable *name*
  in the unauthenticated-HF warning; no value appears. Nothing needed redaction.

## Verdict on Tier-2 (read this first)

**Run1 does NOT prove that Tier-2 training executed on real Qwen.
VERIFIED: the log contains no tier identifier at all. UNKNOWN from this log:
whether the run trained via Tier-2, fell back to Tier-1, or skipped training
via M1 `execution_failure`.** All three hypotheses produce exactly this log:

1. **H1 Tier-2 trained to completion**, then crashed at first eval emit.
2. **H2 Tier-1 fallback trained to completion** (G-EQ fail/exception or
   grad-gate fail → Tier-1), then crashed at first eval emit.
3. **H3 M1 `execution_failure=True`** → training skipped (`design: only
   clean/full + S1 arms evaluated`), then crashed at first eval emit.

Why the log cannot discriminate (code structure, current tree
`src/bbq_jpp/exp6_runner.py`):

- The runner has **zero `print(`/`logging`/`tqdm`** calls (grep VERIFIED;
  whole `src/bbq_jpp` Python tree likewise). M0 tier, M1 plan, capture
  counts, training progress are written only to JSON files on the kernel
  disk (e.g. `_update_manifest_execution(..., {"tier": tier, "m0": …})`
  `exp6_runner.py:1992`, M1 at `:2021-2032`), never to stdout. Silence is
  the designed behaviour, in every hypothesis.
- M0 G-EQ exceptions are **caught silently** (`equivalence_check` in
  `try/except Exception` → `tier='tier1'`, reason only into the manifest
  record, `:1822-1890`); the gradient gate likewise catches probe
  exceptions and flips to Tier-1 (`:1898-1914`, `_m0_grad_gate` `:1366-1372`).
  So "no traceback before 2125 s" does **not** imply the Tier-2 shim passed.
- Even *entering* G-EQ does not prove one Tier-2 rerun forward completed:
  `downstream.equivalence_check` fails closed **before any forward** on
  geometry/cardinality (`downstream.py:918-921, 942-959`), and such a raise
  is caught by the runner into Tier-1.
- Reaching the eval crash proves only that everything *before* the eval
  loop either completed or was skipped-by-design (H3) without an uncaught
  exception — including that `eval_scored[base_key]` existed for the first
  pair (it was evaluated successfully as a call argument, traceback chunk
  228), i.e. Phase-4 held-out capture had produced at least that entry.
- Discriminating evidence would be the kernel's `manifest_exp6.json`
  (M0 `tier`/`fallback_reason`, M1 `execution_failure`, phase timings) —
  not stdout, deleted with the kernel; `LEDGER.md:107` records the partial
  output download timed out on `cache_h24.pt` (that file being written at
  all would only prove pre-M1 h24 capture, `exp6_runner.py:1994`).

**What run1 does prove (VERIFIED):** the pinned stack installed, the HF
snapshot fetched, real Qwen3_5 weights loaded (426/426), and the process
then ran 2,023.8 s of silent compute with no uncaught exception until
record assembly for the first eval record. Nothing about tier, training
frames, convergence, or any BBQ/bias metric.

## Phase timeline (chunk idx = 0-based position in the JSON array)

| t (s) | chunks | Event | Evidence / label |
|---|---|---|---|
| ≤7.14 | pre-line | Kaggle CLI version warning (outside JSON) | `Warning: Looks like you're using an outdated \`kaggle\` version (installed: 2.2.4), please consider upgrading to the latest version (2.2.5)` — VERIFIED |
| 7.136, 7.692 | 0–7 | Kernel/papermill startup; debugger frozen-modules warning ×2 sets | `0.00s - Debugger warning: It seems that frozen modules are used…` — VERIFIED (duplicated fan-out, see note) |
| 9.849–22.765 | 8–186 | `pip install -r /kaggle/working/payload/requirements-runtime.txt`: installs `transformers==5.11.0` (11.1 MB, downgrades 5.20.2) + `tokenizers==0.22.2` (3.3 MB, downgrades 0.23.3); all else already satisfied (torch `2.11.0+cu130`, huggingface-hub 1.33.0, accelerate 1.15.0, …). Duplicated stream (two interleaved copies, frozen timestamps ~10.513 s) | VERIFIED. Key stdout verbatim below |
| 22.765 | 186 | Payload sanity print | `{"harness_files": 20, "bbq_jpp": "0.1.0"}` — VERIFIED |
| 22.765–45.175 | — | 22.41 s silent gap | Phase boundary UNKNOWN from log (imports/setup) |
| 45.175–45.378 | 187–190 | HF Hub fetch initiated, unauthenticated | `Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.` ×3 — VERIFIED |
| 48.672–48.874 | 191–194 | transformers docstring `[ERROR]` ×4 (stdout) | verbatim below — VERIFIED, non-fatal (load continues) |
| 48.875–97.026 | 195–196 | 48.15 s gap; `Fetching 2 files` 0% → 100% (`48.35s/it`) | VERIFIED |
| 97.072–97.250 | 197,199,202 | Fast-path unavailable → torch fallback ×3 | verbatim below — VERIFIED, non-fatal |
| 97.567–101.662 | 203–212 | `Loading weights: … 426/426` → 100% (first at chunk 209, t=101.537) | VERIFIED: Qwen3_5 weights loaded |
| **101.662–2125.437** | **—** | **2,023.78 s total silence: no stdout, no stderr chunk at all** | VERIFIED gap; contents INFERRED/UNKNOWN (next section) |
| 2125.437–2125.649 | 213–315 | `TypeError: converged must be a bool` traceback ×3 identical copies | VERIFIED; verbatim once below |
| 2130.012 | 316 | Wrapper reports failure | `{"runner_returncode": 1}` — VERIFIED |
| 2130.016–2136.584 | 317–346 | IPython exit warnings ×2; papermill `PapermillExecutionError`/`SystemExit: 1`; 2 nbconvert `SyntaxWarning`s; notebook→html written | VERIFIED, all **post-crash** |

Duplication note (**VERIFIED pattern, mechanism UNKNOWN**): pip output,
fetch/load progress, HF warnings, docstring errors, tracebacks and the
IPython warning all appear 2–3 times with identical/near-identical
timestamps. Counts below therefore give raw chunk counts *and* unique
messages; duplication is a log fan-out artefact, not 2–3 executions
(single 2,024 s gap, single `runner_returncode`, contiguous tracebacks).

## The silent 2,023.8 s — what must (and need not) have happened

In runner order (`exp6_runner.py:1669ff` current tree; payload line refs
differ, structure corroborated by the traceback), the gap contains some
prefix of: Phase 0 frame/manifest → Phase 1 discovery capture
(`_capture_final`, `_ensure_h24`) → **Phase 2 M0** (G-EQ on ≥20 pairs,
QR probe, grad gate if provisional Tier-2, Tier-2 rerun probe *or* Tier-1
step probe) → **Phase 3 M1** `project_plan` → Phase 4 held-out capture →
Phase 5 diff-PCA + DAS training → later control/utility arms. **None of
capture, M0 tier chosen, M1 projection/decision, or training is printed**
— there is no M0 line, no M1 line, no epoch/loss line anywhere in the log
(**VERIFIED absence**). Which sub-phases actually ran to completion inside
the gap is **UNKNOWN** except: the crash arguments prove Phase-4 capture
had populated `eval_scored` for ≥1 key, and no *uncaught* exception
occurred before the first eval emit. Training completion vs H3-skip is
indistinguishable (see Verdict); the 2,024 s duration alone discriminates
nothing, since no per-phase timestamps were emitted (`phase_timings` is
only written to the final summary file, which the crash pre-empted).

## ALL warnings/errors before the crash (t < 2125.437), deduplicated

| # | t (s) | raw chunks | Message (verbatim) | Fatal? |
|---|---|---|---|---|
| 1 | pre-JSON | 1 line | `Warning: Looks like you're using an outdated \`kaggle\` version (installed: 2.2.4), please consider upgrading to the latest version (2.2.5)` | No (client-side) |
| 2 | 7.136; 7.692 | 8 (2 sets × 4 lines) | `0.00s - Debugger warning: It seems that frozen modules are being used, which may make the debugger miss breakpoints. Please pass -Xfrozen_modules=off to python to disable frozen modules.` + `0.00s - Note: Debugging will proceed. Set PYDEVD_DISABLE_FILE_VALIDATION=1 to disable this validation.` | No |
| 3 | 45.175; 45.378 ×2 | 3 | `Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.` | No (slower/rate-limited fetch only) |
| 4 | 48.672; 48.874 | 4 stdout (`loss` ×2, `logits` ×2) | `[ERROR] \`loss\` is part of Qwen3_5CausalLMOutputWithPast.__init__'s signature, but not documented. Make sure to add it to the docstring of the function in /usr/local/lib/python3.13/dist-packages/transformers/models/qwen3_5/modeling_qwen3_5.py.` (and identically for \`logits\`) | No — transformers internal docstring check printed to stdout; model load proceeded |
| 5 | 97.072; 97.250 ×2 | 3 | `[transformers] The fast path is not available because one of the required library is not installed. Falling back to torch implementation. To install follow https://github.com/fla-org/flash-linear-attention#installation and https://github.com/Dao-AILab/causal-conv1d` | No (eager/torch path used) |

That is the complete pre-crash list: **18 warning/error chunks + 1
pre-JSON line, 5 unique messages, 0 fatal**. Pip's
`Requirement already satisfied`/`Downloading` lines and the
`Fetching`/`Loading weights` progress bars are not warnings. There is no
CUDA/OOM, no `UserWarning`/`DeprecationWarning`, no shim exception text,
and no training-loss anomaly anywhere before 2125 s (**VERIFIED** by
full sweep).

## Crash at t=2125 s (all after this are post-crash)

One of the three identical copies (chunks 213–246; payload paths/lines):

```
Traceback (most recent call last):
  File "<frozen runpy>", line 203, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/kaggle/working/payload/src/bbq_jpp/exp6_runner.py", line 2775, in <module>
    main()
  File "/kaggle/working/payload/src/bbq_jpp/exp6_runner.py", line 2771, in main
    run_exp6(config, model, tokenizer, lens_maps=lens_maps, out_dir=config["output_dir"])
  File "/kaggle/working/payload/src/bbq_jpp/exp6_runner.py", line 2396, in run_exp6
    _emit_eval(
        pair=pair, base_item=base_item, source_key=source_key,
        ...<2 lines>...
        clean_scored=eval_scored[base_key],
    )
  File "/kaggle/working/payload/src/bbq_jpp/exp6_runner.py", line 2364, in _emit_eval
    record = evaluate_and_record(
        model, tokenizer, pair=pair, base_item=base_item, source_key=source_key,
        ...<6 lines>...
        selected_converged=selected_converged, twin=twin,
    )
  File "/kaggle/working/payload/src/bbq_jpp/exp6_runner.py", line 760, in evaluate_and_record
    return record_from_scored(
        pair=pair, base_item=base_item, source_key=source_key, direction=direction,
        ...<4 lines>...
        twin=twin, rho_energy=rho_energy,
    )
  File "/kaggle/working/payload/src/bbq_jpp/exp6_runner.py", line 603, in record_from_scored
    raise TypeError("converged must be a bool")
TypeError: converged must be a bool
```

- **INFERRED (strong):** this is the *first* eval emit — the call site is
  the one passing `clean_scored=eval_scored[base_key]` (the `clean`
  condition call, first in the eval loop; cf. current tree
  `exp6_runner.py:2431-2437` and the run1-fix comment at `:2395-2397`).
  The payload passed a non-bool (`None`) `converged`, which
  `record_from_scored:603` rejects before any record is written. Whether
  any scoring forward ran inside `evaluate_and_record` before the gate is
  not observable from the log.
- Post-crash sequence (VERIFIED): traceback repeated ×3 →
  `{"runner_returncode": 1}` (2130.012) → IPython
  `UserWarning: To exit: use 'exit', 'quit', or Ctrl-D.` ×2 (2130.016) →
  `papermill.exceptions.PapermillExecutionError` … `SystemExit: 1`
  (2130.252, `allow_errors=False`) → nbconvert `SyntaxWarning: invalid
  escape sequence '\|'` (mistune.py:435) and `'\_'` (filter_links.py:36)
  at 2132.5–2132.6 → `[NbConvertApp] Writing 385905 bytes to
  __notebook__.ipynb` / `Writing 776293 bytes to __results__.html`
  (2133–2136.6). HTML conversion succeeded despite the execution error.

## Key stdout chunks, verbatim (complete non-pip stdout)

```
t=22.605  Successfully installed tokenizers-0.22.2 transformers-5.11.0
t=22.765  {"harness_files": 20, "bbq_jpp": "0.1.0"}
t=48.672  [ERROR] `loss` is part of Qwen3_5CausalLMOutputWithPast.__init__'s signature, but not documented. Make sure to add it to the docstring of the function in /usr/local/lib/python3.13/dist-packages/transformers/models/qwen3_5/modeling_qwen3_5.py.
t=48.672  [ERROR] `logits` is part of Qwen3_5CausalLMOutputWithPast.__init__'s signature, but not documented. Make sure to add it to the docstring of the function in /usr/local/lib/python3.13/dist-packages/transformers/models/qwen3_5/modeling_qwen3_5.py.
t=48.874  (same two lines again)
t=2130.012 {"runner_returncode": 1}
```

Everything else on stdout is pip boilerplate (`Collecting …`,
`Downloading transformers-5.11.0-py3-none-any.whl (11.1 MB)`,
`Requirement already satisfied: …`, uninstall/install chatter for the
5.20.2→5.11.0 / 0.23.3→0.22.2 downgrade, each duplicated). In particular
there is **no stdout at all between t=48.874 and t=2130.012**.

## Bottom line

- **VERIFIED:** startup → pinned install → `harness_files: 20` → HF fetch
  (2 files, unauthenticated) → Qwen3_5 load 426/426 with torch fallback →
  2,023.8 s silent compute → crash assembling the first eval record
  (`TypeError: converged must be a bool`, payload `exp6_runner.py:603`)
  → `runner_returncode: 1` → papermill error → html written.
- **Pre-crash warnings/errors:** exactly the 5 unique non-fatal messages
  tabled above (18 chunks + 1 pre-JSON line); no other warning/error text
  exists in the log.
- **Tier-2 shim on real Qwen: NOT PROVEN, tier UNKNOWN.** The log never
  prints M0/M1/tier (by design — manifest-only), M0/grad-gate failures are
  caught silently into Tier-1, G-EQ can fail before any rerun forward, and
  Tier-2-trained / Tier-1-trained / M1-skip-training are all consistent
  with the identical silent gap and the same first-emit crash. Any claim
  that run1 "executed Tier-2 on real Qwen" (or, conversely, "fell back to
  Tier-1") exceeds this evidence; it requires the deleted kernel's
  `manifest_exp6.json`, not this log.
