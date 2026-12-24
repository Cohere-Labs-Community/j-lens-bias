# FINAL AUDIT lens 45 — test_downstream.py + test_das_train.py fidelity

Date: 2026-12-12. HEAD: `6d5eb44`. Scope: `tests/test_downstream.py` (46 tests),
`tests/test_das_train.py` (85 tests) — real-hybrid probes, padded equivalence,
NaN-grad regression coverage post-F9 (grad gate, `grad_gate_pass`) / post-F15
(padded Tier-2 batching, commits `8149db9` + `f9c4355`). Read-only audit; no
source modified (pre-existing dirty `reports/` files untouched).

## Run evidence (VERIFIED)

- `python -m pytest tests/test_downstream.py tests/test_das_train.py -v -rs
  --tb=short -q` → **131 passed, 0 failed, 0 skipped** (1241.04 s). 131 =
  46 downstream + 85 das_train (AST count agrees with collected count, so the
  denominator is exact). `-q` overrode `-v` (dots only); `-rs` moot with 0 skips.
  Wrapper exit code 1 is PowerShell's stderr handling of the langsmith/pydantic
  UserWarning (INFERRED); pytest's own summary line is unambiguous.
- A targeted 7-test rerun (3 real probes + 2 l2norm spies + 2 padded toy) was
  cancelled twice by server restarts and not repeated; per-probe execution is
  instead established by the full run: 131 collected = 131 passed ⇒ every real
  probe ran and passed locally (a skip would appear in the summary and as `s`).
- Local env (VERIFIED by import): torch `2.10.0+cpu`, transformers `5.12.1`,
  `is_fast_path_available=False`. FLA is absent: `chunk_gated_delta_rule` is
  `None` via the import guard (site-packages `modeling_qwen3_5.py:73-75`),
  `is_fast_path_available` is False (ibid. :217-218), and the GDN instance
  falls back to `torch_chunk_gated_delta_rule` (ibid. :422). Hence the probes'
  skip predicate (`test_downstream.py:1008-1013` and twins) is false locally —
  the python-`l2norm` torch path genuinely executed. Repo pins
  `transformers==5.11.0` (`requirements.txt:2`, `pyproject.toml:12`) ≠ tested
  `5.12.1`: pin is stale vs env (LOW). Kaggle runner's transformers/FLA status
  is UNKNOWN from these two files (no `fla` in requirements/scripts/config).

## Real-hybrid probes — VERIFIED present and passing (downstream only)

Three real-class probes exist, all in `test_downstream.py`, all tiny
4-layer `Qwen3_5ForCausalLM` ([linear, full, linear, full], hidden 64, fp16,
eager), edit at layer 1 so downstream = GDN + full-attention:

1. NaN regression (`:994-1110`): unpatched native forward gives finite margin
   but non-finite edited-row grad; patched gives finite non-zero grad; Tier-2
   rerun matches patched Tier-1 (margin ≤2e-3, grad cos >0.99, rel <0.05,
   `grad_gate_pass` True); `modeling.l2norm` restored; hooks removed.
2. Batched equal-T (`:1396-1497`): B=3, T=8; batched vs per-item margins
   ≤1e-3 (`_batched_gains`, `:1132-1136`), grads cos >0.999 / rel <0.05, finite.
3. Padded variable-T (`:1810-1924`): T=[5,8,6,8]; exactly one padded block
   loop (hook counts `:1919`), margins/grads match per-item, finite.

Limits (LOW, INFERRED): single seed (`manual_seed(0)`, ids seed 100), T≤8,
64-dim/4-layer vs production 31-layer/layer-24 — class-level fidelity (real
blocks, kwargs, masks, `l2norm`), not scale-level. Probe bases are synthetic
(captured base + small noise `:1462-1468`; truncated rows `:1878-1884`), but
both compared paths consume identical inputs, so equivalence validity is
unaffected; real-prompt capture fidelity is not exercised.

`test_das_train.py` has **zero** real-hybrid probes: analytic toy downstream
(`edited_rows @ w`) and `_Tier1ToyModel` zero-embed scale blocks (`:652-676`).

## Padded equivalence (F15) — VERIFIED in downstream; delegation-only in das_train

Downstream toy padded hybrid (`:1597-1607`) combines mask-zeroing causal
recurrence (`BatchedLinearRecurrenceBlock`, `:1583-1594`), full
`[B,1,T,T]` additive-mask attention (`BatchedCausalBlock`, `:1555-1563`) and
RoPE pos-emb. Tests pin: exact causal+key-padding and 2-D padding masks vs an
independent builder (`:1610-1617`, asserted `:1664-1671`); one-loop hook
counts; edited row at each `T_i-1`, zero pads, T=1 edge (`:1690-1717`);
non-vacuous poison test — pad rows carry +8.0 mid-stream (asserted
`:1783-1786`) yet real margins/grads are unchanged vs clean and vs per-item
(`:1765-1807`). These correspond to src guards: zero stack + `index_put` at
own final positions (`downstream.py:1318-1337`), leakage/pad asserts
(`:1342-1348`), padded masks (`:1371-1372`), gather at `T_i-1` (`:1407`).

In `test_das_train.py` padding is never exercised numerically: the batched toy
ignores bases (`:1080`), and the variable-T test (`:1153-1177`) asserts only
that bases pass through as a list with Ts {3,4,5} (as a set — within-call order
vs edited rows is not asserted) and one call per microbatch; microbatch
trajectory equivalence is verified vs the analytic fn (`:1329`, `:1414`).
The composition `train_das → real rerun_fixed_margins_batched` is tested in
neither file (runner binds it via fake, `test_exp6_runner.py:1524`). Residual
risk LOW (single-loop list construction, `das_train.py:1308-1318`), but it is
INFERRED, not verified, within this lens.

## NaN-grad regression (F9 + A04-01) — VERIFIED core; train-loop level is indirect

- F9 grad gate: unit boundaries + fail-closed on NaN/inf/bool/None
  (`:947-967`), end-to-end 10×-scale probe (cos passes, rel≈0.9, gate False,
  `:970-991`), broken-Tier-2 roll probe (cos <0.99, `:855-873`). VERIFIED.
- `fp32_l2norm_context` unit: patch/restore/exception/no-symbol fail-closed,
  math+grad vs manual fp32 (`:897-944`); batched enters exactly once
  (`:1342-1362`); Tier-1 spy in das_train: all 8 forwards enter the real
  context with `modeling.l2norm` swapped, restored after (`test_das_train.py:
  935-971`). VERIFIED — but the Tier-1 toy never calls `l2norm`, so patch
  *efficacy through `train_das_tier1`* on a real GDN is untested; efficacy is
  proven only by the downstream probe (`:994`), which bypasses the train loop.
- Slack at `:1083` (`grad is None or not finite`) is compensated: the paired
  patched branch uses the identical hook/graph and demands a non-None finite
  non-zero grad, so a passed suite implies the unpatched grad was a non-finite
  tensor, not None (VERIFIED by deduction).
- das_train fail-closed guards exist in src (`_assert_basis_grad_flow`,
  `das_train.py:1543-1565`; non-finite batched margins `:1337-1338`) and
  detached-downstream raising is tested (`test_das_train.py:598`, `:1255`)
  — but there is **no NaN-injection test** at train level (no `float("nan")`
  downstream anywhere in the file; only happy-path finite asserts `:229`,
  `:767`), and no direct test of the non-finite-margins raise or of
  `grad_equivalence_check`'s non-finite-grad raise (`downstream.py:1796`).
  Severity MEDIUM-LOW: NaN safety of the production training loops rests on
  composition of three separately-verified pieces (downstream probe + Tier-1
  wrap spy + detached-grad assert), never on one end-to-end real-hybrid
  training test.

## Minor

- Stale header: `test_downstream.py:6-8` still claims real Qwen compatibility
  "UNKNOWN until Kaggle M0", contradicted by the probes at `:994/:1396/:1810`.
  Doc-only (LOW); F15 test commit did not update it.
- Skip hazard (UNKNOWN): if FLA is present in any future env, all 3 real
  probes + l2norm-context tests skip by design and FLA-kernel grad finiteness
  has no local regression. Locally FLA absent (VERIFIED above).

## Verdict

**PASS, no blocking findings.** Denominators exact: 131/131 passed locally
(46 + 85), including 3/3 real-hybrid probes. Padded equivalence and NaN-grad
regression are genuinely covered at the downstream level (toy + poison +
real). Two MEDIUM-LOW/LOW gaps remain: (1) no end-to-end real-hybrid test
through `train_das`/`train_das_tier1` and no NaN-injection test at train level
(detached only); (2) stale header docstring and stale transformers pin.
