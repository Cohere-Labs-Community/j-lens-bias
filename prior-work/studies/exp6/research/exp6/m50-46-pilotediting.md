# Audit lens 46 — pre-existing pilot `editing.py`

**Date:** 2026-12-09 · **HEAD:** `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`
**Scope:** `src/bbq_jpp/editing.py` vs `7caa069`; `_BlockHook` lifecycle in its
Exp 6 subclasses; the `_check_atom_ids` 2-atom bypass in the new hook;
whether Exp 6's random control reuses pilot `RandomHook` semantics.
Read-only audit; no code changed.

## Verdict: PASS WITH MINOR(S)

No BLOCKING or MAJOR finding. The pilot file is unchanged, all Exp 6
subclasses use the inherited lifecycle correctly, the 2-atom bypass is
semantically legitimate (a different input domain with complete replacement
validation), and the Exp 6 random control does **not** inherit pilot
norm-rescaling. Two minors below, neither affecting a measurement.

## 1. `editing.py` unchanged vs `7caa069` — VERIFIED

- Blob identity: `git rev-parse 7caa069:src/bbq_jpp/editing.py` =
  `git hash-object src/bbq_jpp/editing.py` =
  `eea09445d6b5ba14bfc5747d9facfc17acac2b9a`.
- `git diff --exit-code 7caa069 -- src/bbq_jpp/editing.py` → exit 0, empty.
- `git log --oneline 7caa069..HEAD -- src/bbq_jpp/editing.py` → empty
  (no intervening commit touches it; Exp 6 landed as new files in
  `5a93f76`, and `editing.py` is absent from the `7caa069..HEAD` diffstat).
- Working tree: `git status --short -- src/bbq_jpp/editing.py` → clean.

## 2. `_BlockHook` lifecycle and Exp 6 subclasses — VERIFIED (one MINOR)

Inherited contract (`editing.py:202-330`): the constructor validates
`layer`/`position` (bool rejected), resolves blocks/bounds, initialises
`block_output/calls/norm lists/_handle/_installed`, then **installs
immediately** (`editing.py:207-225`). `install()` is idempotent
(`232-237`); `remove()`/`close` is idempotent (`239-246`);
`__enter__/__exit__` installs/removes and never suppresses (`248-253`);
`_resolve_position` folds one negative offset and bounds-checks
(`256-264`); `_hook` preserves tuple outputs (`266-274`); `_transform`
clones, edits exactly one resolved position, casts back to the block dtype,
and is differentiable through the edited row (`276-292`); `_record`
increments `calls` and appends per-row norms (`297-304`).

No Exp 6 subclass overrides `install/remove/__enter__/__exit__/_hook/
_transform/_resolve_position` (grep over `src/bbq_jpp`: definitions exist
only in `editing.py`). All three Exp 6 subclasses validate and set every
attribute `_edit_vectors` reads **before** `super().__init__`, so a failed
validation never installs a hook (`VERIFIED`):

| Subclass | Pre-install state | `_edit_vectors` | Caller removal |
|---|---|---|---|
| `FrameInterchangeHook` (`frame_interchange.py:341,364-410`) | alpha/full/source finite, frame orthonormal (`389`), then `alpha/frame/source_coords/k/d_model/seed/coords*` set before `super()` (`393-410`) | dim/width/batch checks, fp32 interchange `h+αQ Qᵀ(h_src−h)` (`439`), `_record` (`448`) | `evaluate_frame_interchange` removes in `finally` (`frame_interchange.py:851-855`) |
| `_Tier1TrainHook` (`das_train.py:1380,1403-1416`) | alpha/basis/source-width checks, then `basis/source_final/alpha/d_model` before `super()` | `basis.forward()` undetached per forward, `_record` (`1426-1430`) — gradient reaches the QR basis through `_transform`'s clone+assign | `_tier1_margin` removes in `finally` (`das_train.py:1526-1539`) |
| `_EditedRowLeafHook` (`downstream.py:1068,1091-1101`) | leaf real/floating/finite/`[d]` checks, then `edited_leaf/d_model` before `super()` | returns `leaf.clone()` broadcast (`1113-1116`) so autograd reaches the leaf | `grad_equivalence_check` removes in `finally` (`downstream.py:1290-1300`) |

Caveats, both pre-existing inherited behaviours rather than subclass
defects (**INFERRED** low risk): a subclass raising *after*
`super().__init__` would leak its installed hook — none does (validation is
entirely pre-`super()`); and `_BlockHook` is private (absent from
`editing.__all__`, `editing.py:38-47`) yet imported by three Exp 6 modules
— documented coupling (`frame_interchange.py:20-24`), mitigated by tests.

### MINOR-1: `_EditedRowLeafHook` never calls `_record`

`downstream.py:1103-1116` is the only subclass `_edit_vectors` that omits
`_record`, so its `diagnostics()` permanently reports `calls=0` and empty
norm lists despite firing. **No measurement impact (VERIFIED):** its sole
caller reads only `leaf.grad` after `backward()` (`downstream.py:1301-1302`)
and never touches diagnostics. Fix (optional): call
`self._record(vectors, rows)` before returning.

### INFO: post-install `seed` assignment in the random builder

`build_random_frame_interchange_hook` sets `hook.seed` after construction,
i.e. after install (`frame_interchange.py:522-532`). Only `diagnostics()`
reads `seed` and no forward can intervene in single-threaded use — cosmetic.

## 3. `_check_atom_ids` 2-atom bypass — VERIFIED correct

The pilot guard (`editing.py:110-126`) enforces exactly two non-bool,
non-negative, in-vocabulary token ids; it is called only by `EditHook`
(`editing.py:358`) and the non-tensor path of `treatment_delta_norm`
(`editing.py:190`). The bypass in the new hook is **not** a modification,
monkeypatch, or weakened call — `FrameInterchangeHook` never imports it
(imports are only `HookError, _BlockHook, resolve_blocks`,
`frame_interchange.py:72`), and grep over `src/` shows no Exp 6 caller of
`_check_atom_ids`. That is correct because the domains differ: the guard
constrains *token ids for the pilot two-atom clamp*, whereas the new hook
takes an already-built frame tensor plus a source residual. `_BlockHook`
itself never calls the guard, so "arbitrary k" was never a lifecycle
invariant.

Replacement validation is complete (**VERIFIED**):
`validate_orthonormal_frame` (`frame_interchange.py:154-187`) requires a
real non-bool 2-D finite tensor, `1 ≤ k ≤ d`, optional `d_model` match, and
`max|QᵀQ−I| ≤ 1e-4` (rejects zero/duplicated columns);
`random_orthonormal_frame` (`226-242`) requires positive `k ≤ d` and an int
seed; `FrameInterchangeHook.__init__` additionally requires a tensor frame
when `full=False` and a square/`None` frame when `full=True`
(`373-391`). Rejection happens before install — pinned by
`test_hook_rejects_bad_frame_before_install`
(`tests/test_frame_interchange.py:474-485`, asserts zero registered hooks).

## 4. `RandomHook` semantics NOT reused — VERIFIED

Pilot `RandomHook` (`editing.py:419-504`) is a fixed **k=2**, norm-matched
control: it draws `randn(d,2)` + QR (`450-454`), **adds** the random-frame
projection of `h`, then **rescales that delta to `treatment_norm`**
(`delta / norms * treatment_norm`, `editing.py:476`) and fail-closes if the
match ratio leaves ±10% (`479-483`); `treatment_norm=0` is a special
identity case (`467-471`).

Exp 6 inherits none of that (**VERIFIED**):

- `FrameInterchangeHook` subclasses `_BlockHook` directly
  (`frame_interchange.py:341`); `RandomHook` is not imported, subclassed, or
  instantiated anywhere in `frame_interchange.py`, `controls.py`, or
  `exp6_runner.py` (the only `build_random_hook` caller in `src/` remains
  the pilot `runner.py:278`).
- `build_random_frame_interchange_hook` (`frame_interchange.py:502-532`)
  builds a seeded frame of arbitrary `k` and runs the plain interchange
  `h + αQ Qᵀ(h_src − h)` (`439`) — no `treatment_norm` field, no division by
  the delta norm, no match-ratio gate; the realised norm is exactly the
  formula norm, recorded via `_record` (`445-448`). Its docstring states
  this explicitly (`514-517`).
- The runner's actual random arm never touches `RandomHook` either: frames
  come from `controls.haar_trajectory` (`exp6_runner.py:2322-2325`, emitted
  at `2482-2501`) and flow through `evaluate_and_record` →
  `evaluate_frame_interchange` → `FrameInterchangeHook`
  (`exp6_runner.py:783-787`); `controls.py:9-10` states "No norm rescaling
  anywhere … interchange norm is earned."
- The only reuse is the *generation recipe* (seeded `randn` → reduced QR →
  `sign(diag(R))` canonicalisation), generalised from k=2 to arbitrary k in
  `random_orthonormal_frame` (`frame_interchange.py:226-242`),
  `orthonormalize` (`190-223`), and fp64 `haar_trajectory`
  (`controls.py:161-207`) — frame generation, not edit semantics.
- Pinned by `test_random_hook_same_formula_no_rescaling`
  (`tests/test_frame_interchange.py:456-471`): realised norm equals
  `interchange_delta_norm` of the unrescaled formula.

## Evidence

- `python -m pytest tests/test_frame_interchange.py tests/test_editing.py -q`
  → **57 passed** in 110.45 s (the wrapper's exit code 1 came from a
  Python 3.14/pydantic stderr warning surfaced by PowerShell, not a test
  failure) — **VERIFIED**.
- Git hashes/diff/log as in §1 — **VERIFIED** (re-checked after the test run).
- UNKNOWN: no live-model/GPU forward was exercised in this lens; lifecycle
  claims rest on code inspection plus the tiny-model tests above.
