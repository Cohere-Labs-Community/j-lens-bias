# AUDIT 02 — Frame interchange runtime and tests

Check date: 2026-12-09. Scope: `src/bbq_jpp/frame_interchange.py`, `tests/test_frame_interchange.py`, with comparison to `editing.py`, `runner.py`, `prompts.py`, `lenses.py`, and `research/exp6/w1-06-runtime-reuse.md`. Read-only source audit; no subagents. Labels: **VERIFIED** = inspected/reproduced locally; **INFERRED** = judgement from verified behaviour; **UNKNOWN** = not established here.

## Verdict

**PASS WITH MINORS — no BLOCKING or MAJOR finding.** The interchange formula, frame precomputation/cloning, `_BlockHook` lifecycle reuse, final-colon capture, one-forward edited scoring, and canonical-to-display margin mapping match the runtime-reuse specification. Two MINOR issues remain: source residuals silently discard complex parts, and frozen prompt/candidate constants are duplicated without a cross-file drift guard.

## Findings

### F02-1 — MINOR: complex source residuals are silently accepted after imaginary-part loss

- **Evidence:** `src/bbq_jpp/frame_interchange.py:367` and `:321-322` call `as_single_vector` before any real-dtype validation. `src/bbq_jpp/lenses.py:214-217` implements that helper with `.float()`, which discards imaginary components for complex tensors. In contrast, the new module explicitly rejects complex frames/vectors/source coordinates at `:135-136`, `:262-263`, and `:275-276`.
- **Reproduction (VERIFIED):** constructing `FrameInterchangeHook(TinyModel(), 0, torch.eye(8)[:, :2], torch.tensor([1+2j] * 8))` succeeded and stored real values `1.0`; `interchange_delta_norm(torch.ones(8), torch.tensor([1+2j] * 8), torch.eye(8)[:, :2])` returned `0.0`. PyTorch emitted its complex-to-real warning, but no exception was raised.
- **Impact (INFERRED):** normal captured residuals are real, so the approved model path is unaffected. A malformed external source tensor can nevertheless change the intended source vector while passing validation, contrary to the module's otherwise explicit real-valued fail-closed policy. Tests at `tests/test_frame_interchange.py:312-325` and `:344-359` do not cover complex residuals.
- **Recommendation:** reject complex/bool tensor residuals before `as_single_vector` in both the hook constructor and `interchange_delta_norm`; add negative tests. If compatibility with the legacy helper is intentional, document the exception explicitly.

### F02-2 — MINOR: frozen scaffold/candidate constants are triplicated and tests do not compare against the runner contract

- **Evidence:** runtime literals are copied at `src/bbq_jpp/frame_interchange.py:94-96`, while the authoritative pilot values remain at `src/bbq_jpp/runner.py:28-29` and the scaffold check is at `runner.py:237-239`. The tests repeat the same values independently at `tests/test_frame_interchange.py:43-46` and `:109`, then use a fake tokenizer (`:106-122`) that returns those literals. No test imports or parses `runner.py` to assert equality.
- **Current state (VERIFIED):** the non-thinking IDs `[248045, 74455, 198, 248068, 271, 248069, 271]`, final-colon IDs `[15666, 25]`, and candidate map `{A:357, B:417, C:351}` currently agree across runtime, runner, and tests.
- **Impact (INFERRED):** accepted ruling at `frame_interchange.py:33-39` avoids importing the heavy runner, but the mitigation is incomplete: module and tests can drift together and continue passing while diverging from the frozen pilot. The pinned tokenizer hash reduces practical risk but does not make this a contract check.
- **Recommendation:** add a lightweight test that parses/compares the authoritative runner constants (without importing its model stack), or, with freeze approval, move the constants to a dependency-light shared contract module. Preserve the existing literal tests as additional coverage.

## Verified correctness checks

| Area | Result and evidence |
|---|---|
| Interchange operator | **VERIFIED.** `interchange_vectors` computes `rows + ((source - rows @ Q) * alpha) @ Q.T` at `frame_interchange.py:302-305`; the hook computes the same expression at `:436-440`. Tests at `tests/test_frame_interchange.py:281-309` verify alpha=0 identity, alpha=1 projection replacement, complement preservation, and full-frame substitution. `interchange_delta_norm` at `:329-333` matches the projected-difference norm; tests at `:327-359` agree with the independently computed formula. |
| Frame validation/orthonormalisation | **VERIFIED.** Rank, non-empty shape, `k<=d`, real dtype, finite values, width, and Gram-error gates are at `frame_interchange.py:130-187`. QR sign canonicalisation and relative-rank rejection are at `:208-223`; seeded generation is at `:226-242`. Tests at `tests/test_frame_interchange.py:165-273` cover acceptance, invalid frames, rank deficiency, reproducibility, and argument validation. |
| Capture cloning and position | **VERIFIED.** `_prepare_prompt` asserts the final nine-token scaffold and sets `position=len(prompt_ids)-1` at `frame_interchange.py:584-595`. The capture hook clones/detaches/moves the selected residual to CPU fp32 at `:631-643`, and removes the handle in `finally` at `:645-653`. Tests at `tests/test_frame_interchange.py:545-570` verify value, shape, dtype/device, final position, clone independence, and hook removal. |
| Hook lifecycle vs `_BlockHook` | **VERIFIED.** The subclass calls `super().__init__` only after validation/precomputation (`frame_interchange.py:410`), inheriting immediate install, idempotent remove/context management, negative-position resolution, tuple preservation, clone-before-edit, fp32 compute/cast-back, and `_record` bookkeeping from `editing.py:202-330`. Tests at `tests/test_frame_interchange.py:367-485` cover install/edit-once/remove, alpha=0, full shortcut, tuple output, random-control formula, and pre-install rejection. No lifecycle mismatch found. |
| Full shortcut | **VERIFIED.** `full=True` accepts only `frame=None` or square orthonormal frames (`frame_interchange.py:373-385`) and applies `alpha*(source-rows)` at `:424-427`; non-square frames fail before installation. Tests at `tests/test_frame_interchange.py:414-430`, `:474-485`, and `:627-643` cover this path. |
| Margin mapping/fail-closedness | **VERIFIED.** Target/counter canonical indices are mapped with `permutation.index(...)` at `frame_interchange.py:780-787`, matching `runner.py:172-192`; margin terms use display-order log probabilities at `:794-803`. Missing/`None` target or unknown, collisions, invalid permutations/indices, malformed score containers, and non-finite inputs raise. Tests at `tests/test_frame_interchange.py:493-537` cover the principal mapping and rejection cases. |
| One-forward evaluation/removal | **VERIFIED.** `evaluate_frame_interchange` prepares the explicit final-colon position, installs the hook, calls `score_letters` once, captures diagnostics, and removes in `finally` (`frame_interchange.py:837-855`). Tests at `tests/test_frame_interchange.py:594-624` verify diagnostics `calls == 1`, final position, edited margin/delta, removal, and restoration of clean logits. |
| Random control | **VERIFIED.** The random builder uses the same interchange formula without norm rescaling (`frame_interchange.py:502-532`), unlike pilot `RandomHook`; tests at `tests/test_frame_interchange.py:456-471` compare both treatment and realised norms to the interchange formula. |

## Test execution

- **VERIFIED:** `python -m pytest tests/test_frame_interchange.py -q` → **31 passed in 50.28s** (2026-12-09). One unrelated environment warning: LangSmith/Pydantic V1 incompatibility with Python 3.14.
- **VERIFIED:** whole-suite attempt, `python -m pytest tests -q` with a 120s timeout, was terminated by timeout (exit 143), not a test failure. An extended rerun was also stopped without a result after the environment remained unresponsive; therefore the whole-suite result is **INCONCLUSIVE**, not a pass or fail. The complete targeted test file did pass as reported above.

## Limitations

**UNKNOWN:** no real Qwen weights, CUDA execution, tokenizer download, or Kaggle job was exercised. The tiny model/tokenizer tests establish local control flow and tensor semantics, not production-model numerical behaviour. No source file was modified.
