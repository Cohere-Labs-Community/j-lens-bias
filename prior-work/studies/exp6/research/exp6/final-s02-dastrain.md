# S02 critical review — DAS Tier-2 padded rerun, FP32 l2norm, and microbatch accumulation

**Date:** 2026-12-12  
**Tree reviewed:** `6d5eb44e7fe4632cc971d5cfa6756facc06edeea` (both target source files unmodified)  
**Scope:** `src/bbq_jpp/downstream.py`, `src/bbq_jpp/das_train.py`; adjacent M0 wiring and run-11 raw manifest/training log inspected for evidence. Read-only source audit; no subagents or Kaggle contact.  
**Bottom line:** **No demonstrated BLOCKING defect and no proven silent gradient/margin corruption in the current implementation.** The loss-scaling math is exactly the per-item directed-item mean (apart from floating-point summation order), and the padding construction is structurally sound. There is one **MAJOR evidence gap**: run-11's excellent M0 gradient result certifies the *per-item* Tier-2 rerun, not the padded/microbatched training path that actually produced the fits.

## Findings by severity

| ID | Severity | Finding | Disposition |
|---|---|---|---|
| S02-1 | **MAJOR** | Run-11 M0 gradient G-EQ does not compare the padded batched rerun or accumulated basis gradient used in training against per-item Tier-1 semantics. | Open evidence gap; not a demonstrated numerical bug. |
| S02-2 | MINOR | Documentation says M0 scale-gate runner wiring is “a later step,” although it is now wired and was exercised in run-11. | Documentation drift only. |
| S02-3 | MINOR | The real-class padded test uses a tiny `d=64` hybrid and small edited perturbations; it is useful regression coverage but not a production-scale equivalence certificate. | Retain as regression test; supplement with bounded real-path receipt if available. |

## S02-1 — MAJOR: the decisive optimization path is not the path M0 compares

**VERIFIED evidence.**

- `grad_equivalence_check` computes Tier-2 gradients by calling the **per-item** `rerun_fixed_margin` (`downstream.py:1962-1979`), and Tier-1 gradients by a full-model hooked forward (`:1981-2000`). It never calls `rerun_fixed_margins_batched` (`:1114-1422`).
- The actual Tier-2 trainer calls `_batched_directed_margins` once per microbatch (`das_train.py:1781-1800`), which invokes the runner-bound batched rerun (`:1321-1322`).
- The M0 batched probe executes that padded path and checks only shape, finite margins, and finite accumulated edited-leaf gradients (`exp6_runner.py:1823-1853`). It records timing and finiteness, **not** per-item reference margins, gradient cosine, relative norm difference, or an optimizer-update comparison.
- Run-11's raw `manifest_exp6.json` records exactly the expected asymmetry: gradient G-EQ `n=20`, `cos_min=0.9999809265136719`, `rel_norm_diff_max=0.006372139789164066` (`:221-232`), while the separate rerun probe records a successful padded accumulated step with `microbatch_pairs=4`, `n_microbatches=2` (`:235-249`) but no equivalence metrics.
- The run-11 raw training log records executed Tier-2 fits with finite, nonzero window basis-gradient norms and planned steps equal to executed steps. This is evidence against catastrophic detachment/NaNs, but not evidence of equality to the per-item gradient.

**Why this matters.** The M0 cosine is strong evidence for the *unpadded* shim versus the hooked Tier-1 downstream. It cannot detect an error introduced only by right padding, padded masks/rotary, batched head reduction, final-position gathering, or splitting the optimizer step into separate autograd graphs. A 10× gradient-scale error would indeed be caught by M0's relative-norm gate, but a padded-only bias would not be examined at all.

**Required closure (non-blocking for interpreting existing run-11 as an honest observed result, blocking for claiming production-path equivalence):** preserve a bounded real-model receipt comparing, on the same cached H24 bases and edited rows, (a) per-item Tier-2 margins/edited-row gradients, (b) padded batched margins/edited-row gradients, and (c) one accumulated Huber basis gradient/update versus the single-call mean. Report max margin difference, cosine, relative norm difference, and exact denominators. Include heterogeneous lengths and at least one trained/random QR frame, not only the diff-PCA M0 frames. No new experiment is necessary merely to report run-11's observed outcome; the qualification must accompany any claim that its training was numerically equivalent to Tier-1.

## Verified correctness checks

### 1. Microbatch accumulation math — PASS

**VERIFIED by inspection and focused tests.**

For a step containing `P` pairs, there are `N=2P` directed items. A microbatch containing `P_j` pairs has `N_j=2P_j` items. The trainer computes

```text
L_micro_j = N_j / N * mean_Huber(margins_j, targets_j)
L_step     = sum_j L_micro_j
          = 1/N * sum_j sum_{i in microbatch_j} Huber(margin_i, target_i).
```

This is exactly the single-call directed-item mean and the per-item path's `(1/P) * mean_over_two_directions` (`das_train.py:1779-1807`, compared with `:1810-1820`). Partial final batches are handled by the actual `len(batch)` and `len(sub_batch)`, so no fixed-16 denominator bug exists. `zero_grad` occurs once before accumulation, clipping and `optimizer.step()` occur only after all microbatches (`:1766`, `:1821-1827`). Each microbatch recomputes the same deterministic QR basis at the same pre-update raw parameter, so summing its derivative is mathematically the derivative of the full step. Window loss accounting also reduces to the same step mean.

Focused regression result: **3 passed** for direct single-vs-micro gradient equality, full training trajectory equality at microbatch sizes 2 and 1, and the default 4-pair/8-directed chunk configuration.

### 2. Padding and final-position semantics — PASS structurally

**VERIFIED by inspection.**

- Bases are detached constants; pads are zero; each edited row is inserted at its own `T_i-1` using functional `index_put` (`downstream.py:1313-1337`). Construction assertions protect non-final real rows and pad rows (`:1338-1348`).
- Full attention receives a per-item causal **and key-padding** mask (`:766-796`, `:1368-1372`). Real queries therefore cannot read pad keys, and pad query outputs are never gathered.
- Linear attention receives the native 2-D padding mask (`:737-763`, `:1372`). The installed transformers 5.12.1 `Qwen3_5GatedDeltaNet.forward` applies this mask before its projections; right pads follow all real positions, so they cannot enter the causal convolution/recurrent state of a real position.
- Position IDs for real tokens are `0..T_i-1` (`:1350-1358`). Margins gather `[i,T_i-1]`, not `[i,T_max-1]` (`:1403-1420`). Caller order and letter-pair order are preserved.
- Different batched GEMM/einsum reduction order can change floating-point rounding, but no structural margin or gradient misrouting was found.

The repository also contains toy variable-length tests and a real-class tiny hybrid padded-vs-per-item margin/gradient test (`tests/test_downstream.py:1633-1923`). These support the structural argument; see S02-3 for their scale limitation.

### 3. FP32 l2norm patch — PASS, with a semantic qualification

**VERIFIED by inspection.**

- The patch preserves `(x, dim, eps)`, computes square/sum/rsqrt in FP32, and casts the result back to the input dtype (`downstream.py:403-453`). The backward cast remains differentiable, so the stable FP32 reduction is on the gradient path.
- It restores the original module global in `finally`, supports nesting, and fails closed on an unresolvable symbol/signature (`:456-483`).
- It is entered around the per-item rerun (`:1073`), the padded batch loop (`:1312`), both M0 gradient-reference forwards (`:1969`, `:1991`), and every Tier-1 training forward (`das_train.py:2234-2243`). Tier-1 fallback therefore does not silently revert to the unsafe native FP16 normalization.

**Qualification:** this deliberately changes native FP16 forward rounding as well as backward stability. It is not bitwise preservation of an unpatched Tier-1 forward. The M0 gradient comparison is fair because both paths are patched, and training Tier-1 is patched too; however, the forward G-EQ's Tier-1 reference (`equivalence_check:1671-1675`) is not explicitly patched, so its `0.021484` difference mixes the Tier-2/Tier-1 shim difference with the patch's FP16-forward rounding difference. That does not invalidate the training-gradient comparison, but the forward difference should not be described as a pure shim error.

### 4. Run-11 M0 evidence — strong but incomplete

**VERIFIED.** Raw run-11 `manifest_exp6.json:201-249` reports:

- forward G-EQ: 20 pairs, 80 directed comparisons, max difference `0.0214841365814209 <= 0.05`;
- gradient G-EQ: 5 pairs, 20 directed comparisons, `cos_min=0.9999809265136719`, `rel_norm_diff_max=0.006372139789164066`;
- selected tier: `tier2`;
- separate padded accumulated probe: 8 pairs, 16 directed items, 2 microbatches of 8 directed items, passed finiteness checks.

This is good evidence that the unpadded Tier-2 shim's edited-row gradient direction and scale closely match the hooked Tier-1 path on the real pinned model. It is **not sufficient by itself** to certify the actual padded training path, per S02-1. It also supplies no trajectory-level comparison; finite training gradients and completed steps rule out gross failure modes but not small systematic bias.

## Minor observations

- **S02-2:** `downstream.py:110-112` and `:1817-1818` still describe runner M0 wiring as future work, while `exp6_runner.py:1558-1586` now applies `grad_gate_pass`. Update the comments to avoid misleading later reviewers.
- **S02-3:** The real-class padded regression uses `hidden_size=64`, four layers, and edits of magnitude `0.05*(i+1)` (`tests/test_downstream.py:1828-1884`). It is meaningful interface coverage, but its tolerance (`cos > 0.999`, `rel < 0.05`; `:1620-1630`) and dimensions do not establish 4B/T4 behavior across full-strength interchange edits.

## Final assessment

- **BLOCKING:** none established in the reviewed code.
- **MAJOR:** S02-1, an evidence gap between the M0-certified per-item path and the padded/microbatched training path.
- **MINOR:** S02-2 and S02-3.
- **Inference:** absent an untested padded-only defect, the implementation preserves per-item directed Huber semantics and gradient scale by construction. Run-11 is an honest observed Tier-2 result, but “M0 gradient cos 0.99998 proves the padded trainer is equivalent” is too strong.

## Verification record

- Source inspection at tree `6d5eb44` on 2026-12-12.
- Focused command: `python -m pytest -q tests/test_das_train.py::test_microbatch_accumulation_matches_single_batch_grads tests/test_das_train.py::test_train_das_microbatch_calls_and_trajectory_match_single tests/test_das_train.py::test_microbatch_pairs_default_four_pairs_eight_directed_per_chunk` — **3 passed in 95.93s**.
- Additional downstream/FP32 test execution was interrupted by the harness server restart; no pass is claimed for that invocation.
- No source files were changed by this review.
