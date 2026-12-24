# RV7-F3b — Re-review of the RV3-F4 cone blocker

Check date: 2026-12-09. Reviewer: independent F3b re-review (read-only source review; no subagents). Repository HEAD: `7caa069da26d17dde109444a8823dc4e66fb9faf`.

Evidence labels: **VERIFIED** = reproduced locally or read from cited code; **INFERRED** = consequence of verified code plus the frozen definition; **UNKNOWN** = requires held-out artifacts or work outside this review.

## Overall verdict: **CLOSED — PASS for the requested F3b scope**

The RV3-F4 cone-artifact blocker is **CLOSED** for the reviewed working-tree revision. The runner preserves raw official/gain-aware atom matrices alongside QR span frames; `overlap_analysis.py` prefers those raw atoms for exact two-atom NNLS cone capture; and absent raw atoms produce an explicit `qv_fallback` per-pair/meta flag plus a warning that the result is not frozen S3. The requested `argmax_canonical` fields and `selected_by_k` provenance are present in the runner.

This sign-off is revision-bound. `src/bbq_jpp/exp6_runner.py` and `scripts/overlap_analysis.py` are untracked working-tree files at the cited HEAD, and F1b may concurrently edit runner training sections. No held-out numerical result was evaluated.

## Reviewed revision and concurrency snapshot

Final read/check timestamp: `2026-12-09T08:49:27Z` (UTC).

| File | SHA256 | Git blob SHA1 (normalized) |
|---|---|---|
| `src/bbq_jpp/exp6_runner.py` | `f496ffea7dbeef82de2a45fbd0ab7bbc0391ed431510a10fb248baaa49ea9312` | `ec9b01fd52814359d3c09cfbb69664e811c1ec88` |
| `scripts/overlap_analysis.py` | `63a83a40be981dfadcfe2533fa23fb576704ac8eec36526fc2c27f8f83aa089a` | `beeae62a4711a24db48449580f886baa793d031c` |
| `tests/test_exp6_runner.py` | `4a75a20c6d596fd1b638124651e53d30f9589177ea6382dc505b4a20f3f590e1` | — |
| `tests/test_overlap_analysis.py` | `ef029329b9c2076db0ffcc0d6d9da2d3d264089aa98c2d723040a57606035ba9` | — |

Runner/script last-write times at final check: `2026-12-09 08:47:06Z` and `2026-12-09 08:31:47Z`, respectively. **Concurrent F1b edit observed:** the runner initially read as SHA256 `9579c3a684acd4da028daad0341945b9baf86dcc4f9ee6180a3f0fa3daeddb2c` / blob `bd98d41293e83545858eec84ee79d54ef722e680`, then changed during this review. I re-read all cited runner sections and reran both the full relevant suite and the synthetic cone probe against the final normalized blob above.

## Finding status

| Item | Status | Conclusion |
|---|---|---|
| RV3-F4 M1 — raw official atoms preserved separately from `Qv` | **CLOSED** | Runner saves `J_atoms`/`JPP_atoms` and gain-aware equivalents as fp32 clones of adapter-returned raw atoms. |
| RV3-F4 M1 — analysis uses raw atoms for frozen S3 cone | **CLOSED** | Cone computation prefers `*_atoms`; `Qv` is used only as a flagged fallback. |
| RV3-F4 M1 — absent-atoms fallback provenance | **CLOSED** | Per-pair `cone_rays_source`, meta `cone_rays_source`, source counts, and an explicit warning identify `qv_fallback`. |
| F3b — `argmax_canonical` record fields | **CLOSED for presence/schema** | `argmax_canonical`, `target_canonical`, and `counter_canonical` are emitted as integers with permutation-correct semantics. Exact analysis consumption remains the separately tracked rung-2 residual, not this cone blocker. |
| F3b — `selected_by_k` provenance | **CLOSED for presence** | Selection is propagated to records and persisted in `subspaces.pt`, `training_log.json`, and `summary_run.json`; training-log provenance includes selected seed and all restarts. |

## 1. Raw-atom preservation — VERIFIED

`build_overlap_frames` documents and implements the raw-atom contract at `src/bbq_jpp/exp6_runner.py:1411-1435`. For each official lens it:

1. obtains raw adapter atoms (`:1459-1460`);
2. QR-orthonormalizes them into the historical `J`/`JPP` span-frame keys (`:1461-1462`);
3. separately saves a contiguous fp32 clone of the unmodified raw atoms under `J_atoms`/`JPP_atoms` (`:1463-1467`).

Gain-aware atoms follow the same split at `:1468-1475`. Existing regression coverage asserts exact raw-atom preservation, fp32 dtype, key sets, and unavailable gain-aware handling at `tests/test_exp6_runner.py:686-728`.

## 2. Cone preference and fallback flag — VERIFIED

`scripts/overlap_analysis.py` maps raw-atom keys separately from span-frame keys at `:405-421`, attaches usable raw atoms to each analyzed frame at `:722-742`, and then computes cone capture at `:768-776`:

- raw `*_atoms` with two columns → `_cone_capture(q_raw, frame_atoms)`, source `raw_atoms`;
- absent atoms with a two-column saved frame → `_cone_capture(q_raw, frame["saved"])`, source `qv_fallback`.

Per-pair provenance is emitted at `:787-810`. Meta aggregation at `:942-955` sets `meta.cone_rays_source` to `qv_fallback` if any cone value used the fallback, otherwise `raw_atoms` when raw values exist, and emits a warning containing “Qv-cone capture is NOT the frozen S3 raw-atom cone quantity.” Source counts and definitions are emitted at `:1004-1020`.

## 3. Synthetic end-to-end probe — VERIFIED

I ran a fresh synthetic probe through the real `build_overlap_frames` serialization path and the real `compute_overlap_summary`:

- ambient dimension `d=4`;
- nonorthogonal raw atoms at angles ±60° in the first two coordinates, so their positive cone contains the orthonormal learned basis at ±45°;
- learned basis is therefore inside the raw cone and has analytic raw-atom capture `1.0`;
- saved `Qv` is QR-rotated and differs from the raw atoms.

Observed output:

```text
saved_J_atoms_equal_raw_fp32= True
saved_Qv_differs_from_raw= True

raw:
  meta_source= raw_atoms
  source_counts= {'raw_atoms': 2, 'qv_fallback': 0}
  per_pair_source= raw_atoms
  cone_capture= 0.9999999999999999
  cone_mean= 0.9999999999999999

fallback (all *_atoms stripped):
  meta_source= qv_fallback
  source_counts= {'raw_atoms': 0, 'qv_fallback': 2}
  per_pair_source= qv_fallback
  cone_capture= 0.033493647110937275
  cone_mean= 0.033493647110937275
  warning includes: "Qv-cone capture is NOT the frozen S3 raw-atom cone quantity"
```

Thus the original failure mode is directly closed: a basis inside the nonorthogonal raw-atom cone reports cone capture ≈1.0 with `cone_rays_source='raw_atoms'`; stripping atoms changes both the value and the provenance to `qv_fallback` rather than silently presenting the QR-frame cone as S3.

The repository also contains a nonorthogonal runner→analysis regression at `tests/test_exp6_runner.py:851-912`. It uses a mixed captured basis with raw capture `0.5` and verifies the stripped-atom fallback value/flag.

## 4. `argmax_canonical` fields — VERIFIED

- Exact ordered schema includes `argmax_canonical`, `target_canonical`, and `counter_canonical` at `src/bbq_jpp/exp6_runner.py:199-205`.
- `parsed_canonical_from_scored` uses probabilities when present, otherwise `option_logp`, and maps display index through the permutation at `:466-477`.
- `record_from_scored` emits all three as `int` at `:676-683`; target/counter are derived from the base member's canonical target and remaining non-unknown option at `:603-619`.
- Regression tests cover negated base, non-negated base/unknown argmax, and non-identity permutation at `tests/test_exp6_runner.py:806-848`; the test passed in the final full relevant run.

## 5. `selected_by_k` provenance — VERIFIED (static code inspection)

The runner contains end-to-end selection provenance:

- per-k selection is computed with `select_restart` at `src/bbq_jpp/exp6_runner.py:2085-2093`;
- learned fit records receive `selected` and `selected_converged` at `:2094-2099`;
- `subspaces.pt` receives a `selected_by_k` mapping with replicate/convergence/best fraction at `:2129-2139`;
- `training_log.json` receives `selected_by_k` with selected replicate, convergence, best fraction, selected seed, and `all_restarts` seed/convergence/best-fraction records at `:2140-2180`;
- eval records propagate the selected restart and convergence marks at `:2345-2357`;
- `summary_run.json` mirrors `selected_by_k` at `:2600-2602`.

`select_restart` itself returns the original selected fit plus explicit selection fields at `:1091-1135`; its converged-preference and no-converged fallback tests passed. No dedicated test was found that executes the full `run_exp6` write path and asserts the serialized `training_log.selected_by_k` object, so this item is verified by code inspection rather than a full runner execution.

## 6. Test evidence — VERIFIED

Final command run from `D:\test2` against the final reviewed runner content:

```text
python -m pytest -q tests/test_exp6_runner.py tests/test_overlap_analysis.py tests/test_exp6_integration.py
61 passed in 16.13s
```

The only output warning was the environment's existing LangSmith/Pydantic V1-on-Python-3.14 compatibility warning; no test failure occurred.

## Residuals and limits

- **Non-blocking, out of scope:** exact rung-2 flip analysis still has to consume the new canonical fields; field presence does not itself close the separately tracked analysis-consumption residual.
- **Non-blocking interface detail:** raw atoms with a column count other than two are skipped for cone capture rather than falling back to a two-column `Qv`; the requested absent-atoms path is correctly flagged.
- **UNKNOWN:** held-out run cone values, denominators, and report-level numbers were not evaluated.
- **Concurrency limit:** this sign-off applies only to the hashes above. Any later F1b edit to `exp6_runner.py` requires a hash delta check, especially around training/selection sections.

## Sign-off

**PASS — RV3-F4 cone blocker CLOSED.** F3b's requested raw-atom cone path, fallback provenance, canonical argmax fields, and selected-restart provenance are present and verified for the reviewed revision. No source file was modified by this reviewer; only this report was created.
