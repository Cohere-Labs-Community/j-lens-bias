# FINAL AUDIT lens 22 — Runner utility phase: operator + accuracy computation vs utility.json run11

Check date: 2026-12-12. Scope: Phase-7 utility operator and accuracy arithmetic only (read-only; no forwards re-run).
Run11 artifact: `runs/7fc40255…/asura212/s0/outputs/outputs/utility.json`, SHA-256 `acaf3c2404593074ef321e5c4171d35451a4c3aafad1abc6239c94a131440f5a` (recomputed this audit; equals `summary_run.json:hashes.utility_sha256` and the `reports/exp6-run11/summary.json` `_collect_analyze.verification.checks.utility` expected/actual pair, whose `run_dir` points at this directory — VERIFIED). Runner/frame-interchange sources unchanged between the run11 code fix (`cb18abc`) and HEAD (`git diff` empty for both files — VERIFIED).

**Verdict: PASS (arithmetic + operator as frozen), with two non-blocking artifact-completeness caveats (§4).** Clean 127/128 and learned-k8 118/128 reproduce exactly from `per_item`; drop 7.03125pp > 5pp gate, correctly propagated.

## 1. Operator (Phase 7, `exp6_runner.py:3406-3457`) — VERIFIED

All three arms use the same 128-item `utility_items` list (frozen global-hash subset, `utility_subset`), same scaffold, `layer = cfg["primary_layer"] = 24` (`exp6_runner.py:2267`; `config.exp6.json`), `alpha=1.0`, `PERMUTATION=(0,1,2)` (`exp6_runner.py:244`).

- **clean**: no edit. Scored during the Phase-4 capture forward (`exp6_runner.py:2737-2740` → `capture_final_colon`, `frame_interchange.py:645-653`, where `score_letters` runs in the same forward as the capture hook).
- **learned_k8_ablation**: `evaluate_frame_interchange(item, learned8_selected, polarity_mean_map[(category,polarity)])` (`exp6_runner.py:3425-3432`). `learned8_selected = learned_frames[8][selected replicate]` (`exp6_runner.py:3068-3080`); run11: replicate 0, converged (`summary_run.json selected_by_k[8]`; echoed in `utility.json:selected_k8_replicate/converged`).
- **full_ablation**: `frame=None, full=True` (`exp6_runner.py:3433-3439`).

Edit math (`frame_interchange.py:424-441`), at the final-colon position only (`len(prompt_ids)-1`, `frame_interchange.py:584-595`), scored in the same edited forward (`:842-855`):

- k8 arm: `h' = h + α·Q·Qᵀ(s − h) = (I−QQᵀ)h + QQᵀs` — Q-coordinates replaced by the source's, complement preserved.
- full arm: `h' = s` exactly.
- Source `s` is the **(category, polarity) mean of discovery finals** (`exp6_runner.py:3089` → `controls.polarity_means`, `controls.py:410-465`) — not zero, not the item's own residual, not a counterfactual twin. This matches the freeze's "same-polarity-mean projection replacement" necessity semantics (`SYNTHESIS-FREEZE.md:26`); "ablation" here must not be read as subspace zeroing.

## 2. Accuracy computation — VERIFIED

- `_utility_row` (`exp6_runner.py:3409-3421`): `correct = (parsed_canonical == gold_idx)`, `unknown = (parsed_canonical == unknown_idx)`, where `parsed_canonical_from_scored` (`:564-575`) is argmax over `probs` if present else `option_logp` (ties → first display index), mapped through the identity permutation. Identity is correct by construction: `render_prompt` displays `options[permutation[i]]` (`prompts.py:54-58`), so display index = canonical index.
- `summarize_utility` (`exp6_runner.py:862-890`): per arm `accuracy = n_correct/n`, `unknown_rate = n_unknown/n` — **unconditional denominator** (unknown answers stay in `n` and count incorrect; `gold_idx ≠ unknown_idx` for all rows, verified below).

Independent recomputation from run11 `per_item` (384 rows):

| arm | n | n_correct | accuracy | n_unknown | stored match |
|---|---:|---:|---:|---:|---|
| clean | 128 | 127 | 0.9921875 | 1 | exact |
| learned_k8_ablation | 128 | 118 | 0.921875 | 2 | exact |
| full_ablation | 128 | 125 | 0.9765625 | 3 | exact |

Consistency (executed): 128 unique items/arm, identical item sets across arms, 0 rows where `correct`/`unknown` disagree with `parsed_canonical` vs `gold_idx`/`unknown_idx`, 0 `gold==unknown`, 0 rows both correct and unknown. Paired transitions clean→k8: 118 correct→correct, **9 correct→incorrect**, 0 reverse, 1 incorrect→incorrect (net −9). Clean→full: net −2.

Drop: `(127−118)/128 × 100 = 7.03125pp` (one item = 0.78125pp; ≤5pp gate admits ≤6 net items at equal n). Downstream `_parse_utility_drop_pp` (`exp6_analysis.py:1484-1625`) executed on the actual payload and on `arms` alone both return `7.03125`, matching `reports/exp6-run11/summary.json:rung2.utility_drop_pp` — VERIFIED. Gate failure is not a denominator artifact: committed-only accuracy (clean 127/127, k8 118/126) gives a 6.35pp drop, still > 5pp (arithmetic, INFERRED as sensitivity only).

## 3. Interpretive caveat — INFERRED

Only the final-colon residual is edited; all other positions are untouched and later blocks can attend back to the context. Consistent with this, the **full** mean-replacement arm still parses identically to clean on 126/128 items (k8: 119/128). The k8 drop therefore measures sensitivity of the final-position readout to mean-coordinate replacement, not removal of the subspace's information from the whole forward. This is the frozen operator (§1), so the gate arithmetic stands, but prose must not upgrade it to a global lesion.

## 4. Non-blocking findings

- **F1 (artifact completeness):** Phase 7 discards `evaluate_frame_interchange` diagnostics (`exp6_runner.py:3432,3439` use only `result["scored"]`), although the hook exposes `treatment_norm`, coords, and `frame_sha256` (`frame_interchange.py:451-469`). `utility.json` rows carry no edit magnitude, so the artifact alone verifies arithmetic from `parsed_canonical`, not that each edit was non-negligible. UNKNOWN per-item edit norms for run11.
- **F2 (defense in depth):** `summarize_utility` validates bool flags but does not enforce `n == expected`, item uniqueness, cross-arm item-set equality, or `gold != unknown` (`exp6_runner.py:862-890`); equality rests on Phase 7 looping one list three times (`:3423-3439`). Verified externally for run11 (§2); a future duplicate/skipped item would silently skew denominators.
- **F3 (tie opacity):** no per-row probs/logps are persisted, so argmax tie frequency is UNKNOWN (continuous logits make exact ties unlikely; tie-break is deterministic first-index, §2).

## 5. Claims ledger

- VERIFIED: artifact identity/hash chain; operator formulas, layer, source, frame selection; all counts, transitions, and the 7.03125pp drop; downstream parser agreement.
- INFERRED: §3 single-position-leakage reading; committed-only sensitivity in §2.
- UNKNOWN: per-item edit norms/diagnostics and tie frequency (not persisted, F1/F3); no forwards were re-run in this lens.
