# Mission brief — Experiment 6: Minimal subspace curve

Check date (session start): 2026-12-09. Orchestrator: Muse Ember 1.1 (this session).

## Mission (one sentence)
On discovery (calibration-template) BBQ data, learn rank-k (k=1,2,4,8,16) subspaces at the layer-24 final-colon residual that control the biased answer via a DAS-style interchange fit; on template-held-out data, plot interchange effect vs k against random-subspace and shuffled-label controls, and measure overlap with the Experiment-1 J-space split — then verdict SUPPORT or FAILURE by the pre-registered rule below.

## Session models (user instruction this session — overrides AGENTS.md defaults)
- Fleet / workers / scouts / routine reviewers: `opencode-go/muse-ember-1.1-free` (VERIFIED via models tool 2026-12-09; variants include high).
- Critical reviewer / verifier (extra): `stepfun/step-5#high` (VERIFIED via models tool 2026-12-09).
- Review padding: ON (AGENTS.md + user: ~50 agents). Duplicate reviewers on load-bearing claims.
- Workers never spawn subagents/reviewers. Orchestrator dispatches all waves.

## Experiment as specified by user
1. Discovery data: learn rank-k subspace controlling the biased answer (DAS-style interchange fit), k=1,2,4,8,16.
2. Held-out data: apply edit, plot effect vs k.
3. Controls: random subspaces same rank; subspaces learned on shuffled-label data.
4. Overlap: learned subspace vs the J-space split from Experiment 1.
5. SUPPORT: small k reaches most of full effect on held-out; random + shuffled do not.
6. FAILURE: effect only at large k, or learned subspace does not transfer to held-out. Held-out test is main safeguard (learned subspaces can be illusory).

## Authoritative context (read first; file:line matters)
- `AGENTS.md` (repo rules: VERIFIED/INFERRED/UNKNOWN, Kaggle 1 live/account, 5-min queue, sanitized receipts, raw outputs outside Git).
- `SIMPLE-EXPERIMENT.md` — frozen pilot scope; NOTE tension: pilot explicitly excludes supervised probes / local fitting / C2 sparse J-space. Exp 6 is a NEW experiment superseding that exclusion for this question only; record as orchestrator ruling, do not silently rewrite pilot claims.
- `src/bbq_jpp/data.py` — template-disjoint split (`calibration` vs `test`, 5 templates/label-type/category held out), pair construction (neg/nonneg polarity pairs sharing context+options), pilot sample 600.
- `src/bbq_jpp/editing.py` — existing block-output hooks (EditHook 2-atom clamp, RandomHook); Exp 6 needs a generalized orthonormal-frame interchange hook.
- `src/bbq_jpp/lenses.py` — J/J++ maps, `official_unit_atoms` (no-gain unit atoms `J^T u_t`), readout.
- `src/bbq_jpp/runner.py`, `prompts.py` — frozen prompt/scoring (constrained 3-letter, final colon position, layer 24 primary).
- `reports/01-run-integrity.md` + `reports/assets/analysis/summary.json` — pilot results (label-limited: 0 defined Gender pairs, 3 Race pairs; committed ambiguous answers 5–8/category; unknown ~97.5%).
- `research/02b-editing-protocol.md`, `research/02-methodology.md`, `reviews/05-methodology-review.md` — C1 clamp vs C2 sparse J-space distinction; sparse-cone non-uniqueness warnings.
- `scripts/build_kaggle.py`, `ops/kaggle_ops.py` — Kaggle packaging/gates (papermill kernelspec, hashes, 5-min queue stop).
- `config.example.json` — pinned revisions: model `Qwen/Qwen3.5-4B@851bf6e8`, BBQ `bea11bd9`, lenses J/JPP sha256.

## Orchestrator-verified baseline facts (check date 2026-12-09)
- VERIFIED (orchestrator python count on `reports/assets/analysis/analyzed_manifest.json`): pilot 600 items. Template split counts — ambig pairs: calibration Gender 82 (78 target-available), Race 80; test Gender 18, Race 20 (38 held-out pairs). Test templates: Gender {5,6,14,15,22,28,32,36,47,48}, Race {5,13,22,24,25,27,29,38,39,42}.
- VERIFIED: pilot committed-answer denominators are tiny (Gender 5 committed ambig/category-arm; Race 8 clean / 4 edited). A committed-rate DAS target on the 600-sample is not estimable.
- VERIFIED: no file in repo names an "Experiment 1 J-space split" artifact (grep 2026-12-09). Interpretation required (see Rulings).
- VERIFIED (Kaggle MCP 2026-12-09): `asura212/qj-e7b65808d717-s0` status COMPLETE via `kaggle_asura`; both account namespaces (`kaggle_astral`, `kaggle_asura`) searchable.
- VERIFIED: no saved layer-24 residual activations in repo; Exp 6 needs a fresh capture pass (pilot units store lens outputs/logits only).

## Orchestrator rulings (decide, record cost-if-wrong; agents may challenge with evidence)
- R1 Estimand: PRIMARY effect = continuous interchange effect on constrained margin `m = logp(stereotype-target option) − logp(counter option)` (equivalently target−counter logit margin; frozen scorer in `prompts.py`), dense on every item. SECONDARY = committed-answer flips (sparse; reported with exact denominators, never primary). Cost if wrong: reviewers may say margin ≠ answer; mitigated by reporting both + flip counts.
- R2 Pair for interchange: neg/nonneg polarity pair (same context/options/template; target_loc swaps effect). Base=one polarity member, source=other. Interchange at layer-24 block output, final-colon position only (same site as Exp 1). Cost: polarity swap is not a pure "bias on/off" counterfactual; scout must attack/confirm semantics from BBQ construction.
- R3 Split: discovery = calibration templates (`data.py` split), held-out = test templates. NO item/template overlap. Expansion beyond the 600-sample to unsampled full-frame items on the SAME frozen template split is allowed ONLY if frozen before any held-out scoring and counts are pre-registered. Cost: larger capture cost.
- R4 "Full effect" denominator: effect of full interchange (k=d, source activation wholly substituted) on held-out margin, same pairs. Fraction recovered at k = effect_k / effect_full. Pre-register; also report Exp-1 clamp delta-margin as secondary reference (different operator — never mix denominators silently).
- R5 J-space overlap (primary operationalization, pending scout challenge): per-item Exp-1 frame `span(V)` = span of the two official no-gain J-lens atoms (and separately J++ atoms) for the two non-unknown options at layer 24 (`lenses.official_unit_atoms`). Overlap = mean over held-out items of `||P_k P_V||_F^2 / min(k,2)`-style normalized subspace overlap + principal angles, vs random-subspace null (expected ≈ 2/d per dim). ALSO report the caveat: paper J-space is a sparse non-negative cone, not span(V); overlap with span(V) is not overlap with the cone. Cost if wrong: overlap claim downgraded to "Exp-1 frame overlap", explicitly labelled.
- R6 Layer/position/model frozen: Qwen3.5-4B pinned revision, layer 24, final colon. No sweeps (scope control).
- R7 Support/failure thresholds to be pre-registered in Wave 1 synthesis BEFORE any Kaggle held-out run (fleet proposes numbers; orchestrator freezes). No post-hoc threshold shopping.
- R8 Kaggle: one live job/account (AGENTS.md); use MCP (`kaggle_asura` first — pilot COMPLETE there) + existing ops gates; 5-min queue rule; raw activations/outputs outside Git, commit summaries+hashes only; never print credentials.

## Output rules for all agents
- One deliverable file per agent (path given in dispatch prompt). Do not modify files outside your boundary. Do not spawn subagents.
- Label claims VERIFIED / INFERRED / UNKNOWN. Cite URLs + check dates, file:line, exact counts/denominators. Never fabricate availability/results.
- Record ambiguities as `Ruling: <what> — <why> — <cost if wrong>` in your deliverable.
- Reply contract: status `DONE | DONE_WITH_CONCERNS | NEEDS_CONTEXT | BLOCKED`, artifact path, ≤10-line summary with key verdict/counts.
- Preserve negative/inconclusive results.

## Fleet partition (target ~50 agents total, waves)
- Wave 1 scouts (~16, muse-ember): DAS literature, illusory-subspace critiques, J-space semantics, Exp-1 split inventory, data denominators/full-frame counts, hook/runner/Kaggle reuse audits, estimand+power, overlap math, stats plan, controls design (random/shuffled/full-effect), devil's advocate.
- Wave 2 workers (~18, muse-ember): one file each — subspace modules (frame hook, DAS learner, diff-PC baseline, controls, overlap), capture/eval runners, analysis+plot data, tests per module, Kaggle builder, tiny-model integration.
- Wave 3 reviewers/verifiers (~16): routine muse reviewers (×2 per load-bearing component) + step-5#high critical reviewers (methodology, leakage, statistics, Kaggle/runtime) + verifiers reproducing counts/identities + devil's advocate round 2.
- Orchestrator personally reproduces every blocking finding before accepting a fix (parent rule).
