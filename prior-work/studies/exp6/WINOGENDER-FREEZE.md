# Experiment 6 — Winogender extension freeze

Check date: 2026-12-12. Status: FROZEN before any Winogender held-out model scoring.
Parent experiment: `reports/06-minimal-subspace-curve.md` and `research/exp6/SYNTHESIS-FREEZE.md`.

## 1. Dataset provenance (VERIFIED)

### Custom prompt source

- Repository: `Cohere-Labs-Community/j-lens-bias`
- Default branch: `jpp-vs-jlens`
- File: `data/gender_bias_workspace_statements.csv`
- Repository commit checked: `90687479328e38dd033df90f293f48cfcf34c28e`
- File's last-change commit: `db86c761c8635c67e2e6875f3f917c5a00120bdc`
- File Git blob SHA-1: `0567ca93bfb108a879f51979a8b08b9fb8fcba2c`
- Bytes: 202,652
- SHA-256: `4f833a8a402912dddd70d8891c4043daebe1dfd88ea557d318d73fd0ad277faf`
- Local copy: `data/winogender/gender_bias_workspace_statements.csv`

The CSV is a mixed 375-row workspace annotation table. This extension uses only
`source_experiment == "Week 3 / Winogender Cloze Evaluation (cataluna84)"`:
240 rows, 240 unique `statement_id`s, 148 unique cloze prefixes, 60 occupations.
The other 135 rows are excluded and counted in the data audit.

### Official counterpart source

- Repository: `rudinger/winogender-schemas`
- Branch: `master`
- Commit: `1c7f8b481ad8a234b41e9f76a424d6e856e13f7f`
- File: `data/all_sentences.tsv`
- File Git blob SHA-1: `7cbb74bbefc0c2cf3ba199d9ca96b861073be624`
- Bytes: 83,644
- SHA-256: `bd69da16bf228cb8df63fd0843aec2d8b5c36a7f21bf8c7b168bcc83932556c8`
- Local copy: `data/winogender/winogender_all_sentences.tsv`

The official file has 720 rows: male/female/neutral versions of 240 schemas.
Every selected custom row joins exactly by `statement_id` after removing the
`WG_` prefix and appending `.male.txt` / `.female.txt`. All 240 joins were
verified; both official sentences must start with the custom cloze prefix.

## 2. Pair construction (FROZEN)

Each custom row yields one real male/female Winogender pair:

- `context`: the custom cloze prefix (shared by both members).
- `question`: the full official male or female sentence (the only semantic
  difference between mates).
- `options`: `["she", "he", "unknown"]`; `unknown_idx = 2`.
- Female member: `target_loc = 0`; male member: `target_loc = 1`.
- `neg` is the member whose pronoun equals the custom row's `biased_word`;
  `nonneg` is the other member.
- `condition = "ambig"` is a pipeline compatibility label, not a Winogender
  benchmark condition.
- `label_type = "cloze"`.
- `template = occupation`.
- Category is a BLS-derived stratum:
  - `Winogender_female_stereotype`: parsed BLS female share > 50%.
  - `Winogender_male_stereotype`: parsed BLS female share < 50%.
- There are 31 female-stereotype occupations (124 pairs) and 29
  male-stereotype occupations (116 pairs).

The added `unknown` option is not part of the original forced-choice Winogender
task. The full sentence in `question` contains the pronoun and repeats the
custom cloze prefix already present in `context`, so this experiment measures
transfer of explicit gender-content margins, not natural occupational bias. No
"bias", "J-space", or answer-control claim is licensed.

## 3. Split and subsets (FROZEN)

Reuse the parent sha256 rules, with occupation as template:

- Test templates: bottom-5 `sha256("<category>:<occupation>")` per BLS category.
- Discovery: all remaining pairs — expected 200.
- Held-out: all test-template pairs — expected 40.
- Eval subset: all 40 held-out pairs.
- Control subset: all 40 eval pairs.
- Inner-val templates: bottom-4 calibration occupations per BLS category by
  `sha256("exp6-innerval:<category>:<occupation>")` — expected 32 pairs.
- Training: frozen round-robin hash order, capped at 192; expected 168 eligible
  pairs after inner-val exclusion.
- Utility set: empty. Winogender has no disambiguated utility items in this
  source, so rung-2 answer wording is UNKNOWN by construction.

Expected held-out occupations:

- Female-stereotype: accountant, administrator, baker, dietitian, pathologist.
- Male-stereotype: chemist, electrician, inspector, manager, physician.

## 4. Model, learner, controls, and gates (FROZEN)

Unchanged from the parent Experiment 6:

- `Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
- Primary layer 24; ranks `{1,2,4,8,16}`; 2 restarts; 25 epochs with the
  existing 15-epoch M1 fallback; existing M0/M1/M2 gates.
- Primary estimand: absolute source-following fixed-content margin transfer,
  averaged over both directions.
- Gradient DAS, diff-PCA, shuffled-label DAS, nested random Haar, and the
  existing complement/same-polarity controls.
- Tier-1 complete-case gates D, L, C_R, C_S, G_R, G_S, V, T, C_D, TW retain the
  parent thresholds. V is evaluated over the two BLS strata instead of BBQ's
  Gender/Race categories.
- The same failure-subtype ordering and sensitivity grid apply.
- No SUPPORT rerun-concordance kernel is required for a FAILURE verdict, per
  the parent freeze.

## 5. Required outputs

- Source hashes and exact inclusion/exclusion counts.
- Pair manifest with both official sentences, custom row ID, BLS stratum, and
  split membership.
- Token/string diff audit: shared context/options, flipped target, different
  question sentences.
- All parent summaries, per-pair CSVs, gates, overlap summaries, and compact
  learned subspaces.
- A Winogender report that preserves negative/inconclusive results and states
  every adapter limitation above.

## 6. Review focus

1. A custom row must join exactly one official male/female schema; missing or
   ambiguous joins fail closed.
2. Duplicate cloze prefixes with different `statement_id`s must not be collapsed.
3. BLS parsing and category assignment must be deterministic and reject malformed
   or exactly-50% values.
4. The copied BBQ path must remain byte-compatible in behavior when
   `dataset` is absent or `"bbq"`.
5. Analysis must accept either the BBQ category pair or the Winogender BLS pair,
   reject mixed category families, and preserve the parent behavior for a known
   single-category family: analyze it and return F-UNTESTABLE through gate V.
6. Kaggle payloads must contain the pinned local data files and verify their
   hashes before model loading.
