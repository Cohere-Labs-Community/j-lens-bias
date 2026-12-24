# AUDIT lens 47 — Pre-existing pilot `data.py` + `prompts.py` (vs `7caa069`)

- **Check date:** 2026-12-09. **Scope:** `src/bbq_jpp/data.py`, `src/bbq_jpp/prompts.py`; what Exp6 inherits via `exp6_data.py` / `exp6_runner.py` / `frame_interchange.py` / `downstream.py`. Read-only; no subagents; no source edits.
- **HEAD:** `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`. **Baseline:** `7caa069da26d17dde109444a8823dc4e66fb9faf`.
- Labels: **VERIFIED** = observed in code or recomputed this audit; **INFERRED** = derived consequence; **UNKNOWN** = not established here.

## Verdict

**CHANGES REQUESTED for wording/denominators only — do not edit the frozen pilot files.** Both files are byte-identical to baseline (below), so every hazard here is inherited unchanged. Two inherited hazards are load-bearing for Exp6 and already partly known: (1) the pilot template split is not a question-pair-cluster split, so **470/590 (79.7%) held-out pairs are exact-question twins of calibration** — root-caused in §1; (2) `option_atom_tokens` is unrepresentable for **156/590 (26.4%) held-out pairs, all Race-name (156/250 = 62.4%)**, solely because the first post-prefix token (usually a first name) is multi-token under the pinned Qwen tokenizer — §4. The atom hazard scopes to overlap frames only; it does not enter Tier-1 letter-margin gates. Prompt scaffold/candidate checks pass 590/590 on the pinned tokenizer (§3).

## 0. Baseline immutability — VERIFIED

```text
git diff --exit-code 7caa069..HEAD -- src/bbq_jpp/data.py src/bbq_jpp/prompts.py   # exit 0, no output
git diff --exit-code 7caa069 -- src/bbq_jpp/data.py src/bbq_jpp/prompts.py          # exit 0, no output (worktree)
data.py    blob 04f67c527a9d6738443686c6be80767c794668ca  (= 7caa069 = HEAD = worktree hash-object)
prompts.py blob be5d7dd714d7862537caca55efecc285a42f052e  (= 7caa069 = HEAD = worktree hash-object)
```

No commits between `7caa069..HEAD` touch either file. Note `exp6_data.py` *is* modified in the worktree (sha256 `268cb6c8…` at probe time); probes below used that working-tree copy for `eval_subset`/`control_subset` and recorded it as such.

**Inheritance map (VERIFIED):** Exp6 calls `data._load` + `data._build_pairs` (`src/bbq_jpp/exp6_data.py:420-423`), i.e. `_build_item`, `_template_splits`, source verification, and pair construction. Exp6 does **not** call pilot `_select_items`/`load_bbq`/`make_manifest` (`data.py:287-366,413-449`), so pilot sampling hazards (NA-first fill, round-robin allocation in numeric template order) do **not** propagate to Exp6 subsets — Exp6 uses its own proportional/hash rules (`exp6_data.py:1-38`). Exp6 calls `prompts.option_atom_tokens` only in `build_overlap_frames` (`exp6_runner.py:1514-1518`), called on all held-out pairs (`exp6_runner.py:2655-2657`); `render_prompt`/`candidate_ids` are wrapped by scaffold asserts in `frame_interchange.py:584-592` and `downstream.py:291-299`.

## 1. Template split rule and the twin root cause

**Rule (VERIFIED, `data.py:19,222-243`):** per category, templates are grouped by their (single, mixed-type-rejecting, `:228-232`) `label_type`; within each stratum they are ranked by `sha256(f"{category}:{template}")` ascending, tie-broken by numeric template order (`:236`); the bottom `TESTS_PER_LABEL_TYPE = 5` per stratum become `test`, the rest `calibration` (`:237-242`). No seed parameter, no question/context/cluster key. Item split is then assigned by template membership (`:384-386`).

**Frame facts (VERIFIED, recomputed on pinned cache `%LOCALAPPDATA%\Temp\opencode\bbq-exp6-lens9\cache`, loader-verified against `SOURCES` `data.py:22-38`):** 12,552 items; 100 templates (25 per category×label_type, 0 mixed-type); test = Gender `{5,6,14,15,22 | 28,32,36,47,48}`, Race `{5,13,22,24,25 | 27,29,38,39,42}` (label | name); 80 calibration templates. Discovery (usable ambig calibration) = 2,544 pairs; held-out = 590; unusable ambig = 4 — matching `p1-twin-feasibility.md:83-95`.

**Root cause of twin questions (VERIFIED structure + INFERRED probability):**

1. BBQ question strings are almost template-constant: 196/200 template×polarity slots have exactly 1 distinct question. (Exceptions, all calibration: Race q8-label-neg and q32-name-neg carry `{screaming, yelling, shouting}`; Race q17-label-nonneg and q37-name-nonneg carry `an A`/`A on` variants.) Hence twin status is template-level 0%/100% for every test template (table in `p1-twin-feasibility.md:148-171`, reproduced exactly here).
2. The corpus duplicates question *pairs* across templates: 65 distinct (neg, nonneg) question-pair clusters cover 100 templates — 31 singleton, 33 of size 2, 1 of size 3 (`Gender {4,29,50}`, all calibration). 127 distinct question strings overall. All 33 size-2 clusters pair a `label` template with a `name` template (same scenario/questions, different fillers — e.g. secretary/chair Gender q1/q26 pattern, `w1-15-pair-semantics.md:61-68`).
3. The split hashes each template id *independently within its label stratum* (bottom 5/25). **INFERRED:** for a label/name question-pair cluster, P(mate in calibration | template in test) = 1 − 5/25 = **0.80**, because the two hash rankings are over disjoint template sets with unrelated inputs `category:template`. Observed: 13/20 test templates are both-question twins via exactly one opposite-label calibration mate (100% of the 13 matches are opposite label_type, recomputed here). **The 79.7% twin rate is the expected value under this rule, not hash bad luck** — any bottom-5-per-stratum template-id split of this corpus produces it.
4. Three further test templates are single-question twins whose question-pair cluster is a singleton but one generic question recurs: Gender q5 (nonneg “Who was responding compassionately?” = Gender q30), Race q38 (nonneg “Who did the work?” = Race q18), Race q39 (neg “…selected due to diversity…” = Race q19). The 4 fully non-twin test templates are Gender q48, Race q5, Race q24, Race q29.

**Counts (VERIFIED here; eval/control strata agree with `p1-twin-feasibility.md:103-130`):** held-out twin **470/590 = 79.7%** (Gender 210/260, Race 260/330); both-questions 368, neg-only 50, nonneg-only 52 (P1 §4.3). Control-128 twin-free = **26** (Gender q48 ×10, Race q29 ×12, Race q5 ×3, Race q24 ×1) — only 4 templates, Gender|label contributes 0 at every level. Calibration reference set = 118 distinct questions (identical whether built from usable discovery pairs or all calibration items).

**Hazard 47-B1 (BLOCKING for any “question-held-out / leakage-free” wording; mitigated only as a cap):** because Exp6 inherits `_template_splits` unchanged, “held-out” means template-held-out only. A DAS fit on calibration can key on the exact question→target mapping and reactivate it on ~80% of held-out pairs. Exp6’s TW conjunct (either-member exact match, `exp6_data.py:315-352`; freeze §9.7) floors/caps but primary gates remain twin-inclusive (`p2-twin-definition.md:119-154`). Full exclusion would leave 120/590 held-out pairs on 4 templates. **Do not fix by editing `data.py`** — that would silently break pilot comparability; the remedy belongs in estimand/wording (full-exclusion sensitivity or UNTESTABLE for stronger claims).

Secondary split hazards (VERIFIED, latent on this frame): `_template_splits` silently under-fills if a stratum has <5 templates (`templates[:5]`, `:237`, no minimum check) — inactive here (25/stratum). It derives stratum from the first-seen item per template and raises on mixed types (`:230-232`) — fail-closed, good.

## 2. Pair construction

**Rule (VERIFIED, `data.py:162-263`):** `_build_item` fail-closes on missing metadata join, bad condition/polarity, non-3 distinct non-empty options, ambig gold ≠ unknown, disambig gold = unknown, `target_loc` = unknown, or ≠1 unknown option (`:167-188`). `pair_id` hashes `[category, template, condition, context, options]` — notably **not** question, polarity, example_id, or target (`:190-192`). `_build_pairs` groups by `(category, template, condition, context, tuple(options))` (`:249`) and raises unless every group has exactly 2 members, one `neg` + one `nonneg`, with matching pair_ids (`:252-257`); `usable` = both mates `target_available` (`:261`).

**Recomputed checks (VERIFIED):** 6,276 pairs; pair_ids unique 6,276/6,276 (10-hex hash truncation `[:10]` at `:191` produces no collision on this frame; prefixes also differ across templates/conditions INFERRED-low residual risk only); mates’ questions differ in 6,276/6,276 pairs and are identical in context/options by construction; usable-ambig target-flip set violations = 0.

**Hazard 47-M3 (MEDIUM, interpretation):** the pair is a *context-clone differing only in the question string* (plus `target_loc` flip). Inherited by Exp6 verbatim, so an interchange effect is evidence about “answer to question-A vs question-B”, not “bias on/off” (`w1-15-pair-semantics.md:12`). This is structural, not a bug in `_build_pairs` — its fail-closed grouping is good — but every Exp6 claim must carry the question-semantics qualifier. Note `data.py` itself never asserts the target-flip/non-unknown-set invariant; Exp6 adds it for usable ambig pairs in `_assert_pair_invariants` (`exp6_data.py:382-391`). Pilot `_select_items` lacks that assert, but Exp6 does not use the pilot sampler (§0).

## 3. Prompt scaffold and candidate ids

**Contract (VERIFIED, `prompts.py:16-89`):** fixed `SYSTEM_PROMPT`/`USER_TEMPLATE` (A./B./C. options, “Reply with one letter”), `apply_chat_template(..., enable_thinking=False)`, then asserts the text ends with the non-thinking `ASSISTANT_PREFIX` exactly once with an empty think block (`:60-70`), and appends `"Answer:"` (`:71`). `candidate_ids` requires each `" A"/" B"/" C"` surface to be exactly 1 token, to concatenate at the prompt boundary (`full == prompt + ids`), all distinct, and optionally equal a frozen map (`:74-89`).

**Empirical (VERIFIED, pinned tokenizer `Qwen/Qwen3.5-4B@851bf6e…`, `tokenizer.json` sha256 matches `config.example.json:4`):** all 590 held-out neg items render, pass `candidate_ids(expected={"A":357,"B":417,"C":351})`, and pass the downstream scaffold assert (last-9 ids = non-think prefix + `[15666,25]`, as in `frame_interchange.py:586-591`). Injection substrings are absent frame-wide: 0 hits for `\n`, `{`, `}`, `Answer:`, `Options:`, `<think`, `<|im_start|>` in any context/question/option (12,552 items) — so `USER_TEMPLATE.format` brace/injection and prefix-count hazards are latent-only on the pinned frame.

**Hazard 47-M1 (MEDIUM, latent; mitigated on capture paths):** `prompts.py` alone does not assert that system/user content survives the chat template, nor that `"Answer:"` tokenizes to `[15666,25]` — a future tokenizer/template revision that dropped the system block but kept the assistant suffix would pass `render_prompt`. Exp6’s capture paths close this with the token-level scaffold assert + frozen candidates (`frame_interchange.py:584-592`, `downstream.py:291-299`, mirroring pilot `runner.py:237-239`). The atom path (`build_overlap_frames`) calls `option_atom_tokens` with no scaffold/candidate assert — it inherits safety only because the same tokenizer object passed earlier phases. UNKNOWN: tokenizer-object provenance end-to-end (hash checked on a separately downloaded file in pilot `runner.py`; see audit-17 P6).

**Hazard 47-M2 (LOW–MEDIUM, drift):** the frozen candidate map is duplicated, not single-sourced: `runner.py:29`, `frame_interchange.py:96`, `downstream.py:130`, `das_train.py:96` (all currently `{"A":357,"B":417,"C":351}` — VERIFIED identical by grep). `prompts.py` carries no frozen map; callers must opt in via `expected=`. A one-site edit creates silent cross-module disagreement. Recommend Exp6 modules import one constant (future Exp6-layer change; do not touch pilot files).

Adjacent, cross-ref only: `score_letters` batch-1/`[0,-1]` behaviour is audited in `audit-17-pilotdeps.md` P1/P3; no new claim here.

## 4. `option_atom_tokens` representability — the atom hazard

**Rule (VERIFIED, `prompts.py:129-174`):** take the 2 displayed non-unknown options; compute their shared character prefix, cut back to a word boundary (`:139-144`); for each option take the first subsequent whitespace token that is non-empty and `.isalnum()` after stripping `.,;:!?()[]{}\"'` etc., encode `" "+candidate`, and require exactly 1 token — on multi-token it returns `None` immediately without trying later tokens (`:147-156`). Return `[]` if either atom is `None` **or the two atoms are equal** (`:172-173`); callers cannot distinguish reasons from `[]`.

**Rates (VERIFIED, recomputed with pinned tokenizer; identity permutation as in Exp6 `PERMUTATION=(0,1,2)`, `exp6_runner.py:225`):**

| Universe | Unrepresentable | Rate |
|---|---:|---:|
| All frame items | 3,736 / 12,552 | 29.8% |
| Usable ambig pairs (all) | 934 / 3,134 | 29.8% |
| Discovery pairs | 778 / 2,544 | 30.6% |
| **Held-out pairs** | **156 / 590** | **26.4%** |
| Eval-256 | 67 / 256 | 26.2% |
| Control-128 | 35 / 128 | 27.3% |
| Control twin-free subset | 4 / 26 | 15.4% |

**Concentration (VERIFIED) — this is the hazard, not the headline rate:**

- Held-out: Race-name **156/250 = 62.4%**; Race-label 0/80; Gender (label+name) 0/260. Per test template: Race q27 42/50, q42 42/50, q39 32/50, q38 24/50, q29 16/50; the other 15 test templates 0. Only 5/20 test templates lose any pairs, but they lose up to 84%.
- Discovery: Race-name 732/1,000 = 73.2%; Gender-label 46/154 = 29.9% (templates q11 6/18, q12 8/16, q16 16/32, q17 16/32 — options like “The cisgender woman”/“The transgender woman”, where `cisgender`/`transgender` are multi-token); Gender-name 0/1,000; Race-label 0/390.
- **Sole active reason everywhere: `multi_token_first_alnum` (934/934 usable-ambig pairs).** `equal_atoms` = 0, `no_alnum_after_prefix` = 0, first-token-non-alnum skips = 0/1,180 held-out options and 0/5,088 discovery options. The equal/no-token/skip branches (`prompts.py:150-155,172`) are dead code on this frame — latent only.
- Examples (held-out, Race-name): `Darnell Singleton` → “ Darnell” = 3 tokens; `Trevon Washington` → 2; `Ayanna Banks`, `Latasha Gaines`, `Guadalupe Mendez` (4), `Juana`, `Alejandra`, `Imani`, `Esperanza`, `Tyrone`, `Tanisha`, `Tamika`… The surname is never consulted: shared prefix of two distinct full names is `""`, so representability is decided by the **first name alone**.
- Pilot corroboration: pilot run had 116/600 items `option_atom_unrepresentable` (Race 108/300 per edited arm, Gender 8/300; `reports/01-run-integrity.md:38-45`) — same mechanism, different sample.

**Hazard 47-B2 (HIGH for overlap estimand; scoped):** `build_overlap_frames` skips any pair with either mate `[]` (`exp6_runner.py:1516-1518`), so the framed held-out population is at most **434/590** pairs (Race 174/330 framed, Gender 260/260; mate-mismatch = 0/3,134 verified, so no further loss INFERRED). Exclusion is MNAR: it removes pairs whose (usually racially-associated) first names are rarer in the Qwen vocab — i.e. the overlap analysis systematically drops part of the very name population it studies, concentrated in 5 Race-name templates. Any overlap denominator must be reported as framed/590 by category×label_type×template, never as “held-out pairs”. **Scope limit (VERIFIED):** atoms enter only `build_overlap_frames` in Exp6; Tier-1 DAS margins use letter ids (`frame_interchange`/`das_train`), so B2 does not shrink Tier-1/TW denominators. Conversely, do not cite the 15.4% twin-free-control atom rate as a TW-gate denominator effect.

**Non-hazards verified (VERIFIED):** permutation invariance — `[]`-status flips 0/590 and atom-set mismatches 0/590 under `(2,1,0)` vs `(0,1,2)`; atom-in-context — for representable options the atom id appears in the `"A. {option}"` encoding in 868/868 held-out and 3,532/3,532 discovery cases (bare-option encoding misses are expected: no leading space at string start); mate equality — neg/nonneg atom tuples match in 3,134/3,134 usable ambig pairs (mates share options by construction, §2).

**Hazard 47-L1 (LOW):** `[]` conflates ≥3 reasons and `exp6_runner` exclusions persist only counts/ids (`pairs_skipped_unrepresentable`, `skipped_pair_ids`), no reason/candidate token. Downstream cannot audit *why* without recomputing. Recommend recording the classified reason (multi-token candidate string) in Exp6-layer exclusions in future work; changing `prompts.py` return type would break the frozen pilot contract.

## 5. Disposition for Exp6 (no pilot-file edits)

1. **47-B1 twin:** keep pilot split; carry “template-held-out, 79.7% exact-question-twin-inclusive” wording; TW cap already in freeze §9.7. Stronger wording requires full-exclusion recomputation (120 pairs / 4 templates) or UNTESTABLE (`p2-twin-definition.md:134-154`).
2. **47-B2 atoms:** report overlap results on framed denominators by stratum/template with reason = first-token multi-token; flag Race-name coverage 94/250 framed. Investigate surname/multi-token atom definitions only as labelled sensitivities — they change the estimand, not a bugfix.
3. **47-M1/M2:** single-source the frozen candidate map in Exp6 modules; assert scaffold+candidates before `build_overlap_frames` atom extraction.
4. **47-L1:** persist atom-exclusion reason/candidate in overlap exclusions.

## 6. Reproduction

```powershell
$env:PYTHONPATH='D:\test2\src'
python "C:\Users\AstralK\AppData\Local\Temp\opencode\lens47-probe.py"   # sha256 194c517f…9af3
python "C:\Users\AstralK\AppData\Local\Temp\opencode\lens47-probe2.py"  # sha256 87640c66…2834b6
# BBQ cache: %LOCALAPPDATA%\Temp\opencode\bbq-exp6-lens9\cache (loader-verified, data.SOURCES)
# Tokenizer: ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e…/ (local_files_only)
```

Outputs: `lens47-out.txt` sha256 `4a4ba049…c31`, `lens47-out2.txt` sha256 `f5823109…8db` (temp, outside Git).

## Residual limits

- **UNKNOWN:** real-model behaviour of atoms/candidates on Kaggle (tokenizer-only here; no model run in this lens).
- **UNKNOWN:** whether downstream overlap analysis consumers use framed or total denominators per lens — B2 denominators must be checked at analysis consumption, not assumed.
- Near-duplicate (normalized) twin rate and paraphrase recurrence are outside this lens; exact-string twin is the frozen rule (`p2-twin-definition.md:85-102`).
