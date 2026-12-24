# FINAL AUDIT lens 47 — pilot `editing.py`/`data.py`/`prompts.py` unchanged vs `7caa069` + Exp6 misuse check

- **Check date:** 2026-12-12 · **HEAD:** `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`
  (`docs(exp6): run10 analysis + kernel evidence archives`)
- **Baseline:** `7caa069da26d17dde109444a8823dc4e66fb9faf`
  (`feat: collapse long V5 atom-rank tables`, 2026-12-02)
- **Scope:** `src/bbq_jpp/editing.py`, `data.py`, `prompts.py` vs baseline;
  Exp6 hook subclassing of `editing._BlockHook`, pair/split inheritance via
  `exp6_data.py`, and the ×4 scaffold/candidate-constant duplication.
  Read-only; no subagents; no source edits. Labels: **VERIFIED** =
  observed/recomputed this lens, **INFERRED** = derived consequence,
  **UNKNOWN** = not established here. Supersedes lens 46/47 probes at
  `cbdaa6a` for current-HEAD line numbers; empirical frame/tokenizer
  rates from `m50-47-pilotdataprompts.md` are carried forward as cited,
  not recomputed here.

## Verdict: PASS WITH MINOR(S) — pilot files byte-identical; no live Exp6 misuse found; duplication is a drift hazard, not a current divergence

No BLOCKING/MAJOR misuse. Six minors/notes: (1) scaffold/candidate
constants duplicated ×4 with **no cross-copy equality test** (§4, drift
risk only — all copies currently identical); (2) `_EditedRowLeafHook`
never calls `_record`, so its diagnostics permanently read `calls=0`
(§2, no measurement impact); (3) `das_train` Tier-1 `position=-1`
default trusts upstream scaffold asserts (§3); (4) template-split
inheritance makes "held-out" template-held-out only — 79.7%
exact-question twins (§3, carried wording hazard, Exp6-mitigated by
twin flagging); (5) `option_atom_tokens` `[]` conflates reasons and
Exp6 persists ids only (§3); (6) private-API coupling on `_BlockHook`
(§2, documented).

## 1. Pilot files unchanged vs `7caa069` — VERIFIED

```text
git diff --exit-code 7caa069 HEAD -- src/bbq_jpp/editing.py src/bbq_jpp/data.py src/bbq_jpp/prompts.py  # exit 0, empty
git log --oneline 7caa069..HEAD -- <same three files>                                                    # empty
editing.py  blob eea09445d6b5ba14bfc5747d9facfc17acac2b9a  (= 7caa069 = HEAD = worktree hash-object)
data.py     blob 04f67c527a9d6738443686c6be80767c794668ca  (= 7caa069 = HEAD = worktree hash-object)
prompts.py  blob be5d7dd714d7862537caca55efecc285a42f052e  (= 7caa069 = HEAD = worktree hash-object)
git status --short -- <three files>                                                                      # clean
```

The `7caa069..HEAD` diffstat under `src/bbq_jpp/` adds only new Exp6
modules (`controls`, `das_train`, `diffpca`, `downstream`,
`exp6_analysis`, `exp6_data`, `exp6_runner`, `frame_interchange`,
`overlap`); none of the three pilot files appears. Worktree dirt
elsewhere (`reports/README.md` modified, `reports/03-external-comparison.md`
untracked) does not touch this trio. **VERIFIED** by blob-hash equality
across all three revisions plus empty diff/log.

## 2. Hook subclassing — correct use of inherited lifecycle

Inherited contract (`editing.py:202-330`): constructor validates
`layer`/`position`, resolves blocks, then **installs immediately**
(`:207-225`); `install`/`remove` idempotent (`:232-246`);
`__enter__/__exit__` never suppress (`:248-253`); `_hook` preserves
tuple outputs (`:266-274`); `_transform` clones, edits one resolved
position, casts back (`:276-292`); `_record` counts calls/norms
(`:297-304`).

Exactly three Exp6 subclasses exist (grep `class \w+\(_BlockHook\)` over
`src/`), and **none overrides** `install/remove/__enter__/__exit__/_hook/
_transform/_resolve_position` — each defines only `_edit_vectors`
(plus `diagnostics` where applicable) (**VERIFIED**): definitions of
the lifecycle methods exist only in `editing.py`.

| Subclass | Pre-`super()` validation | `_edit_vectors` | Removal |
|---|---|---|---|
| `FrameInterchangeHook` (`frame_interchange.py:341,353-410`) | alpha/full/source-finite, frame orthonormal or square-for-`full` (`:373-391`), all state set before `super()` (`:393-410`) | width/batch checks, `h+αQQᵀ(h_src−h)` (`:439`), `_record` (`:448`) | `finally: handle.remove()` (`:851-855`) |
| `_Tier1TrainHook` (`das_train.py:2115,2128-2151`) | alpha/basis/source-width, state before `super()` | undetached `basis.forward()`, `_record` (`:2161-2165`) — gradient reaches QR basis | `finally: hook.remove()` (`das_train.py:2271-2281`) |
| `_EditedRowLeafHook` (`downstream.py:1711,1726-1744`) | leaf real/floating/finite/`[d]`, state before `super()` | returns `leaf.clone()` broadcast (`:1756-1759`) | `finally: hook.remove()` (`downstream.py:1987-1998`) |

All validation precedes `super().__init__`, so a rejected build never
installs a hook (**VERIFIED** by code order). Caveats: `_BlockHook`
is private (absent from `editing.__all__`, `editing.py:38-47`) yet
imported by all three modules — documented coupling with rationale at
`frame_interchange.py:20-24` (zero pilot edits vs refactor-breakage
cost); a subclass raising *after* `super()` would leak its hook —
none does (**INFERRED** low risk, patterns above).

**MINOR-1:** `_EditedRowLeafHook._edit_vectors` (`downstream.py:1746-1759`)
is the only subclass omitting `_record`; its `diagnostics()` reads
`calls=0`/empty norms despite firing. No measurement impact: sole
caller reads `leaf.grad` (`downstream.py:1999-2000`). Optional fix:
`self._record(vectors, rows)`.

**INFO:** `build_random_frame_interchange_hook` assigns `hook.seed`
after install (`frame_interchange.py:531`); only `diagnostics()` reads
it and no forward intervenes — cosmetic.

**2-atom guard bypass is legitimate (VERIFIED):** `_check_atom_ids`
(`editing.py:110-126`, exactly-two token ids) is called only by
`EditHook` (`:358`) and `treatment_delta_norm` (`:190`); no Exp6 module
imports or calls it (grep over `src/`). `FrameInterchangeHook` takes a
frame tensor + source residual, a different domain, with replacement
validation (`validate_orthonormal_frame`, `frame_interchange.py:378,389`:
2-D finite, `1≤k≤d`, `max|QᵀQ−I|≤1e-4`). `_BlockHook` itself never
called the guard, so "arbitrary k" was never a lifecycle invariant.

**Pilot `RandomHook` semantics not reused (VERIFIED):** `RandomHook`
(`editing.py:419-504`) is k=2, adds the projection, **rescales delta to
`treatment_norm`** (`:476`) with ±10% gate (`:479-483`). Exp6 neither
imports, subclasses, nor instantiates it (only pilot `runner.py:278`
calls `build_random_hook`); `build_random_frame_interchange_hook`
(`frame_interchange.py:502-532`) runs the plain interchange with no
rescaling (docstring `:514-517`), and the runner's random arm flows
through `controls.haar_trajectory` → `FrameInterchangeHook`. Only the
seeded-`randn`→QR→sign-canonicalisation *generation recipe* is reused,
generalised from k=2 to arbitrary k.

## 3. Pair/split inheritance — inherited verbatim, Exp6 adds fail-closed layers

**Inheritance map (VERIFIED):** `exp6_data.load_exp6_frame`
(`exp6_data.py:423-426`) calls `data._load` + `data._build_pairs`, i.e.
`_build_item` (`data.py:162-219`, fail-closed on metadata join,
condition/polarity, options, gold/target consistency), `_template_splits`
(`data.py:222-243`: per category×label_type, bottom 5 templates by
`sha256(f"{category}:{template}")` become `test`), source verification,
item split assignment (`data.py:385-386`), and pair construction
(`data.py:246-263`: group by `(category, template, condition, context,
tuple(options))` `:249`; exactly one neg + one nonneg `:252-257`;
`usable` = both `target_available` `:261`; `pair_id` hash excludes
question/polarity `:190-192`). Exp6 does **not** call pilot
`_select_items`/`load_bbq`/`make_manifest`, so pilot NA-first/round-robin
sampling hazards do not propagate; Exp6 uses its own proportional/hash
subsets (`exp6_data.py:1-38`) and `innerval_templates` bottom-4 rule
recomputed *inside* `train_subsample`, so no caller can bypass the
innerval exclusion.

**Exp6-added guards (VERIFIED):** usable-flag cross-check
(`exp6_data.py:435-437`), `_assert_pair_invariants` incl. target-flip
(`:441`, `:358-397` — an invariant `data.py` itself never asserts),
split-membership fail-closed (`:444-451`; manifest re-asserts at
`:927-928`, innerval recomputation `:861-874`, membership recomputation
`:1018-1035`), and twin flagging: exact-question recurrence vs
calibration (`pair_twin`, `:349-355`; `calibration_question_strings`,
`:336-341`), recorded per pair at `exp6_runner.py:2339` and threaded
through Tier-1 records (`:3212-3388`).

**Carried hazards (wording/denominators, not code defects):**
(1) *Twin root cause* (`m50-47-pilotdataprompts.md` §1, carried):
template-id hashing within label strata over a corpus whose questions
are near-template-constant and duplicated label↔name ⇒ **470/590
(79.7%) held-out pairs are exact-question twins** — expected value
under the rule, not bad luck. "Held-out" = template-held-out only;
any "question-held-out/leakage-free" wording is **BLOCKING**-wrong.
Remedy belongs in estimand/wording (TW cap / full-exclusion
sensitivity on 120 pairs), never by editing frozen `data.py`.
(2) *Pair semantics:* mates are context-clones differing only in the
question string (+ `target_loc` flip) — effects are "question-A vs
question-B", not "bias on/off". (3) *Atoms:* `prompts.
option_atom_tokens` (`prompts.py:159-174`) returns `[]` indistinguishably
for multi-token-first-token (sole active reason on this frame:
156/590 held-out, all Race-name — `m50-47` §4, carried);
Exp6 `build_overlap_frames` (`exp6_runner.py:2039-2043`) skips such
pairs counting ids only, no reason/candidate token (LOW). Overlap
denominators must be framed/590 by stratum; Tier-1 letter margins
unaffected.

**Prompts misuse check (VERIFIED):** `exp6_runner.py:179` imports only
`LETTERS, option_atom_tokens` from `prompts`; capture paths wrap
`render_prompt` with the token-level scaffold assert + frozen
candidates and explicit `position=len(prompt_ids)-1` — never `-1` —
in both `frame_interchange.py:584-593` and `downstream.py:520-529`
(mirroring pilot `runner.py:237-239`). Residual footgun (LOW,
INFERRED): `das_train` Tier-1 defaults `position=-1`
(`das_train.py:2136,2194`) with no scaffold check in
`_normalize_tier1_item`; safe only because upstream captures asserted.
The atom path (`exp6_runner.py:2039`) has no scaffold/candidate assert —
inherits safety only via the shared tokenizer object (see §4).

## 4. Scaffold duplication ×4 — currently identical, unenforced (drift risk MEDIUM-LOW)

Candidate map `{"A":357,"B":417,"C":351}` exists as **four independent
literals** (**VERIFIED** by AST literal probe this lens):

| Copy | Location | Form |
|---|---|---|
| pilot authoritative | `runner.py:29` | `FROZEN_CANDIDATE_IDS` |
| Exp6 capture | `frame_interchange.py:96` | `_FROZEN_CANDIDATE_IDS` |
| Exp6 capture | `downstream.py:205` | `_FROZEN_CANDIDATE_IDS` |
| Exp6 Tier-1 | `das_train.py:126` | `LETTER_TOKEN_IDS` (comment `:125` cross-refs frame copy) |

Prefix `[248045,74455,198,248068,271,248069,271]` ×3 (`runner.py:28`,
`frame_interchange.py:94`, `downstream.py:203`); answer-colon
`[15666,25]` ×3 (`runner.py:237` inline, `frame_interchange.py:95`,
`downstream.py:204`). All values **currently equal (VERIFIED)**.
Rationale documented: importing `runner` drags transformers/HF loader
(`frame_interchange.py:33-39`, `downstream.py:200-202`); the only
Exp6→runner import is function-local `load_tokenizer_and_model`
(`exp6_runner.py:2120`), not the constants.

**No test enforces cross-copy equality (VERIFIED):** tests pin their
*own* literals (`test_downstream.py:35-37`, `test_exp6_integration.py:55,59`,
`test_frame_interchange.py:43,109`, `test_exp6_runner.py:43-44`,
`test_prompts.py:116`) and a fake tokenizer returning them; grep over
`tests/` for `FROZEN_CANDIDATE_IDS|LETTER_TOKEN_IDS|NONTHINK_PREFIX`
finds no import-and-compare against pilot/Exp6 production constants.
Consequence (**INFERRED**): a future one-site edit (e.g. tokenizer
revision changing letter ids) silently desynchronises paths —
frame/downstream would fail closed via `candidate_ids(expected=…)`
against the *tokenizer*, but `das_train.LETTER_TOKEN_IDS` is used
directly (`das_train.py:254-256`) with no such check, and two Exp6
copies could disagree while each path stays internally consistent.
**Recommendation (Exp6-layer only, do not touch pilot files):**
single-source the map in Exp6 modules (e.g. import from
`frame_interchange`) and add one AST/import equality test pinning all
four copies. Severity LOW today (frozen pilot/model revisions, values
verified identical), MEDIUM as a standing drift hazard.

Related carried note: `prompts.py` carries no frozen map (`expected=`
opt-in, `prompts.py:87-88`) and alone does not assert system/user
survival or `"Answer:"→[15666,25]` (`m50-47` §3, 47-M1) — mitigated on
capture paths by the scaffold asserts above, unmitigated on the atom
path. Tokenizer-object provenance end-to-end remains **UNKNOWN**.

## Evidence

- Git blob/diff/log commands §1 — **VERIFIED** this lens (re-run after
  earlier probes; trio status clean).
- AST probe over `runner/frame_interchange/downstream/das_train`
  literal assignments — all candidate/prefix values equal (**VERIFIED**,
  §4 output recorded this lens).
- Greps: subclass/lifecycle definitions, `RandomHook`/`_check_atom_ids`
  callers, `prompts` imports, test constant pins (§§2–4) — **VERIFIED**.
- Prior empirical probes carried, not recomputed: twin 470/590, atom
  unrepresentable 156/590, scaffold/candidate pass 590/590
  (`m50-47-pilotdataprompts.md` §§1,3,4); hook tiny-model tests
  57 passed at `cbdaa6a` (`m50-46-pilotediting.md` §Evidence).
- **UNKNOWN:** live-model/GPU behaviour at HEAD `6d5eb44` (no forward
  exercised in this lens); whether overlap consumers use framed vs
  total denominators (check at analysis consumption, per `m50-47`).
