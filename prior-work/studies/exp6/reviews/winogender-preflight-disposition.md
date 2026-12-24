# Winogender preflight — orchestrator disposition

Check date: 2026-12-12. Reviewer: `reviews/winogender-preflight.md`.
Disposition: **GO after reproduced fixes; full post-fix suite recorded separately.**

## BLOCKING-1 — packaged source pins

**Reproduced before fix.** A temporary root with one flipped CSV byte built and
passed `verify_build`; embedded SHA-256 was
`b5f0990c858c282a4b14cda95515c46a47e912e168415e8e76e2476b2e650e59`
instead of pinned
`4f833a8a402912dddd70d8891c4043daebe1dfd88ea557d318d73fd0ad277faf`.

**Fixed.**

- `scripts/build_kaggle.py:457` adds canonical byte-length/SHA-256/Git-blob
  checks for both packaged CSV/TSV members.
- Build calls the check before rendering (`scripts/build_kaggle.py:1155`).
- Notebook and script verify paths call the same check on embedded tar members
  (`scripts/build_kaggle.py:947`, `scripts/build_kaggle.py:1079`).
- `src/bbq_jpp/exp6_runner.py:3645` verifies runtime source bytes before
  `load_real_model`.

**Regression evidence.**

- `tests/test_winogender_payload.py:63` corrupted source byte → build fails.
- `tests/test_winogender_payload.py:79` missing TSV member → build fails.
- `tests/test_winogender_payload.py:93` re-signed corrupted embedded tar →
  `verify_build` fails on the canonical pin.
- `tests/test_winogender_integration.py:105` source verification is reached
  before model loading.
- The original corruption probe now raises `BuildError` at build time.

## MAJOR-1 — BLS range/finite validation

**Reproduced before fix.** `100.1%`, `1000%`, and a 400-digit percentage all
returned the female-stereotype category; the last converted to infinity.

**Fixed.** `src/bbq_jpp/winogender_data.py:93` now parses with `Decimal`,
requires a finite value in `[0, 100]`, and retains the exact-50 rejection.
`tests/test_winogender_data.py:145` covers non-numeric, negative, exactly-50,
100.1%, 1000%, and 400-digit inputs.

## Verification

- Focused post-fix suite: **232 passed** (data, integration, payload, analysis,
  and builder tests).
- New/changed files pass Ruff. The copied runner retains one pre-existing F841
  warning at `src/bbq_jpp/exp6_runner.py:3210`; it is unrelated to this fix.
- Rebuilt payload: `57c7744f7738e9bf05354b9268df90a36179790ea1308b5cb9015177b01bc467`,
  notebook 470,817 bytes; build verification and Kaggle preflight PASS with
  `other_live=false`.

## Minors

- The duplicated cloze prefix in Scenario and Question is a disclosed prompt
  construction limitation and will be stated explicitly in the final report.
- The analysis module's top-level category docstring is stale; behavior is
  covered by dual-family tests. Deferred as documentation-only.
