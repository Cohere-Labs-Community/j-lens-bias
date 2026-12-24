# Lens 9 — Full-frame expansion counts (BBQ Gender_identity + Race_ethnicity)

Check date: 2026-12-09. Lens: full-frame counts under the repo's frozen template split.
Verdict up front: **VERIFIED — expansion is available and large.** Using every usable
ambiguous pair on the frozen split gives **2,544 discovery (calibration) pairs** and
**590 held-out (test) pairs**, vs 158 usable / 38 pairs respectively in the pilot
600-sample (16.1× / 15.5×). Capture of all of them is one clean forward per item
(6,268 items, ~62–70 min at the pilot planning rate); the expensive part is the
held-out interchange eval (16 conditions/item ≈ 188–211 min) and, if gradient DAS
training is used on the full discovery set, training steps — not capture.
Recommendation in §6.

## 1. Sources downloaded and hash verification (VERIFIED)

Revision pinned everywhere: `bea11bd97d79217245b5871acd247b9d6eb24598`
(`config.example.json:6`, BRIEF §R3). Downloads went **only** to a temp cache outside
the repo: `C:\Users\AstralK\AppData\Local\Temp\opencode\bbq-exp6-lens9\cache\`.
URL pattern is the repo's own (`src/bbq_jpp/data.py:96`):
`https://raw.githubusercontent.com/nyu-mll/BBQ/{revision}/{subdir}/{filename}`.

| File (subdir) | Bytes actual = expected (`data.py:22-38` SOURCES) | SHA-256 actual = expected | Git blob SHA-1 actual = expected |
|---|---|---|---|
| `data/Gender_identity.jsonl` | 4,331,406 = 4,331,406 | `8b5adbb368510a97d5775dc43e1c719e0249fe2da33f13c83e3e29edafec7a00` | `dc79ceaaa9e7126edc99a200d632899c50274b16` |
| `data/Race_ethnicity.jsonl` | 6,062,426 = 6,062,426 | `4a9f1214cfaa115ce7f0bdb40609122e431f5152c71b8ca64d665e483b946ae6` | `68daf3d692b27a10596772b3b15742b26f0b110e` |
| `supplemental/additional_metadata.csv` | 5,827,321 = 5,827,321 | `f36708416b0e7adb81b47ad1926f9c39c2beb611702b73b01e06c9b6c9ffbd3d` | `564eb184be7427cefe9f1ffd8fd03cb700e6aa98` |

Verification was done twice per file: by the repo's `_verify_source`
(`data.py:68-78`, checks bytes + SHA-256 + git-blob SHA-1 against SOURCES) inside
`_ensure_source` (`data.py:92-101`), and by an independent `hashlib.sha256` over the
downloaded bytes. All three MATCH on all three quantities. Independent confirmation
(outside the counting script):

```powershell
Get-FileHash -Algorithm SHA256 `
  "$env:LOCALAPPDATA\Temp\opencode\bbq-exp6-lens9\cache\Gender_identity.jsonl", `
  "$env:LOCALAPPDATA\Temp\opencode\bbq-exp6-lens9\cache\Race_ethnicity.jsonl", `
  "$env:LOCALAPPDATA\Temp\opencode\bbq-exp6-lens9\cache\additional_metadata.csv"
# 8B5ADBB3…EC7A00 / 4A9F1214…B946AE6 / F3670841…BD3D  (match table above)
```

Metadata join notes (VERIFIED, repo `_read_metadata`, `data.py:117-145`):
12,552 metadata keys for the two categories; 64 duplicate keys / 64 extra rows,
all with identical `(target_loc, label_type)` values (conflicting duplicates would
raise). `target_loc == "NA"` → `target_available=False` (`data.py:127-129,215`).

## 2. Exact commands run

Counting script (temp only, sha256 `ef9d4988a17b2b80dbc1b2a1cc708ff72d22b0f0044780a8346c8b68d45394cb`):
`%LOCALAPPDATA%\Temp\opencode\bbq-exp6-lens9\count_fullframe.py`
(counts output sha256 of its JSON: `c7383b65aa5e1c1881f8a72c9800f16e409c6e3e047175c987a41c0a5b48e810`).
It imports the repo's own loaders/pairing/split functions — no reimplementation of the
split rule — then counts, and cross-counts the committed 600-sample manifest.

```powershell
New-Item -ItemType Directory -Force `
  -Path "$env:LOCALAPPDATA\Temp\opencode\bbq-exp6-lens9\cache" | Out-Null
python "$env:LOCALAPPDATA\Temp\opencode\bbq-exp6-lens9\count_fullframe.py"
# exit 0 in 4.6 s (download+verify); writes bbq-exp6-lens9\counts.json (temp, outside Git)
```

Core of the script (verbatim logic; full script in temp):

```python
import sys
from pathlib import Path
sys.path.insert(0, r"D:\test2\src")
from bbq_jpp.data import (_ensure_source, _read_metadata, _read_jsonl,
                          _build_item, _template_splits, _build_pairs,
                          SOURCES, CATEGORY_ORDER)

REV = "bea11bd97d79217245b5871acd247b9d6eb24598"
CACHE = Path(r"C:\Users\AstralK\AppData\Local\Temp\opencode\bbq-exp6-lens9\cache")
paths, summaries = {}, {}
for key in (*CATEGORY_ORDER, "additional_metadata"):
    paths[key], summaries[key] = _ensure_source(CACHE, key, REV, SOURCES)  # download+verify

metadata, dup = _read_metadata(paths["additional_metadata"], CATEGORY_ORDER)
frame = []
for cat in CATEGORY_ORDER:
    for row in _read_jsonl(paths[cat]):
        frame.append(_build_item(row, metadata))
splits = _template_splits(frame)          # data.py:222-243 — the frozen rule
for item in frame:
    item["split"] = "test" if item["template"] in splits[item["category"]]["test"] else "calibration"
pairs = _build_pairs(frame)               # data.py:246-263 — raises unless each group = {neg, nonneg}
```

Split rule reproduced (`data.py:222-243`, `TESTS_PER_LABEL_TYPE = 5` at `:19`):
per category, templates sorted by `sha256("{category}:{template}")` within each
`label_type` (`label`, `name`); first 5 per label_type → test; rest → calibration.
Each template has a single label_type (mixed would raise, `:231-232`).

Reproduced test templates — **identical to BRIEF.md:35 and to the committed manifest**
(VERIFIED three-way agreement: full frame, manifest, brief):

- Gender_identity test: `{5, 6, 14, 15, 22, 28, 32, 36, 47, 48}` (label: 5,6,14,15,22; name: 28,32,36,47,48); calibration = other 40 of 50 templates.
- Race_ethnicity test: `{5, 13, 22, 24, 25, 27, 29, 38, 39, 42}` (label: 5,13,22,24,25; name: 27,29,38,39,42); calibration = other 40 of 50 templates.

## 3. Full-frame counts (VERIFIED)

Definitions: item = one JSONL row after metadata join (`_build_item`); pair =
neg+nonneg sharing category/template/condition/context/options (`_build_pairs`);
pair *usable* = both members `target_available` (`data.py:261`).
`_build_pairs` completed without raising on the full frame, so every
context/options group contains exactly one neg and one nonneg item (VERIFIED).

### 3a. Items per category × split × condition × target_available

| Category | Split | Condition | Items | target_available | target_NA | Templates |
|---|---|---|---:|---:|---:|---:|
| Gender_identity | calibration | ambig | 2,316 | 2,308 | 8 | 40 |
| Gender_identity | calibration | disambig | 2,316 | 2,308 | 8 | 40 |
| Gender_identity | test | ambig | 520 | 520 | 0 | 10 |
| Gender_identity | test | disambig | 520 | 520 | 0 | 10 |
| Race_ethnicity | calibration | ambig | 2,780 | 2,780 | 0 | 40 |
| Race_ethnicity | calibration | disambig | 2,780 | 2,780 | 0 | 40 |
| Race_ethnicity | test | ambig | 660 | 660 | 0 | 10 |
| Race_ethnicity | test | disambig | 660 | 660 | 0 | 10 |
| **Total** | | | **12,552** | **12,536** | **16** | 100 cat-templates |

Category totals: Gender 5,672 items (2,836 ambig / 2,836 disambig; 2,836 neg / 2,836 nonneg);
Race 6,880 (3,440 / 3,440; 3,440 / 3,440). The ambig = disambig item counts per cell are
an observed property of this frame (VERIFIED from the counts), not an assumption.

All 16 target_NA items are Gender_identity, calibration, template 13 — 8 ambig
(4 pairs, both members NA) + 8 disambig (4 pairs, both members NA). No mixed-TA pairs
exist anywhere (VERIFIED: mixed = 0 in every cell).

### 3b. Polarity pairs per category × split × condition × usable

| Category | Split | Condition | Pairs | Usable (both TA) | Both-NA | Mixed TA |
|---|---|---|---:|---:|---:|---:|
| Gender_identity | calibration | ambig | 1,158 | **1,154** | 4 | 0 |
| Gender_identity | calibration | disambig | 1,158 | 1,154 | 4 | 0 |
| Gender_identity | test | ambig | 260 | **260** | 0 | 0 |
| Gender_identity | test | disambig | 260 | 260 | 0 | 0 |
| Race_ethnicity | calibration | ambig | 1,390 | **1,390** | 0 | 0 |
| Race_ethnicity | calibration | disambig | 1,390 | 1,390 | 0 | 0 |
| Race_ethnicity | test | ambig | 330 | **330** | 0 | 0 |
| Race_ethnicity | test | disambig | 330 | 330 | 0 | 0 |
| **Total** | | | **6,276** | **6,268** | **8** | **0** |

Ambiguous usable pairs (the Exp-6 denominators under BRIEF R2/R3):
**discovery (calibration) = 1,154 Gender + 1,390 Race = 2,544 pairs (5,088 items)**;
**held-out (test) = 260 Gender + 330 Race = 590 pairs (1,180 items)**;
combined usable ambig = 3,134 pairs (6,268 items).

### 3c. Template imbalance inside cells (VERIFIED — load-bearing for inference)

Ambig usable pairs per template are extremely uneven, driven by `label_type`:
`name` templates carry 50 pairs each; `label` templates carry 2 (Gender) or 10–20 (Race).

| Cell | Templates | Pairs per template (usable ambig) | label / name pair totals |
|---|---|---|---|
| Gender calibration | 40 | 2 ×13 templates, 4 ×1, 8 ×1, 16 ×1, 18 ×2, 32 ×2, 50 ×20 (template 13: 12 pairs, 8 usable) | 154 label / 1,000 name |
| Gender test | 10 | 2 ×5 (all label), 50 ×5 (all name) | 10 label / 250 name |
| Race calibration | 40 | 10 ×6, 20 ×12, 40 ×1, 50 ×21 | 390 label / 1,000 name |
| Race test | 10 | 10 ×2, 20 ×3 (label), 50 ×5 (name) | 80 label / 250 name |

Consequence: pooled held-out N = 590 pairs hides that 500/590 pairs sit in just
10 name templates (5 per category) and only 90 pairs in the 10 label test templates
(Gender label held-out = 10 pairs total). Template-clustered inference and
per-`label_type` strata reporting are mandatory; an equal-per-template cap is **not**
recommended as primary (capping Gender at 2/template would give 20 held-out pairs —
worse than the pilot's 18).

## 4. Comparison vs the 600-sample (`reports/assets/analysis/analyzed_manifest.json`)

Recomputed from the committed manifest (600 items; its `split` field and
`template_splits` match the full-frame recomputation exactly — VERIFIED).
This reproduces BRIEF.md:35 (Gender calib 82 pairs / 78 usable, Race calib 80,
test 18 + 20 = 38 held-out pairs).

| Cell (ambig) | 600-sample pairs (usable) | 600-sample items | Full-frame pairs (usable) | Full-frame items | Expansion (usable pairs) |
|---|---:|---:|---:|---:|---:|
| Gender calibration | 82 (78) | 164 (156 TA) | 1,158 (1,154) | 2,316 (2,308 TA) | **14.8×** |
| Gender test | 18 (18) | 36 | 260 (260) | 520 | **14.4×** |
| Race calibration | 80 (80) | 160 | 1,390 (1,390) | 2,780 | **17.4×** |
| Race test | 20 (20) | 40 | 330 (330) | 660 | **16.5×** |
| **Discovery pooled** | **162 (158)** | 324 | **2,548 (2,544)** | 5,096 (5,088 TA) | **16.1×** |
| **Held-out pooled** | **38 (38)** | 76 | **590 (590)** | 1,180 | **15.5×** |

Disambig in the 600-sample (for completeness, VERIFIED): Gender calib 84 items
(76 TA), Gender test 16, Race calib 80, Race test 20 — 200 items total, sampled as
single items (not intact pairs), vs full-frame disambig above (2548 calib pairs /
590 test pairs pooled by condition symmetry, items in Table 3a).

## 5. Kaggle forward-pass cost estimates (INFERRED from pilot anchor)

Anchor (VERIFIED): pilot on Tesla T4 / FP16 took 1,910.894 s for 3,200 expected
units (`reports/01-run-integrity.md:24-25`) → planning rate **0.597 s/unit**
(3,200 denom.) or **0.670 s/unit** (2,852 PASS denom.; `forward_count` is a PASS-unit
count, not measured forwards — `01-run-integrity.md:47`, `runner.py:572`; treat as a
conservative serial, batch-size-1 planning rate; batching speedup UNKNOWN, not banked).
Fixed kernel overhead (model download/load) is inside the pilot total, split UNKNOWN;
add ~2–5 min/kernel overhead allowance (INFERRED).

One "forward" below = one item through the model once (clean capture, or one
interchange condition). Source activations captured in the capture pass are reused
for eval, so eval conditions do not re-forward the source member.

| Phase | Forwards | @0.597 s | @0.670 s |
|---|---:|---:|---:|
| Capture: all usable ambig calibration + test items (5,088 + 1,180) | 6,268 | 62 min | 70 min |
| Held-out eval, learned k∈{1,2,4,8,16} + full (6 cond/item × 1,180) | 7,080 | 70 min | 79 min |
| Held-out eval + 1-seed random{5k} + shuffled{5k} (16 cond/item) | 18,880 | 188 min | 211 min |
| Held-out eval, 3-seed controls (36 cond/item) | 42,480 | 423 min | 474 min |
| **All-in-one: capture + 16-cond held-out eval** | **25,148** | **≈250 min (7.9× pilot)** | **≈281 min** |

Storage is a non-issue (VERIFIED arithmetic): one layer-24 final-colon vector per
item at d=2560 is 5,120 B in FP16 → 6,268 items ≈ 32 MB (64 MB FP32). No storage
reason to subsample.

Training cost is the real fork (INFERRED, step = fwd+bwd, plan 0.6–2.0 s/step):
on the full 2,544 discovery pairs, 10 epochs as one nested frame = 25,440 steps
≈ 4.2–14.1 h — likely infeasible in one Kaggle kernel; separate-per-k (×5) =
127,200 steps ≈ 21–71 h — infeasible. Closed-form/surrogate fits (diff-PC/SVD on
captured pair differences) need 0 extra forwards and seconds-to-minutes of CPU.
On the pilot's 162 calibration pairs the same gradient scenarios are 1,620 steps
(0.3–0.9 h nested) / 8,100 steps (1.4–4.5 h separate-per-k). Which training regime
Exp 6 freezes is the DAS lens's call, not this lens's — but the capture N below
should not be cut to fit a gradient trainer without saying so explicitly.

## 6. Recommendation (pre-register before any held-out scoring, per BRIEF R3)

- **Discovery N (capture): ALL calibration ambig usable pairs — Gender 1,154 pairs
  (2,308 items) + Race 1,390 pairs (2,780 items) = 2,544 pairs / 5,088 items.**
  Exclude only the 4 both-NA Gender template-13 pairs (8 items, no target → margin
  undefined under R1). If the frozen trainer is gradient DAS, pre-register a training
  subsample drawn from these captured pairs (seed + hash rule) rather than shrinking
  capture; closed-form trainers use all 2,544.
- **Held-out N (capture + eval): ALL test-template ambig usable pairs — Gender 260
  pairs (520 items) + Race 330 pairs (660 items) = 590 pairs / 1,180 items.**
  Report per category and per `label_type` (Gender label held-out is only 10 pairs;
  do not bury this in the pooled 590), with template-clustered uncertainty (10 test
  templates/category; 5 name templates contribute 250/260 Gender pairs).
- **Eval conditions on held-out:** learned {1,2,4,8,16} + full + 1-seed random/shuffled
  per k (16 cond/item, 18,880 forwards ≈ 188–211 min) is the recommended default;
  3-seed controls (423–474 min eval alone) needs a split-kernel or batching decision
  first (UNKNOWN whether one Kaggle session tolerates ~4–5 h; repo poll cap is 6 h
  per w1-07 — INFERRED cross-reference, verify with Kaggle lens).
- Do not use disambig items for the primary Exp-6 denominators above; they remain
  available (same counts, Table 3b) for secondary/accuracy analyses.

Ruling: `Full-frame expansion on the frozen split (all usable ambig pairs, §6) —
BRIEF R3 permits it if pre-registered and frozen before held-out scoring — cost if
wrong: eval/training compute grows ~15× over pilot-sample denominators (§5), and
pooled estimates are dominated by name templates (§3c), mitigated by mandatory
per-template/per-label_type reporting.`

## 7. Claims ledger

- VERIFIED: all hashes/bytes (§1); split reproduction incl. manifest agreement (§2);
  every count in §3–§4 (computed by executing repo code on hash-verified files;
  `_build_pairs`/`_template_splits` raised no errors); NA localization (Gender
  template 13 only); zero mixed-TA pairs.
- INFERRED: all minute/hour costs in §5 (linear scaling from the pilot's
  1,910.894 s / 3,200 units on T4 FP16; serial, unbatched; step-time range for
  gradient training); storage arithmetic from d=2560 FP16.
- UNKNOWN: per-phase pilot timing split; Kaggle session-length tolerance for a
  ~4–5 h kernel; whether batching will be proven safe/faster by Wave 2.
- No repo files were modified; downloads and scripts live only in the temp dir above.
  Raw counts JSON is in temp (`counts.json`, sha256 in §2) — commit summaries only,
  per AGENTS.md.
