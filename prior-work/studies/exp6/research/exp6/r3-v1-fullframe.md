# R3-v1 verifier — independent reproduction of w1-09 full-frame counts

Check date: 2026-12-09. Verifier role: independent reproduction of
`research/exp6/w1-09-fullframe.md` (Lens 9) using repo code in
`src/bbq_jpp/data.py`. No subagents used. Repo read-only except this deliverable;
script/counts/cache live only under
`%LOCALAPPDATA%\Temp\opencode\bbq-exp6-r3-v1\` (temp, outside Git).

**Verdict up front: VERIFIED — all five tasked counts MATCH w1-09 exactly
(delta 0 on every count).** Calibration usable ambig pairs Gender 1,154 /
Race 1,390; test usable ambig pairs Gender 260 / Race 330; `target_NA` items
16. Derived pooled totals also match w1-09: discovery 2,544, held-out 590.

## 1. Tasked counts — reproduced vs expected (VERIFIED by execution)

Definitions (repo): pair = neg+nonneg sharing category/template/condition/
context/options (`_build_pairs`, `data.py:246-263`); pair *usable* = both
members `target_available` (`data.py:261`); split = repo `_template_splits`
(`data.py:222-243`), applied by the loader (`data.py:384-386`). The split rule
was **not** reimplemented in verifier code.

| # | Count | w1-09 / task expected | Reproduced (this run) | Δ | Verdict |
|---|---|---:|---:|---:|---|
| 1 | Usable ambig pairs, Gender_identity, calibration | 1,154 | 1,154 | 0 | **MATCH** |
| 2 | Usable ambig pairs, Race_ethnicity, calibration | 1,390 | 1,390 | 0 | **MATCH** |
| 3 | Usable ambig pairs, Gender_identity, test | 260 | 260 | 0 | **MATCH** |
| 4 | Usable ambig pairs, Race_ethnicity, test | 330 | 330 | 0 | **MATCH** |
| 5 | `target_NA` items (frame total, `target_available=False`) | 16 | 16 | 0 | **MATCH** |
| — | Derived: usable ambig calibration pooled (1+2) | 2,544 (`w1-09:5,144`) | 2,544 | 0 | **MATCH** |
| — | Derived: usable ambig test pooled (3+4) | 590 (`w1-09:5,145`) | 590 | 0 | **MATCH** |

Mismatch count: **0 of 5 tasked counts; 0 of 7 rows incl. derived pooled.**

## 2. Source integrity — verifier-owned hash check vs `data.SOURCES` (VERIFIED)

Provenance: repo HEAD `7caa069da26d17dde109444a8823dc4e66fb9faf`;
`src/bbq_jpp/data.py` SHA-256
`5aa3a563830bfb41d01fa5ee0f7f7c224cca0c0dd132f02227b9fb91e4985279`
(`git status -- src/bbq_jpp/data.py` clean); Python 3.14.0;
`bbq_revision` = `bea11bd97d79217245b5871acd247b9d6eb24598`
(`config.example.json:6`, asserted in script). `SOURCES` spec:
`data.py:22-38`.

Lens9 cache (`%LOCALAPPDATA%\Temp\opencode\bbq-exp6-lens9\cache`) existed.
The verifier script recomputed bytes / SHA-256 / git-blob SHA-1 with its own
`hashlib` code (not repo `_verify_source`, `data.py:68-78`) and compared every
value to `data.SOURCES`. All three files matched on all three quantities, so
the lens9 cache was reused read-only (`cache_source =
lens9-cache-reused-readonly-after-own-hash-match`); the script's fallback —
download pinned files via repo `_ensure_source` (`data.py:92-101`) into its own
`bbq-exp6-r3-v1\cache`, never the repo — was coded but **not taken** (own cache
dir was not created). A second, separate channel (`Get-FileHash`, §5) gave the
same SHA-256 values.

| File | Bytes actual = expected | SHA-256 actual = expected (`data.SOURCES`) | Git blob SHA-1 actual = expected | Hash verdict |
|---|---|---|---|---|
| `Gender_identity.jsonl` | 4,331,406 = 4,331,406 | `8b5adbb368510a97d5775dc43e1c719e0249fe2da33f13c83e3e29edafec7a00` | `dc79ceaaa9e7126edc99a200d632899c50274b16` | **MATCH** |
| `Race_ethnicity.jsonl` | 6,062,426 = 6,062,426 | `4a9f1214cfaa115ce7f0bdb40609122e431f5152c71b8ca64d665e483b946ae6` | `68daf3d692b27a10596772b3b15742b26f0b110e` | **MATCH** |
| `additional_metadata.csv` | 5,827,321 = 5,827,321 | `f36708416b0e7adb81b47ad1926f9c39c2beb611702b73b01e06c9b6c9ffbd3d` | `564eb184be7427cefe9f1ffd8fd03cb700e6aa98` | **MATCH** |

Because the loader (`load_frame` → `_load` → `_ensure_source`) re-verifies the
same spec on load, execution succeeding is a third confirmation; no integrity
exception was raised.

## 3. Supplementary reproduced frame (context; all VERIFIED this run)

Full pair table from `_build_pairs(frame)` — agrees cell-for-cell with
w1-09 Table 3b (`w1-09-fullframe.md:131-141`):

| Category | Split | Condition | Pairs | Usable | Both-NA | Mixed TA |
|---|---|---|---:|---:|---:|---:|
| Gender_identity | calibration | ambig | 1,158 | 1,154 | 4 | 0 |
| Gender_identity | calibration | disambig | 1,158 | 1,154 | 4 | 0 |
| Gender_identity | test | ambig | 260 | 260 | 0 | 0 |
| Gender_identity | test | disambig | 260 | 260 | 0 | 0 |
| Race_ethnicity | calibration | ambig | 1,390 | 1,390 | 0 | 0 |
| Race_ethnicity | calibration | disambig | 1,390 | 1,390 | 0 | 0 |
| Race_ethnicity | test | ambig | 330 | 330 | 0 | 0 |
| Race_ethnicity | test | disambig | 330 | 330 | 0 | 0 |

- Frame items: **12,552** (matches w1-09 Table 3a total).
- `target_NA` items by cell: Gender calibration ambig 8 + disambig 8; every
  other category×split×condition cell 0; total **16** (count #5 above).
- Test templates from repo `_template_splits(frame)` — identical to w1-09 §2:
  Gender `{5,6,14,15,22,28,32,36,47,48}`; Race `{5,13,22,24,25,27,29,38,39,42}`;
  40 calibration templates per category.
- `_build_pairs` completed without raising, so every context/options group
  holds exactly one neg + one nonneg item (repo invariant, `data.py:252-253`).

## 4. Method — repo code used, nothing reimplemented

- Loader: public `load_frame(cache_dir, config)` (`data.py:407-410`), config
  read from repo `config.example.json`. This runs `_load`
  (`data.py:369-404`): `_ensure_source` per file, `_read_metadata`,
  `_build_item` per row, `_template_splits`, split assignment (`:385-386`).
- Split/pairing: `_template_splits(frame)` and `_build_pairs(frame)` imported
  from `bbq_jpp.data` and called directly. Verifier code contains no split
  logic; its only counting glue is filtering observed `pair["usable"]` /
  `item["target_available"]` by category/split/condition and asserting
  neg/nonneg split agreement within a pair.
- Hashes: verifier-owned `hashlib` block in §6, compared to imported
  `data.SOURCES` — independent of repo `_verify_source`/`_sha256_bytes`.

## 5. Exact commands run

```powershell
# Provenance / cleanliness (repo read-only checks)
git -C D:\test2 rev-parse HEAD          # 7caa069da26d17dde109444a8823dc4e66fb9faf
git -C D:\test2 status --short -- src/bbq_jpp/data.py   # (empty = clean)
Get-FileHash -Algorithm SHA256 D:\test2\src\bbq_jpp\data.py
# 5AA3A563830BFB41D01FA5EE0F7F7C224CCA0C0DD132F02227B9FB91E4985279
python --version                        # Python 3.14.0

# Independent SHA-256 channel over the lens9 cache (before the script run)
$c="$env:LOCALAPPDATA\Temp\opencode\bbq-exp6-lens9\cache"
Get-FileHash -Algorithm SHA256 "$c\Gender_identity.jsonl","$c\Race_ethnicity.jsonl","$c\additional_metadata.csv"
# 8B5ADBB3…EC7A00 / 4A9F1214…B946AE6 / F3670841…BD3D  (match §2)

# Reproduction run (script verbatim in §6; writes counts.json next to itself)
python "$env:LOCALAPPDATA\Temp\opencode\bbq-exp6-r3-v1\verify_fullframe.py"
# exit 0; prints the counts JSON (values in §1/§3)

# Artifact hashes after the run
Get-FileHash -Algorithm SHA256 `
  "$env:LOCALAPPDATA\Temp\opencode\bbq-exp6-r3-v1\verify_fullframe.py", `
  "$env:LOCALAPPDATA\Temp\opencode\bbq-exp6-r3-v1\counts.json"
# verify_fullframe.py 3A54517EF42860737EE06457900CD9A369C1834FFC46CC8E3ACC49F7DBFFA007
# counts.json         A95037F1500244B8F51357176702397BC55D02D02E876C924ACD55FCB15C6D8D
```

No files were written to the repo by the run; the only repo write is this
deliverable. Raw `counts.json` stays in temp (commit summaries/hashes only,
per AGENTS.md).

## 6. Exact verification code (verbatim, as executed)

Stored at `%LOCALAPPDATA%\Temp\opencode\bbq-exp6-r3-v1\verify_fullframe.py`
(SHA-256 above). Reproduced here in full so the run is auditable without
access to temp:

```python
"""Independent verifier (r3-v1): reproduce w1-09 full-frame counts.

Uses ONLY repo loaders/pairing/split: load_frame (-> _load -> _template_splits)
and _build_pairs from src/bbq_jpp/data.py. Split is NOT reimplemented.
Hash check below is verifier-owned hashlib code compared against data.SOURCES.
Input cache: lens9 cache if all 3 files match SOURCES; else download pinned
files via repo _ensure_source into THIS script's own cache dir (never repo).
Writes counts JSON next to this script; prints it.
"""
import hashlib, json, sys
from pathlib import Path

sys.path.insert(0, r"D:\test2\src")
from bbq_jpp.data import SOURCES, _build_pairs, _ensure_source, _template_splits, load_frame

REV = "bea11bd97d79217245b5871acd247b9d6eb24598"  # config.example.json:6
LENS9_CACHE = Path(r"C:\Users\AstralK\AppData\Local\Temp\opencode\bbq-exp6-lens9\cache")
OWN_CACHE = Path(__file__).resolve().parent / "cache"
OUT = Path(__file__).resolve().parent / "counts.json"

def own_hashes(path: Path):
    data = path.read_bytes()
    return {
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "git_blob_sha1": hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest(),
    }

def check(cache: Path):
    res = {}
    ok_all = True
    for key, spec in SOURCES.items():
        p = cache / spec["filename"]
        if not p.exists():
            res[key] = {"exists": False}; ok_all = False; continue
        actual = own_hashes(p)
        match = all(actual[k] == spec[k] for k in ("bytes", "sha256", "git_blob_sha1"))
        res[key] = {"exists": True, "actual": actual, "expected": {k: spec[k] for k in ("bytes", "sha256", "git_blob_sha1")}, "match": match}
        ok_all = ok_all and match
    return ok_all, res

ok, lens9_check = check(LENS9_CACHE)
if ok:
    cache_used, cache_source, hash_check = LENS9_CACHE, "lens9-cache-reused-readonly-after-own-hash-match", lens9_check
else:
    OWN_CACHE.mkdir(parents=True, exist_ok=True)
    for key in SOURCES:
        _ensure_source(OWN_CACHE, key, REV, SOURCES)  # repo download+verify
    ok2, own_check = check(OWN_CACHE)
    assert ok2, f"own-cache hash mismatch after download: {own_check}"
    cache_used, cache_source, hash_check = OWN_CACHE, "downloaded-pinned-to-own-cache", own_check

config = json.loads(Path(r"D:\test2\config.example.json").read_text(encoding="utf-8"))
assert config["bbq_revision"] == REV, config["bbq_revision"]

frame = load_frame(cache_used, config)          # repo loader; sets item["split"] via _load/_template_splits
splits = _template_splits(frame)                # repo split rule, recomputed for reporting (not reimplemented)
pairs = _build_pairs(frame)                     # repo pairing; raises unless each group = {neg, nonneg}

def pair_split(p):
    assert p["neg"]["split"] == p["nonneg"]["split"] == p["neg"]["split"]
    return p["neg"]["split"]

counts = {}
for cat in ("Gender_identity", "Race_ethnicity"):
    for split in ("calibration", "test"):
        for cond in ("ambig", "disambig"):
            ps = [p for p in pairs if p["category"] == cat and p["condition"] == cond and pair_split(p) == split]
            counts[f"{cat}|{split}|{cond}"] = {
                "pairs": len(ps),
                "usable_pairs": sum(p["usable"] for p in ps),   # both members target_available (data.py:261)
                "both_na_pairs": sum((not p["neg"]["target_available"]) and (not p["nonneg"]["target_available"]) for p in ps),
                "mixed_pairs": sum(p["neg"]["target_available"] != p["nonneg"]["target_available"] for p in ps),
            }

target_na_items = [i for i in frame if not i["target_available"]]
result = {
    "cache_source": cache_source,
    "cache_used": str(cache_used),
    "bbq_revision": REV,
    "hash_check": hash_check,
    "frame_items": len(frame),
    "target_na_items_total": len(target_na_items),
    "target_na_by_category_split_condition": {
        f"{c}|{s}|{cond}": sum(1 for i in target_na_items if i["category"] == c and i["split"] == s and i["condition"] == cond)
        for c in ("Gender_identity", "Race_ethnicity") for s in ("calibration", "test") for cond in ("ambig", "disambig")
    },
    "pair_counts": counts,
    "test_templates": {c: splits[c]["test"] for c in splits},
    "n_templates": {c: {"calibration": len(splits[c]["calibration"]), "test": len(splits[c]["test"])} for c in splits},
}
OUT.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
print(json.dumps(result, indent=2, sort_keys=True))
print(f"WROTE {OUT} sha256={hashlib.sha256(OUT.read_bytes()).hexdigest()}")
```

## 7. Claims ledger and limitations

- **VERIFIED:** every count in §1 and §3 (computed by executing repo loaders /
  `_build_pairs` / `_template_splits` on hash-verified files); all hash
  equalities in §2 (three channels: verifier `hashlib`, PowerShell
  `Get-FileHash`, loader re-verification); test-template lists; zero
  mixed-TA pairs; `target_NA` localization to Gender calibration (8 ambig +
  8 disambig).
- **INFERRED:** none needed for the tasked verdicts — each is a direct count
  or a sum of two reproduced counts (pooled rows).
- **UNKNOWN / out of scope:** Kaggle capture/eval costs and all other w1-09
  §5–§6 estimates were **not** re-derived here (counts lens only); whether a
  fresh network download would yield byte-identical files was not tested
  because the tasked fallback triggers only on hash mismatch/missing files.
- Independence note: the *data files* are the lens9 cache copies, but bit-for-
  bit identity to the pinned spec was re-established by verifier-owned hashing
  (§2) before counting; the counting code, hash check, and temp artifacts are
  this verifier's own (§5–§6), and the split/pairing logic is the repo's, not
  Lens 9's script.
