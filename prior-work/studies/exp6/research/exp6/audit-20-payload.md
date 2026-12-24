# AUDIT 20 — Payload integrity

**Check date:** 2026-12-09
**Status:** PASS — no payload drift detected; **not BLOCKING**.
**Target (as supplied):** `astralks/asura212` `qj-2bcb1fa28948-s0`, RUNNING.
**Committed HEAD:** `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69` (2026-12-09T19:09:30+05:30).

## Scope and method

1. Exported exactly `HEAD` with `git archive` to a temporary directory outside the repository and built from that exported tree, so unrelated working-tree changes could not affect the result.
2. Ran the exported `scripts/build_kaggle.py build` with:
   - `--account asura212`
   - `--shard 0`
   - `--config <export>/config.exp6.json`
   - `--entrypoint bbq_jpp.exp6_runner`
   - output `<temp>/rebuilt` (fresh build; `reused: false`)
3. Ran `scripts/build_kaggle.py verify` against both `build/kaggle/qj-exp6` and the fresh rebuild; both returned `ok: true`.
4. Compared payload fields, every artifact's bytes/digest, the complete harness map and tar digest, and all build-record fields except the intentionally variable `created_at`.
5. Independently parsed the notebook's embedded config, normalized the HEAD config as the builder does (`output_dir=/kaggle/working/outputs`, `cache_dir=/kaggle/temp/cache`; JSON indent 2, sorted keys, trailing newline), and compared bytes and JSON values.
6. No Kaggle API/network contact was made.

Temporary audit root: `C:\Users\AstralK\AppData\Local\Temp\opencode\audit20-payload` (outside Git). The complete machine-readable comparison is `comparison.json` in that directory; it is not committed.

## VERIFIED results

| Field | Reference `build/kaggle/qj-exp6` | Fresh HEAD rebuild | Equal |
|---|---|---|---|
| `payload_hash` | `2bcb1fa28948b786e5fc7f6038f2d4e8920a256737076c89477abfca79a7e0ea` | `2bcb1fa28948b786e5fc7f6038f2d4e8920a256737076c89477abfca79a7e0ea` | YES |
| `slug` | `qj-2bcb1fa28948-s0` | `qj-2bcb1fa28948-s0` | YES |
| `kernel_ref` | `asura212/qj-2bcb1fa28948-s0` | `asura212/qj-2bcb1fa28948-s0` | YES |
| `notebook_bytes` | `362794` | `362794` | YES |
| `entrypoint` | `bbq_jpp.exp6_runner` | `bbq_jpp.exp6_runner` | YES |
| `config_kind` | `exp6` | `exp6` | YES |
| `embedded_config_sha256` | `ecfc465f72831b5d89a33c34e725cfdd322f5befa6035d221843a39d2588a16f` | `ecfc465f72831b5d89a33c34e725cfdd322f5befa6035d221843a39d2588a16f` | YES |
| `harness_tar_sha256` | `8cdd5831d6b36781c1592f3e862a18b037982b822bce812e6e4b0e6b6593f759` | `8cdd5831d6b36781c1592f3e862a18b037982b822bce812e6e4b0e6b6593f759` | YES |

### Artifact byte comparison

| Artifact | Bytes | SHA-256 (reference = rebuild) | Byte-identical |
|---|---:|---|---|
| `run.ipynb` | 362794 | `d2e2884a92a7858438ac40fa50a41d3a390f9eb191036165e66ad6d81b8a8e34` | YES |
| `config.json` | 1158 | `ecfc465f72831b5d89a33c34e725cfdd322f5befa6035d221843a39d2588a16f` | YES |
| `kernel-metadata.json` | 328 | `769bd7190cb725c0d17cded714e82ef96af752e2801765fd6ce923c22369e517` | YES |

The complete 19-entry harness hash map is identical, including `src/bbq_jpp/exp6_runner.py` (`341e311757e41c48d68a438d1406eda4d17d3b63cba492ee634b90dbcd5aeee5`). No build-record field other than `created_at` differs.

### Embedded config normalization

- HEAD `config.exp6.json` raw-byte SHA-256: `24e60b2969f4cd295b7af8d6e0fc2c845769284461ac5a0f51b0c5474b9109bf`.
- Builder-normalized config SHA-256: `ecfc465f72831b5d89a33c34e725cfdd322f5befa6035d221843a39d2588a16f`.
- Normalized HEAD source = reference `config.json` = rebuilt `config.json` = notebook-embedded config, all byte-for-byte.
- The reference build record's `embedded_config_sha256` equals the normalized source digest and the independently parsed embedded digest.
- Independent payload-hash recomputation from the rebuilt notebook + embedded config + harness map equals both records' `payload_hash`.

Normalization/entrypoint handling is defined in `scripts/build_kaggle.py:509-552` and `scripts/build_kaggle.py:1062-1068`; notebook embedding is at `scripts/build_kaggle.py:623-660`; payload hashing is at `scripts/build_kaggle.py:722-736`. Reference values are recorded in `build/kaggle/qj-exp6/build.json:1-50`.

## Verdict and limits

**INFERRED:** The committed source at `HEAD` regenerates the same local payload identity and bytes as the reference build, so the supplied RUNNING payload is consistent with committed code.

**UNKNOWN:** This audit did not contact Kaggle and therefore does not independently prove that the remote running kernel currently contains those exact bytes, nor that it is still RUNNING. That limitation is required by the no-contact instruction, not a detected integrity failure.

**No BLOCKING drift found.** The only repository changes observed were `reports/README.md` (modified) and `reports/03-external-comparison.md` (untracked); neither is a builder input, and the HEAD-archive build excluded both.
