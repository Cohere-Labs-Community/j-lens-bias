# `causal_lenses` — Causal Interpretability & Blind Intervention Prediction Harness (CPU Core)

Strictly CPU-only core package implementing the §15 interfaces, §8/§13.4 E3/`111` embargo firewall, §7.2 atomic split & cluster registry, §10/§11 algebraic design checks, §16 pre-unblinding evidence auditor, and deterministic 11-category BBQ + historical dense-M1 exposure audit.

## Quickstart

```bash
cd research/causal_lenses
uv sync --locked
uv run pytest
uv run causal-lenses verify-env
uv run causal-lenses audit-bbq --bbq-dir "${CAUSAL_LENSES_BBQ_DIR:-./bbq_pinned}" --repo-root ../..
```
