# Jacobian Lens Bias — Causal Lenses Community Research

**Cohere Labs Community Open Research Project** investigating when readable internal representations of social stereotypes—surfaced by **Jacobian (J), J++, R, and S Lenses** and individual **signed neurons**—causally influence language-model behavior across dense and Mixture-of-Experts (MoE) architectures, and whether small predictors can forecast unseen joint causal interventions.

> **New here?** Read [`HISTORY.md`](HISTORY.md) for the full 5-phase arc from the September 2026 Cohere Labs Community cohort sprint through our controlled dense studies, the Qwen4-35B-A3B R-Lens negative findings, and the current preregistered blind-prediction programme.

---

## Core Scientific Questions

1. **Readability vs. Causal Use:** When an intermediate workspace lens detects a stereotype-congruent concept, does intervening on that subspace change downstream answers beyond matched magnitude, Gaussian, and label-shuffled controls?
2. **Specificity & Harm:** Can stereotype-sensitive computation be separated from static group priors, answer-format suppression, abstention failures, and general linguistic capability?
3. **Blind Intervention Prediction (Active Programme):** Given a fixed budget of single and paired causal interventions, can signed neuron contributions improve blind forecasts of a previously unseen joint intervention (`111` vs. `000`) on new prompts beyond aggregate writes, routing information, cost-matched predictors, and orthogonally rotated coordinate controls?
4. **Cross-Architecture Generalization:** Which mechanisms replicate across **7 core checkpoints** spanning dense and MoE models across two families (Qwen3.5 dense/MoE, Qwen4 4-stream MoE, Gemma 4 E4B/31B/26B-A4B) plus 5 matched base checkpoints?

---

## Repository Map

| Path | Description |
|---|---|
| [`research/causal_lenses/`](research/causal_lenses/) | **Active causal-lenses harness** (`uv`-locked Python 3.12 package, CLI `causal-lenses`, 7-architecture adapters, primal-VJP lens fitter, embargo/firewall checks, signed-neuron & rotation controls, blind-prediction benchmark, and 190+ offline pytest tests). |
| [`docs/causal-lenses/`](docs/causal-lenses/) | Active preregistered specifications: [`PREREGISTRATION.md`](docs/causal-lenses/PREREGISTRATION.md), [`RESEARCH_PLAN.md`](docs/causal-lenses/RESEARCH_PLAN.md), [`DATASETS_AUDIT.md`](docs/causal-lenses/DATASETS_AUDIT.md), and [`METHODOLOGY_SAFEGUARDS.md`](docs/causal-lenses/METHODOLOGY_SAFEGUARDS.md). |
| [`results/causal_lenses/`](results/causal_lenses/) | Frozen cryptographic preregistration lock ([`manifests/preregistration_lock.json`](results/causal_lenses/manifests/preregistration_lock.json)) and deterministic 11-category BBQ connected-component & exposure audit ([`audits/bbq_split_and_exposure_audit.json`](results/causal_lenses/audits/bbq_split_and_exposure_audit.json)). |
| [`tracking/`](tracking/) | Isolated workstation W&B observer (`tracking/causal_lenses.py`, [`tracking/README.md`](tracking/README.md), [`tracking/RUNS.md`](tracking/RUNS.md)) with SHA-256 mirror verification, embargo/privacy firewalls, and 61 offline tests. |
| [`scripts/`](scripts/) | CLI wrappers (`track-causal-lenses`, `track`) and readout/viewer utilities (`run_csv.py`, `build_page.py`). |
| [`prior-work/`](prior-work/) | Archived prior work preserved intact: [`prior-work/cohort-2026/`](prior-work/cohort-2026/) (Weeks 1–4 sprint, tagged `archive/cohere-cohort-2026`) and [`prior-work/studies/`](prior-work/studies/) (Exp 1–9, J++ Knob, Qwen4 R-Lens Rank-256 & Rank-512). See [`prior-work/README.md`](prior-work/README.md). |
| [`HISTORY.md`](HISTORY.md) | Complete chronological research history, verified headline findings (including negative results), and community contributor credits. |

---

## Quickstart (CPU — No GPU/TPU Required)

All core verification suites, algebraic checks, firewall tests, and synthetic 7-architecture parity tests run offline on CPU using [`uv`](https://docs.astral.sh/uv/).

### 1. Run the `causal_lenses` Harness & Offline Verification Suite

```bash
cd research/causal_lenses
uv sync --locked --extra dev
uv run pytest -q
```

Run the built-in CLI verification checks:

```bash
uv run causal-lenses verify-env
uv run causal-lenses verify-firewall
uv run causal-lenses check-algebra
uv run causal-lenses audit-checklist
```

### 2. Run the Isolated Tracking & Firewall Tests

From the repository root:

```bash
make tracking-test
```

### 3. Lint & Format Check

```bash
uvx ruff check research/causal_lenses tracking scripts
uvx ruff format --check research/causal_lenses tracking scripts
```

### 4. Optional W&B Observer Configuration

W&B tracking is strictly optional and isolated from model environments. Copy [`.env.example`](.env.example) to a local, gitignored `.env` file and configure `WANDB_API_KEY`, optional `WANDB_ENTITY`, `WANDB_PROJECT`, and `CAUSAL_LENSES_MIRROR`. Never commit `.env` or copy credentials into accelerator environments. See [`tracking/README.md`](tracking/README.md) for full observer usage.

---

## Methodological & Integrity Standards

- **Preregistration Lock & Embargo:** Held-out confirmation targets (`111` joint edits and every algebraically equivalent E3 full-write patch) are sealed prior to formal sign-off, anchored to SHA-256 lock manifests in [`results/causal_lenses/manifests/preregistration_lock.json`](results/causal_lenses/manifests/preregistration_lock.json).
- **Zero-Leakage Feature Firewall:** Predictors read only declared clean-run features for their access tier; edited downstream routing, post-edit KL, and evaluator stereotype-polarity labels are blocked programmatically.
- **Indivisible Cluster Splits:** BBQ connected template components, donor–recipient pairs, cyclic answer rotations, paraphrases, and translations are treated as atomic split and bootstrap units.
- **Candid Reporting:** Negative findings, null distributions, failed specificity controls (e.g., Exp 6 DAS shuffled controls; Qwen4 R-Lens Rank-256 & Rank-512 crossover failures), and exclusions are preserved verbatim alongside positive results.
- **Repository Hygiene:** Model weights, lens `.pt` checkpoints, activation caches, raw dataset dumps, virtual environments, and credentials stay out of Git (enforced via [`.gitignore`](.gitignore)).

---

## Prior Work & Community

- Full narrative, verified numbers, and contributor acknowledgments: [`HISTORY.md`](HISTORY.md)
- Archived cohort sprint & controlled follow-up studies index: [`prior-work/README.md`](prior-work/README.md)
- Immutable pre-reorganization cohort baseline tag: `archive/cohere-cohort-2026`
