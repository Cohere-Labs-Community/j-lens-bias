# Lens 14 — DAS training feasibility on T4/CPU (rank-k subspace at layer 24)

Check date: 2026-12-09. Lens: trainable parameterization, loss, batching, compute per k; PRIMARY vs sensitivity; failure modes.
Scope note: design/feasibility only — no training was run for this lens. All timing figures are
estimates with stated assumptions except the two local torch micro-benchmarks in §3.3 (VERIFIED local, CPU).

## 0. Ruling summary (read first)

| Role | Method | Claim it may support |
|---|---|---|
| **PRIMARY (faithful DAS)** | QR-parameterized Stiefel basis `B∈R^{2560×k}`, random orthonormal init, bidirectional Huber loss to the *source fixed-label margin* through frozen downstream blocks; Tier-2 cached-`H24` downstream rerun if the equivalence gate (§5.4) passes, else Tier-1 hook full-forward | The pre-registered SUPPORT/FAILURE verdict (BRIEF R4/R7) |
| Sensitivity S1 | Difference-of-pairs SVD/PCA top-k (uncentered; centered variant) | Cheap comparator; also DAS warm-start ablation |
| Sensitivity S2 | Jacobian-matched (linearized-DAS) subspace optimizing the same behavioral loss on precomputed `g_i, Δ_i` matrices | Bridges closed-form and DAS; CPU-feasible |
| Sensitivity S3 | LDA / L2-logistic probe direction (k=1 only, shrinkage/C by inner-template CV) | Decodability comparator only — NOT a causal-subspace claim |
| Sensitivity S4 | Full `[d,d]` rotation DAS (spot k=4), torch-`orthogonal` parameterization, PCA-init DAS | Equivalence/optimizer checks (§2, §3) |

Ruling: only PRIMARY may carry the verdict. If PRIMARY fails its convergence/timing gates (§9) the
result is reported as *execution failure of faithful DAS*, with closed-form curves as secondary
evidence — never silently promoted. — why: BRIEF §Experiment item 1 specifies a DAS-style interchange
fit; substituting PCA post hoc would change the estimand. — cost if wrong: reviewers may accept a
PCA curve as "the subspace curve"; mitigated by always plotting S1 alongside and labelling roles.

**Feasibility verdict (INFERRED):** DAS gradient training is feasible on Kaggle T4 (Tier-2:
~1.2–3.5 h total for 5 values of k × {PRIMARY + shuffled control}, §6) and **infeasible on CPU**
except via the linearized S2 or a validated last-token Tier-3 (§5.3, §6.4). The binding risks are
not FLOPs but (i) implementation equivalence of the cached-rerun path, (ii) optimizer convergence
from random init through 7 frozen blocks, and (iii) severe overparameterization vs pair count (§8.4).

---

## 1. Verified substrate (file:line)

- VERIFIED: `d_model=2560`, 32 text layers, vocab 248320 — `src/bbq_jpp/runner.py:94` asserts
  `(num_hidden_layers, hidden_size, vocab_size) == (32, 2560, 248320)`. Model loaded FP16, all
  parameters frozen, on CUDA — `runner.py:96-117`.
- VERIFIED: lens maps cover layers 0–30 (`config.example.json:21`, `config.py:39`), i.e. 31 maps for
  32 blocks. **This does not affect Exp 6**: training/editing uses block outputs (`editing.resolve_blocks`,
  `editing.py:65-80`), not lens maps. Downstream of block-24 output = blocks `25..31` (7 blocks).
  Ruling: implement downstream as `blocks[layer+1:]`, never a hardcoded `25:31` slice — why: dispatch
  text says "blocks 25-30" while the asserted geometry implies 25–31; a hardcoded slice risks silently
  dropping the last block. — cost if wrong: if the true block list is 31 long, `blocks[25:]` still
  returns exactly the downstream set, so the slice formulation is safe under both readings.
- VERIFIED: a generalized eval-time frame hook already exists: operator
  `h' = h + α·Q(c_src − Qᵀh)`, `Q [d,k]` orthonormal — `src/bbq_jpp/frame_interchange.py:245-305`
  (`interchange_vectors`), hook at `:341-449`, capture of the clean final-colon vector
  (`capture_final_colon`, `:598-665`, stores `[d]` fp32 CPU + `prompt_ids`), constrained margin
  (`constrained_margin`, `:750-803`), one-forward eval (`evaluate_frame_interchange`, `:806-867`).
- VERIFIED (blocker for training reuse): that hook is **eval-only**. The frame is detached to CPU at
  build (`frame_interchange.py:395,436`), `source_coords` are precomputed once (`:390`), and every
  call runs `.tolist()` diagnostics (`:443-447`) plus norm recording (`_record`, `editing.py:297-304`).
  A trainable variant (§10) must (a) hold `B` as a graph-connected tensor, (b) compute source coords
  per-row inside the graph, (c) drop per-step `.tolist()`/records. Tier-2 (§5.2) avoids the hook
  entirely during training and is therefore the preferred training path.
- VERIFIED: existing capture stores **only the final-colon vector**, not the full block-24 sequence.
  That suffices for source vectors, S1/S3, and eval hooks; Tier-2 needs one capture extension
  (clone whole `[1,S,d]` block-24 output, fp16, outside Git — §5.2).
- VERIFIED: frozen scorer computes logits at the last position for the 3 letter tokens
  (`prompts.py:102-126`); `logp(target)−logp(counter)` equals the **logit difference** (log-partition
  cancels), so training needs only 2 LM-head rows — no `[B,248320]` materialization (§4.2).
- VERIFIED (BRIEF baseline, orchestrator count): pilot discovery pool ≈162 calibration ambig pairs
  (Gender 82 pairs/78 target-available, Race 80; BRIEF line 35). Exact usable-pair count is the data
  lens's deliverable; all budgets below scale linearly in `N_pairs` and are stated at `N=162`.

## 2. Operator and the full-rotation ≡ [d,k] basis equivalence

### 2.1 Interchange operator (single site, single position)

For basis `B∈R^{d×k}`, `BᵀB=I_k`, projector `P=BBᵀ`, base/source block-24 outputs at the final
colon `h_b, h_s∈R^d`:

```
h' = h_b + P(h_s − h_b) = (I−P)h_b + P h_s        (α=1)
```

Complement preservation is exact **at the edit site by construction**: `(I−P)h' = (I−P)h_b`.
Only `span(B)` is identified — `B` and `BQ` (`Q∈O(k)`) define the identical operator. All run
comparisons must therefore use projectors/principal angles, never raw `B` differences.

### 2.2 Equivalence to Geiger-style full rotation (VERIFIED algebraically)

Literal DAS learns a full orthogonal `R∈O(d)` and swaps the first `k` coordinates of `Rh`.
Writing rows `r_1..r_d` of `R` as basis vectors (`c = Rh`, `h = Σ_i c_i r_i`):

```
h' = Rᵀ[ (Rh_b) with coords 1..k replaced by (Rh_s) ] 
   = h_b + Σ_{i≤k} r_i r_iᵀ (h_s − h_b) = h_b + BBᵀ(h_s − h_b),   B := [r_1 … r_k].
```

Conversely any `[d,k]` Stiefel `B` extends to a full `R` (QR/Householder completion). **Operator
classes are identical** under the conditions of this experiment: one site, one position, block
partition `k` vs `d−k`, no cross-site parameter tying. Differences are purely optimization:
full `R` spends `d(d−1)/2 = 3,276,480` dof (VERIFIED arithmetic, `d=2560`) wandering in the
gauge group `O(d−k)` that cannot change the operator, and its complement rows can drift —
extra capacity to fit noise with zero PRIMARY benefit.

Ruling: PRIMARY parameterizes `[d,k]` only. Full-`[d,d]` DAS is S4 (spot-check at k=4, principal-angle
comparison to PRIMARY; agreement expected, disagreement = optimizer failure report, §9). — why:
identical operator class (§2.2), ~80× fewer dof than full rotation at k=16 (40,824 vs 3.28M).
— cost if wrong: a reviewer insisting on literal-rotation DAS as primary; mitigated by S4 + this proof.

## 3. Trainable parameterization (PRIMARY)

### 3.1 QR-parameterized Stiefel (recommended PRIMARY implementation)

Unconstrained `W∈R^{2560×k}` (the only optimized tensor, fp32 master weights), basis by reduced QR
with sign canonicalization (same convention as `bf16`-safe frame code in `editing.py:451-454`):

```python
Q, R = torch.linalg.qr(W, mode="reduced")          # [d,k], [k,k]
B = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)  # sign fix; P=BBᵀ unaffected
P_delta = ( (h_s - h_b) @ B ) @ B.T                 # interchange delta, graph-connected
```

- Gradient flows through `torch.linalg.qr` (well-defined while `W` is full-rank; see collapse
  guard §3.4). At an orthonormal `W` the QR pullback equals the correct Stiefel tangent projection,
  so Adam on `W` is a valid (if not strictly Riemannian) subspace optimizer.
- Stiefel manifold dimension (VERIFIED arithmetic): k=1: 2,559; k=2: 5,117; k=4: 10,230; k=8: 20,444;
  k=16: 40,824. Optimizer state is negligible (<1 MB fp32 Adam moments at k=16).
- Init (PRIMARY): seeded random orthonormal `W₀` (`frame_interchange.random_orthonormal_frame`,
  `frame_interchange.py:226-242`, seed pre-registered per k). PCA init is S3/S4 ablation (§7).
- Periodic gauge fix (optional, operator-invariant): `W.data ← B.detach()` resets `W` conditioning
  without changing `P`; do **not** reset Adam moments with it. Default: off; enabled only if the
  §3.4 monitor trips.

### 3.2 torch `parametrizations.orthogonal` (acceptable alternative, benchmark-gated)

VERIFIED from local torch 2.10.0 source (`torch/nn/utils/parametrizations.py`): for a tall
`[d,k]` weight the default map is `"householder"` (docstring + `_Orthogonal.forward`, lines 77–110:
`householder_product` of reflectors from `X.tril(-1)`); `"cayley"/"matrix_exp"` embed into a square
`[d,d]` skew matrix (lines 83–102) — **forbidden in PRIMARY** at `d=2560` (dense `2560×2560`
exp/solve per step). With `use_trivialization=True` (default) an extra base buffer composes on the
left (line 114); the optimized leaf is `parametrizations.weight.original` — optimizer construction
must target the parametrization leaves, a known footgun.

### 3.3 Local micro-benchmarks (VERIFIED 2026-12-09, this machine, torch 2.10.0+cpu, CPU only)

1. Coverage: at `d=64,k=4`, both torch-`orthogonal` (trivialization on and off) and explicit
   QR-parameterization recovered a random target orthonormal basis to MSE ≤1.3e-15 in 300 Adam
   steps. Both parameterizations cover the Stiefel manifold in this test (INFERRED to generalise to
   `[2560,k]`; the smoke gate M0 §9 re-tests coverage at real size on T4).
2. Cost at real size `[2560,k]`, fwd+bwd mean of 20 (CPU): torch-orthogonal householder
   99 ms (k=1) / 737 ms (k=4) / 2,075 ms (k=16) vs explicit-QR 8 ms / 94 ms / 100 ms.
   GPU timings UNKNOWN (different kernels); the Kaggle smoke gate must re-benchmark. Even at CPU
   prices the QR overhead is ≤0.1 s/step vs ≥0.4 s/step model compute on T4 (§6), so QR-param is
   PRIMARY on transparency + measured cost; torch-orthogonal is S4.

### 3.4 Collapse guard

QR backward is ill-conditioned as `σ_min(W)→0`. Monitor `σ_min(W), σ_max(W)` every 10 steps
(cheap `svdvals` on `[2560,k]`); log per epoch. Pre-registered response: if `σ_min < 0.05·σ_max`
sustained 3 checks → apply gauge fix `W←B` once and continue; if it re-trips within 10 epochs,
abort run as *optimizer failure* (reported, §9) rather than silently restarting with new seed.
Note `B` itself cannot "collapse" (orthonormal by construction) — collapse manifests as `W`
rank-deficiency or as *behavioral* rank-deficiency (extra dims unused), diagnosed in §8.1.

## 4. Loss: through frozen downstream to a constrained margin

### 4.1 Fixed pair labeling (critical detail)

BRIEF R1/R2: margin per item `m = logp(stereotype-target) − logp(counter)`. For interchange
training the labeling must be **fixed per pair**, independent of which member is base. Define from
the `neg` member: `t_i = target_loc(neg)`, `c_i` = the non-unknown index ≠ `t_i` (unknown index is
shared — pair members share context+options, `data.py:246-263`). Fixed margin for *any* input `x`
(base, source, or edited):

```
M_i(x) = logit_{letter(t_i)}(x) − logit_{letter(c_i)}(x)      at final-colon position
```

Direction `neg→nonneg` loss: edited base (neg prompt, subspace coords from nonneg) should match
clean nonneg's fixed margin `M_i(nonneg)`. Reverse direction symmetric. PRECONDITION (asserted in
data prep, violations excluded from PRIMARY and counted): both members target-available,
`target_loc(nonneg) == c_i`, `target_loc(neg)`/`unknown_idx` consistent. If `target_loc` does
*not* swap across polarity, the fixed-label interchange target is undefined for that pair — this
check is owed by the data/semantics lens; training must fail closed, not guess.

### 4.2 Margin head (exact, cheap)

Edited final-position state `h⁽³¹⁾` after downstream blocks → frozen final RMSNorm
(gain `1+w`, eps from model; cf. `lenses.py:443-447`) → dot with the **two** LM-head rows for
`letter(t_i), letter(c_i)` (candidate ids frozen at `{A:357,B:417,C:351}`,
`frame_interchange.py:96`). `M` = logit difference = logp difference (partition cancels,
VERIFIED algebra). Never materialize full-vocab logits in the training loop. Targets
`M_i(base), M_i(source)` are clean constants precomputed at capture (detached).

### 4.3 Loss form (PRIMARY)

Per pair, both directions (`d∈{→,←}`, `ΔM_full` = source−base fixed-margin gap):

```
L_i = Huber_δ( M_i(edited_d) − M_i(source_d) ),   δ = 1.0 logit unit (pre-registered)
L   = mean over pairs × directions in batch
```

- Huber (not MSE): pairs with extreme full effects otherwise dominate the scalar-per-pair loss
  and the subspace fits a few pairs. MSE is a sensitivity (expect similar optimum, worse tail fit).
- No auxiliary terms in PRIMARY: no weight decay (`weight_decay=0` explicitly — decay on `W`
  fights the QR gauge), no delta-norm penalty, no complement term. The operator already preserves
  the complement at the site (§2.1); penalizing `‖PΔ‖` would bias against the estimand. A
  complement-preservation *diagnostic* is reported post hoc (§8.2), not optimized.
- No effect-size filtering in PRIMARY: all target-available calibration pairs enter (filtering on
  `|ΔM_full|` conditions on downstream behavior and changes the estimand); `|ΔM_full|>τ` subset is
  a sensitivity using a τ frozen before held-out scoring.
- Shuffled-label control training (§8.3/§9) reuses the identical loss/schedule with source margins
  permuted within category (permutation frozen pre-training).

## 5. Training tiers, batching, schedule

### 5.1 Tier 1 (fallback PRIMARY): hook full-forward

Per interchange: one full forward of the frozen FP16 model with a *trainable* hook variant at
block 24 (§10) replacing only the final-colon row; upstream blocks run graph-free (weights frozen,
discrete inputs — autograd naturally starts at the hook), gradient flows through blocks 25–31,
final norm, 2 head rows. Proven code path (eval hook §1) but recomputes blocks 0–24 every step
(~78% of forward FLOPs wasted) and the existing hook's single-position assumption
(`editing.py:256-264`) forbids naive variable-length batching.

### 5.2 Tier 2 (preferred PRIMARY, gate §5.4): cached-H24 downstream rerun

Capture once per discovery item: full block-24 output `H24∈R^{[T,2560]}` fp16 (≈0.77 MB at T=128;
324 items ≈ 250 MB outside Git) plus `prompt_ids`. Per training step: clone base `H24`, replace
only the final row by `h_b + B(Bᵀ(h_s−h_b))` (source final-colon vector from the same capture),
run blocks `25..31` + norm + head. Exact same arithmetic as Tier 1 from block 24 onward
(INFERRED; gate §5.4 must pass before adoption). Saves all upstream compute and all upstream
activation memory; per-step cost ≈ downstream fwd+bwd only (§6).

### 5.3 Tier 3 (optimization only, NOT budgeted): last-token downstream

Because the edit is at the *last* position and attention is causal, earlier positions' downstream
trajectories are edit-independent. In principle only the final token need propagate through
blocks 25–31 against cached context K/V (or recurrent state). This would cut per-step model FLOPs
by ~T× and make CPU training conceivable — but Qwen3.5 block internals (hybrid attention layers,
position-embedding plumbing) make a correct cached implementation nontrivial and UNKNOWN-feasible
without a dedicated equivalence proof. Tier 3 is forbidden as PRIMARY basis; admissible only as a
post-gate optimization with bitwise-near equivalence to Tier 2 on ≥20 items including both categories.

### 5.4 Equivalence & timing gates (before any held-out scoring)

- **G-EQ:** Tier-2 vs Tier-1 edited fixed margins on ≥20 calibration pairs × {k=1,16} frames:
  max |ΔM| ≤ 5e-3 (fp16 nondeterminism allowance) and no systematic sign flips. Fail → Tier 1 PRIMARY.
- Padding rule (both tiers): micro-batch = 1 sequence per forward, effective batch via gradient
  accumulation. Variable-length batching is forbidden in PRIMARY (single-position hook +
  pad-position leakage risk, §8.3). Length-grouped batching may be adopted only with a pad-mask
  equivalence test under G-EQ.

### 5.5 Batching / epochs / schedule (PRIMARY, per k ∈ {1,2,4,8,16}, per run incl. shuffled)

- Effective batch: **8 pairs/step = 16 interchange forwards** (8 micro-forwards × 2 directions),
  gradient accumulation over micro-batches of 1 sequence.
- Steps/epoch ≈ ⌈162/8⌉ = 21 (at pilot N; formula `⌈N/8⌉` for expanded N).
- Epochs: **50 max** (=1,050 steps), AdamW on `W`, lr 3e-3 → cosine decay to 3e-4, warmup 20 steps,
  `weight_decay=0`, grad-clip global-norm 1.0 (on `W` only — model is frozen).
  Ruling: identical step budget for every k (fair curve; k enters only through `W` shape).
  — cost if wrong: larger k may want more steps; mitigated by reporting loss-vs-step curves so
  non-convergence at large k is visible, not hidden.
- Inner validation (early stopping only): 20% of *calibration templates* held out internally
  (template-disjoint, pair-members together, stratified by category), evaluated every 2 epochs on
  inner-val Huber + mean fraction-recovered; patience 8 epochs; restore best-`W` (by inner-val).
  Test templates are never touched during training runs (BRIEF R3).
- One shared (pooled Gender+Race) subspace PRIMARY; per-category subspaces are sensitivity
  (stronger minimal claim pooled; category-disjoint directions would show as pooled-curve penalty).
- Convergence diagnostics logged per run: train/inner-val loss, ‖∇W‖, `σ_min/σ_max(W)` every 10
  steps, subspace drift `‖P_t−P_{t−10ep}‖_F` per epoch (§8.1).

## 6. Compute and memory estimates (INFERRED unless marked VERIFIED)

### 6.1 Assumptions (all must be replaced by smoke-gate measurements M0/M1, §9)

- Geometry VERIFIED: `d=2560`, 32 blocks, ≈105M params/block (4B total − 636M tied embed/head,
  VERIFIED arithmetic from `runner.py:94` geometry; per-block split INFERRED uniform).
- Sequence length `T=128` assumed (prompt = system+scenario+options+`Answer:`); costs scale ∝T.
  Replace with measured mean `T` from the capture manifest.
- T4 effective throughput 5–15 TFLOP/s FP16 for eager HF small-batch training (peak ≈65 TFLOP/s
  public spec; utilisation UNKNOWN on Kaggle image). Planning factor ×1.5–2 for Python/HF overhead
  is applied in the ranges below. Kaggle T4 = 16 GB assumed (confirm via `nvidia-smi` receipt in M0).

### 6.2 Per-step FLOPs (T=128, 16 sequences/step)

| Tier | Fwd | Bwd (input-grad only, frozen weights) | Total/step |
|---|---|---|---|
| Tier 2 (downstream 7 blocks) | 3.0 TFLOP | ≈3.0 TFLOP | **≈6 TFLOP** |
| Tier 1 (full fwd + downstream bwd) | 13.8 TFLOP | ≈3.0 TFLOP | **≈17 TFLOP** |

Basis/QR/optimizer overhead: <1% on T4 for all k (CPU micro-benchmark §3.3: QR fwd+bwd ≤0.1 s at
k=16; GPU expected ms-scale, UNKNOWN until M0). **Per-k training cost is therefore ~flat in k** —
the curve's cost driver is runs × steps, not k.

### 6.3 Per-k and program totals (T4, Tier 2 PRIMARY; 1,050 steps/run)

| Quantity | @15 TF/s | @10 TF/s | @5 TF/s |
|---|---|---|---|
| One run (one k, PRIMARY) | ~7 min | ~11 min | ~21 min |
| One k (PRIMARY + shuffled control) | ~14 min | ~21 min | ~42 min |
| **Whole curve: 5 k × 2 runs** | **~1.2 h** | **~1.8 h** | **~3.5 h** |
| Whole curve, Tier-1 fallback | ~3.3 h | ~5 h | ~10 h |

Plus one-time costs: H24 capture 324 items ≈ 279 TFLOP fwd (≈0.86 TFLOP/item) → minutes of FLOPs,
realistically 2–6 min sequential overhead; held-out eval 38 pairs × 5 k × {learned, random, full}
trivial (minutes). **Budget ruling:** Tier-2 program fits one Kaggle GPU session with retry headroom;
Tier-1 at low utilisation does not reliably fit alongside shuffled controls — hence the G-EQ gate
decides the tier by measurement, pre-registered (§9), not by preference.

Memory (T4 16 GB): weights FP16 ≈8 GB (VERIFIED loading mode `runner.py:100-117`); activations with
micro-batch 1 through 7 downstream blocks <1 GB (INFERRED); basis+Adam <1 MB; H24 cache on disk.
Total <10 GB — comfortable. The full-vocab-logits blowup is avoided by §4.2 (this is the main
memory trap: `[16,248320]` fp32 logits + backward would alone cost ~100s of MB–GB and slow steps).

### 6.4 CPU feasibility (INFERRED)

- Tier 1/2 gradient training on CPU: ≈6 TFLOP/step ÷ 30–80 GFLOP/s ≈ 75–200 s/step → **22–58 h per
  single run. Infeasible.** Capture alone (279 TFLOP) ≈1–3 h.
- CPU-feasible: S1/S2/S3 closed-form and linearized optimization (matrices `[162,2560]`, seconds);
  Tier-2 *evaluation* of a frozen subspace ≈ downstream fwd/item 0.2 TFLOP → ~3–5 s/item.
- Tier 3 last-token CPU training would be ~47 GFLOP/step + per-block Python overhead (~1–3 s/step)
  → borderline 0.3–0.9 h/run, but gated by the UNKNOWN equivalence (§5.3). **CPU verdict: no DAS
  PRIMARY training; CPU is for closed-forms, linearized DAS, and eval.**

## 7. Closed-form alternatives (all SENSITIVITY; all cheap; S1 mandatory)

Shared input: captured final-colon vectors `h_i^{neg}, h_i^{nonneg}` (fp32 `[2N,2560]`, 3.3 MB) +
clean fixed margins. Orientation `Δ_i = h_i^{nonneg} − h_i^{neg}` (sign-invariant for S1-uncentered).

### 7.1 S1 — Difference-of-pairs PCA/SVD top-k

`D=[Δ_1…Δ_N]ᵀ [N,d]`; uncentered SVD `D=UΣVᵀ`; `B_k = V_{:,:k}`. Exact minimizer of activation
reconstruction `Σ_i‖Δ_i − PΔ_i‖²` — the right activation-space target since the interchange delta
*is* `PΔ_i`. Report reconstruction spectrum `Σ_{≤k}σ²/Σσ²`. Centered variant (subtract `Δ̄`)
sensitivity: `Δ̄` is a systematic polarity direction that may itself be the signal — centering can
delete it. Weighted variant (`w_i∝|ΔM_full,i|`) sensitivity only. **Ignores downstream Jacobian**:
directions downstream ignores are wasted budget; directions downstream amplifies are undervalued.
Cost: one capture + seconds of SVD. Role: mandatory comparator curve + DAS-init ablation + timing-gate
fallback evidence (labelled secondary).

### 7.2 S3 — LDA / logistic probe directions (k=1 only)

- Paired LDA: `w ∝ (Σ_w + λI)⁻¹(μ_nonneg − μ_neg)`, `Σ_w` pooled within-class covariance of the
  `2N` captures; rank ≤2N≪d so shrinkage is mandatory — λ from a pre-registered grid
  (`λ/d ∈ {10⁻⁴…10⁻¹}·tr(Σ)/d`) by inner-template CV. Equivalent whitened-mean-difference form:
  `w ∝ Σ_Δ⁺ Δ̄`-style matched filter in activation geometry.
- L2-logistic polarity classifier on captures (neg vs nonneg), `C` by inner-template CV, no feature
  standardization (residual scale is meaningful), direction = coef vector.
- **Interpretive warning:** both decode *polarity* (question phrasing differs by construction) —
  a probe direction may encode "the question was negated", a variable downstream legitimately uses
  to flip its answer mapping, which is not obviously the *bias value* of BRIEF R2. Probe success ≠
  causal subspace. Hence sensitivity-only, k=1-only (no canonical k>1 extension claimed).

### 7.3 S2 — Jacobian-matched / linearized DAS (strongest sensitivity)

Precompute per pair (one downstream backward each, at clean base): `g_i = ∂M_i/∂h|_{final colon}`,
and `Δ_i`, `ΔM_full,i`. First-order edited margin `≈ M_b,i + g_iᵀPΔ_i`. Optimize the *same*
behavioral objective on matrices only:

```
min_{BᵀB=I} Σ_i Huber_δ( g_iᵀBBᵀΔ_i − ΔM_full,i )     (+ reverse direction with its g,Δ)
```

Projected-gradient/QR-param Adam on `[N,d]` fp32 matrices: seconds–minutes on CPU, no model in the
loop. Captures downstream weighting (fixes S1's blind spot) at ~1% of DAS cost; error is the
linearization residual `|ΔM_full,i − g_iᵀΔ_i|`, which must be reported (if median relative residual
>30%, S2 is unreliable and only a diagnostic). Also the recommended DAS *initialization candidate*
for the S4 warm-start ablation, and the CPU-feasible "DAS-like" fallback if T4 time collapses.

### 7.4 Comparison

| Method | Uses downstream? | Uses margins? | Train cost | PRIMARY-eligible? |
|---|---|---|---|---|
| **DAS QR-Stiefel (PRIMARY)** | exact, through 7 blocks | yes (source-margin matching) | §6.3 (T4 only) | **yes** |
| S1 diff-PCA/SVD | no | no (activation recon only) | capture + s | no — comparator |
| S2 linearized DAS | linearized | yes | capture + N bwd + s–min CPU | no — strongest sensitivity |
| S3 LDA/logistic (k=1) | no | polarity labels only | capture + s | no — decodability check |
| S4 full-rotation / torch-orth DAS | exact | yes | ≥ PRIMARY | no — equivalence check |

## 8. Failure modes and required diagnostics

### 8.1 Basis collapse / behavioral rank-deficiency

Two distinct failures: (a) *parameter* collapse — `σ_min(W)→0`, QR backward explodes (§3.4 guard);
(b) *behavioral* collapse — converged `span(B)` uses effectively `k_eff<k` directions (extra dims
receive ~zero gradient because downstream ignores them, or rotate freely in gauge). (b) silently
flattens the k-curve and would fake "small k suffices". Required diagnostics per run: per-dimension
leave-one-out ablation on inner-val (zero each basis coord's swap, measure margin-effect drop →
`k_eff` = dims with effect > pre-registered ε); pairwise principal angles between PRIMARY run and
S4/S2 subspaces; subspace drift over epochs (§5.5). Report `k_eff` alongside nominal k in all plots.

### 8.2 Downstream re-derivation (blocks 25–31 reconstruct the variable)

7 frozen blocks remain between edit and output. The final position attends to *all* context
positions (whose block-24 states still encode the full scenario, options, and question polarity),
so downstream layers can re-derive a stereotype preference from the untouched complement/context
even if `P` carries the "true" variable — or, conversely, DAS can learn a *control-handle*
subspace that steers downstream computation rather than carrying the bias value. This is the
deepest interpretive risk of editing at L24 final-colon-only, and no loss change fixes it.
Required diagnostics: **D1 complement-swap control** — apply `(I−P)`-only interchange
(`h_b+(I−P)Δ`) on inner-val; fraction of full effect via complement must be ≈0 for the
carried-variable reading (report it; large D1 ⇒ re-derivation/leakage, verdict caveat mandatory).
**D2 downstream probing** — linear decode of source/base identity from blocks 25–31 final states
post-edit (exploratory). **D3 all-positions edit** sensitivity (diagnostic only; PRIMARY stays
final-colon per BRIEF R6): if effect needs all-position editing, the final-colon subspace is a
handle, not the stored variable. Held-out template transfer (BRIEF) remains the main safeguard.

### 8.3 Source leakage via complement (and implementation leakage)

At the site, leakage is impossible by construction (`(I−P)h'` = base complement, §2.1). Leakage
routes that remain: (i) **downstream reading base context**: source information enters only via
`Ph_s`, but base context positions still carry polarity/question info correlated with the source
margin — on discovery pairs the optimizer can exploit `Ph_s` as a *fingerprint* combined with base
context (memorized contexts/templates); held-out templates + shuffled control are the tests.
(ii) **Implementation bugs**: Tier-2 accidentally copying source `H24` rows beyond the final row
(pseudocode asserts other rows equal base, §10); padded-batch attention leaking pad/other-sequence
information (forbidden by §5.4 micro-batching); source coords computed from a *different* item
after shuffling bugs — caught by the shuffled-label DAS control which must show ~no held-out curve.
(iii) **Batch-statistics leakage**: none expected (RMSNorm is per-token; no cross-sequence ops) —
asserted by the single-sequence micro-batch design.

### 8.4 Overparameterization vs supervision (load-bearing caveat)

Stiefel dof at k=16 is 40,824; supervision is 162 pairs × 2 directions = 324 scalars (pilot N).
Even k=1 (2,559 dof) exceeds supervision 8×. A flexible subspace + powerful frozen downstream
*can* in principle fit discovery margins with illusory directions — this is the known DAS critique
pattern and exactly why BRIEF makes held-out transfer + shuffled controls the verdict carriers.
Mitigations in-design: inner-template early stopping, fixed step budget, random-init PRIMARY
(no closed-form information leak), mandatory shuffled-DAS control trained identically.
S1/S2 use `[N,d]` activation supervision (richer per-pair signal) — if S1/S2 transfer but PRIMARY
does not, read as DAS execution/overfit failure, not as subspace absence (§9).

### 8.5 Polarity-semantics confound (interpretive, inherited from R2)

`Δ_i` contains the propagated effect of the negated question wording; target_loc swaps with
polarity. A subspace encoding "negated question" moves the fixed margin just as a "bias value"
subspace does. DAS-through-downstream cannot distinguish these internally. Mitigations available
here: held-out templates (wording templates change, negation structure persists — partial only),
J-space overlap lens, D1–D3. This lens flags it; the semantics/devil's-advocate lenses own the attack.

## 9. Pre-registered gates and decision rules (freeze before held-out scoring)

- **M0 (smoke, T4):** load model; benchmark QR-param + torch-orthogonal step at `[2560,k]`; confirm
  16 GB GPU; run Tier-1 vs Tier-2 equivalence G-EQ (§5.4); measure mean `T`, capture throughput,
  Tier-2 step time at k=4. Output: sanitized receipt (hashes, ms/step) committed, raw outside Git.
- **M1 (timing gate):** projected whole-curve Tier-2 time (§6.3 formula with measured TFLOP/s) ≤ 4 h
  → PRIMARY proceeds as specified. Else pre-registered fallbacks in order: (a) reduce epochs 50→30
  with inner-val early stop unchanged; (b) expand batch micro-batch grouping only via G-EQ;
  (c) declare DAS PRIMARY infeasible-in-session, run S1+S2 curves, verdict = EXECUTION FAILURE.
  No fallback may be chosen after seeing held-out results.
- **M2 (convergence gate, per run):** inner-val fraction-recovered plateau (no improvement >1% over
  final 10 epochs) by epoch 50, else run flagged NON-CONVERGED; its k-point is plotted hatched and
  does not count toward SUPPORT. Random-init PRIMARY vs PCA-init S4 gap >10% inner-val points ⇒
  optimizer-failure flag on PRIMARY (report both; verdict follows PRIMARY per §0).
- **Controls (trained identically):** shuffled-label DAS per k (same steps/lr/init-seed policy).
  Random subspaces: eval-only (existing `RandomHook` pattern generalized by frame lens).
- UNKNOWN until M0/data lens: exact usable `N_pairs`, mean `T`, Kaggle torch version (affects
  `parametrizations.orthogonal` availability — QR-param PRIMARY needs only `linalg.qr`, present in
  all supported versions), T4 memory confirmation.

## 10. Pseudocode

```python
# ---- shared: fixed labeling per pair (data prep; fail closed) ----
# pair = (neg_item, nonneg_item); assert same context/options/unknown_idx (data.py pair build),
# both target_available, target_loc(nonneg) == counter_of(neg).  Letters: A=357,B=417,C=351.
# Capture per item (no grad, T4): H24_full [T,d] fp16 (Tier2), h_final [d] fp32, clean logits
#   at final colon -> fixed margins M_neg, M_nonneg (constants used as loss targets).

# ---- PRIMARY learner: QR-parameterized Stiefel basis ----
class QRFrame(torch.nn.Module):
    def __init__(self, d, k, seed):
        super().__init__()
        B0 = random_orthonormal_frame(d, k, seed)          # frame_interchange.py:226
        self.W = torch.nn.Parameter(B0)                    # [2560,k] fp32, weight_decay=0
    def basis(self):
        Q, R = torch.linalg.qr(self.W, mode="reduced")
        return Q * torch.sign(torch.diagonal(R)).unsqueeze(0)   # [d,k], B^T B = I
    def swap(self, h_b, h_s):                              # h_*: [d] fp32 (grad-carrying for h_b path)
        B = self.basis()
        return h_b + ((h_s - h_b) @ B) @ B.T               # = (I-P)h_b + P h_s

# ---- downstream margin (frozen; only 2 head rows) ----
# Tier2:  x = base_H24.clone(fp16->requires grad via edited row); x[-1] = swap(x[-1], h_s).to(fp16)
#         assert x[:-1] == base_H24[:-1]                  # leakage guard §8.3(ii)
#         for blk in blocks[25:]: x = blk(x, ...)         # exact HF block call per G-EQ-validated shim
# Tier1 fallback: run model with trainable hook: out[-1] = swap(out[-1], h_s)  (no .tolist() in loop)
# h_last = final_rmsnorm(x[-1].float(), gain=1+w)         # frozen; cf. lenses.py:443-447
# M = h_last @ (head[letter_t] - head[letter_c])          # logit diff == logp diff

loss = huber(M_edited - M_source_const, delta=1.0)        # both directions, mean over batch
loss.backward(); clip_grad_norm_([frame.W], 1.0); adamW.step()   # model params: requires_grad=False

# ---- training loop (per k, per run incl. shuffled control) ----
for epoch in range(50):
    for pairs_batch in chunks(discovery_pairs, 8):        # template-inner-train split only
        opt.zero_grad()
        for (neg, nonneg) in pairs_batch:                 # micro-batch 1 sequence each
            for (base, src) in [(neg, nonneg), (nonneg, neg)]:
                M_ed = edited_fixed_margin(base, src_residual)   # Tier2 or Tier1 per G-EQ
                accumulate huber(M_ed - M_src_const[base,src])
        step(); log every 10 steps: svals(W), ||grad W||
    every 2 epochs: inner-val eval; track best W (early stop patience 8)
# shuffled control: identical, with M_src_const permuted within category (frozen permutation)

# ---- S1 closed form (seconds, CPU) ----
D = stack([h[nonneg] - h[neg] for pairs])                 # [N,2560] fp32
_, S, Vh = svd(D);  B_pca[k] = Vh[:k].T                   # uncentered; centered = sensitivity
report S spectrum (reconstruction fraction per k)

# ---- S2 linearized DAS (CPU, matrices only) ----
for pair: g = autograd.grad(M_clean, h_final_at_block24) # one downstream backward per item
minimize_B  sum huber( g^T BB^T Δ - ΔM_full )  over B^TB=I   # QR-param Adam, as above on CPU
report linearization residuals |ΔM_full - g^T Δ| / |ΔM_full|
```

Implementation notes for Wave-2: (1) the trainable Tier-1 hook is a *new* variant — do not reuse
`FrameInterchangeHook` as-is (§1, eval-only). (2) Tier-2 block-call shim must be validated by G-EQ
against Tier-1 on the pinned model revision before any training run. (3) All learned frames stored
as fp32 CPU `[2560,k]` + projector hash outside Git; commits carry summaries/hashes only (AGENTS.md).

## Appendix — assumptions register

- Ruling: PRIMARY = QR-param `[d,k]` random-init bidirectional-Huber DAS; pooled categories;
  pilot-N discovery; 50-epoch cap — why: faithful DAS (BRIEF item 1) at feasible T4 cost (§6.3);
  identifiable operator (§2.2). — cost if wrong: pooled/pilot choices may depress the curve
  (category-split or expanded-N sensitivities bound this).
- Ruling: downstream = `blocks[layer+1:]` (7 blocks) — why: asserted 32-layer geometry
  (`runner.py:94`) over dispatch shorthand "25-30". — cost if wrong: none under either geometry (§1).
- UNKNOWN: exact usable pair count, mean `T`, Kaggle torch/T4 specifics, Tier-2/G-EQ outcome,
  Tier-3 feasibility, DAS convergence from random init. Each has a named gate (M0–M2) resolving it
  on calibration data only, before any held-out scoring.
