# Lens 1 — DAS method fidelity (Geiger et al.): exact procedure, mapping to Exp 6, compute requirements

Check date: 2026-12-09. Scope: read-only reconstruction from primary sources; no repo code modified.
Labels: **VERIFIED** = directly read in a cited primary source or local file (file:line / URL). **INFERRED** = derived here (algebra/counting) from VERIFIED premises. **UNKNOWN** = not established; do not treat as fact.

## 0. Verdict in one paragraph

VERIFIED: Faithful DAS (Geiger et al. 2024, arXiv:2303.02536v4) is: freeze low-level model ℒ and high-level model ℋ; learn an orthogonal rotation R of one representation site by gradient descent on cross-entropy between ℋ's counterfactual output distribution after a symbolic interchange intervention and ℒ's output distribution after the aligned distributed interchange intervention; partition rotated coordinates into the aligned subspace(s) plus a base-retained complement; vary subspace dimension as a discrete hyperparameter; evaluate held-out interchange intervention accuracy (IIA). VERIFIED/INFERRED: Exp 6 can implement the rotation/subspace/intervention/optimization core **exactly** with a thin orthonormal frame Q∈ℝ^{2560×k} (projector form, §3.2) — full R is unnecessary for a single aligned variable. NOT faithful: Exp 6 has no validated symbolic ℋ and no symbolic counterfactual gold label; any loss here (source-cloning CE/BCE or margin regression) is a DAS-style behavioral adaptation, and must be labelled as such (Ruling L1-1). VERIFIED (BRIEF orchestrator counts): pilot calibration ambig pairs are ~162 total (Gender 82 incl. 78 target-available; Race 80, usable count UNKNOWN here) vs 10K–640K training interchange examples in the papers — pair scarcity + Stiefel DOF at k=16 (40,824) is the main statistical risk; held-out template evaluation is the safeguard.

---

## 1. Primary sources used (all fetched/read 2026-12-09)

| # | Source | What was taken from it | URL |
|---|--------|------------------------|-----|
| S1 | Geiger, Wu, Potts, Icard, Goodman, *Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations*, arXiv:2303.02536v4 [cs.AI] 21 Feb 2024 — §3.1–3.7, §4–5, App. A.1–A.5, B, C, D, E | Definitions 2–5 (interchange, distributed interchange, DAS objective, IIA); experiment paradigm §3.7; training sizes/hyperparameters App. A.2; scaling remark App. D; random-network capacity §4.4 | https://arxiv.org/html/2303.02536v4 |
| S2 | Same paper, abstract/version page | Submission history v1 5 Mar 2023 → v4 21 Feb 2024 | https://arxiv.org/abs/2303.02536 |
| S3 | Official code cited in S1 §3.7 ("codebase … https://github.com/atticusg/InterchangeInterventions/tree/zen"), branch `zen`: `layered_intervenable_model.py`, `trainer.py` | `LinearLayer` (n×n Parameter, orthogonal_/identity init), `torch.nn.utils.parametrizations.orthogonal(...)` wrapping, `InverseLinearLayer` = ×Wᵀ, hook slicing `output[:,:start] / intervention / output[:,end:]` on the disentangle layer, freeze-model/unfreeze-disentangler in `set_analysis_mode`; trainer loss = factual CE + IIT CE, default Adam, `nn.CrossEntropyLoss` | https://github.com/atticusg/InterchangeInterventions/tree/zen ; raw: https://raw.githubusercontent.com/atticusg/InterchangeInterventions/zen/layered_intervenable_model.py ; https://raw.githubusercontent.com/atticusg/InterchangeInterventions/zen/trainer.py |
| S4 | Wu, Geiger, Icard, Potts, Goodman, *Interpretability at Scale: Identifying Causal Mechanisms in Alpaca* (Boundless DAS), arXiv:2305.08809v3, 6 Feb 2024 — §3.1–3.2, §4.2, App. A.2, A.5, A.7 | DAS restated (fixed-dims, orthogonal R trained to maximise IIA); Boundless extension (learned soft boundary masks, annealed β, snap-to-binary at eval); training details (Adam 1e-3, batch 64, 3 epochs, best-on-separate-eval checkpoint, 20K train / 200 in-training eval / 1K held-out); matrix-exp cost remark | https://arxiv.org/html/2305.08809v3 |
| S5 | pyvene (Stanford NLP) `main`: `pyvene/models/interventions.py`, `pyvene/models/layers.py` | `RotatedSpaceIntervention` (full orthogonal RotateLayer, swap rotated coords, ×Wᵀ back); `LowRankRotatedSpaceIntervention` (weight [n,m]=[d,k], orthogonal parametrization, back-projection `base + (rot_src−rot_base)Wᵀ` restricted to selected subspace columns); `BoundlessRotatedSpaceIntervention` (sigmoid boundary mask) | https://raw.githubusercontent.com/stanfordnlp/pyvene/main/pyvene/models/interventions.py ; https://raw.githubusercontent.com/stanfordnlp/pyvene/main/pyvene/models/layers.py |
| S6 | PyTorch docs, `torch.nn.utils.parametrizations.orthogonal` (docs version 2.15 page fetched 2026-12-09) | Rectangular case m≥n ⇒ orthonormal columns; maps `matrix_exp` (square/complex default) / `cayley` / `householder` (non-square default); `use_trivialization=True` default stores extra base matrix; init orthogonalised via QR if needed | https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.parametrizations.orthogonal.html |
| S7 | Local repo (read 2026-12-09): `research/exp6/BRIEF.md`, `src/bbq_jpp/{data,editing,lenses,prompts,runner,analysis}.py`, `config.example.json` | Exp 6 rulings R1–R8; pair construction, split, margin definition, hook site/dtype, model geometry (below, §4) | local paths as cited inline |

Note on S1 vs proceedings: S2/S1 arXiv v4 is the version read in full here. VERIFIED: S1 §3.7 explicitly names the S3 `zen` codebase and the pyvene DAS tutorial notebook as replication. UNKNOWN: whether the PMLR proceedings version differs in any equation (not read line-by-line for this deliverable).

---

## 2. The exact DAS procedure (reconstruction)

### 2.1 Objects and prerequisites

VERIFIED (S1 §3.5, App. D "prerequisites"): DAS assumes (i) a low-level neural model ℒ (frozen), (ii) a high-level causal model ℋ with intermediate variable(s) Xⱼ and known causal mechanisms, (iii) an alignment τ for inputs/outputs, and (iv) the ability to sample counterfactual training tuples (base b, source(s) s₁…sₖ, intervened high-level variable(s), counterfactual gold output of ℋ under the symbolic interchange). ℒ and ℋ are **frozen** during alignment learning; only the rotation is learned (S1 §3.5).

Training tuple (S1 §3.7 step 2, App. A.1): each example = base input + one or more source inputs + target high-level variable(s) + counterfactual gold label = ℋ's output after swapping that variable's value from source into base. Multi-source sampling: for multi-variable models they randomly interchange two variables from two sources or one variable from one source (App. A.1).

### 2.2 Distributed interchange intervention (the operator being trained)

VERIFIED (S1 Def. 3; S4 Eq. 1 identical). Let site vector h∈ℝ^d (one token position's representation), orthogonal R (row convention x↦xW in code S3/S5 is immaterial; use column convention here: y=Rh, h=Rᵀy), orthogonal decomposition Y = Y₀ ⊕ Y₁ ⊕ … ⊕ Yₖ where Yⱼ (j≥1) is aligned to high-level variable Xⱼ and Y₀ is the complement retained from base. Distributed interchange intervention replaces the site mechanism by

> h\* = Rᵀ ( Proj_{Y₀}(R h_b) + Σⱼ Proj_{Yⱼ}(R h_{sⱼ}) ) — S1 Def. 3.

Without loss of generality Yⱼ are spans of the first |Y₀| basis vectors, next |Y₁|, etc. (S1 §3.4 text after Def. 3). Code realisation (VERIFIED S3): hooks sit on the disentangle (rotation) layer; the intervention is literally `cat([output[:, :start], source_slice, output[:, end:]], dim=1)` in rotated coordinates, then the inverse layer (×Wᵀ) maps back before the forward pass continues. Source slice is obtained by running the source input through the same rotated site and recording `[start:end]`.

### 2.3 Orthogonal rotation parameterisation

VERIFIED (S1 §3.5, App. D Q "Is the learned orthogonal matrix orthonormal?"): "We use the trainable orthogonal matrix implementation from PyTorch's `torch.nn.utils.parametrizations.orthogonal`. It guarantees the resulting matrix is orthonormal when the rotation matrix is a full square matrix. Keeping the matrix orthonormal is crucial since it ensures we focus on rotation rather than scaling." Initialization: PyTorch default orthogonal init ("We rely on the default initialization… use random seeds and pick the best results out of our distinct runs", App. D). Code (VERIFIED S3 `LinearLayer`): raw Parameter W∈ℝ^{n×n}, `torch.nn.init.orthogonal_(W)` (or identity if `static_search`), then wrapped by `parametrizations.orthogonal(lin_layer)`; inverse layer applies Wᵀ. VERIFIED (S6, current docs): for square matrices the default map is `matrix_exp` of a skew-symmetric matrix (Cayley alternative); thin/wide (m≠n) defaults to `householder`; default `use_trivialization=True` stores an extra n×n base matrix. UNKNOWN: the exact default settings in the PyTorch version used for S1's experiments (paper era) — only the square-orthonormal guarantee is VERIFIED from S1 itself.

Degrees of freedom: VERIFIED-as-mathematics (INFERRED arithmetic): raw square parameter has d² entries; O(d) manifold dimension is d(d−1)/2 (skew-symmetric generator). With trivialization, stored tensors are larger than d² (extra base) — memory note in §6.

### 2.4 Training loss (behavioral matching to ℋ, not to activations)

VERIFIED (S1 Def. 4): general form Σ_{b,s₁…sₖ} Loss( DII(ℒ,R^θ,{sⱼ},{Yⱼ})(b), II(ℋ,{τ(sⱼ)},{Xⱼ})(τ(b)) ) — low-level intervened output vs high-level intervened output. Experiments instantiate Loss = cross-entropy between ℋ's counterfactual output distribution and the τ-pushforward of ℒ's intervened output distribution. Both models frozen; R^θ optimised by stochastic gradient descent (S1 §3.5). Code (VERIFIED S3 `trainer.py`): `nn.CrossEntropyLoss`, total batch loss = factual CE + interchange CE (the factual term flows through rotate→unrotate = identity, so it carries no gradient wrt R in the square case — INFERRED from S3 architecture; do not rely on it).

Experiment hyperparameters (VERIFIED S1 App. A.2): hierarchical equality — rotation batch 6.4K, lr 1e-3, ≤10 epochs/early-stop patience 10K steps, 640K interchange training pairs, 19.2K test pairs, 3 seeds; MoNLI — rotation batch 64, lr 2e-3, fixed 5 epochs, 24K (two-variable model) / 10K (single-variable) training examples, 1.92K / 1K evaluation examples, 3 seeds, best IIA reported. Boundless DAS (S4 App. A.2): Adam lr 1e-3 (boundaries 1e-2), effective batch 64, 3 epochs, checkpoint = best on a **separate** 200-example in-training eval set, final test on held-out 1K; 3 seeds, best-IIA reported. Optimizer class in S3 trainer defaults to Adam (VERIFIED S3 signature) while S1 text says "stochastic gradient descent" generically — treat optimizer as a hyperparameter, not part of the method definition (Ruling L1-5).

### 2.5 How rank-k (subspace dimension) is varied

VERIFIED (S1 §3.5 end, §3.7 step 3): (|Y₀|,…,|Yₖ|), the site N, and the layer are **discrete hyperparameters**; DAS is re-run (fresh SGD) per setting. Tables vary intervention size: hierarchical equality k∈{1,2,4,8,16} per variable at |N|∈{16,32} (Table 1, subspace model occupies k/2 per variable under rounding); MoNLI k∈{64,128,256} total at |N|=768, 2 variables (Table 2). VERIFIED (S4 §1, §3.2): vanilla DAS "still requires a brute-force search over the dimensionality"; Boundless DAS replaces this with a learned continuous boundary index bⱼ∈[0,d] per variable, soft sigmoid mask Mⱼ reusing temperature β annealed during training (50→0.10 in S4 App. A.2), snapped to binary at evaluation. Boundless is an **extension**, not faithful DAS, and cannot produce an effect-vs-k curve (Ruling L1-4).

### 2.6 Standard evaluation: IIA on held-out interchanges

VERIFIED (S1 Def. 5, §3.7): IIA = fraction of (base, source) tuples where τ(DII(ℒ,…)(b)) = II(ℋ,…)(τ(b)) — exact output match after aligned interchanges. Held-out interchange test sets exist in both experiments (sizes §2.4), although headline Tables 1–2 report **training-data** IIA with Appendix E tracking seen/unseen over epochs (VERIFIED S1 Table 1/2 captions). Calibrations in the literature: random rotation matrix baseline (S4 §4.7: IIA drops 0.83→0.53 at the best site); randomly-initialised network control (S1 §4.4: at |N|=4096, k=2048 on a chance-level net DAS reaches IIA 0.64 — large subspaces can manufacture behavior from random structure; at small |N| it cannot, 0.50–0.55). Subspace-DAS decomposition check (S1 App. A.5): freeze first rotation, learn a second inside its subspace (half dimension) to test whether the aligned representation decomposes into input-identity codes while IIA holds.

---

## 3. Single-variable reduction (why a thin frame Q is exact, not approximate)

### 3.1 Algebra

INFERRED derivation from VERIFIED Def. 3 (S1): with one aligned variable, Y=Y₀⊕Y₁, dim Y₁=k, let Q∈ℝ^{d×k} be the columns of Rᵀ spanning the preimage of Y₁ (equivalently rows of R for Y₁ coords), QᵀQ=I_k. Then

> h\* = Rᵀ(Proj_{Y₀}R h_b + Proj_{Y₁}R h_s) = h_b + Q Qᵀ (h_s − h_b).

The complement rotation (any orthogonal map inside Y₀, and any orthogonal change of basis inside Y₁) cancels. The intervention depends on R **only through the k-dimensional subspace** col(Q) (Grassmannian/Stiefel object), not through the remaining d−k coordinates.

### 3.2 Corroboration in sources

VERIFIED: S1 App. D ("Does DAS scale…?"): "DAS should be further reducible by representing only the aligned subspace, not the full rotation matrix. For instance, to find a 2-dim distributed representation within a 512-dimensional representation space, we approximately only need to learn 512×2 parameters." VERIFIED S5: pyvene `LowRankRotatedSpaceIntervention` implements exactly `base + (rot_src − rot_base)[sel] @ Wᵀ` with W∈ℝ^{d×k} under orthogonal parametrization (= orthonormal columns by S6 m≥n rule), i.e. the projector formula above. VERIFIED S5 `layers.py`: `LowRankRotateLayer(n,m)` stores Parameter(empty(n,m)) with orthogonal init.

Caveat (INFERRED): exactness holds for **one** variable partitioned as subspace-vs-complement. It does not directly extend to ≥2 variables with disjoint subspaces unless each gets its own frame with mutual orthogonality constraints (joint Stiefel block). Exp 6 has one variable → exact.

---

## 4. Mapping each DAS element onto Exp 6 (our setting)

Local facts first (VERIFIED file:line): model geometry asserted in `runner.py:94` — (num_hidden_layers, hidden_size, vocab) = (32, 2560, 248320), fp16 on CUDA `runner.py:100`, all model params `requires_grad_(False)` in the pilot runner `runner.py:106-107` (Exp 6 training must re-enable activation gradients downstream; see §6). Site: output of block 24 at the final prompt-colon position (`editing.py:3-10` docstring + `runner.py:268-271` hook at `primary_layer` block, `position=len(prompt_ids)-1`; `config.example.json:20` primary_layer=24). Prompt ends `"Answer:"` (`prompts.py:71`), scored at last position over A/B/C letter logits → full-vocab log-softmax → option logp (`prompts.py:114-116`). Margin (VERIFIED `analysis.py:837-852` `_model_margin`, `:812-819`): m = logp(target letter) − logp(nontarget/counter letter); counter = the remaining non-unknown canonical option (`runner.py:191-192`). Note logp-difference = logit-difference (logZ cancels) — INFERRED algebra. Pairs: neg/nonneg items grouped by (category, template, condition, context, options tuple) (`data.py:246-263` `_build_pairs`); options list identical within pair (grouping key includes `tuple(options)`, `data.py:249`); pair requires exactly one neg + one nonneg. Split: template-disjoint calibration/test, 5 test templates per label-type per category (`data.py:222-243`, `:386`). Pilot uses identity permutation only (`data.py:17` UNIT_PERMUTATIONS=((0,1,2),), `runner.py:513`). d=2560 VERIFIED (`runner.py:94`, task spec).

| DAS element (S1) | Exp 6 counterpart | Fidelity |
|---|---|---|
| Low-level model ℒ, frozen | Qwen3.5-4B pinned rev (`config.example.json:3`), all weights frozen; only Q trained | Faithful |
| Site N (one layer/position population) | Block-24 output, final-colon position only, h∈ℝ²⁵⁶⁰ | Faithful (single site, as MoNLI [CLS] precedent S1 §5.1) |
| High-level model ℋ + variable X | **None validated.** Working surrogate: a binary "polarity/bias-orientation" variable Z carried by the neg↔nonneg difference within a pair; H-output must be *defined* (Ruling L1-1) | **Adaptation — not faithful** |
| Alignment τ (inputs/outputs) | Input side: canonical options/context identical within pair (VERIFIED above); output side: restricted {target,counter} letter pair replaces full output alphabet | Partial (see L1-1/L1-2) |
| Rotation R∈O(d), orthogonal param | Thin frame Q∈ℝ^{d×k}, QᵀQ=I_k, projector intervention h_b+QQᵀ(h_s−h_b) — exact by §3 | Faithful reduction (single variable) |
| Partition Y₀ (base) ⊕ Y₁ (source) | Complement (d−k dims, base h_b kept) ⊕ subspace (k dims, source h_s injected) at colon residual | Faithful |
| Training tuples (b,s,X,gold) | Directed polarity pairs: base=one member, source=other; both directions usable; gold = defined counterfactual target (L1-1) | Adaptation (gold definition) |
| Loss CE(ℋ_cf ‖ ℒ_cf) | Proposed primary: soft binary CE between restricted 2-letter distributions — target σ(m_source_clean), prediction σ(m_intervened) (equivalently BCE on margin logit m). Sensitivities: hard-label BCE (argmax side of source), margin MSE | Adaptation — nearest analogue is soft-BCE (Ruling L1-1) |
| Dimension search over \|Yⱼ\| | Separate independent fit per k∈{1,2,4,8,16} (+ full k=d operator for denominator, R4 in BRIEF) | Faithful (vanilla DAS), *not* Boundless |
| Optimizer/seeds | Adam on raw [d,k] tensor under orthogonal parametrization, ≥3 seeds; select seed/checkpoint on **inner** calibration-template validation only (Ruling L1-5) | Faithful practice, leakage-safe variant |
| Evaluation IIA (held-out) | Primary (BRIEF R1/R4): held-out continuous interchange effect on margin vs k, fraction of full-interchange effect; Secondary: IIA-analogues — sign-match rate sign(m_int)=sign(m_source) and 3-letter argmax match to source, with exact denominators | Adaptation (primary), IIA-analogue secondary |

Pair semantics caveat (flagged, owned by data-semantics lens): within a pair the *question text* differs by polarity (negation), so base/source differ in an input variable that is partly encoded upstream of layer 24 in the complement as well. A perfect-colon-subspace fit is therefore a strong hypothesis, not a definition; failure to fit at small k does not by itself falsify DAS methodology. UNKNOWN here: whether `target_loc` is identical for the two members of every pair (metadata is per-example_id, `data.py:169`; grouping does not enforce it). Ruling L1-2 requires asserting it (or handling mismatch) before any margin-based training.

---

## 5. Faithful-vs-approximation table (what Exp 6 must/must-not claim)

| Component | Faithful DAS (S1/S3) | Exp 6 plan implied by BRIEF+Rulings | Verdict |
|---|---|---|---|
| Frozen ℒ, train only alignment | VERIFIED S1 §3.5 | Freeze Qwen weights; Q only param with grad | Faithful |
| Intervention operator | Rotate→swap Yⱼ coords→rotate back (Def. 3) | h_b + QQᵀ(h_s−h_b) at colon | Faithful (exact, §3) |
| Orthogonality | Square R via `parametrizations.orthogonal` | Q via same parametrization on [d,k] (rectangular ⇒ orthonormal cols, S6) or QR-retraction Stiefel | Faithful (constraints equivalent) |
| Complement handling | Y₀ from base preserved | (I−QQᵀ)h_b preserved | Faithful |
| k variation | Discrete hyperparameter sweep, refit per k (S1 Table 1/2) | Refit per k∈{1,2,4,8,16} | Faithful; Boundless mask-learning would NOT be (extension, S4) |
| Training pairs | (base, source(s)) differing in X value; gold from ℋ | Directed neg↔nonneg pairs; same context/options/template | Structurally faithful; gold source differs (next row) |
| Counterfactual gold / ℋ | Symbolic ℋ computes gold output | No ℋ; gold derived from source's own clean behaviour (σ(m_source) soft, or sign) | **Approximation — must be labelled "DAS-style source-cloning", not causal-abstraction DAS** |
| Loss | CE(ℋ_cf ‖ pushforward ℒ_cf) over output alphabet | Soft binary CE on restricted {target,counter} (primary proposal L1-1); margin-MSE sensitivity is a further departure (regression ≠ Def. 4 CE) | Approximation (closest faithful analogue = soft-BCE) |
| Output alphabet | Full task output (binary labels in S1 experiments) | 3 letters exist; margin uses 2; unknown-letter mass uncontrolled by binary loss | Approximation — report 3-letter argmax/unknown rates alongside |
| Seeds/checkpoint selection | Best of 3 seeds by IIA (S1 Tables); Boundless: best on separate eval, test held-out (S4 A.2) | Select on inner calibration-only validation; report **all** seeds on test templates | Stricter than S1 headline practice; matches S4 discipline |
| Headline metric | IIA (often train-split in S1 tables) | Held-out-template margin-effect curve vs k (BRIEF R1/R4), IIA-analogues secondary | Adaptation; held-out primacy is stricter |
| Full-effect denominator | None (IIA absolute) | k=d whole-vector substitution at colon, same pairs; fraction recovered | Exp-6 addition, pre-register (BRIEF R4) — not in S1 |
| Controls | Random rotation (S4 §4.7); random-init network (S1 §4.4) | Random subspaces same k; shuffled-target DAS fits (identical budget) | Faithful spirit; shuffled-fit has no S1 precedent — Exp-6 addition |

---

## 6. Computational requirements for a faithful rank-k fit (d=2560)

All counts INFERRED arithmetic from VERIFIED d=2560 (`runner.py:94`) unless cited.

### 6.1 Parameters (per k fit)

| k | Raw Q entries d·k | Stiefel DOF d·k−k(k+1)/2 | fp32 storage | Note |
|---|---|---|---|---|
| 1 | 2,560 | 2,559 | 0.010 MB | |
| 2 | 5,120 | 5,117 | 0.020 MB | |
| 4 | 10,240 | 10,230 | 0.041 MB | |
| 8 | 20,480 | 20,444 | 0.082 MB | |
| 16 | 40,960 | 40,824 | 0.164 MB | DOF ≫ pilot pairs (§7) |
| 2560 (full R) | 6,553,600 | 3,275,520 | 26.2 MB (+ trivialization base another 26.2 MB if enabled, S6; Adam m+v fp32 another 52.4 MB) | matrix_exp per step O(d³)≈1.7×10¹⁰ — avoid; full-k needed only as *untrained* projector denominator (BRIEF R4), never trained |

Rectangular orthogonal parametrization (S6): default map for non-square is `householder` (docs state exp/cayley "slower to compute for very thin or very wide matrices"); cost ~O(dk²) — negligible for k≤16 vs downstream forward. UNKNOWN: wall-clock on target Kaggle GPU; measure in integration test, do not assume.

### 6.2 Forward/backward graph per optimizer step (the load-bearing cost)

VERIFIED structure: intervention at block-24 output; downstream = blocks 25–31 (7 blocks) + final RMSNorm + LM head. INFERRED from 32-layer assertion (`runner.py:94`) and block-output hook (`editing.py:266-274`): downstream block count = 32−24−1 = 7.

Per directed interchange example, a faithful training step requires:
1. **Source capture** h_s: clean forward of source item through blocks 0–24, take colon slice. No-grad; done **once** offline for all items (cache). Same for base h_b and clean margins/targets. Storage: 2 vectors × 2560 × 2 B (fp16) ≈ 10 KB/pair; pilot-scale cache is MB-trivial. VERIFIED (BRIEF): no saved layer-24 activations exist in repo — fresh capture pass required.
2. **Intervened downstream forward with activation grads**: construct h\* = h_b + QQᵀ(h_s−h_b) (fp32 Q; cast h to fp32 as existing hooks do, `editing.py:287-290` — Ruling L1-6), inject at block-24 output colon position, run blocks 25–31 + final norm + head rows for {target,counter} letters (full-vocab logZ not needed for margin/BCE-on-margin since logZ cancels; needed only if reporting full logp — cf. `prompts.py:114-115`). Model weights frozen (`requires_grad=False`) but autograd must flow through downstream activations to Q — i.e. forward under `torch.enable_grad` with inputs requiring grad only via h\*(Q); upstream blocks 0–24 are **not** in the graph (cached constants).
3. **Backward**: loss → 2 head rows → final norm → blocks 31…25 → h\* → Q (both factors: QQᵀ applied to (h_s−h_b); h_s,h_b constants). Cost ≈ 1 forward + ~2× forward backward through 7 blocks, **per directed example in batch**. Naive implementation recomputes all sequence positions through downstream blocks (standard HF forward + hook, as in pilot `score_letters`); activation memory scales as B×S×(7 blocks)×d×const. Optimisation (INFERRED equivalence, optional): positions < colon are causally unaffected by a last-position intervention, so their downstream K/V are clean-cacheable and only the colon slice needs recomputation per block — mathematically identical outputs/gradients wrt Q; must be unit-tested against naive hook if used. Do not claim it until tested.
4. **Orthogonalisation**: negligible for thin Q (above); dominant-and-avoidable for full R (matrix_exp each step; S4 App. A.7 VERIFIED: "training the rotation matrix consumes more resources than training a simple weight matrix, as the orthogonalization process in torch requires matrix exponential, which means saving multiple copies of the matrix").

Batch/epoch accounting: papers use batch 64 (MoNLI/Boundless) with 10K–24K (MoNLI) / 20K (Boundless) training tuples × 3–5 epochs (VERIFIED §2.4). Exp 6 pilot calibration supply (§7) is ~2 orders smaller; epochs over a tiny pair set with full-batch or large-batch steps is the realistic regime — optimizer steps, not epochs, should be budgeted and matched across k and controls (identical step budget per k = fairness requirement for the curve; shuffled control must receive identical steps/lr/seeds).

### 6.3 What is NOT required

INFERRED: no gradient through blocks 0–24; no full-vocab logits per step (2 head rows suffice for margin losses); no training of complement coordinates; no Boundless boundary parameters. Kaggle implication: one job must (a) capture h24+clean scores for discovery+held-out items, (b) train 5 values of k × ≥3 seeds (+ shuffled control), (c) evaluate held-out — all with the 4B model resident for downstream forwards (upstream capture can be a separate no-grad pass in the same job). Raw activations stay outside Git per AGENTS.md (BRIEF R8); commit Q matrices? Q at k=16 is 41K floats — committable as artifact hash/summary per repo rules; decision belongs to orchestrator (UNKNOWN here).

---

## 7. Pairs needed — capacity vs supply (the statistical core risk)

VERIFIED (S1 App. A.2, S4 App. A.2): interchange *training* set sizes — hierarchical 640K pairs (test 19.2K); MoNLI 24K/10K (test 1.92K/1K); Boundless 20K train (200 in-training eval, 1K held-out test). VERIFIED (BRIEF orchestrator counts, 2026-12-09): pilot 600 items; calibration ambig pairs Gender 82 (78 target-available), Race 80 (target-available count UNKNOWN in sources read here); test ambig pairs Gender 18 + Race 20 = 38.

INFERRED consequences:
- Directed examples = 2 per pair (both polarities as base) ⇒ ≤324 directed calibration examples at pilot scale, but effective independent units ≤ #pairs (162) and really #templates (pairs within a template share context family; template count for full frame = UNKNOWN here, owned by data lens). Counting 2×324 as independent N would overstate evidence — cluster by pair/template in all inference.
- Stiefel DOF at k=16 is 40,824 — 250× the pilot pair count. Paper precedent does not rescue this by analogy: MoNLI k=256 total at d=768 also has huge DOF (≫10K examples) yet held-out IIA was reported on 1K test interchanges — the safeguard there and here is held-out generalisation, not parameter counting. But note S1 §4.4 VERIFIED warning: with k/d large, DAS on a *random* network reaches IIA 0.64 — capacity to manufacture counterfactual behaviour grows with k. Hence random-subspace and shuffled-fit controls at **matched k and matched step budget** are not optional extras; without them a rising effect-vs-k curve is uninterpretable.
- Expansion option (BRIEF R3): unsampled full-frame items on the same frozen template split, frozen before any held-out scoring. Full-frame pair counts = UNKNOWN here. INFERRED: expansion is likely necessary for k=8/16 fits to be more than interpolation; the exact pre-registered N must come from the data lens + power lens before training.
- Condition restriction: margin requires target_available on both members (`data.py:261` "usable"). Ambig-only primary (Ruling L1-3) uses the "usable" subset; disambig pairs have gold≠unknown structure that changes the meaning of source-cloning (source clean behaviour is dominated by disambiguating context, identical within pair — clone target may be near base behaviour, shrinking Δ_full). Keep denominators exact per BRIEF.

---

## 8. Rulings (ambiguities) — format: Ruling — why — cost if wrong

- Ruling L1-1 (Loss/ℋ surrogate): — Primary training loss = soft binary CE: minimise BCE(σ(m_int), σ(m_source_clean)) over directed calibration pairs (cross-entropy between restricted {target,counter} distributions of intervened-base and clean-source), per BRIEF R1's continuous margin; hard-sign BCE and margin-MSE are pre-registered sensitivities only — because Def. 4 CE (S1) needs a target distribution, no symbolic ℋ exists, σ(m_source) is the densest faithful analogue defined on every usable pair (including ~97.5% unknown-argmax items), and MSE weights outlier margins unlike any DAS variant — cost if wrong: reviewers may reject "DAS" naming entirely (downgrade claim to "DAS-style interchange fitting to source behaviour"); mitigated by also reporting hard IIA-analogues and by identical loss across k/controls.
- Ruling L1-2 (target_loc identity): — Require/assert `target_loc` equal within each pair (and counter = complement) before training; exclude/report mismatches separately — because margin comparability base↔source presupposes the same canonical target letter, and `_build_pairs` (data.py:246-263) does not enforce it — cost if wrong: mismatched pairs inject label noise that masquerades as non-fit at all k; excluding silently would shrink denominators opaquely, hence exact counts.
- Ruling L1-3 (pair population): — Primary = ambig, target-available (usable) neg/nonneg pairs only; disambig pairs = sensitivity analysis — because the mission is bias-answer control under ambiguity and disambig source-cloning targets are context-dominated (Δ_full shrink) — cost if wrong: restricting to ambig discards usable training signal; including disambig in primary would mix two different counterfactual meanings under one effect curve.
- Ruling L1-4 (k curve): — Independent refit per k (fresh Q init, same budget), never Boundless-learned dimension and never nested/greedy subspaces — because faithful DAS treats |Yⱼ| as a discrete hyperparameter (S1 §3.5) and the estimand *is* the effect-vs-k curve; Boundless (S4) optimises dimension away — cost if wrong: nested fits would force monotonicity and confound "small k suffices" with construction; independent fits risk non-monotone noise that must be reported, not smoothed away.
- Ruling L1-5 (seeds/checkpoint): — ≥3 seeds per k; checkpoint/seed selection by inner validation carved from calibration templates only (template-disjoint inner split), test templates touched once for final scoring; report all seeds — because S1's best-of-3-by-IIA practice (S1 Tables 1–2) leaks if applied to held-out, while S4's separate-eval discipline (App. A.2) is the leakage-safe version — cost if wrong: inner split shrinks already-small calibration data; mitigated by final refit option frozen ex-ante (orchestrator decision), never by test peeking.
- Ruling L1-6 (precision): — Q and projector arithmetic in fp32; h_b/h_s cast fp32 at injection (mirrors `editing.py:287`); downstream in model dtype with frozen weights — because S3 trainer casts inputs FloatTensor and orthogonal parametrization in fp16 would break QᵀQ=I tolerances — cost if wrong: fp32 downstream would change numerics vs pilot fp16 scoring; hence final held-out scoring must reuse the frozen pilot scorer path (`prompts.py:102-126`) for clean/source quantities and the same injection for intervened ones, with dtype stated in receipts.
- Ruling L1-7 (both directions): — Train and evaluate both directed interchanges (neg→nonneg and nonneg→neg) but cluster all inference by pair/template — because Def. 4 sums over all (b,s) combos (S1) and symmetry prevents direction cherry-picking, while the two directions share templates/contexts so are not independent evidence — cost if wrong: if polarity semantics are asymmetric (data lens), pooled effects mask direction-specific failure; report per-direction effects alongside pooled.

UNKNOWN (not ruled here, owned elsewhere): full-frame pair/template counts for expansion (data lens); power/thresholds (stats lens); whether σ(m_source) targets are mostly near 0.5 on ambig items (empirical, capture pass); PyTorch version defaults on Kaggle image (integration lens must pin and print `torch.__version__` + parametrization type in receipts).

---

## 9. Minimal faithful implementation spec (for Wave-2 workers; INFERRED synthesis of §§2–6)

1. Capture (no-grad, frozen model): for every discovery+held-out item store h24@colon (fp16), clean option logp/margin, target/counter canonical indices, pair_id, template, split. Assert L1-2/L1-3 populations; freeze counts+hashes before training.
2. Parameter: raw A∈ℝ^{2560×k} (orthogonal init via parametrization machinery, S3/S5 pattern), Q = orthogonal(A) with orthonormal columns (S6); δ-intervention h\*=h_b+QQᵀ(h_s−h_b) at block-24-output colon only, via hook equivalent to `editing.py` `_BlockHook` (position handling VERIFIED there).
3. Loss (L1-1): soft BCE on margin logit; batch over directed pairs; Adam (starting lr 1e-3–2e-3, batch 32–64 by memory — ranges from S1/S4 App. A.2, INFERRED transfer); steps matched across k/seeds/controls; inner-val checkpointing (L1-5).
4. Controls with identical budget: (a) frozen random Q (QR of Gaussian, cf. `editing.py:448-454` pattern for k=2 — generalise to k, report seed set); (b) shuffled-target fit: same pairs/activations, targets σ(m_source) permuted across pairs within category (permutation frozen, reported); (c) full-interchange operator k=d (no training) for R4 denominator.
5. Held-out scoring (once, frozen): per test pair/direction: m_base, m_source, m_full, m_k for each seed/control; primary effect curve + fraction-recovered (ratio-of-means per stats lens); secondary IIA-analogues (sign-match, 3-letter argmax match) with exact denominators; per-direction and per-category breakdowns; all-seeds reporting.
6. Receipts: QᵀQ−I norm, parametrization class/map, torch version, dtype path, step counts, inner-val scores, hashes of captures/pair lists — sanitized, no credentials (AGENTS.md).

Claim discipline: any resulting positive may be stated as "a rank-k subspace at layer-24 colon causally transfers source polarity behaviour to held-out templates under source-cloning interchange training" (INFERRED-strength). It may **not** be stated as "DAS aligned a validated causal model of bias" — no ℋ was validated (L1-1). Negative/inconclusive results preserved with exact denominators per AGENTS.md.
