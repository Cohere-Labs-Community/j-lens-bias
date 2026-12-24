# Lens 3 — J-space semantics: cone vs span vs row space, and what Experiment 1 actually spans

**Check date:** 2026-12-09 (web fetches and repo reads this session).
**Scope:** pin down, from primary sources, what "the J-space" mathematically is; pin down what the repo's Experiment-1 edit spans; assess brief Ruling R5 overlap operationalization (`research/exp6/BRIEF.md:46`) and recommend primary + secondary overlap definitions with exact formulas.
**Labels:** VERIFIED = checked in cited artifact on 2026-12-09; INFERRED = follows from verified facts plus stated convention; UNKNOWN = not established.

---

## 1. Verdict in one paragraph

VERIFIED: The paper's J-space is **not** a subspace, span, or row space. It is a **union of sparse non-negative cones** over the full vocabulary atom frame: $\mathcal{F}_{k_s}=\{\sum_{i\in S}a_i v_i : |S|\le k_s,\ a_i\ge 0\}$, operationalized by non-negative sparse pursuit (gradient pursuit), with $k_s$ typically $\le 25$. VERIFIED: The repo's Experiment-1 edit spans something much smaller and linear — a **per-item 2-dimensional plane** $\operatorname{span}(\hat v_{t_1},\hat v_{t_2})$ of the two official no-gain option atoms at layer 24 (the C1 clamp, `src/bbq_jpp/editing.py:367`, `src/bbq_jpp/lenses.py:352-375`). INFERRED: R5 overlap with per-item $\operatorname{span}(V)$ is a legitimate, computable **"Exp-1 frame overlap"** quantity, but it is neither necessary nor sufficient for overlap with the paper cone, is sign-blind where the cone is sign-committed, and carries a tautology risk via the readout-difference direction. It must not be reported as "J-space overlap" without the downgrade label R5 already contemplates. A cone-faithful metric is definable (paper's distance $\Delta_\mu$ between cone-unions, plus a cheap per-item 2-atom cone capture) but requires freezing an atom bank, a pursuit algorithm, a sparsity $k_s$ distinct from DAS rank $k$, and orientation handling for signed DAS bases — see §5–§6.

---

## 2. Primary sources: what the J-space mathematically is

### 2.1 The J map and the atoms (VERIFIED)

- J-lens transport is the corpus-averaged Jacobian $\;J_\ell = \mathbb{E}\,[\partial h_{\text{final}}/\partial h_\ell]$ and readout $\operatorname{lens}_\ell(h)=\operatorname{softmax}(W_U\,\operatorname{norm}(J_\ell h))$ — `anthropics/jacobian-lens` README (fetched 2026-12-09, https://raw.githubusercontent.com/anthropics/jacobian-lens/main/README.md); same equations in `research/02-methodology.md:42-48` citing `jlens/fitting.py:11-21`, `lens.py:135-143`.
- Per-token atom: inner products $\langle v_t, h_\ell\rangle$ determine pre-softmax lens logits (up to a shared normalization); $v_t$ is $J_\ell^\top u_t$ in row form, $u_t=W_U[t]$ — Transformer Circuits paper §Methods "The Jacobian Lens" (fetched 2026-12-09, https://transformer-circuits.pub/2026/workspace/index.html); repo notation `research/02b-editing-protocol.md:88-97`.
- Neuronpedia hosts pre-fitted J/J++/R maps and states fits use Anthropic's library on WikiText prompts (fetched 2026-12-09, https://huggingface.co/neuronpedia/jacobian-lens and https://neuronpedia.org/qwen3.5-4b/jlens). VERIFIED as hosting/provenance only; the Neuronpedia pages fetched define no cone/span formula — the mathematical definition lives in the paper, not the lens-hosting docs. UNKNOWN: any Neuronpedia-specific "J-space" metric definition beyond the paper's (none found in fetched pages, 2026-12-09).

### 2.2 The J-space is a sparse non-negative cone union — not span, not row space (VERIFIED)

Paper §Methods, "The J-Space" (fetched 2026-12-09):

> "…there is no unique way to decompose a given activation vector as a linear combination of J-lens vectors… we define the J-space as the set of points expressible as a sparse nonnegative combination of J-lens vectors. For the J-space to be properly defined, we must specify an allowable sparsity level $k$ … we typically choose it to be no more than 25… Geometrically, for a given $k$, the J-space corresponds to a union of $k$-dimensional cones, one for each possible set of $k$ J-lens vectors."

Verbatim operationalization: "we solve for a sparse nonnegative combination of $k$ J-lens vectors that approximate it well using gradient pursuit" (same section). Introduction restatement: J-lens vectors form a "sparse subframe" of the superposition feature frame (paper Introduction, fetched 2026-12-09).

Formal appendix (fetched 2026-12-09): "the J-lens vectors define a union of $k$-dimensional polyhedral cones, each … the set of nonnegative linear combinations of a particular choice of $k$ J-lens vectors. This union of cones is the J-space." It then defines, for sparsity $k$ (≈25) and vocabulary vectors $v_1,\dots,v_n$:

$$\mathcal{F}=\bigcup_{|S|=k}\operatorname{span}\{v_i:i\in S\}\quad\text{[paper's notation — see caveat below]}$$

$$d_{\mathcal{F}}(x):=\min_{|S|=k}\|x-\Pi_S x\|=\min_{y\in\mathcal{F}}\|x-y\|,$$

with $\Pi_S$ the orthogonal projection onto $\operatorname{span}\{v_i:i\in S\}$, and a distance between two cone-unions over a data distribution $\mu$:

$$\Delta_\mu(\mathcal{F},\mathcal{G})=\Big(\mathbb{E}_{x\sim\mu}\big[(d_{\mathcal{F}}(x)-d_{\mathcal{G}}(x))^2\big]\Big)^{1/2},$$

plus a one-sided containment version $D_\mu(\mathcal{F}\to\mathcal{G})=\|(d_{\mathcal{G}}-d_{\mathcal{F}})_+\|_{L_2(\mu)}$.

**Caveat (VERIFIED discrepancy in the paper text):** the formal line writes $\operatorname{span}\{v_i\}$ while the surrounding sentences define each piece as *nonnegative* combinations (a cone), and the distance uses the *unconstrained* linear projection $\Pi_S$, not the cone (NNLS) projection. So the paper carries two nearby notions: (i) the semantic cone union (Methods definition + gradient-pursuit operationalization, $a\ge0$), and (ii) a span-union distance used for analysis (sign-free). Any repo metric must say which one it implements and must not call (ii) "cone overlap". Repo protocol already encodes this distinction: `research/02b-editing-protocol.md:132-143` (sparse arm C: $a=\arg\min_{a\ge0,\|a\|_0\le k}\|h-V_{\text{all}}a\|^2$, non-unique, algorithm-dependent) vs `:120-130` (low-rank clamp B inside $\operatorname{span}(V)$).

### 2.3 Why "span of all atoms" / "row space of $J$" is the wrong object (VERIFIED reasoning, with one UNKNOWN premise)

- The full atom frame $V_{\text{all}}\in\mathbb{R}^{d\times V}$ is overcomplete ($V\gg d$; repo 4B: $V=248{,}320$, $d=2560$ — `research/02b-editing-protocol.md:169`, `:54`). Its span is $\operatorname{col}(V_{\text{all}})=\operatorname{row}(W_U J_\ell)$, of rank $\le d$.
- If $J_\ell$ is numerically full rank, that span is all of $\mathbb{R}^d$ and the definition is vacuous (everything is "in J-space"). `reviews/05-methodology-review.md:102-104` correctly downgrades "J is full rank" from asserted fact to **must-be-measured**: a square averaged Jacobian can be singular/ill-conditioned (`research/02b-editing-protocol.md:155-165`). UNKNOWN (not measured in repo): the singular spectrum / stable rank of the pinned Qwen3.5-4B layer-24 J and J++ maps. Either way — full rank (vacuous) or rank-deficient (a large linear subspace, still sign-symmetric and sparsity-free) — row/span-of-all-atoms ≠ the paper's sparse non-negative cone. VERIFIED conclusion (`reviews/05-methodology-review.md:152`): "$\operatorname{span}(J)$ is not the paper's sparse non-negative J-space; C1 and C2 license different claims."

### 2.4 J++ atoms (VERIFIED)

At inference J++ is still one fixed linear map per layer, $\hat J_\ell=\sum_i w_{i,\ell}\hat J_{i,\ell}$ with signed learned weights over cluster-expert Jacobians computed through an LRP backward pass, plus readout filtering to semantic tokens $V_{\text{sem}}$ — `safety-research/jpp_lens` README (fetched 2026-12-09, https://raw.githubusercontent.com/safety-research/jpp_lens/main/README.md), equations for $J_i,\ell$, $J_\ell$, readout; repo restatement `research/02-methodology.md:50-57`, `research/02b-editing-protocol.md:101`. INFERRED: a "J++ J-space" means the same cone-union construction with J++ atoms $\hat v_t=\hat J_\ell^\top u_t$ substituted. That substitution is an extension of the paper's J-lens definition, not paper-verbatim; report J-cone and J++-cone as separate, separately labelled objects (R5 already separates the lenses for span overlap; the same separation must apply to any cone metric).

### 2.5 Summary table

| Candidate object | Set | Subspace? | Sign restriction | Sparsity | Paper's J-space? |
|---|---|---|---|---|---|
| Row space of $J_\ell$ / col($W_UJ_\ell$) | linear subspace, rank $\le d$ | yes | none | none | **No** — vacuous if full rank, else wrong geometry (§2.3) |
| $\operatorname{span}(V)$, $V$ = selected $K$ atoms | $K$-dim linear plane | yes | none ($a\in\mathbb{R}^K$) | only $|V|=K$ | **No** — this is repo C1 (see §3) |
| Paper $\mathcal{F}_{k_s}$, $k_s\le25$ | union of cones over **all** vocab atoms | no (union, non-convex in general) | $a\ge0$ | $\|a\|_0\le k_s$ | **Yes** (Methods definition) |
| Paper appendix distance $d_{\mathcal{F}}$ via $\Pi_S$ | span-union distance function | n/a (function) | none in $\Pi_S$ | $|S|=k$ | Analytic proxy — label "span-union distance", not cone (§2.2 caveat) |

---

## 3. What the repo's Experiment-1 edit actually spans (VERIFIED from code)

1. **Two atoms per item, option-surface tokens.** `option_atom_tokens` returns the two displayed non-unknown options' first single-token alphanumeric content tokens after stripping the longest shared prefix, or `[]` if either is missing/multi-token or the ids coincide (`src/bbq_jpp/prompts.py:147-174`). Exactly two atoms are enforced downstream (`src/bbq_jpp/editing.py:124-125`).
2. **Official no-gain unit atoms at layer 24.** $v_t = J_{24}^\top u_t$, unit-normalized, **without** the final-norm gain $g$ (`src/bbq_jpp/lenses.py:352-375`, `official_unit_atoms`; gain-aware variant is a separate diagnostic at `:377-399` and is not used for editing, `:378`). Frame $V_i=[\hat v_{t_1},\hat v_{t_2}]\in\mathbb{R}^{2560\times2}$ per item/lens. Near-parallel guard $|\cos|>0.999$ → `LensError` (`src/bbq_jpp/editing.py:368-372`).
3. **The edit is a zero-clamp inside that 2-plane only.** $c=V_i^+h$, $c^*=0$, $h'=h-\alpha V_ic$ with $\alpha=1$ primary; orthogonal complement untouched (`src/bbq_jpp/editing.py:7-15`, `:385-400`; `research/02-methodology.md:139-143`). This is intervention (B) "patching in lens coordinates" (`research/02b-editing-protocol.md:120-130`), explicitly **not** the sparse arm (C) (`:132-143`), and the pilot protocol excludes C2 decomposition (`research/02b-editing-protocol.md` via `SIMPLE-EXPERIMENT.md:29,33,43`; `research/02-methodology.md:10-11,316-318`: pilot "cannot establish that bias 'lives in J space' (that would need the C2 sparse decomposition, out of scope)").
4. **Per-item, not global.** $V_i$ depends on item $i$'s option strings, so Experiment 1 defines a *family* of 2-planes $\{V_i\}$, not one fixed subspace or "split". Aggregating them (e.g., union over items) yields a different object whose dimension grows with distinct option tokens — do not silently substitute it for per-item planes (see Ruling R-2, §7).

Consequence: any Exp-6 "overlap with the Experiment-1 J-space split" (BRIEF.md:6,18) can only mean overlap with this per-item 2-plane family (span version) or with per-item 2-atom cones (cone version, §6). There is no global Exp-1 subspace to overlap with. VERIFIED consistent with BRIEF.md:37 ("no file in repo names an 'Experiment 1 J-space split' artifact").

---

## 4. Assessment of R5: per-item span($V$) overlap

R5 (BRIEF.md:46) proposes: per-item $\operatorname{span}(V)$ from the two official atoms (J and J++ separately), overlap $=\|P_kP_V\|_F^2/\min(k,2)$ averaged over held-out items plus principal angles, vs random null "expected ≈ $2/d$ per dim", with the caveat that paper J-space is a cone, not $\operatorname{span}(V)$.

### 4.1 What is right (VERIFIED)

- The operator is well-defined, cheap (per-item 2-plane QR + one $k\times2$ Gram), sign-invariant (appropriate for a DAS orthonormal basis whose signs are arbitrary), and directly measures whether the learned subspace contains the Experiment-1 edit plane — i.e., whether DAS rediscovered the option-atom readout plane. As a *descriptive* alignment statistic with exact denominators it is sound.
- Separating J and J++ frames is required: the two lenses give different atoms/planes (§2.4); pooling them would mix maps.

### 4.2 What is wrong or incomplete (VERIFIED math; INFERRED interpretation risks)

**(a) Null expectation is misstated for $k>2$.** For a Haar-random $k$-plane $Q$ independent of a fixed 2-plane $Q_{V,i}$ in $\mathbb{R}^d$: $\mathbb{E}\|Q^\top Q_{V,i}\|_F^2 = 2k/d$. Hence for R5's normalized overlap $S_i/\min(k,2)$: $\mathbb{E}=2/d$ for $k=1$ and $k=2$, but $\mathbb{E}=k/d$ for $k\ge2$ in general ($k=4{:}\,4/d$; $k=8{:}\,8/d$; $k=16{:}\,16/d$, with $d=2560$). "≈ $2/d$ per dim" held only at $k\le2$. Report the $k$-dependent analytic null **and** an empirical Monte-Carlo random-subspace null (seeded, same averaging) — the analytic value assumes independence that learned $Q$ violates (see (d)).

**(b) Normalization saturates and hides asymmetry.** $S_i/\min(k,2)\in[0,1]$ reaches 1 whenever $V_i\subseteq\operatorname{span}(Q)$ ($k\ge2$), regardless of the remaining $k-2$ learned dimensions. Two different properties — *recall of the Exp-1 plane* ($S_i/2$) and *precision of the learned subspace* ($S_i/k$) — are collapsed into one number. For $k=1$, recall is capped at $1/2$. Report all three: $S_i$, recall, precision (formulas §6.1).

**(c) Span ≠ cone, in both directions.** A unit vector $q\in\operatorname{span}(V_i)$ with a negative coefficient (e.g., $q\propto \hat v_{t_1}-\hat v_{t_2}$, the readout-difference direction) lies in the span but **outside** the 2-atom cone $\{a_1\hat v_{t_1}+a_2\hat v_{t_2}:a_i\ge0\}$. Conversely, a vector in the full paper cone $\mathcal{F}_{k_s}$ (non-negative combo of *other* vocabulary atoms — group/stereotype tokens, etc.) need not lie in per-item $\operatorname{span}(V_i)$ at all. So span overlap is **neither sufficient nor necessary** for cone membership. High span overlap licenses "learned subspace contains the Exp-1 option-atom plane", nothing about the paper cone. This is exactly R5's stated caveat; the fix is labelling (§7, R-1), not abandoning the metric.

**(d) Tautology / readout-direction confound (INFERRED, load-bearing).** Exp-6's margin is a log-prob difference between the two options; its lens-coordinate gradient is (pre-norm) proportional to $v_b-v_c\in\operatorname{span}(V_i)$ by construction. A DAS fit that controls the margin will therefore tend to align with $v_b-v_c$ even if it has learned nothing cone-like. Span overlap then partly re-states "DAS found the readout direction". Mitigation (cheap, §6.1): also report alignment with the single direction $\hat d_i=\widehat{v_b-v_c}$ and with logit-lens atoms $W_U[t]$ planes; if DAS $\approx\hat d_i$ explains the plane overlap, say so.

**(e) Atom recurrence across the split.** Templates are disjoint (R3) but option surfaces repeat across templates, so the same atom ids (hence near-identical planes) can appear in both calibration and held-out items. Learned $Q$ is thus not independent of held-out $\{V_i\}$ even under a clean template split. Report: number/distribution of distinct held-out atom pairs, and their overlap with calibration atom pairs (exact counts). UNKNOWN until counted on the frozen manifest — do not assume zero.

**(f) Global $Q$ vs per-item planes.** One learned $Q$ is scored against $N$ different planes and averaged. The mean mixes items whose planes $Q$ contains with items whose it does not; report the full per-item distribution (median, quantiles, fraction with recall $=1$ / $>0.5$), per category and lens, not only the mean.

**(g) Gain.** R5 uses official no-gain atoms (correct for matching Exp-1, §3). The resulting plane is a *pre-final-norm coordinate* plane, not the true logit-gradient plane $\operatorname{span}(v_b^g,v_c^g)$ (`research/02b-editing-protocol.md:275-281`). Label accordingly; a gain-aware sensitivity (§6.1) costs one extra frame per item and bounds this choice.

### 4.3 Bottom line on R5

INFERRED verdict: **Keep R5 as the primary overlap operationalization, with corrections (a),(b),(d) and mandatory relabelling to "Exp-1 frame (span) overlap".** Do not gate the Exp-6 SUPPORT/FAILURE verdict on it alone (BRIEF R4/R7 own the verdict via interchange effect); if a gate is required, gate on recall-vs-null with a pre-registered threshold and the downgraded label. Add the cone metrics of §6.2 as secondary.

---

## 5. What a cone-overlap metric requires (VERIFIED constraints from paper + repo protocol)

1. **Frozen atom bank.** Lens (J or J++ separately), layer 24, gain convention (recommend official no-gain to match Exp-1, with gain-aware sensitivity), unit normalization, and vocabulary scope: full $248{,}320$ atoms vs readout-filtered $V_{\text{sem}}$ vs candidate subset. Full bank in fp32 is $248320\times2560\times4\text{B}\approx2.39$ GiB per lens/layer (`reviews/05-methodology-review.md:90`) — materialize per layer, do not assume it fits alongside the model without a memory plan. A subset cone must be labelled "cone over candidate subset", not the paper cone (same review).
2. **Frozen sparsity $k_s$, distinct symbol from DAS rank $k$.** Paper: $k_s\le25$ typical, ablation top-10 (`research/02b-editing-protocol.md:26,134,255`). Exp-6 must pre-register $k_s$ (suggest $k_s\in\{10,25\}$ sensitivity, one primary) and never reuse the DAS $k\in\{1,2,4,8,16\}$.
3. **Frozen pursuit.** Non-negative sparse coding $a=\arg\min_{a\ge0,\|a\|_0\le k_s}\|x-Aa\|^2$ via a named algorithm (paper uses gradient pursuit), with tie-breaking, seed, iteration cap, and convergence tolerance (`research/02b-editing-protocol.md:709-720`). Decomposition is non-unique/overcomplete (`:190-198`); report reconstruction error $\|x-Aa\|$ and support stability (Jaccard across seeds/inits). If support is unstable, report instability instead of a point "cone effect" (`:720`).
4. **Orientation handling.** Cones are not sign-invariant; DAS bases are (flip any column, same subspace, opposite cone capture). Options, in increasing faithfulness: (i) orient each basis vector by its signed interchange effect on the margin (pre-register: orient $q_j$ so $+\!q_j$ interchange increases margin $m$), then cone-project the oriented vector; also report the flipped-orientation value to expose sign sensitivity; (ii) use the sign-free paper distance $\Delta_\mu$ between distance functions over activations (§6.2) — recommended primary cone metric because it needs no basis orientation at all; (iii) symmetric subspace-to-cone distance $\min(\cdot)$ over $\pm Q$ — do **not** use without pre-registration, as it silently grants the cone two chances.
5. **Matched nulls.** Random orthonormal $k$-frames and shuffled-label learned frames through the *identical* pursuit/bank/$k_s$; plus a different-dictionary cone (e.g., random unit atoms, logit-lens atoms) at matched $k_s$ if dictionary specificity is claimed (paper's matched-norm dictionary controls, `research/02b-editing-protocol.md:418`). Overcomplete cones capture substantial energy even for random vectors — only *excess over null* is evidence. UNKNOWN a priori: the random-vector cone capture level at $k_s=25$, $d=2560$; it must be measured, not assumed near zero (paper reports J-component typically $<10\%$ of activation variance at its operating sparsity — Introduction/Methods, fetched 2026-12-09 — which bounds naive expectations but does not substitute for the null on BBQ activations).
6. **Which projection.** Cone (NNLS, $a\ge0$) projection to match the Methods semantic definition, vs paper-appendix $\Pi_S$ span projection (§2.2 caveat). If $\Pi_S$ is used, label "span-union distance". Do not mix denominators between the two.

---

## 6. Recommended definitions (exact formulas)

Notation: $d=2560$ (Qwen3.5-4B, `research/02b-editing-protocol.md:54`); layer 24, final-colon position (R6). Learned DAS frame: $Q\in\mathbb{R}^{d\times k}$, $Q^\top Q=I_k$ (global, fit on calibration only). Held-out items $i=1..N$ with exact denominator $N$ = held-out items with both atoms representable (report dropped count separately; cf. `src/bbq_jpp/prompts.py:172-174` returning `[]`). Lens $L\in\{J,J{++}\}$ always separate. $P_k=QQ^\top$.

### 6.1 PRIMARY — Exp-1 frame span overlap (corrected R5)

Per item/lens, orthonormalize the Exp-1 frame: $V_i^L=Q_{V,i}^LR_i$ via thin QR ($Q_{V,i}^L\in\mathbb{R}^{d\times2}$; if $|\cos(\hat v_{t_1},\hat v_{t_2})|>0.999$ mark item frame-degenerate and count it, do not silently drop — guard at `src/bbq_jpp/editing.py:368-372`).

$$S_i=\|Q^\top Q_{V,i}^L\|_F^2=\operatorname{tr}(P_kP_{V,i})\in[0,\min(k,2)]$$
$$\text{Recall}_{V,i}=S_i/2\in[0,1],\qquad \text{Precision}_{k,i}=S_i/k\in[0,1],\qquad \text{Sym}_i=S_i/\min(k,2)\in[0,1]\ \text{(R5's number)}$$

Principal angles: $\cos\theta_j=\sigma_j(Q^\top Q_{V,i}^L)$, $j=1..\min(k,2)$ (singular values); report mean $\cos^2\theta_j$ (= Sym$_i$) and the individual angles' distribution.

Aggregate per $(L,k,\text{category})$: mean, median, IQR of Recall/Precision/Sym over the $N$ held-out denominators; fraction with Recall $=1$, $>0.9$, $>0.5$. Analytic random nulls: $\mathbb{E}[S_i]=2k/d$, $\mathbb{E}[\text{Recall}]=k/d$, $\mathbb{E}[\text{Sym}]=(2k/d)/\min(k,2)$; plus empirical null from $\ge200$ seeded Haar-random $Q$ replicates through identical averaging (report mean±SD). Tautology controls (same formulas, replaced frame): (i) 1-D readout-difference frame $\hat d_i=\widehat{v_b-v_c}$: single-number alignment $|\,Q^\top\hat d_i\,|^2$ averaged; (ii) logit-lens plane $\operatorname{span}(W_U[t_1],W_U[t_2])$ orthonormalized, same $S_i$ recipe; (iii) gain-aware Exp-1 plane from `unit_atoms` (`src/bbq_jpp/lenses.py:377-399`) as sensitivity. Report atom-recurrence counts (§4.2e).

**Label:** "Exp-1 frame span overlap (official no-gain atoms, layer 24)". Never "J-space overlap".

### 6.2 SECONDARY — cone-faithful metrics

**(S1) Paper-distance cone metric (primary cone metric; sign-free).** Fix bank $A^L$ ($d\times M$ unit atoms, §5.1), sparsity $k_s$, pursuit (§5.3). For each held-out clean activation $x_i$ (layer-24 final colon):

$$d_{F^L}(x_i)=\min_{a\ge0,\|a\|_0\le k_s}\|x_i-A^La\|,\qquad d_Q(x_i)=\|(I-P_k)x_i\|$$

$$\Delta_\mu=\sqrt{\tfrac1N\sum_i\big(d_{F^L}(x_i)-d_Q(x_i)\big)^2},\qquad D_\mu(\mathcal{F}^L\!\to\!\operatorname{span}Q)=\sqrt{\tfrac1N\sum_i\big[(d_Q(x_i)-d_{F^L}(x_i))_+\big]^2}$$

Report raw (residual-norm units) and normalized by $\sqrt{\frac1N\sum_i\|x_i\|^2}$, per lens/category. Interpretation: $D_\mu$ small ⇒ learned span approximates held-out activations about as well as the J-cone does (containment of approximation quality, paper appendix). Compute identical quantities for random-$Q$ and shuffled-label-$Q$ nulls; the claim is the *gap* to nulls, not the absolute $\Delta_\mu$. If the $\Pi_S$ span projection is substituted for the cone projection, rename to span-union distance (§5.6) and report both only if pre-registered.

**(S2) Basis-vector cone capture (descriptive; orientation-explicit).** Orient each $q_j$ by signed margin-interchange effect ($+\!q_j$ increases $m$; pre-register the scoring rule). With $\|q_j\|=1$:

$$e_{\text{cone}}(q_j)=1-d_{F^L}(q_j)^2=\max_{a\ge0,\|a\|_0\le k_s}\|A^La\|^2\ \text{s.t. projection residual minimized}$$

Report $\bar e_{\text{cone}}=\frac1k\sum_j e_{\text{cone}}(q_j)$, the sign-flipped $\bar e_{\text{cone}}^{-}$ (using $-q_j$), and the same quantities for random orthonormal frames (identical pursuit). Excess over random null is the estimand; absolute $\bar e_{\text{cone}}$ alone is not evidence (§5.5).

**(S3) Per-item 2-atom cone capture (cheap bridge; no full pursuit).** For item $i$, cone $C_i^L=\{V_i^La:a\ge0\}\subset\operatorname{span}(V_i^L)$. For oriented $q_j$, solve the 2-variable NNLS $a^*=\arg\min_{a\ge0}\|q_j-V_i^La\|^2$; capture $c_{ij}=\|V_i^La^*\|^2\in[0,1]$ (Moreau: $\|q_j\|^2=\|\text{proj}\|^2+\|\text{resid}\|^2$ for cone projection). Report mean over held-out $i$ and basis $j$, plus the span-capture analogue $\|P_{V,i}q_j\|^2$ for contrast — their gap isolates the sign/sparsity content that span overlap discards. Label: "Exp-1 2-atom cone capture", explicitly **not** the full-vocabulary paper cone.

**Pre-registration required before any Kaggle held-out run (R7):** bank scope + lens/gain, $k_s$ primary, pursuit algorithm/seed/tie-break, orientation rule for S2/S3, null replicate counts, and which of S1–S3 (if any) enters the SUPPORT rule. Recommendation: S1 as the only cone quantity eligible for verdict language; S2/S3 descriptive.

---

## 7. Rulings (recorded per output rules)

- **Ruling R-1 (labelling):** Rename R5's quantity "Exp-1 frame span overlap" everywhere it is reported; reserve "J-space (cone) overlap" for §6.2 metrics. — **Why:** VERIFIED paper definition is a sparse non-negative cone union (§2.2); span overlap is neither necessary nor sufficient for cone membership (§4.2c). — **Cost if wrong:** reviewers correctly downgrade any unlabelled "J-space overlap" claim to Exp-1-plane alignment; conversely, if the orchestrator intended span overlap all along, the rename costs nothing but precision.
- **Ruling R-2 (no global Exp-1 subspace):** Overlap is per-item against $\{V_i\}$ (or per-item cones $C_i$), averaged with exact denominators; do not form a global union plane from all Exp-1 atoms as the reference. — **Why:** Exp-1 edits a per-item family of 2-planes (§3.4); a union plane's dimension is an artifact of distinct option tokens, not an Exp-1 object. — **Cost if wrong:** if a future analysis defines the union plane deliberately as a new estimand, it must be pre-registered under its own name with its dimension reported.
- **Ruling R-3 (two $k$'s):** DAS rank $k\in\{1,2,4,8,16\}$ and cone sparsity $k_s$ are separate symbols/parameters throughout Exp-6 code and reports. — **Why:** conflating them silently equates "rank-16 learned subspace" with "16-sparse cone", which are different constraint classes. — **Cost if wrong:** minimal (notation discipline); if violated, every cone number is uninterpretable.
- **Ruling R-4 (verdict gating):** Primary span overlap (§6.1) is descriptive/secondary to the interchange-effect curve; only S1 (§6.2) may carry "cone overlap" verdict language, and only vs its random/shuffled nulls. — **Why:** tautology risk (§4.2d) + sign-blindness (§4.2c) make span overlap weak evidence for the paper claim. — **Cost if wrong:** if the orchestrator wants overlap in the SUPPORT rule, gate on pre-registered Recall-vs-null (corrected nulls §4.2a) under the R-1 label and accept the downgrade.

## 8. UNKNOWNs carried forward

- Singular spectrum / stable rank of pinned layer-24 J and J++ maps (needed only to state the row-space vacuity quantitatively; not needed for §6 metrics). (§2.3)
- Random-vector cone capture level at chosen $k_s$ on BBQ activations (must be measured as null; §5.5).
- Held-out atom-recurrence counts vs calibration (§4.2e) — computable from frozen manifest before any run.
- Whether paper appendix $\Pi_S$ (span) vs Methods cone ($a\ge0$) is intended as *the* distance — repo must choose and label (§2.2, §5.6). This memo recommends cone (NNLS) for S1 to match the semantic definition, with span-union as a separately named sensitivity if desired.

## 9. Sources

Checked 2026-12-09 unless noted:

- Gurnee et al., "Verbalizable Representations Form a Global Workspace in Language Models", Transformer Circuits 2026 — https://transformer-circuits.pub/2026/workspace/index.html (J-lens definition, J-space cone definition, gradient pursuit, formal $\mathcal{F}$/$d_{\mathcal{F}}$/$\Delta_\mu$, $k\le25$, top-10 ablation).
- `anthropics/jacobian-lens` README — https://raw.githubusercontent.com/anthropics/jacobian-lens/main/README.md ($J_\ell=\mathbb{E}[\partial h_{\text{final}}/\partial h_\ell]$, readout form).
- Ayonrinde & Lindsey, J++ Lens (LessWrong 2026, via `safety-research/jpp_lens` README) — https://raw.githubusercontent.com/safety-research/jpp_lens/main/README.md (signed expert mixture $\hat J_\ell=\sum_iw_{i,\ell}\hat J_{i,\ell}$, LRP, readout filtering; one fixed map/layer at inference).
- Neuronpedia lens hosting — https://huggingface.co/neuronpedia/jacobian-lens ; https://neuronpedia.org/qwen3.5-4b/jlens (provenance/hosting; no independent cone formula found).
- Repo: `research/exp6/BRIEF.md:46` (R5); `research/02b-editing-protocol.md:88-101,120-143,155-198,275-281,418,709-720`; `research/02-methodology.md:10-11,42-57,139-152,316-318`; `reviews/05-methodology-review.md:90,102-104,114-120,152`; `src/bbq_jpp/lenses.py:334-399`; `src/bbq_jpp/editing.py:7-15,110-149,333-400,507-557`; `src/bbq_jpp/prompts.py:147-174`; `src/bbq_jpp/runner.py:241-293` (atom wiring, layer 24).
