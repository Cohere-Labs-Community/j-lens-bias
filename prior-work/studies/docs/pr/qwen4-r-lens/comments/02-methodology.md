## 02 / 10 · What did we remove?

The intervention acts on **one 2,048-dimensional write**. At each valid token position we capture the combined MoE output before Qwen4 injects it into the four residual branches. Changing this one write keeps the projection and its complement in the same coordinate system. The model's own injection weights distribute the changed write across branches.

The [Qwen4 R-out maps](https://huggingface.co/lyraaaa/qwen4-rs-lenses/tree/0f135a32ebef0648c67e27a196bbfc778ae971ee) describe the influence of writes on a mixed representation after block 38. The remaining model computation, including block 39, produces the scored logits. The R-lens defines where to intervene. We measure the effect using the model’s own next-token probabilities.

### Defining inside and outside

For layer $L$, take the leading $k$ orthonormal eigenvectors of the following matrix as the columns of $V$. Here $R_L$ is the R-out map and $W_U$ is the language model head.

$$
G_L = R_L^\top W_U^\top W_U R_L, \qquad k=256.
$$

We estimate the gender-associated direction from the last real token of matched discovery prompts. We project that direction into the basis and take the remaining component.

$$
d = \mathbb{E}[h_F] - \mathbb{E}[h_M],\quad
d_R = V V^\top d,\quad d_{\perp}=d-d_R.
$$

For each edit, separately normalize the relevant vector to a unit direction $u$. For the raw ablation use

$$
h' = h - (h^\top u)u.
$$

The [basis code](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp_qwen4/src/build.py) computes the Gram matrix in FP64. The [hook and replay code](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp_qwen4/src/engine.py) applies the edit at every valid token and replays downstream blocks. [Direction construction](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp_qwen4/src/geometry.py) checks orthogonality and reconstruction before normalization.

<details>
<summary>How much direction energy falls inside the basis?</summary>

The [diagnostics](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/directions.json) give 13.88% at layer 22 and 11.10% at layer 30. An isotropic vector would have an expected share of 256/2,048 = 12.5%. Energy describes the geometry of the discovery direction. It cannot establish which edit has the greater effect on answers.

</details>

**Interpretation limit.** This is an extension of the J/J++ question to a different representation. [The methodology](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/METHODOLOGY.md) documents the distinction between the R-out target and the intervention in the earlier study.
